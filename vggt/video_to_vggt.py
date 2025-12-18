# -*- coding: utf-8 -*-
"""
Pipeline: video(.mp4) -> VGGT -> per-frame scan_XXXX.obj

Usage:
    python video_to_vggt_meshes.py \
        --video_path /path/to/video.mp4 \
        --fps_sample 1.0 \
        --stride 4 \
        --output_root /path/to/output_root

说明：
- video_path: 输入 mp4 视频路径
- fps_sample: 抽帧频率（每秒抽多少帧，默认 1.0）
- stride: 对 VGGT 点云做网格化时的下采样步长（越大顶点数越少，默认 4）
- output_root: 输出根目录；不填的话会在当前目录下自动建一个带时间戳的文件夹
"""

import os
import sys
import argparse
from datetime import datetime

import cv2
import numpy as np
import torch

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


# ------------------------------------------------------------
# 1. 从视频中抽帧
# ------------------------------------------------------------
def extract_frames_from_video(video_path, fps_sample=1.0, output_root=None):
    """
    从 video_path 里按 fps_sample 抽帧，保存到:
        target_dir/images/*.png
    返回 (target_dir, image_dir, image_paths)
    """
    if output_root is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        target_dir = f"vggt_video_proc_{timestamp}"
    else:
        target_dir = output_root

    image_dir = os.path.join(target_dir, "images")
    os.makedirs(image_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # fallback
    frame_interval = int(max(1, fps / fps_sample))

    image_paths = []
    count = 0
    video_frame_num = 0
    while True:
        gotit, frame = cap.read()
        if not gotit:
            break
        count += 1
        if count % frame_interval == 0:
            out_path = os.path.join(image_dir, f"{video_frame_num:06d}.png")
            cv2.imwrite(out_path, frame)
            image_paths.append(out_path)
            video_frame_num += 1

    cap.release()
    image_paths = sorted(image_paths)
    print(f"[extract] Extracted {len(image_paths)} frames to {image_dir}")
    if len(image_paths) == 0:
        raise ValueError("No frames extracted from video.")
    return target_dir, image_dir, image_paths


# ------------------------------------------------------------
# 2. 跑 VGGT 拿到 world_points_from_depth
# ------------------------------------------------------------
def run_vggt_on_images(image_paths, device="cuda"):
    """
    给定若干图片路径，用 VGGT 推理，并返回 predictions 字典。
    我们关心：
      - predictions["world_points_from_depth"] : (S, H, W, 3)
    """
    print("[vggt] Loading VGGT model...")
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    state_dict = torch.hub.load_state_dict_from_url(_URL)
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    images = load_and_preprocess_images(image_paths).to(device)
    print(f"[vggt] Preprocessed images shape: {images.shape}")

    if device == "cuda" and torch.cuda.is_available():
        cc_major = torch.cuda.get_device_capability()[0]
        dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    else:
        dtype = torch.float32

    with torch.no_grad():
        if device == "cuda" and torch.cuda.is_available():
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = model(images)
        else:
            predictions = model(images)

    # 计算 extrinsic / intrinsic
    print("[vggt] Converting pose encoding to extrinsic / intrinsic ...")
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    # 转 numpy, 去掉 batch 维度
    for key in list(predictions.keys()):
        if isinstance(predictions[key], torch.Tensor):
            predictions[key] = predictions[key].detach().cpu().numpy().squeeze(0)

    # 从 depth 反投影到 world_points
    print("[vggt] Computing world points from depth map ...")
    depth_map = predictions["depth"]   # (S, H, W, 1)
    world_points = unproject_depth_map_to_point_map(
        depth_map, predictions["extrinsic"], predictions["intrinsic"]
    )
    predictions["world_points_from_depth"] = world_points

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions


# ------------------------------------------------------------
# 3. 把 world_points 转成一个 mesh (OBJ)
# ------------------------------------------------------------
def write_obj(vertices, faces, out_path):
    """
    简单写一个 .obj 文件：只包含 v / f。
    vertices: (N, 3)
    faces: (M, 3)  0-based -> obj 要 +1
    """
    with open(out_path, "w") as f:
        for v in vertices:
            f.write(f"v {float(v[0])} {float(v[1])} {float(v[2])}\n")
        for tri in faces:
            f.write(
                f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n"
            )
    print(f"[mesh] Saved OBJ to {out_path} (V={len(vertices)}, F={len(faces)})")


def depth_points_to_mesh(predictions, frame_idx, out_obj_path, stride=4):
    """
    从 predictions["world_points_from_depth"][frame_idx] 生成一个规则网格 mesh:

    - world_points_from_depth: (S, H, W, 3)
    - 选定 frame_idx: (H, W, 3)
    - 下采样 stride（比如 4），构造 grid faces
    """
    wp = predictions["world_points_from_depth"]  # (S, H, W, 3)
    if wp.ndim != 4:
        raise ValueError(f"world_points_from_depth shape unexpected: {wp.shape}")
    S, H, W, C = wp.shape
    if frame_idx < 0 or frame_idx >= S:
        raise ValueError(f"frame_idx {frame_idx} out of range [0, {S-1}]")

    pts = wp[frame_idx]  # (H, W, 3)

    # 有些点可能是 inf / nan，做个有效 mask
    valid_mask = np.isfinite(pts).all(axis=-1)  # (H, W)

    # 下采样
    pts_ds = pts[::stride, ::stride, :]         # (Hs, Ws, 3)
    mask_ds = valid_mask[::stride, ::stride]    # (Hs, Ws)
    Hs, Ws, _ = pts_ds.shape

    # 展平顶点
    vertices = pts_ds.reshape(-1, 3)  # (Hs*Ws, 3)

    # 构造 grid faces（两个三角形拼成一个小方格）
    faces = []
    for i in range(Hs - 1):
        for j in range(Ws - 1):
            idx0 = i * Ws + j
            idx1 = i * Ws + (j + 1)
            idx2 = (i + 1) * Ws + j
            idx3 = (i + 1) * Ws + (j + 1)

            # 任意一个顶点无效，就不要这个 quad
            if not (mask_ds[i, j] and mask_ds[i, j + 1] and mask_ds[i + 1, j] and mask_ds[i + 1, j + 1]):
                continue

            faces.append([idx0, idx2, idx1])
            faces.append([idx1, idx2, idx3])

    faces = np.array(faces, dtype=np.int32)
    write_obj(vertices, faces, out_obj_path)


# ------------------------------------------------------------
# 4. 主入口：为所有帧生成 .obj
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True, help="输入 mp4 视频路径")
    parser.add_argument("--fps_sample", type=float, default=1.0, help="抽帧频率 (每秒几帧, 默认 1.0)")
    parser.add_argument("--stride", type=int, default=4, help="网格下采样 stride，越大网格越稀疏")
    parser.add_argument("--output_root", type=str, default=None, help="输出根目录（可选）")
    args = parser.parse_args()

    video_path = args.video_path
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"video_path not found: {video_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[main] Device: {device}")

    # 1) 从视频抽帧
    target_dir, image_dir, image_paths = extract_frames_from_video(
        video_path, fps_sample=args.fps_sample, output_root=args.output_root
    )
    print(f"[main] Frames saved in: {image_dir}")

    # 2) VGGT 推理
    predictions = run_vggt_on_images(image_paths, device=device)

    # 3) 为所有帧生成 .obj
    wp = predictions["world_points_from_depth"]
    if wp.ndim != 4:
        raise ValueError(f"world_points_from_depth shape unexpected: {wp.shape}")
    S, H, W, C = wp.shape
    print(f"[main] world_points_from_depth shape: S={S}, H={H}, W={W}, C={C}")

    mesh_dir = os.path.join(target_dir, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)

    for fi in range(S):
        out_obj = os.path.join(mesh_dir, f"scan_frame_{fi:04d}.obj")
        depth_points_to_mesh(
            predictions,
            frame_idx=fi,
            out_obj_path=out_obj,
            stride=args.stride,
        )

    print("\n========== Done ==========")
    print(f"Video: {video_path}")
    print(f"Output root: {target_dir}")
    print(f"Meshes dir: {mesh_dir}")
    print(f"Total frames with OBJ: {S}")
    print("======================================\n")


if __name__ == "__main__":
    main()

#python video_to_vggt.py --video_path /data3/xuelu/test.mp4 --fps_sample 1.0 --stride 4 --output_root /data3/xuelu/vggt/vggt_out
