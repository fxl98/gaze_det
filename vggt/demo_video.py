import os
import glob
import cv2
import torch
from datetime import datetime

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


# ------------ 1. 从视频中按 1fps 抽帧，保存到临时目录 ------------

def extract_frames_from_video(video_path, fps_sample=1.0):
    """
    从 video_path 里每秒抽一帧，保存到:
        target_dir/images/*.png
    返回 (target_dir, image_dir, image_paths)
    """
    # 生成一个唯一的目录名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target_dir = f"input_images_{timestamp}"
    image_dir = os.path.join(target_dir, "images")
    os.makedirs(image_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # 保险起见给个默认值
    frame_interval = int(fps * (1.0 / fps_sample))  # 这里 1.0/fps_sample = 1秒抽一帧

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
    print(f"Extracted {len(image_paths)} frames to {image_dir}")
    if len(image_paths) == 0:
        raise ValueError("No frames extracted from video.")
    return target_dir, image_dir, image_paths


# ------------ 2. 跑 VGGT 模型（基本照搬 run_model 逻辑） ------------

def run_vggt_on_images(image_paths, model, device="cuda"):
    """
    给定若干图片路径，用 VGGT 推理，并返回 predictions 字典。
    """
    model = model.to(device)
    model.eval()

    images = load_and_preprocess_images(image_paths).to(device)
    print(f"Preprocessed images shape: {images.shape}")

    # 和 demo 一样的 dtype 逻辑
    if device == "cuda":
        cc = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    with torch.no_grad():
        if device == "cuda":
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = model(images)
        else:
            predictions = model(images)

    # 下面这部分是你 demo 里的几何后处理逻辑，可以按需保留或删掉
    print("Converting pose encoding to extrinsic and intrinsic matrices...")
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    # tensor -> numpy, 去掉 batch 维度
    for key in list(predictions.keys()):
        if isinstance(predictions[key], torch.Tensor):
            predictions[key] = predictions[key].detach().cpu().numpy().squeeze(0)
    predictions["pose_enc_list"] = None

    # 从 depth map 反投影出世界坐标点
    print("Computing world points from depth map...")
    depth_map = predictions["depth"]   # (S, H, W, 1)
    world_points = unproject_depth_map_to_point_map(
        depth_map, predictions["extrinsic"], predictions["intrinsic"]
    )
    predictions["world_points_from_depth"] = world_points

    if device == "cuda":
        torch.cuda.empty_cache()

    return predictions


# ------------ 3. 主函数：从 mp4 -> 帧 -> VGGT ------------

def main():
    video_path = "/data3/xuelu/vggt/test.mp4"  # TODO: 换成你的 mp4 路径

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # 初始化模型（和 Gradio demo 一样从 ckpt 加）
    print("Loading VGGT model...")
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    state_dict = torch.hub.load_state_dict_from_url(_URL)
    model.load_state_dict(state_dict)

    # 1) 抽帧
    target_dir, image_dir, image_paths = extract_frames_from_video(video_path, fps_sample=1.0)
    print("Frames saved in:", image_dir)

    # 2) 跑 VGGT
    predictions = run_vggt_on_images(image_paths, model, device=device)

    # 这里你可以根据需要做后续处理 / 保存
    # 比如保存 npz:
    save_path = os.path.join(target_dir, "predictions.npz")
    import numpy as np
    np.savez(save_path, **predictions)
    print("Predictions saved to:", save_path)


if __name__ == "__main__":
    main()
