# -*- coding: utf-8 -*-
"""
Single image(.png/.jpg) -> VGGT -> mesh OBJ (named by input image filename)

Usage:
  python image_to_vggt.py \
    --image_path /path/to/image.jpg \
    --stride 4 \
    --output_root /path/to/output_root

Outputs:
  {output_root}/meshes/{image_basename}.obj
"""

import os
import argparse
from datetime import datetime

import numpy as np
import torch

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


# ------------------------------------------------------------
# 1) VGGT inference on images -> predictions (numpy)
# ------------------------------------------------------------
def run_vggt_on_images(image_paths, device="cuda"):
    print("[vggt] Loading VGGT model...")
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    state_dict = torch.hub.load_state_dict_from_url(_URL, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    images = load_and_preprocess_images(image_paths).to(device)
    print(f"[vggt] Preprocessed images shape: {tuple(images.shape)}")

    if device == "cuda" and torch.cuda.is_available():
        cc_major = torch.cuda.get_device_capability()[0]
        amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    else:
        amp_dtype = torch.float32

    with torch.no_grad():
        if device == "cuda" and torch.cuda.is_available():
            with torch.cuda.amp.autocast(dtype=amp_dtype):
                predictions = model(images)
        else:
            predictions = model(images)

    # pose -> extrinsic / intrinsic
    print("[vggt] Converting pose encoding to extrinsic / intrinsic ...")
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    # tensor -> numpy, remove batch dim
    for k in list(predictions.keys()):
        if isinstance(predictions[k], torch.Tensor):
            predictions[k] = predictions[k].detach().cpu().numpy().squeeze(0)

    # depth -> world points
    print("[vggt] Computing world points from depth map ...")
    depth_map = predictions["depth"]  # (S, H, W, 1)
    world_points = unproject_depth_map_to_point_map(
        depth_map, predictions["extrinsic"], predictions["intrinsic"]
    )
    predictions["world_points_from_depth"] = world_points

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions


# ------------------------------------------------------------
# 2) Mesh writing utilities
# ------------------------------------------------------------
def write_obj(vertices, faces, out_path):
    """
    vertices: (N,3)
    faces: (M,3) 0-based, written as 1-based in OBJ
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for v in vertices:
            f.write(f"v {float(v[0])} {float(v[1])} {float(v[2])}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")
    print(f"[mesh] Saved OBJ to {out_path} (V={len(vertices)}, F={len(faces)})")


def depth_points_to_mesh(predictions, frame_idx, out_obj_path, stride=4):
    """
    predictions["world_points_from_depth"]: (S,H,W,3)
    Build a regular grid mesh after downsampling with stride.
    """
    wp = predictions["world_points_from_depth"]
    if wp.ndim != 4:
        raise ValueError(f"world_points_from_depth shape unexpected: {wp.shape}")

    S, H, W, C = wp.shape
    if frame_idx < 0 or frame_idx >= S:
        raise ValueError(f"frame_idx {frame_idx} out of range [0, {S-1}]")

    pts = wp[frame_idx]  # (H,W,3)
    valid_mask = np.isfinite(pts).all(axis=-1)  # (H,W)

    # downsample
    pts_ds = pts[::stride, ::stride, :]
    mask_ds = valid_mask[::stride, ::stride]
    Hs, Ws, _ = pts_ds.shape

    vertices = pts_ds.reshape(-1, 3)

    faces = []
    for i in range(Hs - 1):
        for j in range(Ws - 1):
            idx0 = i * Ws + j
            idx1 = i * Ws + (j + 1)
            idx2 = (i + 1) * Ws + j
            idx3 = (i + 1) * Ws + (j + 1)

            # skip if any corner invalid
            if not (mask_ds[i, j] and mask_ds[i, j + 1] and mask_ds[i + 1, j] and mask_ds[i + 1, j + 1]):
                continue

            faces.append([idx0, idx2, idx1])
            faces.append([idx1, idx2, idx3])

    faces = np.asarray(faces, dtype=np.int32)
    write_obj(vertices, faces, out_obj_path)


# ------------------------------------------------------------
# 3) Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True, help="Input single image path (.jpg/.png)")
    parser.add_argument("--stride", type=int, default=4, help="Downsample stride for meshing (bigger -> fewer verts)")
    parser.add_argument("--output_root", type=str, default=None, help="Output directory (optional)")
    args = parser.parse_args()

    if not os.path.isfile(args.image_path):
        raise FileNotFoundError(f"image_path not found: {args.image_path}")

    # output dir
    if args.output_root is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_dir = f"vggt_image_proc_{timestamp}"
    else:
        out_dir = args.output_root
    os.makedirs(out_dir, exist_ok=True)

    mesh_dir = os.path.join(out_dir, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)

    # obj name = image basename
    img_base = os.path.splitext(os.path.basename(args.image_path))[0]
    out_obj = os.path.join(mesh_dir, f"{img_base}.obj")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[main] Device: {device}")
    print(f"[main] Image: {args.image_path}")
    print(f"[main] Output OBJ: {out_obj}")

    predictions = run_vggt_on_images([args.image_path], device=device)

    wp = predictions["world_points_from_depth"]
    if wp.ndim != 4:
        raise ValueError(f"world_points_from_depth shape unexpected: {wp.shape}")
    S, H, W, C = wp.shape
    print(f"[main] world_points_from_depth shape: S={S}, H={H}, W={W}, C={C}")

    # single image -> use frame_idx=0
    depth_points_to_mesh(predictions, frame_idx=0, out_obj_path=out_obj, stride=args.stride)

    print("\n========== Done ==========")
    print(f"Image: {args.image_path}")
    print(f"Output root: {out_dir}")
    print(f"Meshes dir: {mesh_dir}")
    print(f"OBJ: {out_obj}")
    print("======================================\n")


if __name__ == "__main__":
    main()
