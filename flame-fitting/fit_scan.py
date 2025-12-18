# -*- coding: utf-8 -*-
'''
Max-Planck-Gesellschaft zur Foerderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights on this computer program.

with the FLAME model. Any use not explicitly granted by the LICENSE is prohibited.

Copyright 2020 Max-Planck-Gesellschaft zur Foerderung der Wissenschaften e.V. (MPG). acting on behalf of its 
Max Planck Institute for Intelligent Systems. All rights reserved.

More information about FLAME is available at http://flame.is.tue.mpg.de.
For comments or questions, please email us at flame@tue.mpg.de
'''

import os
import numpy as np
import chumpy as ch
from os.path import join, splitext

from psbody.mesh import Mesh
from smpl_webuser.serialization import load_model
from sbody.mesh_distance import ScanToMesh
from sbody.robustifiers import GMOf
from sbody.alignment.objectives import sample_from_mesh
from fitting.landmarks import load_embedding, landmark_error_3d, mesh_points_by_barycentric_coordinates
from fitting.util import write_simple_obj, safe_mkdir, get_unit_factor

# -----------------------------------------------------------------------------


def compute_approx_scale(lmk_3d, model, lmk_face_idx, lmk_b_coords, opt_options=None):
    """Compute approximate scale to align scan and model using landmarks."""

    scale = ch.ones(1)
    scan_lmks = scale * ch.array(lmk_3d)
    model_lmks = mesh_points_by_barycentric_coordinates(model, model.f,
                                                        lmk_face_idx, lmk_b_coords)
    lmk_err = scan_lmks - model_lmks

    # options
    if opt_options is None:
        print("fit_lmk3d(): no 'opt_options' provided, use default settings.")
        import scipy.sparse as sp
        opt_options = {}
        opt_options['disp'] = 1
        opt_options['delta_0'] = 0.1
        opt_options['e_3'] = 1e-4
        opt_options['maxiter'] = 2000
        sparse_solver = lambda A, x: sp.linalg.cg(A, x, maxiter=opt_options['maxiter'])[0]
        opt_options['sparse_solver'] = sparse_solver

    # on_step callback
    def on_step(_):
        pass

    ch.minimize(fun=lmk_err,
                x0=[scale, model.trans, model.pose[:3]],
                method='dogleg',
                callback=on_step,
                options=opt_options)
    return scale.r


# -----------------------------------------------------------------------------


def fit_scan(scan,                        # input scan
             lmk_3d,                      # input scan landmarks
             model,                       # model
             lmk_face_idx, lmk_b_coords,  # landmark embedding
             weights,                     # weights for the objectives
             gmo_sigma,                   # weight of the robustifier
             shape_num=300, expr_num=100, opt_options=None):
    """ Fit FLAME model to a 3D scan. """

    # variables
    shape_idx = np.arange(0, min(300, shape_num))        # 0-299
    expr_idx = np.arange(300, 300 + min(100, expr_num))  # 300-399
    used_idx = np.union1d(shape_idx, expr_idx)

    model.betas[:] = np.random.rand(model.betas.size) * 0.0  # init to zero
    model.pose[:] = np.random.rand(model.pose.size) * 0.0    # init to zero
    free_variables = [model.trans, model.pose, model.betas[used_idx]]

    # weights
    print("fit_scan(): use the following weights:")
    for kk in weights.keys():
        print("  weights['%s'] = %f" % (kk, weights[kk]))

    # objectives
    # landmark error
    lmk_err = landmark_error_3d(
        mesh_verts=model, mesh_faces=model.f,
        lmk_3d=lmk_3d, lmk_face_idx=lmk_face_idx, lmk_b_coords=lmk_b_coords
    )

    # scan-to-mesh distance
    sampler = sample_from_mesh(scan, sample_type='vertices')
    s2m = ScanToMesh(scan, model, model.f,
                     scan_sampler=sampler,
                     rho=lambda x: GMOf(x, sigma=gmo_sigma))

    # regularizers
    shape_err = weights['shape'] * model.betas[shape_idx]
    expr_err = weights['expr'] * model.betas[expr_idx]
    pose_err = weights['pose'] * model.pose[3:]  # exclude global rotation

    objectives = {
        's2m':  weights['s2m'] * s2m,
        'lmk':  weights['lmk'] * lmk_err,
        'shape': shape_err,
        'expr':  expr_err,
        'pose':  pose_err
    }

    # options
    if opt_options is None:
        print("fit_lmk3d(): no 'opt_options' provided, use default settings.")
        import scipy.sparse as sp
        opt_options = {}
        opt_options['disp'] = 1
        opt_options['delta_0'] = 0.1
        opt_options['e_3'] = 1e-4
        opt_options['maxiter'] = 2000
        sparse_solver = lambda A, x: sp.linalg.cg(A, x, maxiter=opt_options['maxiter'])[0]
        opt_options['sparse_solver'] = sparse_solver

    # on_step callback
    def on_step(_):
        pass

    # optimize
    from time import time

    # step 1: rigid alignment
    timer_start = time()
    print("\nstep 1: start rigid fitting...")
    ch.minimize(fun=lmk_err,
                x0=[model.trans, model.pose[:3]],
                method='dogleg',
                callback=on_step,
                options=opt_options)
    timer_end = time()
    print("step 1: fitting done, in %f sec\n" % (timer_end - timer_start))

    # step 2: non-rigid alignment
    timer_start = time()
    print("step 2: start non-rigid fitting...")
    ch.minimize(fun=objectives,
                x0=free_variables,
                method='dogleg',
                callback=on_step,
                options=opt_options)
    timer_end = time()
    print("step 2: fitting done, in %f sec\n" % (timer_end - timer_start))

    # return results
    parms = {'trans': model.trans.r, 'pose': model.pose.r, 'betas': model.betas.r}
    return model.r, model.f, parms


# -----------------------------------------------------------------------------


def run_fitting_for_folder(
    scan_dir,
    scan_unit='m',
    output_dir='./output_batch',
    model_path='./models/FLAME2020/generic_model.pkl',   # 可以改成 female/male
    lmk_emb_path='./models/flame_static_embedding.pkl',
    scan_lmk_path='./data/scan_lmks.npy',
):
    """
    批量版本：
      - scan_dir: 存放所有 VGGT mesh .obj 的目录
      - 所有帧共用同一份 landmarks: scan_lmk_path (npy)
      - 为每一帧做 FLAME fitting，输出结果到 output_dir
    """
    if not os.path.isdir(scan_dir):
        raise FileNotFoundError("scan_dir not found: %s" % scan_dir)

    if not os.path.isfile(scan_lmk_path):
        raise FileNotFoundError("Global landmark file not found: %s" % scan_lmk_path)

    safe_mkdir(output_dir)

    # 列出所有 obj
    obj_files = [f for f in os.listdir(scan_dir) if f.lower().endswith('.obj')]
    obj_files = sorted(obj_files)
    if not obj_files:
        raise RuntimeError("No .obj files found in scan_dir: %s" % scan_dir)

    print("Found %d OBJ scans in %s" % (len(obj_files), scan_dir))
    print("Using global landmarks file:", scan_lmk_path)

    # 预加载 landmark embedding（所有帧共用）
    lmk_face_idx, lmk_b_coords = load_embedding(lmk_emb_path)
    print("loaded lmk embedding from:", lmk_emb_path)

    # 预加载 landmarks（所有帧共用）
    lmk_3d_global = np.load(scan_lmk_path)
    print("loaded global scan landmarks, shape:", lmk_3d_global.shape)

    # weights（所有帧共用）
    weights = {}
    weights['s2m'] = 2.0
    weights['lmk'] = 1e-2
    weights['shape'] = 1e-4
    weights['expr'] = 1e-4
    weights['pose'] = 1e-3
    gmo_sigma = 1e-4

    # optimization options（共用）
    import scipy.sparse as sp
    opt_options = {}
    opt_options['disp'] = 1
    opt_options['delta_0'] = 0.1
    opt_options['e_3'] = 1e-4
    opt_options['maxiter'] = 2000
    sparse_solver = lambda A, x: sp.linalg.cg(A, x, maxiter=opt_options['maxiter'])[0]
    opt_options['sparse_solver'] = sparse_solver

    # 单位转换：可选择 per-scan 估计或全局固定
    if scan_unit.lower() == 'na':
        print('scan_unit == NA: will estimate scale separately for each scan based on landmarks')
        scale_factor_global = None
    else:
        scale_factor_global = get_unit_factor('m') / get_unit_factor(scan_unit)
        print('Global scale factor (all scans): %f' % scale_factor_global)

    # 逐个 .obj 处理
    for obj_name in obj_files:
        scan_path = join(scan_dir, obj_name)
        base = splitext(obj_name)[0]

        print("\n==============================")
        print("Processing scan:", scan_path)

        # 载入 scan mesh
        scan = Mesh(filename=scan_path)
        print("  loaded scan mesh")

        # 每一帧拷贝一份 landmarks（避免原地修改）
        lmk_3d = lmk_3d_global.copy()

        # 为当前帧加载一个 FLAME 模型实例（避免参数污染）
        model = load_model(model_path)
        print("  loaded FLAME model from:", model_path)

        # scale scans and scan landmarks
        if scan_unit.lower() == 'na':
            print('  No scale specified - compute approximate scale based on the landmarks')
            scale_factor = compute_approx_scale(lmk_3d, model, lmk_face_idx, lmk_b_coords,
                                                opt_options=opt_options)
            print('  Scale factor (per scan): %f' % scale_factor)
        else:
            scale_factor = scale_factor_global
            print('  Using global scale factor: %f' % scale_factor)

        scan.v[:] *= scale_factor
        lmk_3d[:] *= scale_factor

        # run fitting
        mesh_v, mesh_f, parms = fit_scan(
            scan=scan,
            lmk_3d=lmk_3d,
            model=model,
            lmk_face_idx=lmk_face_idx, lmk_b_coords=lmk_b_coords,
            weights=weights,
            gmo_sigma=gmo_sigma,
            shape_num=300, expr_num=100, opt_options=opt_options
        )

        # 写结果：文件名带上 frame 的 basename
        result_obj_path = join(output_dir, 'fit_scan_result_%s.obj' % base)
        scan_scaled_path = join(output_dir, 'scan_scaled_%s.obj' % base)
        parms_path = join(output_dir, 'fit_scan_parms_%s.pkl' % base)

        write_simple_obj(mesh_v=mesh_v, mesh_f=mesh_f,
                         filepath=result_obj_path, verbose=False)
        print('  output mesh saved to:', result_obj_path)

        write_simple_obj(mesh_v=scan.v, mesh_f=scan.f,
                         filepath=scan_scaled_path, verbose=False)
        print('  scaled scan saved to:', scan_scaled_path)

        import pickle
        with open(parms_path, 'wb') as f:
            pickle.dump(parms, f, protocol=2)
        print('  FLAME parameters saved to:', parms_path)

    print("\nAll done. Results are in:", output_dir)


# -----------------------------------------------------------------------------


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="Batch FLAME fitting for all VGGT meshes in a folder."
    )
    parser.add_argument('--scan_dir', type=str, required=True,
                        help='目录，里面是视频每一帧的 VGGT mesh (.obj)')
    parser.add_argument('--scan_unit', type=str, default='m',
                        help="扫描单位 ['m', 'cm', 'mm', 'NA']，NA 表示用 landmark 自动估计 scale")
    parser.add_argument('--output_dir', type=str, default='./output_batch',
                        help='输出目录')
    parser.add_argument('--model_path', type=str,
                        default='./models/FLAME2020/generic_model.pkl',
                        help='FLAME 模型路径')
    parser.add_argument('--lmk_emb_path', type=str,
                        default='./models/flame_static_embedding.pkl',
                        help='FLAME landmark embedding 路径')
    parser.add_argument('--scan_lmk_path', type=str,
                        default='./data/scan_lmks.npy',
                        help='全局 scan landmarks (npy)，所有帧共用这一份')
    args = parser.parse_args()

    run_fitting_for_folder(
        scan_dir=args.scan_dir,
        scan_unit=args.scan_unit,
        output_dir=args.output_dir,
        model_path=args.model_path,
        lmk_emb_path=args.lmk_emb_path,
        scan_lmk_path=args.scan_lmk_path,
    )

# python fit_scan.py --scan_dir /data3/xuelu/vggt/vggt_out/meshes --scan_unit m --output_dir ./output_batch --scan_lmk_path ./data/scan_lmks.npy
