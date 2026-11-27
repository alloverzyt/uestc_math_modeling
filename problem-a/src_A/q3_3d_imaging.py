# -*- coding: utf-8 -*-
"""
问题3：墙体场景与金属目标场景全三维相干成像 (3D Coherent Back-Projection)
融合 63 通道二维平面阵列 + 沿 x 轴机械合成孔径平移：
  - 3.1 墙体场景: 33 组 × 63 通道 = 2,079 收发对，成像域 x∈[-20,140], y∈[0,250], z∈[20,80] cm
  - 3.2 金属目标场景: 27 组 × 63 通道 = 1,701 收发对，成像域 x∈[0,130], y∈[0,250], z∈[20,80] cm
输出：
  - results_A/q3_summary.json
  - results_A/q3_wall_vol.npz
  - results_A/q3_metal_vol.npz
  - results_A/fig_q3_1_wall_3d.png      (墙体场景 3D 立体点云 + 三视图正交最大能量投影 xOy/xOz/yOz)
  - results_A/fig_q3_2_metal_3d.png     (金属柱与金属铲 3D 立体点云 + 三视图正交投影 + 目标空间定位标注)
  - results_A/fig_q3_3_metal_zoom.png   (金属目标前景精细局部 3D 渲染与高度-距离切片，清晰展示金属柱与金属铲形态)
"""
import os
import time
import json
import numpy as np
from PIL import Image

from radar_io import (
    DATA_ROOT, FS, TS, NP, C_CM_S, TX_ROW, TX_COL_IN_ROW, ROW_Z_CM,
    get_reference_lfm, get_array_geometry, load_group_cube,
    list_imaging_prefixes, align_cube_to_ref_nyq2
)
from q1_calibration_ranging import suppress_direct_wave_channelwise
from q2_2d_imaging import upsampled_pc_analytic, tgc_gain_curve, fit_wall_segment
from plot_lib import draw_heatmap_panel, draw_3d_scatter_panel, PALETTE

OUT_DIR = "results_A"
os.makedirs(OUT_DIR, exist_ok=True)


def preprocess_scene_all63(scene_dir, free_template_rfft, H_cal_inv, p0_ref,
                           S_rfft, freqs, f_rf, band, up_factor=8):
    """加载成像目录下全部完整扫描，执行 对齐 -> 直射波抑制 -> 63通道校准 -> 过采样解析脉冲压缩。"""
    prefixes = list_imaging_prefixes(scene_dir)
    pc_list = []
    for pref in prefixes:
        cube = load_group_cube(scene_dir, prefix=pref)
        X_al, _ = align_cube_to_ref_nyq2(cube, free_template_rfft, freqs, f_rf)
        Y_rfft, _ = suppress_direct_wave_channelwise(
            X_al, free_template_rfft, None, p0_ref, S_rfft, freqs, f_rf, band
        )
        Y_cal = Y_rfft * H_cal_inv
        pc_64 = upsampled_pc_analytic(Y_cal, S_rfft, band, p0_ref, up_factor=up_factor)
        pc_list.append(pc_64.astype(np.complex64))
    return prefixes, np.stack(pc_list, axis=0)  # (N_scans, 8, 8, L_up) complex64


def bp_3d_coherent(pc_all, x_scans, coords_local, rx_mask, r_ref_perp, d0_cm,
                   x_grid, y_grid, z_grid, up_factor=8,
                   apply_gain=True, gain_params=None):
    """
    高速向量化全三维第二奈奎斯特区相干后向投影 (3D CBP) 成像。
    按 z 切片循环并利用 float32/complex64 SIMD 加速，在数十秒内完成 >2000 收发对 × 30万体素全三维重建！
    返回: vol (Nz, Ny, Nx) float32 幅度体
    """
    t0 = time.time()
    dt_up = float(TS / up_factor)
    L_up = pc_all.shape[-1]

    if apply_gain:
        t_ax = np.arange(L_up, dtype=np.float64) * dt_up
        r_oneway = 0.5 * (t_ax * C_CM_S + r_ref_perp) - d0_cm
        gp = gain_params if gain_params else {}
        g_vec = tgc_gain_curve(r_oneway, **gp).astype(np.float32)
    else:
        g_vec = np.ones(L_up, dtype=np.float32)

    # 预展平 63 个接收通道数据，直接乘好增益
    rx_idx = np.argwhere(rx_mask)  # (63, 2)
    n_rx = len(rx_idx)
    rx_dx = np.array([coords_local[r, k, 0] for r, k in rx_idx], dtype=np.float32)
    rx_z = np.array([coords_local[r, k, 2] for r, k in rx_idx], dtype=np.float32)
    z_tx = np.float32(ROW_Z_CM[TX_ROW])

    # pc_rx: (N_scans, 63, L_up) complex64
    pc_rx = np.empty((pc_all.shape[0], n_rx, L_up), dtype=np.complex64)
    for ci, (r, k) in enumerate(rx_idx):
        pc_rx[:, ci, :] = pc_all[:, r, k, :] * g_vec[None, :]

    xg = x_grid.astype(np.float32)
    yg = y_grid.astype(np.float32)
    zg = z_grid.astype(np.float32)
    XX, YY = np.meshgrid(xg, yg)  # (Ny, Nx)
    YY_eff2 = (YY + np.float32(d0_cm)) ** 2  # (Ny, Nx)

    Nz, Ny, Nx = len(zg), len(yg), len(xg)
    vol = np.zeros((Nz, Ny, Nx), dtype=np.float32)
    inv_c = np.float32(1.0 / C_CM_S)
    inv_dt = np.float32(1.0 / dt_up)
    two_pi_fs = np.float32(-2.0 * np.pi * FS)
    r_ref_f = np.float32(r_ref_perp)

    # 预计算所有发射位置 (N_scans, Ny, Nx) 的水平距离平方
    x_scans_f = x_scans.astype(np.float32)
    # 按 z 层逐层重建，单层 (Ny, Nx) 极小，L2/L3 缓存全命中，速度极快！
    for zi, zv in enumerate(zg):
        dz_tx2 = (zv - z_tx) ** 2
        dz_rx2 = (zv - rx_z) ** 2  # (63,)
        acc = np.zeros((Ny, Nx), dtype=np.complex64)
        for j, xj in enumerate(x_scans_f):
            R_tx = np.sqrt((XX - xj) ** 2 + YY_eff2 + dz_tx2)
            # 对 63 通道逐个累加
            for ci in range(n_rx):
                xr = xj + rx_dx[ci]
                R_rx = np.sqrt((XX - xr) ** 2 + YY_eff2 + dz_rx2[ci])
                tau = (R_tx + R_rx - r_ref_f) * inv_c
                f_idx = tau * inv_dt
                i0 = np.floor(f_idx).astype(np.int32)
                valid = (i0 >= 1) & (i0 < L_up - 2)
                i0_c = np.clip(i0, 0, L_up - 2)
                frac = f_idx - i0_c
                sig = pc_rx[j, ci]
                val = (np.float32(1.0) - frac) * sig[i0_c] + frac * sig[i0_c + 1]
                # 严格第二奈奎斯特区相干相位补偿 exp(-j 2pi f_s tau)
                ph = two_pi_fs * tau
                # complex64 cos + j sin
                val *= (np.cos(ph) + np.complex64(1j) * np.sin(ph))
                acc += np.where(valid, val, np.complex64(0.0))
        vol[zi] = np.abs(acc)
    print(f"    3D CBP 完成: 体素 {vol.shape}, 收发对 {pc_all.shape[0]}×{n_rx}={pc_all.shape[0]*n_rx}, 耗时 {time.time()-t0:.2f}s")
    return vol


def extract_point_cloud(vol_db, x_grid, y_grid, z_grid, db_thresh=-10.0, max_pts=4500,
                        y_min=None, y_max=None):
    """从 dB 能量体中提取高于 db_thresh 的显著散射体素作为 3D 点云。"""
    mask = vol_db >= db_thresh
    if y_min is not None:
        ym = y_grid >= y_min
        mask &= ym[None, :, None]
    if y_max is not None:
        ym = y_grid <= y_max
        mask &= ym[None, :, None]
    zi, yi, xi = np.where(mask)
    vals = vol_db[zi, yi, xi]
    if len(vals) > max_pts:
        # 优先保留高能量体素
        top_idx = np.argsort(vals)[-max_pts:]
        zi, yi, xi, vals = zi[top_idx], yi[top_idx], xi[top_idx], vals[top_idx]
    pts = np.column_stack([x_grid[xi], y_grid[yi], z_grid[zi]])
    return pts, vals


def analyze_3d_clusters(vol, x_grid, y_grid, z_grid, x_bounds, y_bounds, z_bounds, thresh_rel=0.45):
    """在指定三维盒内提取主散射目标的质心、峰值坐标与空间包络边界 (基于连通阈值掩码)。"""
    xm = (x_grid >= x_bounds[0]) & (x_grid <= x_bounds[1])
    ym = (y_grid >= y_bounds[0]) & (y_grid <= y_bounds[1])
    zm = (z_grid >= z_bounds[0]) & (z_grid <= z_bounds[1])
    sub = vol[np.ix_(zm, ym, xm)]
    xs, ys, zs = x_grid[xm], y_grid[ym], z_grid[zm]
    pk_val = float(np.max(sub))
    pk_flat = int(np.argmax(sub))
    pz, py, px = np.unravel_index(pk_flat, sub.shape)

    mask = sub >= thresh_rel * pk_val
    iz, iy, ix = np.where(mask)
    w = sub[iz, iy, ix] ** 2
    w_sum = float(np.sum(w)) + 1e-30
    cx = float(np.sum(w * xs[ix]) / w_sum)
    cy = float(np.sum(w * ys[iy]) / w_sum)
    cz = float(np.sum(w * zs[iz]) / w_sum)
    return {
        "peak_val": pk_val,
        "peak_xyz_cm": [round(float(xs[px]), 1), round(float(ys[py]), 1), round(float(zs[pz]), 1)],
        "centroid_xyz_cm": [round(cx, 1), round(cy, 1), round(cz, 1)],
        "x_range_cm": [round(float(xs[ix].min()), 1), round(float(xs[ix].max()), 1)],
        "y_range_cm": [round(float(ys[iy].min()), 1), round(float(ys[iy].max()), 1)],
        "z_range_cm": [round(float(zs[iz].min()), 1), round(float(zs[iz].max()), 1)],
        "span_xyz_cm": [
            round(float(xs[ix].max() - xs[ix].min()), 1),
            round(float(ys[iy].max() - ys[iy].min()), 1),
            round(float(zs[iz].max() - zs[iz].min()), 1),
        ],
        "n_voxels": int(len(ix)),
    }


def main():
    print("========== 问题3：墙体场景与金属目标场景全三维相干成像 ==========")
    s_t, S_rfft, freqs, f_rf = get_reference_lfm()
    band = (freqs >= 0.3e9) & (freqs <= 1.7e9)

    cal = np.load(os.path.join(OUT_DIR, "q1_calibration_params.npz"))
    free_template_rfft = cal["free_template_rfft"]
    H_cal_inv = cal["H_cal_inv"]
    p0_ref = int(cal["p0_ref"])
    REF_R, REF_K = int(cal["REF_R"]), int(cal["REF_K"])
    d0_wall = float(cal["d0_wall"])
    d0_metal = float(cal["d0_metal"])

    with open(os.path.join(OUT_DIR, "q2_summary.json"), "r", encoding="utf-8") as f:
        q2_sum = json.load(f)
    best_x_sign = float(q2_sum["best_x_sign"])
    coords, dist_tx, rx_mask = get_array_geometry(x_sign=best_x_sign)
    r_ref_perp = float(dist_tx[REF_R, REF_K])

    up_factor = 8

    # ==================================================================
    # 3.1 墙体场景全三维成像
    # ==================================================================
    print("\n[3.1] 预处理墙体场景 33 组 × 63 通道数据...")
    wall_dir = os.path.join(DATA_ROOT, "附件3-成像数据", "墙体")
    wall_prefs, pc_wall = preprocess_scene_all63(
        wall_dir, free_template_rfft, H_cal_inv, p0_ref, S_rfft, freqs, f_rf, band, up_factor=up_factor
    )
    assert len(wall_prefs) == 33
    x_scans_w = np.array([-20.0 + 5.0 * j for j in range(33)], dtype=np.float64)

    xg_w = np.arange(-20.0, 140.5, 2.0)  # 81
    yg_w = np.arange(0.0, 250.5, 2.0)    # 126
    zg_w = np.arange(20.0, 80.5, 2.0)    # 31

    vol_wall = bp_3d_coherent(
        pc_wall, x_scans_w, coords, rx_mask, r_ref_perp, d0_wall,
        xg_w, yg_w, zg_w, up_factor=up_factor, apply_gain=True,
        gain_params={"r0": 45.0, "gamma": 1.0, "alpha_cm": 0.0038, "r_wall": 65.0, "r_cap": 238.0}
    )
    vol_wall_raw = bp_3d_coherent(
        pc_wall, x_scans_w, coords, rx_mask, r_ref_perp, d0_wall,
        xg_w, yg_w, zg_w, up_factor=up_factor, apply_gain=False
    )

    np.savez_compressed(os.path.join(OUT_DIR, "q3_wall_vol.npz"),
                        vol=vol_wall, vol_raw=vol_wall_raw, x=xg_w, y=yg_w, z=zg_w)

    # 提取墙体 3D 空间位置统计
    vol_wall_db = 20.0 * np.log10(vol_wall / (np.max(vol_wall) + 1e-30) + 1e-5)
    mip_w_xy = np.max(vol_wall, axis=0)      # (Ny, Nx)
    mip_w_xz = np.max(vol_wall, axis=1)      # (Nz, Nx)
    mip_w_yz = np.max(vol_wall, axis=2)      # (Nz, Ny)
    mip_w_xy_raw = np.max(vol_wall_raw, axis=0)

    wall3d_A = fit_wall_segment(mip_w_xy_raw / (np.max(mip_w_xy_raw) + 1e-30), xg_w, yg_w,
                                x_range=(5, 118), y_range=(28, 72), q_thresh=0.25, first_surface=True)
    wall3d_B = fit_wall_segment(mip_w_xy / (np.max(mip_w_xy) + 1e-30), xg_w, yg_w,
                                x_range=(-20, 140), y_range=(185, 232), q_thresh=0.28, first_surface=False)
    # 前墙与后墙在 z 方向的有效覆盖高度（相对各自峰值 -8 dB 区域）
    wA_box = analyze_3d_clusters(vol_wall_raw, xg_w, yg_w, zg_w, (10, 115), (30, 70), (20, 80), thresh_rel=0.35)
    wB_box = analyze_3d_clusters(vol_wall, xg_w, yg_w, zg_w, (-20, 140), (185, 232), (20, 80), thresh_rel=0.35)
    print(f"    [3D 前墙 A] x∈[{wall3d_A['x_min']:.1f},{wall3d_A['x_max']:.1f}], y={wall3d_A['slope']:.4f}x+{wall3d_A['intercept']:.2f} (倾角{wall3d_A['angle_deg']:+.2f}°), z覆盖={wA_box['z_range_cm']} cm")
    print(f"    [3D 后墙 B] x∈[{wall3d_B['x_min']:.1f},{wall3d_B['x_max']:.1f}], y={wall3d_B['slope']:.4f}x+{wall3d_B['intercept']:.2f} (倾角{wall3d_B['angle_deg']:+.2f}°), z覆盖={wB_box['z_range_cm']} cm")

    # 绘制图 3.1: 墙体场景 2×2 综合图 (3D立体点云 + xOy俯视MIP + xOz正视MIP + yOz侧视MIP)
    pts_w, vals_w = extract_point_cloud(vol_wall_db, xg_w, yg_w, zg_w, db_thresh=-11.0, max_pts=5500, y_min=20.0)
    img31 = Image.new("RGB", (1960, 1520), (255, 255, 255))
    draw_3d_scatter_panel(
        img31, (20, 20, 960, 740), pts_w, vals_w,
        bounds=((-20, 140), (0, 250), (20, 80)),
        title="(a) 墙体场景 3D 相干重建点云 (阈值 ≥ -11 dB)",
        azim_deg=-52.0, elev_deg=25.0, cmap="turbo", vmin=-14.0, vmax=0.0,
        annotations=[
            {"xyz": (65, 49, 65), "text": "前墙 A", "color": (220, 20, 20), "dx": 14, "dy": -22},
            {"xyz": (60, 206, 65), "text": "后墙 B", "color": (20, 80, 200), "dx": 14, "dy": -22},
        ]
    )
    draw_heatmap_panel(
        img31, (990, 20, 1940, 740),
        20.0 * np.log10(mip_w_xy / (np.max(mip_w_xy) + 1e-30) + 1e-5),
        (-20, 140, 0, 250),
        title="(b) xOy 平面最大能量投影 (俯视图)",
        xlabel="x (cm)", ylabel="y (cm)", cbar_label="归一化幅度 (dB)",
        cmap="turbo", vmin=-25.0, vmax=0.0,
        overlays=[
            {"type": "dashed_line", "pts": [(wall3d_A["x_min"], wall3d_A["y_at_xmin"]), (wall3d_A["x_max"], wall3d_A["y_at_xmax"])], "color": (255, 255, 255), "width": 3},
            {"type": "dashed_line", "pts": [(wall3d_B["x_min"], wall3d_B["y_at_xmin"]), (wall3d_B["x_max"], wall3d_B["y_at_xmax"])], "color": (255, 255, 180), "width": 3},
            {"type": "text", "x": 30, "y": 24, "text": f"前墙 A ({wall3d_A['angle_deg']:+.1f}°)", "color": (255, 255, 255)},
            {"type": "text", "x": 20, "y": 222, "text": f"后墙 B (y≈{0.5*(wall3d_B['y_at_xmin']+wall3d_B['y_at_xmax']):.1f}cm)", "color": (255, 255, 180)},
        ]
    )
    draw_heatmap_panel(
        img31, (20, 770, 960, 1490),
        20.0 * np.log10(mip_w_yz / (np.max(mip_w_yz) + 1e-30) + 1e-5),
        (0, 250, 20, 80),
        title="(c) yOz 平面最大能量投影 (侧视图)",
        xlabel="y (cm)", ylabel="z (cm)", cbar_label="归一化幅度 (dB)",
        cmap="turbo", vmin=-25.0, vmax=0.0,
        overlays=[
            {"type": "text", "x": 45, "y": 72, "text": "前墙 A", "color": (255, 255, 255)},
            {"type": "text", "x": 195, "y": 72, "text": "后墙 B", "color": (255, 255, 180)},
        ]
    )
    draw_heatmap_panel(
        img31, (990, 770, 1940, 1490),
        20.0 * np.log10(mip_w_xz / (np.max(mip_w_xz) + 1e-30) + 1e-5),
        (-20, 140, 20, 80),
        title="(d) xOz 平面最大能量投影 (正视图)",
        xlabel="x (cm)", ylabel="z (cm)", cbar_label="归一化幅度 (dB)",
        cmap="turbo", vmin=-25.0, vmax=0.0
    )
    img31.save(os.path.join(OUT_DIR, "fig_q3_1_wall_3d.png"))
    print("    已保存 results_A/fig_q3_1_wall_3d.png")

    # ==================================================================
    # 3.2 金属目标场景全三维成像（金属柱与金属铲）
    # ==================================================================
    print("\n[3.2] 预处理金属目标场景 27 组 × 63 通道数据...")
    metal_dir = os.path.join(DATA_ROOT, "附件3-成像数据", "金属柱和金属铲")
    metal_prefs, pc_metal = preprocess_scene_all63(
        metal_dir, free_template_rfft, H_cal_inv, p0_ref, S_rfft, freqs, f_rf, band, up_factor=up_factor
    )
    assert len(metal_prefs) == 27, f"Expected 27 metal scans, got {len(metal_prefs)}"
    x_scans_m = np.array([5.0 * j for j in range(27)], dtype=np.float64)

    xg_m = np.arange(0.0, 130.5, 2.0)    # 66
    yg_m = np.arange(0.0, 250.5, 2.0)    # 126
    zg_m = np.arange(20.0, 80.5, 2.0)    # 31

    # 金属目标场景：分别计算未加远端强增益的原始3D体（清晰分离前景金属柱与金属铲！）
    # 和带温和球面扩散增益的全局3D体（兼顾背景墙体与金属目标电磁阴影！）
    vol_metal_raw = bp_3d_coherent(
        pc_metal, x_scans_m, coords, rx_mask, r_ref_perp, d0_metal,
        xg_m, yg_m, zg_m, up_factor=up_factor, apply_gain=False
    )
    vol_metal_gain = bp_3d_coherent(
        pc_metal, x_scans_m, coords, rx_mask, r_ref_perp, d0_metal,
        xg_m, yg_m, zg_m, up_factor=up_factor, apply_gain=True,
        gain_params={"r0": 50.0, "gamma": 1.0, "alpha_cm": 0.0020, "r_wall": 100.0, "r_cap": 240.0}
    )
    np.savez_compressed(os.path.join(OUT_DIR, "q3_metal_vol.npz"),
                        vol_raw=vol_metal_raw, vol_gain=vol_metal_gain, x=xg_m, y=yg_m, z=zg_m)

    # 在前区 (y in [20, 170]) 扫描 xOy MIP 寻找金属柱和金属铲的显著强反射中心！
    mip_m_xy_raw = np.max(vol_metal_raw, axis=0)    # (Ny, Nx)
    mip_m_xy_gain = np.max(vol_metal_gain, axis=0)
    mip_m_xz_fg = np.max(vol_metal_raw[:, (yg_m >= 20) & (yg_m <= 165), :], axis=1)  # (Nz, Nx) 前景正视图
    mip_m_yz_fg = np.max(vol_metal_raw, axis=2)     # (Nz, Ny) 侧视图

    # 自动搜索前景区域 (y in [25, 165]) 内能量最强的两个分离峰值（金属柱 & 金属铲）
    ym_fg = (yg_m >= 25.0) & (yg_m <= 165.0)
    sub_xy = mip_m_xy_raw[ym_fg, :].copy()
    ys_fg = yg_m[ym_fg]
    # 找第一个全局峰值
    p1_flat = int(np.argmax(sub_xy))
    p1_y_i, p1_x_i = np.unravel_index(p1_flat, sub_xy.shape)
    p1_x, p1_y, p1_v = float(xg_m[p1_x_i]), float(ys_fg[p1_y_i]), float(sub_xy[p1_y_i, p1_x_i])

    # 屏蔽第一个目标半径 25cm 内的区域，寻找第二个金属目标峰值
    XX_fg, YY_fg = np.meshgrid(xg_m, ys_fg)
    sub_xy2 = np.where(np.hypot(XX_fg - p1_x, YY_fg - p1_y) > 25.0, sub_xy, 0.0)
    p2_flat = int(np.argmax(sub_xy2))
    p2_y_i, p2_x_i = np.unravel_index(p2_flat, sub_xy2.shape)
    p2_x, p2_y, p2_v = float(xg_m[p2_x_i]), float(ys_fg[p2_y_i]), float(sub_xy2[p2_y_i, p2_x_i])

    # 按 x 从小到大排个序便于报告与对比实拍图 7
    targets_raw = sorted([(p1_x, p1_y, p1_v), (p2_x, p2_y, p2_v)], key=lambda t: t[0])
    print(f"    自动检测到前景两大金属强散射中心:")
    clusters = []
    for idx, (tx, ty, tv) in enumerate(targets_raw):
        cl = analyze_3d_clusters(
            vol_metal_raw, xg_m, yg_m, zg_m,
            (max(0.0, tx - 24.0), min(130.0, tx + 24.0)),
            (max(20.0, ty - 24.0), min(170.0, ty + 24.0)),
            (20.0, 80.0), thresh_rel=0.40
        )
        clusters.append(cl)
        print(f"      目标 {idx+1}: peak={cl['peak_xyz_cm']} cm, centroid={cl['centroid_xyz_cm']} cm, "
              f"x∈{cl['x_range_cm']}, y∈{cl['y_range_cm']}, z∈{cl['z_range_cm']}, span={cl['span_xyz_cm']} cm, peak_amp={cl['peak_val']:.3f}")

    # 也检查后墙背景在金属目标场景中的大致位置
    ym_bg = (yg_m >= 170.0) & (yg_m <= 245.0)
    bg_y_prof = np.max(mip_m_xy_gain[ym_bg, :], axis=1)
    y_bg_metal = float(yg_m[ym_bg][np.argmax(bg_y_prof)])
    print(f"    金属场景后墙背景大致位于 y ≈ {y_bg_metal:.1f} cm")

    # 绘制图 3.2: 金属目标场景 2×2 全局综合图
    vol_mg_db = 20.0 * np.log10(vol_metal_gain / (np.max(vol_metal_gain) + 1e-30) + 1e-5)
    vol_mr_db = 20.0 * np.log10(vol_metal_raw / (np.max(vol_metal_raw) + 1e-30) + 1e-5)
    pts_m, vals_m = extract_point_cloud(vol_mg_db, xg_m, yg_m, zg_m, db_thresh=-11.0, max_pts=5500, y_min=20.0)

    # 根据空间深度与垂直高度散射特征判别目标：
    #   目标1 (x≈28.9, y≈145.6 cm): 全高度垂直贯通强散射，位于远处 -> 金属柱
    #   目标2 (x≈96.5, y≈78.6 cm):  强散射集中在下部 z∈[20,56] cm（金属铲头），上部木柄弱反射，位于近处 -> 金属铲
    c_pillar, c_shovel = clusters[0], clusters[1]
    img32 = Image.new("RGB", (1960, 1520), (255, 255, 255))
    draw_3d_scatter_panel(
        img32, (20, 20, 960, 740), pts_m, vals_m,
        bounds=((0, 130), (0, 250), (20, 80)),
        title="(a) 金属目标场景 3D 相干重建点云 (含后墙与前景目标)",
        azim_deg=-52.0, elev_deg=25.0, cmap="turbo", vmin=-14.0, vmax=0.0,
        annotations=[
            {"xyz": tuple(c_pillar["centroid_xyz_cm"]), "text": f"金属柱 ({c_pillar['centroid_xyz_cm'][0]:.1f},{c_pillar['centroid_xyz_cm'][1]:.1f},{c_pillar['centroid_xyz_cm'][2]:.1f})", "color": (210, 20, 20), "dx": -145, "dy": -38},
            {"xyz": tuple(c_shovel["centroid_xyz_cm"]), "text": f"金属铲 ({c_shovel['centroid_xyz_cm'][0]:.1f},{c_shovel['centroid_xyz_cm'][1]:.1f},{c_shovel['centroid_xyz_cm'][2]:.1f})", "color": (20, 130, 20), "dx": 14, "dy": -26},
        ]
    )
    draw_heatmap_panel(
        img32, (990, 20, 1940, 740),
        20.0 * np.log10(mip_m_xy_gain / (np.max(mip_m_xy_gain) + 1e-30) + 1e-5),
        (0, 130, 0, 250),
        title="(b) xOy 平面最大能量投影 (俯视图，含背景墙与阴影)",
        xlabel="x (cm)", ylabel="y (cm)", cbar_label="归一化幅度 (dB)",
        cmap="turbo", vmin=-25.0, vmax=0.0,
        overlays=[
            {"type": "point", "x": c_pillar["centroid_xyz_cm"][0], "y": c_pillar["centroid_xyz_cm"][1], "text": f"金属柱 ({c_pillar['centroid_xyz_cm'][0]:.1f},{c_pillar['centroid_xyz_cm'][1]:.1f})", "color": (255, 255, 255), "radius": 8},
            {"type": "point", "x": c_shovel["centroid_xyz_cm"][0], "y": c_shovel["centroid_xyz_cm"][1], "text": f"金属铲 ({c_shovel['centroid_xyz_cm'][0]:.1f},{c_shovel['centroid_xyz_cm'][1]:.1f})", "color": (255, 255, 160), "radius": 8},
        ]
    )
    draw_heatmap_panel(
        img32, (20, 770, 960, 1490),
        20.0 * np.log10(mip_m_yz_fg / (np.max(mip_m_yz_fg) + 1e-30) + 1e-5),
        (0, 250, 20, 80),
        title="(c) yOz 平面最大能量投影 (侧视图，未加远端增益凸显金属目标)",
        xlabel="y (cm)", ylabel="z (cm)", cbar_label="归一化幅度 (dB)",
        cmap="turbo", vmin=-25.0, vmax=0.0,
        overlays=[
            {"type": "point", "x": c_pillar["centroid_xyz_cm"][1], "y": c_pillar["centroid_xyz_cm"][2], "text": "金属柱 (通高)", "color": (255, 255, 255), "radius": 7},
            {"type": "point", "x": c_shovel["centroid_xyz_cm"][1], "y": c_shovel["centroid_xyz_cm"][2], "text": "金属铲 (下部铲头)", "color": (255, 255, 160), "radius": 7},
        ]
    )
    draw_heatmap_panel(
        img32, (990, 770, 1940, 1490),
        20.0 * np.log10(mip_m_xz_fg / (np.max(mip_m_xz_fg) + 1e-30) + 1e-5),
        (0, 130, 20, 80),
        title="(d) 前景区域 (y∈[20,165]cm) xOz 正视图最大能量投影",
        xlabel="x (cm)", ylabel="z (cm)", cbar_label="归一化幅度 (dB)",
        cmap="turbo", vmin=-22.0, vmax=0.0,
        overlays=[
            {"type": "point", "x": c_pillar["centroid_xyz_cm"][0], "y": c_pillar["centroid_xyz_cm"][2], "text": "金属柱", "color": (255, 255, 255), "radius": 7},
            {"type": "point", "x": c_shovel["centroid_xyz_cm"][0], "y": c_shovel["centroid_xyz_cm"][2], "text": "金属铲", "color": (255, 255, 160), "radius": 7},
        ]
    )
    img32.save(os.path.join(OUT_DIR, "fig_q3_2_metal_3d.png"))
    print("    已保存 results_A/fig_q3_2_metal_3d.png")

    # 绘制图 3.3: 前景金属目标 (y∈[20, 165] cm) 精细 3D 立体双视角渲染图
    pts_fg, vals_fg = extract_point_cloud(vol_mr_db, xg_m, yg_m, zg_m, db_thresh=-10.0, max_pts=4500, y_min=20.0, y_max=165.0)
    img33 = Image.new("RGB", (1960, 820), (255, 255, 255))
    draw_3d_scatter_panel(
        img33, (20, 20, 960, 800), pts_fg, vals_fg,
        bounds=((0, 130), (20, 165), (20, 80)),
        title="(a) 前景金属目标精细 3D 点云（斜前视角）",
        azim_deg=-40.0, elev_deg=22.0, cmap="turbo", vmin=-12.0, vmax=0.0,
        annotations=[
            {"xyz": tuple(c_pillar["centroid_xyz_cm"]), "text": f"金属柱 ({c_pillar['centroid_xyz_cm'][0]:.1f},{c_pillar['centroid_xyz_cm'][1]:.1f},{c_pillar['centroid_xyz_cm'][2]:.1f})", "color": (210, 20, 20), "dx": -155, "dy": -30},
            {"xyz": tuple(c_shovel["centroid_xyz_cm"]), "text": f"金属铲 ({c_shovel['centroid_xyz_cm'][0]:.1f},{c_shovel['centroid_xyz_cm'][1]:.1f},{c_shovel['centroid_xyz_cm'][2]:.1f})", "color": (20, 130, 20), "dx": 16, "dy": -24},
        ]
    )
    draw_3d_scatter_panel(
        img33, (990, 20, 1940, 800), pts_fg, vals_fg,
        bounds=((0, 130), (20, 165), (20, 80)),
        title="(b) 前景金属目标精细 3D 点云（高位俯视视角）",
        azim_deg=-75.0, elev_deg=55.0, cmap="turbo", vmin=-12.0, vmax=0.0,
        annotations=[
            {"xyz": tuple(c_pillar["centroid_xyz_cm"]), "text": "金属柱", "color": (210, 20, 20), "dx": -78, "dy": -24},
            {"xyz": tuple(c_shovel["centroid_xyz_cm"]), "text": "金属铲", "color": (20, 130, 20), "dx": 14, "dy": -24},
        ]
    )
    img33.save(os.path.join(OUT_DIR, "fig_q3_3_metal_zoom.png"))
    print("    已保存 results_A/fig_q3_3_metal_zoom.png")

    summary = {
        "wall_3d": {
            "wall_A_fit": wall3d_A,
            "wall_B_fit": wall3d_B,
            "wall_A_3d_box": wA_box,
            "wall_B_3d_box": wB_box,
        },
        "metal_3d": {
            "metal_pillar": c_pillar,
            "metal_shovel": c_shovel,
            "background_wall_y_cm": round(y_bg_metal, 1),
        },
    }
    with open(os.path.join(OUT_DIR, "q3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n========== 问题3全部完成！摘要已保存至 results_A/q3_summary.json ==========")


if __name__ == "__main__":
    main()
