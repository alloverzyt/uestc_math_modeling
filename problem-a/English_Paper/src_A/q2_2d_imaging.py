# -*- coding: utf-8 -*-
"""
问题2：远距离回波增强与墙体二维剖面相干成像
功能：
  1. 复用问题1标定的 63 通道硬件校准参数与空场模板，处理 33 组墙体扫描数据。
  2. 自动在实测数据上验证阵列平移方向 x_sign (+1 vs -1) 与第二奈奎斯特区相干相位补偿效果。
  3. 设计物理驱动的远距离回波增益增强方案 (SEC-TGC: 球面扩散补偿 + 前墙穿透指数衰减补偿 + 远端抑噪饱和窗)。
  4. 选取阵列第4行 (z = 54.5 cm，收发严格共面，7个接收通道×33测点=231收发对) 进行高精度 2D 相干后向投影 (CBP) 成像。
  5. 定量拟合前墙 A 与后墙 B 的空间位置、端点坐标与倾角走向，并量化评估增益前后后墙可辨识度指标 (SCR / CNR / 幅度比)。
输出：
  - results_A/q2_summary.json
  - results_A/fig_q2_1_gain_scheme.png       (问题2.1 增益函数曲线与单测点增益前后回波剖面对比)
  - results_A/fig_q2_2_wall_2d_imaging.png   (问题2.2 增益前 vs 增益后 2D 相干剖面成像及两面墙位置走向标注)
  - results_A/fig_q2_3_coh_vs_incoh.png      (扩展验证：第二奈奎斯特区相干BP vs 非相干包络BP清晰度对比)
"""
import os
import json
import numpy as np
from PIL import Image

from radar_io import (
    DATA_ROOT, FS, TS, NP, C_CM_S, C_CM_NS, TX_ROW, TX_COL_IN_ROW, ROW_Z_CM,
    get_reference_lfm, get_array_geometry, load_group_cube,
    list_imaging_prefixes, align_cube_to_ref_nyq2
)
from q1_calibration_ranging import pulse_compress_analytic, suppress_direct_wave_channelwise
from plot_lib import draw_line_panel, draw_heatmap_panel, PALETTE

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_A")
os.makedirs(OUT_DIR, exist_ok=True)


def upsampled_pc_analytic(Y_cal_rfft, S_rfft, band_mask, p0_ref, up_factor=8):
    """
    计算 8 倍过采样解析脉冲压缩信号（时间步长 TS/8 = 0.03125 ns，距离步长 0.468 cm），
    并已将时间零点对齐至参考通道直射波主峰 p0_ref。
    注意：严格保留第二奈奎斯特区解析载波相位 exp(+j 2pi f_s tau)。
    """
    n_up = NP * up_factor
    n_pos = Y_cal_rfft.shape[-1]
    prod = Y_cal_rfft * np.conj(S_rfft)
    prod[..., ~band_mask] = 0.0
    # 将时间零点向左平移 p0_ref 个采样点（整数点平移：乘以 exp(+j 2pi f_D * p0_ref * TS)）
    # 在第二奈奎斯特区，exp(-j 2pi (f_s - f_D) * p0_ref * TS) = exp(+j 2pi f_D * p0_ref * TS) (因为 f_s*p0_ref*TS 为整数!)
    freqs = np.fft.rfftfreq(NP, d=TS)
    shift_ph = np.exp(1j * 2.0 * np.pi * freqs * (p0_ref * TS))
    prod = prod * shift_ph

    full = np.zeros(Y_cal_rfft.shape[:-1] + (n_up,), dtype=np.complex128)
    full[..., :n_pos] = prod
    norm = np.sum(np.abs(S_rfft[band_mask]) ** 2) / NP
    # 只截取前 250*up_factor 个样点 (对应双程 0 ~ 62.5 ns, 即单程 0 ~ 9.3 m，远超成像区 2.5 m)
    pc = np.fft.ifft(full, axis=-1) * up_factor / (norm + 1e-30)
    return pc[..., :260 * up_factor]


def tgc_gain_curve(r_cm, r0=45.0, gamma=1.0, alpha_cm=0.0038, r_wall=65.0, r_cap=238.0):
    """
    问题2.1 物理驱动的远距离回波增益补偿函数 G_TGC(R)：
      1) 球面扩散补偿: (max(R, r0) / r0)^gamma  (面/准镜面反射取 gamma=1.0，200cm相对45cm补偿 +13.0 dB)
      2) 前墙穿透及介质吸收指数补偿: exp(alpha_cm * max(0, R - r_wall)) (200cm处再补偿 +4.5 dB，总补偿 ~17.5 dB)
      3) 远端平滑饱和抑噪窗: 1 / sqrt(1 + (R / r_cap)^10)
    其中 r_cm 可为等效单程距离 R_eq = (R_T + R_R)/2 (cm) 或由时延换算的 R = c*tau/2。
    """
    r_eff = np.maximum(r_cm, r0)
    g_sph = (r_eff / r0) ** gamma
    g_exp = np.exp(alpha_cm * np.maximum(0.0, r_cm - r_wall))
    g_cap = 1.0 / np.sqrt(1.0 + (np.maximum(r_cm, 0.0) / r_cap) ** 10)
    return g_sph * g_exp * g_cap


def bp_2d_row(pc_scans, x_scans, coords_local, r_ref_perp, d0_cm, row_idx=3,
              x_grid=None, y_grid=None, up_factor=8, apply_gain=False, coherent=True):
    """
    单行天线 2D 相干/非相干后向投影 (Back-Projection) 成像。
    pc_scans: (N_scans, 8, L_up) 第 row_idx 行的过采样解析脉冲压缩信号
    x_scans:  (N_scans,) 发射天线 x 坐标 (cm)
    coords_local: (8, 8, 3) 相对发射天线的局部坐标
    返回: img_2d (Ny, Nx) 幅度图
    """
    dt_up = TS / up_factor
    L_up = pc_scans.shape[-1]
    XX, YY = np.meshgrid(x_grid, y_grid)  # (Ny, Nx)
    z_plane = ROW_Z_CM[row_idx]
    z_tx = ROW_Z_CM[TX_ROW]
    dz_tx = z_plane - z_tx
    dz_rx = z_plane - ROW_Z_CM[row_idx]  # 0

    # 有效接收通道列表（若选第4行，跳过发射通道 k=3）
    rx_ks = [k for k in range(8) if not (row_idx == TX_ROW and k == TX_COL_IN_ROW)]
    rx_dx = np.array([coords_local[row_idx, k, 0] for k in rx_ks])

    # 在时延域预计算 TGC 增益（如开启 apply_gain）
    if apply_gain:
        t_axis = np.arange(L_up) * dt_up
        r_oneway = 0.5 * (t_axis * C_CM_S + r_ref_perp) - d0_cm
        gain_vec = tgc_gain_curve(r_oneway)
    else:
        gain_vec = np.ones(L_up, dtype=np.float64)

    img_acc = np.zeros((len(y_grid), len(x_grid)), dtype=np.complex128 if coherent else np.float64)

    for j, xj in enumerate(x_scans):
        # 发射天线位置 (xj, -d0_cm, z_tx)
        R_tx = np.sqrt((XX - xj) ** 2 + (YY + d0_cm) ** 2 + dz_tx ** 2)
        for ki, k in enumerate(rx_ks):
            sig = pc_scans[j, k] * gain_vec
            xr = xj + rx_dx[ki]
            R_rx = np.sqrt((XX - xr) ** 2 + (YY + d0_cm) ** 2 + dz_rx ** 2)
            # 相对参考通道直射波零点的物理传播时延 tau (s)
            tau = (R_tx + R_rx - r_ref_perp) / C_CM_S
            f_idx = tau / dt_up
            valid = (f_idx >= 1.0) & (f_idx < L_up - 2.0)
            i0 = np.clip(np.floor(f_idx).astype(np.int32), 0, L_up - 2)
            frac = f_idx - i0
            val = (1.0 - frac) * sig[i0] + frac * sig[i0 + 1]
            val = np.where(valid, val, 0.0)
            if coherent:
                # 严格第二奈奎斯特区相干去调相：扣除 exp(+j 2pi f_s tau)
                # 注意：tau_eff = tau + r_ref_perp/c 与 tau 只差全局常数相位，不影响相干叠加！
                val = val * np.exp(-1j * 2.0 * np.pi * FS * tau)
                img_acc += val
            else:
                img_acc += np.abs(val)

    return np.abs(img_acc)


def fit_wall_segment(img_norm, x_grid, y_grid, x_range, y_range, q_thresh=0.40, first_surface=False):
    """在指定区域内提取高能量脊线像素，使用稳健迭代加权最小二乘 (IRLS) 拟合直线 y = a*x + b。"""
    xm = (x_grid >= x_range[0]) & (x_grid <= x_range[1])
    ym = (y_grid >= y_range[0]) & (y_grid <= y_range[1])
    sub = img_norm[np.ix_(ym, xm)]
    xs_sub = x_grid[xm]
    ys_sub = y_grid[ym]

    peak_global = float(np.max(sub))
    px_list, py_list, pw_list = [], [], []
    for ci in range(sub.shape[1]):
        col = sub[:, ci]
        cmax = float(np.max(col))
        if cmax < q_thresh * peak_global:
            continue
        if first_surface:
            # 找该列所有高于 0.55*cmax 且 >= q_thresh*peak_global 的局部极大值，取 y 最小的前表面峰
            loc = np.where((col[1:-1] > col[:-2]) & (col[1:-1] >= col[2:]) & (col[1:-1] >= max(0.55 * cmax, q_thresh * peak_global)))[0] + 1
            ri = int(loc[0]) if len(loc) > 0 else int(np.argmax(col))
        else:
            ri = int(np.argmax(col))
        px_list.append(xs_sub[ci])
        py_list.append(ys_sub[ri])
        pw_list.append(col[ri] ** 2)

    px = np.array(px_list, dtype=np.float64)
    py = np.array(py_list, dtype=np.float64)
    pw = np.array(pw_list, dtype=np.float64)

    # 3轮 Huber-IRLS 稳健线性回归，剔除次表面或边缘衍射离群点
    w_cur = pw.copy()
    for _ in range(4):
        w_sum = np.sum(w_cur) + 1e-30
        x_bar = np.sum(w_cur * px) / w_sum
        y_bar = np.sum(w_cur * py) / w_sum
        slope = np.sum(w_cur * (px - x_bar) * (py - y_bar)) / (np.sum(w_cur * (px - x_bar) ** 2) + 1e-12)
        intercept = y_bar - slope * x_bar
        res = np.abs(py - (slope * px + intercept))
        scale = max(2.5, float(np.median(res) * 1.4826))
        huber = np.where(res <= 1.5 * scale, 1.0, (1.5 * scale) / (res + 1e-12))
        w_cur = pw * huber

    inliers = np.abs(py - (slope * px + intercept)) <= 6.0
    if np.sum(inliers) >= 5:
        px_in, py_in = px[inliers], py[inliers]
    else:
        px_in, py_in = px, py
    angle_deg = float(np.rad2deg(np.arctan(slope)))
    resid = float(np.sqrt(np.mean((py_in - (slope * px_in + intercept)) ** 2)))
    return {
        "x_min": float(px_in.min()),
        "x_max": float(px_in.max()),
        "y_at_xmin": float(slope * px_in.min() + intercept),
        "y_at_xmax": float(slope * px_in.max() + intercept),
        "slope": float(slope),
        "intercept": float(intercept),
        "angle_deg": angle_deg,
        "fit_rmse_cm": resid,
        "n_pts": int(len(px_in)),
    }


def eval_backwall_metrics(img_2d, x_grid, y_grid):
    """量化评估后墙 B 的可辨识度指标：后/前墙幅度比(dB)、后墙局部信杂比 SCR(dB) 与对比度 CNR。"""
    def region_vals(xr, yr):
        xm = (x_grid >= xr[0]) & (x_grid <= xr[1])
        ym = (y_grid >= yr[0]) & (y_grid <= yr[1])
        return img_2d[np.ix_(ym, xm)]

    front_reg = region_vals((10, 115), (25, 75))
    # 后墙被前墙遮挡的核心透射区 (x in [20, 110], y in [180, 230]) 及全宽后墙 (x in [-15, 135], y in [180, 230])
    back_shadow = region_vals((20, 110), (185, 230))
    back_all = region_vals((-15, 135), (185, 230))
    # 背景杂波区（两墙之间空旷区域 y in [105, 165], x in [10, 120]）
    clutter = region_vals((10, 120), (105, 165))

    p_front = float(np.percentile(front_reg, 99.5))
    p_back_all = float(np.percentile(back_all, 99.5))
    p_back_sh = float(np.percentile(back_shadow, 99.0))
    c_rms = float(np.sqrt(np.mean(clutter ** 2)))
    c_mean = float(np.mean(clutter))
    c_std = float(np.std(clutter)) + 1e-12

    ratio_all_db = 20.0 * np.log10((p_back_all + 1e-12) / (p_front + 1e-12))
    ratio_sh_db = 20.0 * np.log10((p_back_sh + 1e-12) / (p_front + 1e-12))
    scr_all_db = 20.0 * np.log10((p_back_all + 1e-12) / (c_rms + 1e-12))
    scr_sh_db = 20.0 * np.log10((p_back_sh + 1e-12) / (c_rms + 1e-12))
    cnr_sh = float((p_back_sh - c_mean) / c_std)
    return {
        "back_to_front_all_dB": round(ratio_all_db, 2),
        "back_to_front_shadow_dB": round(ratio_sh_db, 2),
        "back_SCR_all_dB": round(scr_all_db, 2),
        "back_SCR_shadow_dB": round(scr_sh_db, 2),
        "back_CNR_shadow": round(cnr_sh, 2),
    }


def main():
    print("========== 问题2：远距离回波增益增强与墙体2D剖面相干成像 ==========")
    s_t, S_rfft, freqs, f_rf = get_reference_lfm()
    band = (freqs >= 0.3e9) & (freqs <= 1.7e9)

    # 加载问题1标定结果
    cal = np.load(os.path.join(OUT_DIR, "q1_calibration_params.npz"))
    free_template_rfft = cal["free_template_rfft"]
    H_cal_inv = cal["H_cal_inv"]
    p0_ref = int(cal["p0_ref"])
    REF_R, REF_K = int(cal["REF_R"]), int(cal["REF_K"])
    d0_wall = float(cal["d0_wall"])
    d0_metal = float(cal["d0_metal"])

    # 加载全部 33 组墙体成像数据
    wall_img_dir = os.path.join(DATA_ROOT, "附件3-成像数据", "墙体")
    prefixes = list_imaging_prefixes(wall_img_dir)
    assert len(prefixes) == 33, f"Expected 33 wall scans, got {len(prefixes)}"
    x_scans = np.array([-20.0 + 5.0 * j for j in range(33)], dtype=np.float64)
    print(f"[1] 加载 33 组墙体扫描数据并执行 对齐 -> 直射波抑制 -> 63通道校准...")

    # 提取第4行 (row=3, z=54.5 cm) 的过采样脉冲压缩复信号（同时缓存整套 63 通道预处理的第4行）
    row_sel = 3
    up_factor = 8
    pc_row_scans = []
    for j, pref in enumerate(prefixes):
        cube = load_group_cube(wall_img_dir, prefix=pref)
        X_al, _ = align_cube_to_ref_nyq2(cube, free_template_rfft, freqs, f_rf)
        Y_rfft, _ = suppress_direct_wave_channelwise(
            X_al, free_template_rfft, None, p0_ref, S_rfft, freqs, f_rf, band
        )
        Y_cal = Y_rfft * H_cal_inv
        pc_row = upsampled_pc_analytic(Y_cal[row_sel], S_rfft, band, p0_ref, up_factor=up_factor)
        pc_row_scans.append(pc_row)
    pc_row_scans = np.stack(pc_row_scans, axis=0)  # (33, 8, L_up)
    print(f"    预处理完成，pc_row_scans 形状 = {pc_row_scans.shape}")

    # 网格: x in [-20, 140], y in [0, 250], 步长 1 cm
    x_grid = np.arange(-20.0, 140.5, 1.0)
    y_grid = np.arange(0.0, 250.5, 1.0)

    # ------------------------------------------------------------------
    # Step 2: 实测自动验证阵列局部 x 坐标方向符号 (x_sign=+1 vs -1)
    # ------------------------------------------------------------------
    print("[2] 实测验证阵列局部 x 方向符号 (x_sign=+1 vs -1) 聚焦尖锐度...")
    sharpness = {}
    for xsgn in (+1.0, -1.0):
        coords_t, dist_tx_t, _ = get_array_geometry(x_sign=xsgn)
        r_ref_p = dist_tx_t[REF_R, REF_K]
        im_t = bp_2d_row(pc_row_scans, x_scans, coords_t, r_ref_p, d0_wall,
                         row_idx=row_sel, x_grid=x_grid, y_grid=y_grid,
                         up_factor=up_factor, apply_gain=False, coherent=True)
        # 聚焦度指标：前墙区域峰均比与图像归一化 L4/L2^2 尖锐度 (kurtosis)
        p_norm = im_t / (np.sqrt(np.mean(im_t ** 2)) + 1e-30)
        sharp = float(np.mean(p_norm ** 4))
        peak = float(np.max(im_t))
        sharpness[xsgn] = (sharp, peak)
        print(f"    x_sign = {xsgn:+.0f}: 聚焦峰度(Sharpness) = {sharp:.2f}, 最大相干峰值 = {peak:.4f}")

    best_x_sign = +1.0 if sharpness[+1.0][0] >= sharpness[-1.0][0] else -1.0
    print(f"    ==> 实测优选阵列方向符号: x_sign = {best_x_sign:+.0f}")

    coords, dist_tx, _ = get_array_geometry(x_sign=best_x_sign)
    r_ref_perp = dist_tx[REF_R, REF_K]

    # ------------------------------------------------------------------
    # Step 3: 生成增益前 / 增益后 2D 相干 BP 图像，以及非相干包络 BP 对比图
    # ------------------------------------------------------------------
    print("[3] 执行 2D 相干后向投影成像（增益前 vs 增益后 vs 非相干包络）...")
    img_raw = bp_2d_row(pc_row_scans, x_scans, coords, r_ref_perp, d0_wall,
                        row_idx=row_sel, x_grid=x_grid, y_grid=y_grid,
                        up_factor=up_factor, apply_gain=False, coherent=True)
    img_gain = bp_2d_row(pc_row_scans, x_scans, coords, r_ref_perp, d0_wall,
                         row_idx=row_sel, x_grid=x_grid, y_grid=y_grid,
                         up_factor=up_factor, apply_gain=True, coherent=True)
    img_incoh = bp_2d_row(pc_row_scans, x_scans, coords, r_ref_perp, d0_wall,
                          row_idx=row_sel, x_grid=x_grid, y_grid=y_grid,
                          up_factor=up_factor, apply_gain=True, coherent=False)

    # 评估增益前后后墙可辨识度指标
    m_raw = eval_backwall_metrics(img_raw, x_grid, y_grid)
    m_gain = eval_backwall_metrics(img_gain, x_grid, y_grid)
    print(f"    [增益前指标] {m_raw}")
    print(f"    [增益后指标] {m_gain}")

    # 拟合前墙 A 与后墙 B 的精确空间位置与走向
    # 注意：先分别打印增益后图像中各区域的峰值分布，确保拟合框精确覆盖真实墙体！
    img_gain_norm = img_gain / (np.max(img_gain) + 1e-30)
    # 自动寻找后墙 y 中心
    back_profile_y = np.max(img_gain_norm[y_grid >= 140, :], axis=1)
    y_back_peak = float(y_grid[y_grid >= 140][np.argmax(back_profile_y)])
    print(f"    检测到后墙峰值大致位于 y ≈ {y_back_peak:.1f} cm")

    wall_A = fit_wall_segment(img_raw / (np.max(img_raw) + 1e-30), x_grid, y_grid,
                              x_range=(5, 118), y_range=(28, 72), q_thresh=0.25, first_surface=True)
    wall_B = fit_wall_segment(img_gain_norm, x_grid, y_grid, x_range=(-20, 140),
                              y_range=(max(175.0, y_back_peak - 22.0), min(240.0, y_back_peak + 22.0)),
                              q_thresh=0.28, first_surface=False)
    print(f"    [前墙 A 拟合] x∈[{wall_A['x_min']:.1f}, {wall_A['x_max']:.1f}], "
          f"y = {wall_A['slope']:.4f}x + {wall_A['intercept']:.2f} cm (倾角 {wall_A['angle_deg']:+.2f}°, 拟合RMSE={wall_A['fit_rmse_cm']:.2f} cm)")
    print(f"    [后墙 B 拟合] x∈[{wall_B['x_min']:.1f}, {wall_B['x_max']:.1f}], "
          f"y = {wall_B['slope']:.4f}x + {wall_B['intercept']:.2f} cm (倾角 {wall_B['angle_deg']:+.2f}°, 拟合RMSE={wall_B['fit_rmse_cm']:.2f} cm)")

    # ------------------------------------------------------------------
    # Step 4: 绘制问题 2 三张论文级高清图
    # ------------------------------------------------------------------
    print("[4] 绘制问题 2 高清学术图表...")

    # === 图 2.1: SEC-TGC 增益方案曲线 & 典型穿墙测点 (x=60cm) 增益前后 1D 距离回波对比 ===
    r_ax = np.linspace(10.0, 260.0, 500)
    g_tot = tgc_gain_curve(r_ax)
    g_sph_only = (np.maximum(r_ax, 45.0) / 45.0) ** 1.0
    g_exp_only = np.exp(0.0038 * np.maximum(0.0, r_ax - 65.0))

    # 取第 16 测点 (x = 55 cm，正对前墙 A 与后墙 B 重叠区) 参考通道的 1D 距离剖面
    j_demo = 15
    dt_up = TS / up_factor
    L_up = pc_row_scans.shape[-1]
    r_1d = 0.5 * (np.arange(L_up) * dt_up * C_CM_S + r_ref_perp) - d0_wall
    mask_r = (r_1d >= 15.0) & (r_1d <= 250.0)
    sig_1d_raw = np.abs(pc_row_scans[j_demo, REF_K, mask_r])
    sig_1d_gain = sig_1d_raw * tgc_gain_curve(r_1d[mask_r])
    db_1d_raw = 20.0 * np.log10(sig_1d_raw / (np.max(sig_1d_raw) + 1e-30) + 1e-5)
    db_1d_gain = 20.0 * np.log10(sig_1d_gain / (np.max(sig_1d_gain) + 1e-30) + 1e-5)

    img21 = Image.new("RGB", (1900, 720), (255, 255, 255))
    draw_line_panel(
        img21, (20, 20, 940, 700),
        [
            {"x": r_ax, "y": 20.0 * np.log10(g_tot), "label": "Combined SEC-TGC gain G(R) (dB)", "color": PALETTE[1], "width": 4},
            {"x": r_ax, "y": 20.0 * np.log10(g_sph_only), "label": "Spherical-spreading compensation (gamma=1.0)", "color": PALETTE[0], "style": "dashed", "width": 2},
            {"x": r_ax, "y": 20.0 * np.log10(g_exp_only), "label": "Material transmission compensation (alpha=0.0038/cm)", "color": PALETTE[2], "style": "dashed", "width": 2},
        ],
        title="(a) Range-dependent gain and its components",
        xlabel="Equivalent one-way range R (cm)", ylabel="Gain (dB)", xlim=(10, 260), ylim=(-2, 24), legend_pos="tl"
    )
    draw_line_panel(
        img21, (960, 20, 1880, 700),
        [
            {"x": r_1d[mask_r], "y": db_1d_raw, "label": "Before gain: 1D range profile (x=55 cm)", "color": PALETTE[0], "width": 2},
            {"x": r_1d[mask_r], "y": db_1d_gain, "label": "After SEC-TGC gain (rear wall enhanced)", "color": PALETTE[1], "width": 3},
        ],
        title="(b) Through-wall point (x=55 cm): range profile before and after gain",
        xlabel="Range y (cm)", ylabel="Normalized echo magnitude (dB)", xlim=(15, 250), ylim=(-45, 4), legend_pos="tr"
    )
    img21.save(os.path.join(OUT_DIR, "fig_q2_1_gain_scheme.png"))

    # === 图 2.2: 墙体 2D 相干剖面成像对比（左：增益前，右：SEC-TGC 增益后 + 墙体拟合线标注）===
    db_raw = 20.0 * np.log10(img_raw / (np.max(img_raw) + 1e-30) + 1e-5)
    db_gain = 20.0 * np.log10(img_gain / (np.max(img_gain) + 1e-30) + 1e-5)
    extent = (-20.0, 140.0, 0.0, 250.0)

    overlays_wall = [
        {
            "type": "dashed_line",
            "pts": [(wall_A["x_min"], wall_A["y_at_xmin"]), (wall_A["x_max"], wall_A["y_at_xmax"])],
            "color": (255, 255, 255), "width": 3
        },
        {
            "type": "text",
            "x": 28, "y": wall_A["y_at_xmin"] - 14,
            "text": f"Front wall A (angle {wall_A['angle_deg']:+.1f}°)", "color": (255, 255, 255)
        },
        {
            "type": "dashed_line",
            "pts": [(wall_B["x_min"], wall_B["y_at_xmin"]), (wall_B["x_max"], wall_B["y_at_xmax"])],
            "color": (255, 255, 180), "width": 3
        },
        {
            "type": "text",
            "x": 15, "y": wall_B["y_at_xmin"] + 14,
            "text": f"Rear wall B (y~{0.5*(wall_B['y_at_xmin']+wall_B['y_at_xmax']):.1f} cm, angle {wall_B['angle_deg']:+.1f}°)",
            "color": (255, 255, 180)
        },
    ]

    img22 = Image.new("RGB", (1960, 860), (255, 255, 255))
    draw_heatmap_panel(
        img22, (20, 20, 960, 840), db_raw, extent,
        title=f"(a) Before gain: 2D coherent BP (shadow rear/front={m_raw['back_to_front_shadow_dB']:.1f} dB)",
        xlabel="x (cm)", ylabel="y (cm)", cbar_label="Normalized magnitude (dB)",
        cmap="turbo", vmin=-30.0, vmax=0.0
    )
    draw_heatmap_panel(
        img22, (990, 20, 1940, 840), db_gain, extent,
        title=f"(b) After SEC-TGC gain: 2D coherent BP (shadow rear/front={m_gain['back_to_front_shadow_dB']:.1f} dB)",
        xlabel="x (cm)", ylabel="y (cm)", cbar_label="Normalized magnitude (dB)",
        cmap="turbo", vmin=-30.0, vmax=0.0, overlays=overlays_wall
    )
    img22.save(os.path.join(OUT_DIR, "fig_q2_2_wall_2d_imaging.png"))

    # === 图 2.3: 物理方法对比（非相干包络 BP vs 第二奈奎斯特区相干 BP）===
    db_incoh = 20.0 * np.log10(img_incoh / (np.max(img_incoh) + 1e-30) + 1e-5)
    img23 = Image.new("RGB", (1960, 860), (255, 255, 255))
    draw_heatmap_panel(
        img23, (20, 20, 960, 840), db_incoh, extent,
        title="(a) Conventional incoherent-envelope BP (diffuse sidelobes)",
        xlabel="x (cm)", ylabel="y (cm)", cbar_label="Normalized magnitude (dB)",
        cmap="turbo", vmin=-25.0, vmax=0.0
    )
    draw_heatmap_panel(
        img23, (990, 20, 1940, 840), db_gain, extent,
        title="(b) Second-Nyquist-zone coherent RF BP (sharp focus)",
        xlabel="x (cm)", ylabel="y (cm)", cbar_label="Normalized magnitude (dB)",
        cmap="turbo", vmin=-25.0, vmax=0.0
    )
    img23.save(os.path.join(OUT_DIR, "fig_q2_3_coh_vs_incoh.png"))

    # 保存问题2结果与优选方向供问题3复用
    summary = {
        "best_x_sign": best_x_sign,
        "sharpness_plus": round(sharpness[+1.0][0], 2),
        "sharpness_minus": round(sharpness[-1.0][0], 2),
        "selected_row_1based": row_sel + 1,
        "selected_row_z_cm": float(ROW_Z_CM[row_sel]),
        "metrics_before_gain": m_raw,
        "metrics_after_gain": m_gain,
        "wall_A_fit": wall_A,
        "wall_B_fit": wall_B,
    }
    with open(os.path.join(OUT_DIR, "q2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("========== 问题2全部完成！摘要已保存至 results_A/q2_summary.json ==========")


if __name__ == "__main__":
    main()
