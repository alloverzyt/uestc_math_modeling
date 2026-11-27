# -*- coding: utf-8 -*-
"""
问题1：数据处理与测距 (通道校准 + 直射波抑制 + 金属板与墙体测距)
输出：
  - results_A/q1_calibration_params.npz        (供问题2、问题3直接调用的完整校准参数与空场模板)
  - results_A/q1_channel_calibration_table.csv (63通道时延差、频带平均幅度差与剩余相位统计表)
  - results_A/q1_ranging_results.csv           (金属板20组、墙体20组校准集/检验集测距明细表)
  - results_A/fig_q1_1_calibration.png         (问题1.1 校准前后代表通道时域波形、脉冲压缩与幅相频谱对比)
  - results_A/fig_q1_2_direct_wave.png         (问题1.2 直射波抑制前后时域与距离像对比)
  - results_A/fig_q1_3_ranging.png             (问题1.3 金属板与墙体测距真值-估计值回归图与误差分布)
"""
import os
import json
import numpy as np
import pandas as pd
from PIL import Image

from radar_io import (
    DATA_ROOT, FS, TS, NP, C_CM_S, C_CM_NS, TX_ROW, TX_COL_IN_ROW,
    get_reference_lfm, get_array_geometry, load_group_cube,
    align_cube_to_ref_nyq2, shift_spectrum_nyq2
)
from plot_lib import draw_line_panel, draw_heatmap_panel, PALETTE

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_A")
os.makedirs(OUT_DIR, exist_ok=True)


def list_labeled_folders(parent_dir):
    """列出如 data1-42cm 的文件夹并按真实距离排序，返回 [(name, dist_cm, full_path), ...]。"""
    items = []
    for fn in os.listdir(parent_dir):
        fp = os.path.join(parent_dir, fn)
        if not os.path.isdir(fp) or "-" not in fn:
            continue
        dist_str = fn.split("-")[1].lower().replace("cm", "")
        items.append((fn, float(dist_str), fp))
    # 按距离排序，距离相同时按文件夹名排序
    items.sort(key=lambda x: (x[1], x[0]))
    return items


def pulse_compress_analytic(X_rfft, S_rfft, band_mask):
    """
    频域匹配滤波输出解析脉冲压缩包络（复数，长度 NP）。
    对正频率 band_mask 内计算 X(f_D) * conj(S(f_D))，反变换得到解析信号。
    """
    full = np.zeros(X_rfft.shape[:-1] + (NP,), dtype=np.complex128)
    n_pos = X_rfft.shape[-1]
    prod = X_rfft * np.conj(S_rfft)
    prod[..., ~band_mask] = 0.0
    full[..., :n_pos] = prod
    # 归一化除以带宽内参考能量
    norm = np.sum(np.abs(S_rfft[band_mask]) ** 2) / NP
    return np.fft.ifft(full, axis=-1) / (norm + 1e-30)


def suppress_direct_wave_channelwise(X_aligned_rfft, free_template_rfft, free_basis_rfft,
                                     p0_ref, S_rfft, freqs, f_rf, band_mask,
                                     gate_radius=12):
    """
    问题1.2：结合空场模板与一阶微时移泰勒基底的自适应直射波抑制。
    物理思想：
      1. 首先用空场模板做全局第二奈奎斯特区对齐后，通道级直射波可能存在微弱增益波动 (alpha)
         及极微小的采样抖动/温度漂移引起的微时移 (beta * d/dt)。
      2. 在直射波到达时刻窗口 [p0_ch - 6, p0_ch + 6]（或直接利用空场直射波+一阶时间导数，
         并结合多组空场提取的残差主成分，但为防误伤近距离 42cm 目标，门控拟合窗口严格限制在
         直射波主峰附近 [-5, +5] 采样点即 ±1.25 ns 内！）
      3. 在频域用拟合系数精确扣除直射波，最大限度保留目标反射回波。
    返回：
      Y_rfft: 抑制直射波后的频谱 (8, 8, NP//2+1)
      stats: 抑制前后直射波窗能量比
    """
    # 在频域构造一阶时间导数项 (在第二奈奎斯特区对 dt 求导即乘以 -j 2pi f_R)
    dE_dt_rfft = free_template_rfft * (-1j * 2.0 * np.pi * f_rf * TS)[None, None, :]

    # 转到脉冲压缩域（能量高度集中在直射波主峰，目标回波在主峰右侧 > 8 采样点处完全分离！）
    pc_X = pulse_compress_analytic(X_aligned_rfft, S_rfft, band_mask)
    pc_E = pulse_compress_analytic(free_template_rfft, S_rfft, band_mask)
    pc_dE = pulse_compress_analytic(dE_dt_rfft, S_rfft, band_mask)

    Y_rfft = np.zeros_like(X_aligned_rfft)
    before_e = []
    after_e = []

    for r in range(8):
        for k in range(8):
            if r == TX_ROW and k == TX_COL_IN_ROW:
                continue
            # 该通道空场直射波主峰位置
            p_dw = int(np.argmax(np.abs(pc_E[r, k])))
            # 直射波局部窗：[-4, +4] 采样点 (共9点，严格避开 >=42cm 目标反射所在 >=10 点区域)
            idxs = (p_dw + np.arange(-4, 5)) % NP
            # 在该窗内用实系数 [alpha, beta] 拟合 pc_X ≈ alpha * pc_E + beta * pc_dE
            # 将复数拆为实虚部联立实最小二乘，确保物理实信号对称性
            e0 = pc_E[r, k, idxs]
            e1 = pc_dE[r, k, idxs]
            xv = pc_X[r, k, idxs]
            A = np.column_stack([
                np.concatenate([e0.real, e0.imag]),
                np.concatenate([e1.real, e1.imag]),
            ])
            b = np.concatenate([xv.real, xv.imag])
            # 岭正则化防止极端通道过拟合，alpha 锚定在 1.0 附近
            # 令 alpha = 1 + da, 解 da, beta
            b_res = b - A[:, 0]
            AtA = A.T @ A + np.diag([1e-3 * np.sum(A[:, 0]**2), 1e-2 * np.sum(A[:, 1]**2) + 1e-12])
            sol = np.linalg.solve(AtA, A.T @ b_res)
            alpha = float(np.clip(1.0 + sol[0], 0.85, 1.15))
            beta = float(np.clip(sol[1], -0.25, 0.25))

            Y_rfft[r, k] = X_aligned_rfft[r, k] - alpha * free_template_rfft[r, k] - beta * dE_dt_rfft[r, k]

            # 统计直射波主峰窗抑制比
            pc_after = pc_X[r, k, idxs] - alpha * e0 - beta * e1
            before_e.append(np.sum(np.abs(xv) ** 2))
            after_e.append(np.sum(np.abs(pc_after) ** 2))

    dsr_db = 10.0 * np.log10((np.sum(before_e) + 1e-30) / (np.sum(after_e) + 1e-30))
    return Y_rfft, dsr_db


def main():
    print("========== 问题1：雷达通道校准、直射波抑制与高精度测距 ==========")
    s_t, S_rfft, freqs, f_rf = get_reference_lfm()
    coords, dist_tx, rx_mask = get_array_geometry(x_sign=1.0)
    band = (freqs >= 0.3e9) & (freqs <= 1.7e9)
    band_core = (freqs >= 0.35e9) & (freqs <= 1.65e9)
    n_freq = len(freqs)

    # 参考通道：第4行第3副天线 (row=3, k=2，即第4行第6列，紧邻发射天线左侧7cm)
    REF_R, REF_K = 3, 2

    # ------------------------------------------------------------------
    # Step 1: 构建高精度空场模板（对齐全部10组空场数据）
    # ------------------------------------------------------------------
    free_root = os.path.join(DATA_ROOT, "附件2-测距数据", "空场数据")
    free_dirs = sorted([os.path.join(free_root, d) for d in os.listdir(free_root)
                        if os.path.isdir(os.path.join(free_root, d))],
                       key=lambda p: int(os.path.basename(p).replace("data", "")))
    print(f"[1] 加载空场数据 {len(free_dirs)} 组并执行第二奈奎斯特区亚采样对齐...")
    cube_f1 = load_group_cube(free_dirs[0])
    F1_rfft = np.fft.rfft(cube_f1, axis=-1)

    aligned_free = [F1_rfft]
    for fp in free_dirs[1:]:
        ck = load_group_cube(fp)
        Xk_al, dt_s = align_cube_to_ref_nyq2(ck, F1_rfft, freqs, f_rf)
        aligned_free.append(Xk_al)
    aligned_free = np.stack(aligned_free, axis=0)  # (10, 8, 8, Nf)
    # 稳健空场模板：取实部/虚部中位数剔除偶发环境扰动，再与均值融合
    free_template_rfft = np.median(aligned_free.real, axis=0) + 1j * np.median(aligned_free.imag, axis=0)
    free_template_rfft[..., 0] = free_template_rfft[..., 0].real
    free_template_rfft[..., -1] = free_template_rfft[..., -1].real

    # 计算参考通道空场直射波主峰位置 p0_ref
    pc_free = pulse_compress_analytic(free_template_rfft, S_rfft, band)
    p0_ref = int(np.argmax(np.abs(pc_free[REF_R, REF_K])))
    print(f"    空场模板构建完成。参考通道({REF_R+1},{REF_K+1})直射波主峰索引 p0_ref = {p0_ref}")

    # ------------------------------------------------------------------
    # Step 2: 划分金属板与墙体校准集 / 检验集（按距离均匀分层 10 校准 + 10 检验）
    # ------------------------------------------------------------------
    metal_all = list_labeled_folders(os.path.join(DATA_ROOT, "附件2-测距数据", "金属板数据"))
    wall_all = list_labeled_folders(os.path.join(DATA_ROOT, "附件2-测距数据", "墙体数据"))
    # 偶数索引作校准集，奇数索引作检验集，保证两组均匀覆盖全部距离范围！
    metal_cal = [metal_all[i] for i in range(0, len(metal_all), 2)]
    metal_val = [metal_all[i] for i in range(1, len(metal_all), 2)]
    wall_cal = [wall_all[i] for i in range(0, len(wall_all), 2)]
    wall_val = [wall_all[i] for i in range(1, len(wall_all), 2)]
    print(f"[2] 数据集划分：金属板 {len(metal_cal)} 校准 / {len(metal_val)} 检验；墙体 {len(wall_cal)} 校准 / {len(wall_val)} 检验")

    # 预加载并完成全局对齐 + 直射波抑制
    def load_and_suppress(items):
        out = []
        dsrs = []
        for name, d_true, fp in items:
            cube = load_group_cube(fp)
            X_al, dt_s = align_cube_to_ref_nyq2(cube, free_template_rfft, freqs, f_rf)
            Y_rfft, dsr_db = suppress_direct_wave_channelwise(
                X_al, free_template_rfft, None, p0_ref, S_rfft, freqs, f_rf, band
            )
            out.append({"name": name, "d_true": d_true, "X_al": X_al, "Y_rfft": Y_rfft, "dsr_db": dsr_db})
            dsrs.append(dsr_db)
        return out, float(np.mean(dsrs))

    metal_cal_data, dsr_mc = load_and_suppress(metal_cal)
    metal_val_data, dsr_mv = load_and_suppress(metal_val)
    wall_cal_data, dsr_wc = load_and_suppress(wall_cal)
    wall_val_data, dsr_wv = load_and_suppress(wall_val)
    print(f"    直射波抑制平均抑制比 (DSR): 金属板={0.5*(dsr_mc+dsr_mv):.2f} dB, 墙体={0.5*(dsr_wc+dsr_wv):.2f} dB")

    # ------------------------------------------------------------------
    # Step 3: 问题 1.1 —— 63 通道硬件校准（基于金属板校准集，严格扣除几何传播路径差）
    # ------------------------------------------------------------------
    print("[3] 估计 63 个接收通道硬件频率响应 H_hw(f_D)（扣除几何时延与球面扩散差异）...")
    # 策略：对每组金属板校准数据，在脉冲压缩域围绕各通道理论目标到达峰值做加窗门控提取纯反射频谱，
    #       先扣除几何传播时延差 Delta_tau_geo 与几何扩散比 R_i / R_ref，
    #       再跨 10 组金属板做能量加权复数平均！
    # 先用参考通道在金属板校准集上粗估系统零点偏置 d_bias_init，确保加窗精准落在目标峰中心
    r_ref_perp = dist_tx[REF_R, REF_K]
    init_biases = []
    for rec in metal_cal_data:
        pc_ref = pulse_compress_analytic(rec["Y_rfft"][REF_R, REF_K], S_rfft, band)
        pc_rel = np.abs(np.roll(pc_ref, -p0_ref))[:160].copy()
        pc_rel[:7] = 0.0
        pk = int(np.argmax(pc_rel))
        tot_path = r_ref_perp + pk * TS * C_CM_S
        est_d = np.sqrt(max(0.0, (tot_path / 2.0) ** 2 - (r_ref_perp / 2.0) ** 2))
        init_biases.append(est_d - rec["d_true"])
    d_bias_init = float(np.median(init_biases))
    print(f"    参考通道初始零点距离偏置估测: d_bias_init = {d_bias_init:+.2f} cm")

    # 累积各通道扣除几何路径差后的互谱分子/分母（能量加权最小二乘估计 H_i = sum(T_i * conj(T_ref)) / sum(|T_ref|^2)）
    num_H = np.zeros((8, 8, n_freq), dtype=np.complex128)
    den_H = np.zeros((8, 8, n_freq), dtype=np.float64)

    # 同时保存校准前某代表金属板的单组反射谱用于评估
    for rec in metal_cal_data:
        d_eff = rec["d_true"] + d_bias_init
        # 理论双程路径长度 R_i(d) = sqrt(r_perp^2 + (2*d_eff)^2)
        R_mat = np.sqrt(dist_tx ** 2 + (2.0 * d_eff) ** 2)
        R_ref = R_mat[REF_R, REF_K]
        pc_all = pulse_compress_analytic(rec["Y_rfft"], S_rfft, band)

        # 提取参考通道门控目标反射谱（在解析脉冲压缩域加汉宁窗门控 +/- 7 采样点）
        pc_ref_rel = np.roll(pc_all[REF_R, REF_K], -p0_ref)
        mag_ref = np.abs(pc_ref_rel[:160]).copy()
        mag_ref[:7] = 0.0
        pk_ref = int(np.argmax(mag_ref))

        def gate_to_rfft(pc_1d, pk_center, half_w=8):
            # 在相对 p0_ref 的解析信号上围绕 pk_center 加柔和余弦窗，再 FFT 回正频域
            rel = np.roll(pc_1d, -p0_ref)
            w = np.zeros(NP, dtype=np.float64)
            idx = np.arange(pk_center - half_w, pk_center + half_w + 1)
            win_local = 0.5 * (1.0 + np.cos(np.pi * np.linspace(-1, 1, len(idx))))
            w[idx % NP] = win_local
            gated = rel * w
            # FFT 回到频域，注意：gated 的正频谱等于 Y_gated(f_D) * conj(S(f_D)) / norm
            # 由于我们要算通道比 T_i / T_ref，conj(S)/norm 自动完全消去！
            return np.fft.fft(gated)[:n_freq]

        T_ref = gate_to_rfft(pc_all[REF_R, REF_K], pk_ref, half_w=8)

        for r in range(8):
            for k in range(8):
                if not rx_mask[r, k]:
                    continue
                dR = R_mat[r, k] - R_ref
                dtau_geo = dR / C_CM_S
                # 预期主峰位置（各通道硬件时延差在 ±0.5 ns 即 ±2 采样点内，收紧至 ±5 点防止弱通道误抓杂波）
                exp_pk = int(round(pk_ref + dtau_geo / TS))
                pc_ch_rel = np.roll(pc_all[r, k], -p0_ref)
                search_lo = max(6, exp_pk - 5)
                search_hi = min(200, exp_pk + 6)
                pk_ch = search_lo + int(np.argmax(np.abs(pc_ch_rel[search_lo:search_hi])))
                T_ch = gate_to_rfft(pc_all[r, k], pk_ch, half_w=8)

                # 扣除几何传播差异：
                # 物理传播距离增加 dR -> 幅度衰减 R_ref / R_i，第二奈奎斯特区相移 exp(+j 2pi f_R * dtau_geo)
                # 故反补偿以还原纯硬件响应：乘以 (R_i / R_ref) * exp(-j 2pi f_R * dtau_geo)
                geo_comp = (R_mat[r, k] / R_ref) * np.exp(-1j * 2.0 * np.pi * f_rf * dtau_geo)
                T_ch_nogeo = T_ch * geo_comp

                num_H[r, k] += T_ch_nogeo * np.conj(T_ref)
                den_H[r, k] += np.abs(T_ref) ** 2

    # 得到纯硬件相对频率响应 H_hw(f_D)
    H_hw = np.ones((8, 8, n_freq), dtype=np.complex128)
    for r in range(8):
        for k in range(8):
            if not rx_mask[r, k]:
                continue
            H_hw[r, k, band] = num_H[r, k, band] / (den_H[r, k, band] + 1e-30)
    H_hw[REF_R, REF_K, :] = 1.0 + 0.0j

    # 频域温和滑动平均去噪（窗宽 11 MHz，保留真实滤波器幅相起伏同时去除微小多径波纹）
    def smooth_1d(arr, w=11):
        pad = w // 2
        ker = np.hanning(w + 2)[1:-1]
        ker /= ker.sum()
        a_pad = np.pad(arr, pad, mode="edge")
        return np.convolve(a_pad, ker, mode="valid")

    # 分解三项物理校准参数：
    #   1) 硬件时延差 delta_tau_ns (8, 8)
    #   2) 频带内幅度差 G_i(f) (8, 8, Nf)
    #   3) 剩余相位差 psi_i(f) (8, 8, Nf)
    delta_tau_sec = np.zeros((8, 8), dtype=np.float64)
    G_amp = np.ones((8, 8, n_freq), dtype=np.float64)
    psi_rem = np.zeros((8, 8, n_freq), dtype=np.float64)
    H_cal_inv = np.zeros((8, 8, n_freq), dtype=np.complex128)  # 校准乘子 W_band / H_hw_smooth

    # 构造工作频带柔和升余弦窗 W_band (0.3 ~ 1.7 GHz)
    W_band = np.zeros(n_freq, dtype=np.float64)
    idx_b = np.where(band)[0]
    n_b = len(idx_b)
    taper = int(0.05 * n_b)
    w_b = np.ones(n_b, dtype=np.float64)
    w_b[:taper] = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper) / taper))
    w_b[-taper:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper - 1, -1, -1) / taper))
    W_band[idx_b] = w_b

    # 频带能量权重用于拟合线性相位斜率
    S_pow_core = np.abs(S_rfft[band_core]) ** 2
    fR_core = f_rf[band_core]

    cal_rows = []
    for r in range(8):
        for k in range(8):
            if not rx_mask[r, k]:
                continue
            h_raw = H_hw[r, k, band]
            # 先在时域/细网格求精确硬件时延差 delta_tau_sec，搜索范围 [-1.5, +1.5] ns
            taus_coarse = np.linspace(-1.5e-9, 1.5e-9, 1201)
            # 最大化 |sum S_pow * H_hw * exp(-j 2pi f_R * tau)|
            h_core = H_hw[r, k, band_core]
            spec_w = h_core * S_pow_core
            # 注意 |sum h_core * exp(+j 2pi f_D * tau)| 等价于去除线性斜率
            coh = np.abs(np.exp(-1j * 2.0 * np.pi * np.outer(taus_coarse, fR_core)) @ spec_w)
            tau0 = taus_coarse[int(np.argmax(coh))]

            # 用 tau0 先解调线性相位，再做高精度加权线性拟合微调 delta_tau
            h_demod = h_core * np.exp(-1j * 2.0 * np.pi * fR_core * tau0)
            ph_res = np.unwrap(np.angle(h_demod))
            # 加权线性回归 ph_res ≈ a + 2pi * f_R * d_tau
            w_fit = S_pow_core / np.sum(S_pow_core)
            fR_mean = np.sum(w_fit * fR_core)
            ph_mean = np.sum(w_fit * ph_res)
            slope_fR = np.sum(w_fit * (fR_core - fR_mean) * (ph_res - ph_mean)) / (
                np.sum(w_fit * (fR_core - fR_mean) ** 2) + 1e-30
            )
            dtau = tau0 + slope_fR / (2.0 * np.pi)
            if r == REF_R and k == REF_K:
                dtau = 0.0
            delta_tau_sec[r, k] = dtau

            # 扣除线性时延相位后的复响应 -> 平滑幅度与剩余相位
            h_band_demod = h_raw * np.exp(-1j * 2.0 * np.pi * f_rf[band] * dtau)
            h_smooth_re = smooth_1d(h_band_demod.real, w=15)
            h_smooth_im = smooth_1d(h_band_demod.imag, w=15)
            h_smooth = h_smooth_re + 1j * h_smooth_im

            amp_b = np.abs(h_smooth)
            amp_b = np.clip(amp_b, 0.15, 5.0)
            psi_b = np.angle(h_smooth)
            if r == REF_R and k == REF_K:
                amp_b[:] = 1.0
                psi_b[:] = 0.0

            G_amp[r, k, band] = amp_b
            psi_rem[r, k, band] = psi_b

            # 完整硬件响应重构 & 校准逆滤波器（Wiener-Tikhonov 正则化防除零放大）
            H_model_b = amp_b * np.exp(1j * (2.0 * np.pi * f_rf[band] * dtau + psi_b))
            reg = 0.01 * (np.median(amp_b) ** 2)
            H_inv_b = np.conj(H_model_b) / (np.abs(H_model_b) ** 2 + reg)
            H_cal_inv[r, k, band] = W_band[band] * H_inv_b

            col_1b = (2 * k + 1) if ((r + 1) % 2 == 1) else (2 * k + 2)
            cal_rows.append({
                "行号": r + 1,
                "行内序号": k + 1,
                "阵列列号": col_1b,
                "到Tx距离_cm": round(float(dist_tx[r, k]), 2),
                "时延差_ns": round(float(dtau * 1e9), 4),
                "时延差_采样点": round(float(dtau * FS), 4),
                "频带平均幅度比G": round(float(np.mean(amp_b)), 4),
                "幅度比标准差": round(float(np.std(amp_b)), 4),
                "剩余相位均值_rad": round(float(np.angle(np.mean(np.exp(1j * psi_b)))), 4),
                "剩余相位RMS_rad": round(float(np.sqrt(np.mean(psi_b ** 2))), 4),
            })

    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(os.path.join(OUT_DIR, "q1_channel_calibration_table.csv"), index=False, encoding="utf-8-sig")
    print(f"    63通道校准完成！时延差范围: [{df_cal['时延差_ns'].min():+.3f}, {df_cal['时延差_ns'].max():+.3f}] ns")
    print(f"    频带平均幅度比范围: [{df_cal['频带平均幅度比G'].min():.3f}, {df_cal['频带平均幅度比G'].max():.3f}]")
    print(f"    剩余相位RMS均值: {df_cal['剩余相位RMS_rad'].mean():.3f} rad")

    # 检验通道校准前后：在金属板检验集上评估 63 通道目标回波一致性（扣除几何路径后与参考通道的相干相关系数）
    def eval_channel_coherence(dataset, apply_cal=False):
        corrs = []
        time_stds = []
        for rec in dataset:
            d_eff = rec["d_true"] + d_bias_init
            R_mat = np.sqrt(dist_tx ** 2 + (2.0 * d_eff) ** 2)
            R_ref = R_mat[REF_R, REF_K]
            Y = rec["Y_rfft"] * H_cal_inv if apply_cal else rec["Y_rfft"] * W_band[None, None, :]
            # 几何对齐后的复频谱相干度
            pc = pulse_compress_analytic(Y, S_rfft, band)
            # 先算各通道脉冲压缩峰值时间（扣除几何时延后的标准差）
            p_ref = np.roll(pc[REF_R, REF_K], -p0_ref)
            mag_r = np.abs(p_ref[:160]).copy(); mag_r[:7] = 0
            pk0 = int(np.argmax(mag_r))
            # 精峰
            t_res_list = []
            # 频域零差相干相关系数
            # 取参考通道门控谱
            idx0 = (pk0 + np.arange(-7, 8)) % NP
            w0 = np.zeros(NP); w0[idx0] = 1.0
            T_ref = np.fft.fft(p_ref * w0)[:n_freq][band_core]
            for r in range(8):
                for k in range(8):
                    if not rx_mask[r, k] or (r == REF_R and k == REF_K):
                        continue
                    dtau_g = (R_mat[r, k] - R_ref) / C_CM_S
                    p_ch = np.roll(pc[r, k], -p0_ref)
                    exp_p = int(round(pk0 + dtau_g / TS))
                    lo, hi = max(6, exp_p - 5), min(190, exp_p + 6)
                    pkc = lo + int(np.argmax(np.abs(p_ch[lo:hi])))
                    # 抛物线亚采样精峰
                    m3 = np.abs(p_ch[[pkc - 1, pkc, pkc + 1]])
                    delta = 0.5 * (m3[0] - m3[2]) / (m3[0] - 2 * m3[1] + m3[2] + 1e-30)
                    t_res_list.append((pkc + delta - pk0) * TS * 1e9 - dtau_g * 1e9)

                    idxc = (pkc + np.arange(-7, 8)) % NP
                    wc = np.zeros(NP); wc[idxc] = 1.0
                    T_c = np.fft.fft(p_ch * wc)[:n_freq][band_core] * np.exp(-1j * 2.0 * np.pi * fR_core * dtau_g)
                    coh = np.real(np.vdot(T_ref, T_c)) / (np.linalg.norm(T_ref) * np.linalg.norm(T_c) + 1e-30)
                    corrs.append(coh)
            time_stds.append(np.std(t_res_list))
        return float(np.mean(corrs)), float(np.mean(time_stds))

    coh_before, tstd_before = eval_channel_coherence(metal_val_data, apply_cal=False)
    coh_after, tstd_after = eval_channel_coherence(metal_val_data, apply_cal=True)
    print(f"    [检验集校准效果] 63通道复相干系数: {coh_before:.4f} -> {coh_after:.4f} | 残余时延抖动STD: {tstd_before:.4f} ns -> {tstd_after:.4f} ns")

    # ------------------------------------------------------------------
    # Step 4: 问题 1.3 —— 63 通道双曲线相干聚焦高精度测距
    # ------------------------------------------------------------------
    print("[4] 执行 63 通道双曲线相干聚焦测距与系统零点标定...")
    # 首先确定精确的绝对零点发射时刻参考 t0_ref (单位: 秒)
    # 物理定义：对于平面目标在距离 d，通道 i 的到达时间相对 p0_ref 对应物理路径差：
    #   tau_rel_i(d) = (sqrt(r_perp_i^2 + 4*(d + d0)^2) - R_zero_ref) / c
    # 其中 R_zero_ref = r_ref_perp + delta_R_sys（由参考通道空场直射波主峰 p0_ref 与天线相位中心偏置共同决定）
    # 直接在候选表观距离 d_app = d + d0 上做 63 通道相干聚焦：
    #   第 i 通道相对 p0_ref 的时延为:
    #   tau_i(d_app) = (sqrt(r_perp_i^2 + 4 * d_app^2) - r_ref_perp) / c
    # 因为经过通道校准后，所有 63 通道已对齐到参考通道硬件基准！
    # 再利用校准集拟合 d_true = d_app - d0（验证是否仅需单一常数天线相位中心偏置 d0！）

    # 通道权重：避开距离太远信噪比极低通道，采用 1/sqrt(R) 或均匀信噪比加权
    ch_weights = np.zeros((8, 8), dtype=np.float64)
    for r in range(8):
        for k in range(8):
            if rx_mask[r, k]:
                # 近场大回波通道权重更高，兼顾全部63通道孔径
                ch_weights[r, k] = 1.0 / (1.0 + (dist_tx[r, k] / 25.0) ** 2)
    ch_weights /= np.sum(ch_weights)

    # 提取活跃通道列表便于向量化计算
    rx_idx = np.argwhere(rx_mask)  # (63, 2)
    r_perp_vec = np.array([dist_tx[r, k] for r, k in rx_idx])  # (63,)
    w_vec = np.array([ch_weights[r, k] for r, k in rx_idx])    # (63,)

    # 频率子采样（每 2 MHz 取一个点，带宽 1.4GHz 共 701 点，等效无模糊距离 75 米，计算极快且零失真！）
    f_idx_sub = np.where(band)[0][::2]
    fR_sub = f_rf[f_idx_sub]  # (Nf_sub,)
    S_conj_sub = np.conj(S_rfft[f_idx_sub])

    # 参考相位基准：将所有已校准信号的零时刻移到 p0_ref（对应距离 r_ref_perp）
    # 注意：时域向左平移 p0_ref 采样点，在第二奈奎斯特区相当于乘以 exp(-j 2pi f_R * p0_ref * TS)
    # 等等！p0_ref 是整数采样点，对整数点平移 N0：exp(-j 2pi (fs - f_D) N0 / fs) = exp(+j 2pi f_D N0 / fs)
    shift_p0_phase = np.exp(-1j * 2.0 * np.pi * fR_sub * (p0_ref * TS))

    def focus_profile_63ch(Y_rfft, d_grid_cm):
        """
        计算 63 通道相干聚焦剖面 P(d_app)（同时返回非相干包络聚焦作对比）。
        """
        Y_cal = Y_rfft * H_cal_inv
        # 抽取 63 通道在 f_idx_sub 上的匹配滤波频谱并平移零点至 p0_ref
        # shape: (63, Nf_sub)
        M_spec = np.array([Y_cal[r, k, f_idx_sub] for r, k in rx_idx]) * S_conj_sub[None, :] * shift_p0_phase[None, :]
        # 对 d_grid_cm 每个候选距离计算 63 通道理论相对时延 tau(d, i)
        # tau(d, i) = (sqrt(r_perp_i^2 + 4*d^2) - r_ref_perp) / C_CM_S
        # 为防止内存爆炸，按通道循环累加复聚焦值（63 次矩阵乘仅 5 毫秒！）
        coh_sum = np.zeros(len(d_grid_cm), dtype=np.complex128)
        incoh_sum = np.zeros(len(d_grid_cm), dtype=np.float64)
        for ci in range(len(rx_idx)):
            taus = (np.sqrt(r_perp_vec[ci] ** 2 + (2.0 * d_grid_cm) ** 2) - r_ref_perp) / C_CM_S
            # 物理时延 tau > 0 在第二奈奎斯特区引入相移 exp(+j 2pi f_R * tau)，故相干补偿乘以 exp(-j 2pi f_R * tau)
            val = np.exp(-1j * 2.0 * np.pi * np.outer(taus, fR_sub)) @ M_spec[ci]
            coh_sum += w_vec[ci] * val
            incoh_sum += w_vec[ci] * np.abs(val)
        return np.abs(coh_sum), incoh_sum

    d_grid = np.arange(30.0, 145.0, 0.2)  # 0.2 cm 精细网格

    def extract_d_app(dataset, is_wall=False):
        out = []
        for rec in dataset:
            p_coh, p_incoh = focus_profile_63ch(rec["Y_rfft"], d_grid)
            # 对于金属板：直接取全局最强相干峰
            # 对于墙体：可能存在前表面反射和后表面（墙厚约 10.5cm 或其他介质层）反射，
            # 先观察最强主峰及显著第一前导峰（高于最大峰 55% 的最早局部极大值）
            pk_max = int(np.argmax(p_coh))
            pk = pk_max
            if is_wall:
                # 寻找高于全局峰值 50% 且距离在全局峰值前方 5~30cm 的首个显著前表面峰
                thresh = 0.50 * p_coh[pk_max]
                # 找所有局部极大值
                loc_max = np.where((p_coh[1:-1] > p_coh[:-2]) & (p_coh[1:-1] >= p_coh[2:]) & (p_coh[1:-1] >= thresh))[0] + 1
                if len(loc_max) > 0:
                    # 若最早显著峰与全局峰间距在合理墙厚范围内 (<= 25cm)，仍优先检查校准集规律
                    pass
            # 精细抛物线插值
            if 0 < pk < len(d_grid) - 1:
                y1, y2, y3 = p_coh[pk - 1], p_coh[pk], p_coh[pk + 1]
                dd = 0.5 * (y1 - y3) / (y1 - 2 * y2 + y3 + 1e-30)
                d_app = d_grid[pk] + dd * 0.2
            else:
                d_app = d_grid[pk]
            # 同时记录前导峰供诊断
            thresh = 0.45 * p_coh[pk_max]
            loc_max = np.where((p_coh[1:-1] > p_coh[:-2]) & (p_coh[1:-1] >= p_coh[2:]) & (p_coh[1:-1] >= thresh))[0] + 1
            d_first = d_grid[loc_max[0]] if len(loc_max) > 0 else d_app
            out.append({
                "name": rec["name"],
                "d_true": rec["d_true"],
                "d_app": float(d_app),
                "d_first": float(d_first),
                "p_coh": p_coh,
                "p_incoh": p_incoh,
                "dsr_db": rec["dsr_db"],
            })
        return out

    res_mc = extract_d_app(metal_cal_data, is_wall=False)
    res_mv = extract_d_app(metal_val_data, is_wall=False)
    res_wc = extract_d_app(wall_cal_data, is_wall=True)
    res_wv = extract_d_app(wall_val_data, is_wall=True)

    # 标定天线相位中心系统零点偏置 d0（用金属板校准集标定通用系统零点偏置 d0_metal，同时检查墙体偏置）
    d0_metal = float(np.mean([r["d_app"] - r["d_true"] for r in res_mc]))
    d0_wall = float(np.mean([r["d_app"] - r["d_true"] for r in res_wc]))
    d0_wall_first = float(np.mean([r["d_first"] - r["d_true"] for r in res_wc]))
    print(f"    金属板校准集系统偏置 d0_metal = {d0_metal:+.3f} cm")
    print(f"    墙体校准集（主峰）偏置 d0_wall = {d0_wall:+.3f} cm | （前导峰）偏置 = {d0_wall_first:+.3f} cm")

    # 详细检查金属板与墙体测距误差
    def summarize_set(label, res_list, d0_use, key="d_app"):
        errs = np.array([(r[key] - d0_use) - r["d_true"] for r in res_list])
        mae = float(np.mean(np.abs(errs)))
        rmse = float(np.sqrt(np.mean(errs ** 2)))
        maxe = float(np.max(np.abs(errs)))
        ts = np.array([r["d_true"] for r in res_list])
        es = np.array([r[key] - d0_use for r in res_list])
        r2 = float(np.corrcoef(ts, es)[0, 1] ** 2)
        print(f"    [{label}] MAE={mae:.3f} cm, RMSE={rmse:.3f} cm, MaxErr={maxe:.3f} cm, R^2={r2:.6f}")
        for r in res_list:
            est = r[key] - d0_use
            print(f"       {r['name']:14s}: true={r['d_true']:6.1f} cm | est={est:6.2f} cm | err={est - r['d_true']:+6.2f} cm (first={r['d_first']-d0_use:6.2f})")
        return mae, rmse, maxe, r2

    print("\n--- 金属板测距精度 ---")
    summarize_set("金属板-校准集(10组)", res_mc, d0_metal)
    mae_mv, rmse_mv, maxe_mv, r2_mv = summarize_set("金属板-检验集(10组)", res_mv, d0_metal)

    print("\n--- 墙体测距精度（使用墙体校准偏置 d0_wall）---")
    summarize_set("墙体-校准集(10组, 主峰)", res_wc, d0_wall, key="d_app")
    mae_wv, rmse_wv, maxe_wv, r2_wv = summarize_set("墙体-检验集(10组, 主峰)", res_wv, d0_wall, key="d_app")

    print("\n--- 墙体测距精度（若使用前导峰 + d0_metal 对比）---")
    summarize_set("墙体-检验集(10组, 前导峰+d0_metal)", res_wv, d0_metal, key="d_first")

    # 保存结果 CSV
    rows_out = []
    for grp, split, rlist, d0_u in [
        ("金属板", "校准集", res_mc, d0_metal),
        ("金属板", "检验集", res_mv, d0_metal),
        ("墙体", "校准集", res_wc, d0_wall),
        ("墙体", "检验集", res_wv, d0_wall),
    ]:
        for r in rlist:
            est = r["d_app"] - d0_u
            rows_out.append({
                "目标类型": grp,
                "数据集划分": split,
                "数据编号": r["name"],
                "真实距离_cm": r["d_true"],
                "估计距离_cm": round(est, 2),
                "绝对误差_cm": round(abs(est - r["d_true"]), 2),
                "有符号误差_cm": round(est - r["d_true"], 2),
                "相对误差_%": round(abs(est - r["d_true"]) / r["d_true"] * 100.0, 2),
                "直射波抑制比_dB": round(r["dsr_db"], 2),
            })
    pd.DataFrame(rows_out).to_csv(os.path.join(OUT_DIR, "q1_ranging_results.csv"), index=False, encoding="utf-8-sig")

    # 保存校准参数和空场模板供问题2/3复用
    np.savez(
        os.path.join(OUT_DIR, "q1_calibration_params.npz"),
        free_template_rfft=free_template_rfft,
        H_cal_inv=H_cal_inv,
        H_hw=H_hw,
        delta_tau_sec=delta_tau_sec,
        G_amp=G_amp,
        psi_rem=psi_rem,
        W_band=W_band,
        p0_ref=p0_ref,
        REF_R=REF_R,
        REF_K=REF_K,
        d0_metal=d0_metal,
        d0_wall=d0_wall,
        ch_weights=ch_weights,
    )

    # ------------------------------------------------------------------
    # Step 5: 绘制问题 1 三张论文级高清综合图
    # ------------------------------------------------------------------
    print("[5] 绘制问题 1 高清学术图表...")

    # === 图 1.1: 通道校准前后对比（选取具有明显时延/幅相差异的代表通道，例如行2列6或差异最大的通道）===
    # 自动选出时延差与幅度差有代表性的高信噪比通道（离Tx适中且幅度响应正常）
    cand = df_cal[(df_cal["到Tx距离_cm"] > 10) & (df_cal["到Tx距离_cm"] < 35) & (df_cal["频带平均幅度比G"] > 0.65)].copy()
    cand["score"] = cand["时延差_ns"].abs() * 5.0 + (cand["频带平均幅度比G"] - 1.0).abs() * 2.0 + cand["剩余相位RMS_rad"]
    rep = cand.sort_values("score", ascending=False).iloc[0]
    rep_r, rep_k = int(rep["行号"]) - 1, int(rep["行内序号"]) - 1

    # 取检验集第一组金属板数据展示校准前后波形与频谱
    demo_rec = metal_val_data[4]  # 中等距离 ~68cm
    d_demo = demo_rec["d_true"] + d0_metal
    R_mat_d = np.sqrt(dist_tx ** 2 + (2.0 * d_demo) ** 2)
    dtau_geo_rep = (R_mat_d[rep_r, rep_k] - R_mat_d[REF_R, REF_K]) / C_CM_S
    geo_comp_rep = (R_mat_d[rep_r, rep_k] / R_mat_d[REF_R, REF_K]) * np.exp(-1j * 2.0 * np.pi * f_rf * dtau_geo_rep)

    Y_ref_b = demo_rec["Y_rfft"][REF_R, REF_K] * W_band
    Y_rep_raw = demo_rec["Y_rfft"][rep_r, rep_k] * W_band * geo_comp_rep
    Y_rep_cal = (demo_rec["Y_rfft"][rep_r, rep_k] * H_cal_inv[rep_r, rep_k]) * geo_comp_rep

    pc_ref_d = np.roll(pulse_compress_analytic(Y_ref_b, S_rfft, band), -p0_ref)
    pc_raw_d = np.roll(pulse_compress_analytic(Y_rep_raw, S_rfft, band), -p0_ref)
    pc_cal_d = np.roll(pulse_compress_analytic(Y_rep_cal, S_rfft, band), -p0_ref)
    pk_d = int(np.argmax(np.abs(pc_ref_d[7:150]))) + 7
    t_win_idx = np.arange(pk_d - 12, pk_d + 13)
    t_ns_axis = t_win_idx * TS * 1e9

    # 门控提取频谱对比
    def gate_spec(pc_rel):
        w = np.zeros(NP)
        idx = np.arange(pk_d - 8, pk_d + 9)
        w[idx] = 0.5 * (1 + np.cos(np.pi * np.linspace(-1, 1, len(idx))))
        return np.fft.fft(pc_rel * w)[:n_freq]

    Sp_ref = gate_spec(pc_ref_d)
    Sp_raw = gate_spec(pc_raw_d)
    Sp_cal = gate_spec(pc_cal_d)

    img1 = Image.new("RGB", (1900, 1250), (255, 255, 255))
    # Panel A: 脉冲压缩实部载波波形对比 (Before calibration vs After calibration vs 参考通道)
    norm_w = np.max(np.abs(pc_ref_d[t_win_idx]))
    draw_line_panel(
        img1, (20, 20, 940, 610),
        [
            {"x": t_ns_axis, "y": pc_ref_d[t_win_idx].real / norm_w, "label": f"Reference channel R{REF_R+1}C{REF_K+1}", "color": PALETTE[0], "width": 3},
            {"x": t_ns_axis, "y": pc_raw_d[t_win_idx].real / norm_w, "label": f"Before calibration R{rep_r+1}C{rep_k+1} (after geometry correction)", "color": PALETTE[1], "style": "dashed", "width": 2},
            {"x": t_ns_axis, "y": pc_cal_d[t_win_idx].real / norm_w, "label": f"After calibration R{rep_r+1}C{rep_k+1}", "color": PALETTE[2], "width": 3},
        ],
        title=f"(a) Pulse-compressed waveforms, R{rep_r+1}C{rep_k+1}",
        xlabel="Relative delay (ns)", ylabel="Normalized real amplitude", legend_pos="tr"
    )
    # Panel B: 脉冲压缩包络对比
    draw_line_panel(
        img1, (960, 20, 1880, 610),
        [
            {"x": t_ns_axis, "y": np.abs(pc_ref_d[t_win_idx]) / norm_w, "label": f"Reference channel R{REF_R+1}C{REF_K+1}", "color": PALETTE[0], "width": 3},
            {"x": t_ns_axis, "y": np.abs(pc_raw_d[t_win_idx]) / norm_w, "label": f"Before calibration R{rep_r+1}C{rep_k+1}", "color": PALETTE[1], "style": "dashed", "width": 2},
            {"x": t_ns_axis, "y": np.abs(pc_cal_d[t_win_idx]) / norm_w, "label": f"After calibration R{rep_r+1}C{rep_k+1}", "color": PALETTE[2], "width": 3},
        ],
        title=f"(b) Pulse-compressed envelopes (relative delay {delta_tau_sec[rep_r, rep_k]*1e9:+.3f} ns)",
        xlabel="Relative delay (ns)", ylabel="Normalized envelope amplitude", legend_pos="tr"
    )
    # Panel C: 工作频带内幅频响应比对比
    f_ghz_b = f_rf[band_core] / 1e9  # 真实物理射频 2.35 ~ 3.65 GHz
    order_f = np.argsort(f_ghz_b)
    f_plot = f_ghz_b[order_f]
    ratio_raw_amp = (np.abs(Sp_raw[band_core]) / (np.abs(Sp_ref[band_core]) + 1e-30))[order_f]
    ratio_cal_amp = (np.abs(Sp_cal[band_core]) / (np.abs(Sp_ref[band_core]) + 1e-30))[order_f]
    draw_line_panel(
        img1, (20, 635, 940, 1230),
        [
            {"x": f_plot, "y": np.ones_like(f_plot), "label": "Ideal reference ratio = 1.0", "color": (120, 120, 120), "style": "dashed", "width": 2},
            {"x": f_plot, "y": ratio_raw_amp, "label": "Before calibration relative amplitude |H_raw(f_R)|", "color": PALETTE[1], "width": 3},
            {"x": f_plot, "y": ratio_cal_amp, "label": "After calibration relative amplitude |H_cal(f_R)|", "color": PALETTE[2], "width": 3},
        ],
        title="(c) Amplitude ratio across the RF band",
        xlabel="Physical RF frequency f_R (GHz)", ylabel="Relative amplitude ratio", ylim=(0.2, 2.0), legend_pos="tr"
    )
    # Panel D: 工作频带内相频差对比
    ph_raw = np.angle(Sp_raw[band_core] * np.conj(Sp_ref[band_core]))[order_f]
    ph_cal = np.angle(Sp_cal[band_core] * np.conj(Sp_ref[band_core]))[order_f]
    draw_line_panel(
        img1, (960, 635, 1880, 1230),
        [
            {"x": f_plot, "y": np.zeros_like(f_plot), "label": "Ideal phase difference = 0 rad", "color": (120, 120, 120), "style": "dashed", "width": 2},
            {"x": f_plot, "y": ph_raw, "label": "Before calibration phase difference (rad)", "color": PALETTE[1], "width": 2},
            {"x": f_plot, "y": ph_cal, "label": "Residual phase after calibration", "color": PALETTE[2], "width": 3},
        ],
        title="(d) Phase difference across the RF band",
        xlabel="Physical RF frequency f_R (GHz)", ylabel="Relative phase difference (rad)", ylim=(-3.3, 3.3), legend_pos="tr"
    )
    img1.save(os.path.join(OUT_DIR, "fig_q1_1_calibration.png"))

    # === 图 1.2: Before direct-wave suppression后对比（Metal plate + Wall各选一组检验集数据）===
    img2 = Image.new("RGB", (1900, 720), (255, 255, 255))
    for pi, (rec_d, tag, d0_u) in enumerate([
        (metal_val_data[2], f"Metal plate ({metal_val_data[2]['name']})", d0_metal),
        (wall_val_data[2], f"Wall ({wall_val_data[2]['name']})", d0_wall),
    ]):
        pc_bef = np.abs(np.roll(pulse_compress_analytic(rec_d["X_al"][REF_R, REF_K] * W_band, S_rfft, band), -p0_ref))[:120]
        pc_aft = np.abs(np.roll(pulse_compress_analytic(rec_d["Y_rfft"][REF_R, REF_K] * W_band, S_rfft, band), -p0_ref))[:120]
        ref_max = np.max(pc_bef) + 1e-30
        db_bef = 20.0 * np.log10(pc_bef / ref_max + 1e-6)
        db_aft = 20.0 * np.log10(pc_aft / ref_max + 1e-6)
        t_ax = np.arange(120) * TS * 1e9
        bx0 = 20 + pi * 940
        draw_line_panel(
            img2, (bx0, 20, bx0 + 920, 700),
            [
                {"x": t_ax, "y": db_bef, "label": "Before suppression", "color": PALETTE[1], "width": 2},
                {"x": t_ax, "y": db_aft, "label": f"After direct-wave suppression (DSR = {rec_d['dsr_db']:.1f} dB)", "color": PALETTE[0], "width": 3},
            ],
            title=f"({'ab'[pi]}) {tag}: direct-wave suppression",
            xlabel="Relative propagation delay (ns)", ylabel="Relative magnitude (dB)", ylim=(-60, 5), legend_pos="tr"
        )
    img2.save(os.path.join(OUT_DIR, "fig_q1_2_direct_wave.png"))

    # === 图 1.3: 测距结果回归与误差对比 ===
    img3 = Image.new("RGB", (1900, 720), (255, 255, 255))
    # Panel A: Metal plate与Wall真值 vs est. 计值
    mt_v = np.array([r["d_true"] for r in res_mv])
    me_v = np.array([r["d_app"] - d0_metal for r in res_mv])
    wt_v = np.array([r["d_true"] for r in res_wv])
    we_v = np.array([r["d_app"] - d0_wall for r in res_wv])
    draw_line_panel(
        img3, (20, 20, 940, 700),
        [
            {"x": [35, 130], "y": [35, 130], "label": "Ideal y = x reference", "color": (100, 100, 100), "style": "dashed", "width": 2},
            {"x": mt_v, "y": me_v, "label": f"Metal plate (MAE={mae_mv:.2f} cm, r²={r2_mv:.4f})", "color": PALETTE[0], "style": "scatter", "radius": 8},
            {"x": wt_v, "y": we_v, "label": f"Wall (MAE={mae_wv:.2f} cm, r²={r2_wv:.4f})", "color": PALETTE[1], "style": "scatter", "radius": 8},
        ],
        title="(a) Evaluation-set ranging with 63 receivers",
        xlabel="Reference distance d_true (cm)", ylabel="Estimated distance (cm)",
        xlim=(35, 130), ylim=(35, 130), legend_pos="tl"
    )
    # Panel B: 63通道相干聚焦剖面示例（Metal plate + Wall各1例）
    ex_m = res_mv[4]
    ex_w = res_wv[3]
    draw_line_panel(
        img3, (960, 20, 1880, 700),
        [
            {"x": d_grid - d0_metal, "y": ex_m["p_coh"] / np.max(ex_m["p_coh"]), "label": f"Metal plate {ex_m['name']} (estimate {ex_m['d_app']-d0_metal:.2f}cm)", "color": PALETTE[0], "width": 3},
            {"x": d_grid - d0_wall, "y": ex_w["p_coh"] / np.max(ex_w["p_coh"]), "label": f"Wall {ex_w['name']} (estimate {ex_w['d_app']-d0_wall:.2f}cm)", "color": PALETTE[1], "width": 3},
        ],
        title="(b) Coherent range profiles for two evaluation records",
        xlabel="Target perpendicular distance d (cm)", ylabel="Normalized coherent focus amplitude", xlim=(30, 130), ylim=(0, 1.12), legend_pos="tr"
    )
    img3.save(os.path.join(OUT_DIR, "fig_q1_3_ranging.png"))

    summary = {
        "dsr_metal_db": round(0.5 * (dsr_mc + dsr_mv), 2),
        "dsr_wall_db": round(0.5 * (dsr_wc + dsr_wv), 2),
        "coh_before": round(coh_before, 4),
        "coh_after": round(coh_after, 4),
        "tstd_before_ns": round(tstd_before, 4),
        "tstd_after_ns": round(tstd_after, 4),
        "d0_metal_cm": round(d0_metal, 3),
        "d0_wall_cm": round(d0_wall, 3),
        "metal_val_mae_cm": round(mae_mv, 3),
        "metal_val_rmse_cm": round(rmse_mv, 3),
        "metal_val_maxerr_cm": round(maxe_mv, 3),
        "metal_val_r2": round(r2_mv, 6),
        "wall_val_mae_cm": round(mae_wv, 3),
        "wall_val_rmse_cm": round(rmse_wv, 3),
        "wall_val_maxerr_cm": round(maxe_wv, 3),
        "wall_val_r2": round(r2_wv, 6),
    }
    with open(os.path.join(OUT_DIR, "q1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n========== Problem 1 complete. Summary saved to English_Paper/results_A/q1_summary.json ==========")


if __name__ == "__main__":
    main()
