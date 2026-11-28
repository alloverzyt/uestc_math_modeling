# -*- coding: utf-8 -*-
"""
Additional quantitative validation & sensitivity analyses for Problem A:
  1. Problem 1.3 Ablation Study (20 held-out records):
       - Uncalibrated 63-channel coherent focusing
       - Single reference channel (R4C3) matched-filter ranging
       - Full calibrated 63-channel coherent hyperbolic focusing
  2. Problem 1.1 63-Channel Spatial Calibration Map (fig_q1_0_array_cal_map.png)
       + Odd-row vs Even-row systematic phase polarity analysis
  3. Problem 2.1 SEC-TGC Gain Parameter Sensitivity Study (3x3 grid over gamma, alpha)
  4. Problem 3.2 Rear-Wall Electromagnetic Shadow Attenuation behind Pillar & Shovel
Outputs written to English_Paper/results_A/ and copied to English_Paper/paper_A/figures/.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # English_Paper
WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(ROOT))) # workspace root
# Locate src_A and data
sys.path.insert(0, os.path.join(ROOT, "src_A"))

from radar_io import (
    FS, TS, NP, C_CM_S, TX_ROW, TX_COL_IN_ROW, ROW_Z_CM,
    get_reference_lfm, get_array_geometry, load_group_cube,
    list_imaging_prefixes, align_cube_to_ref_nyq2
)
import radar_io
# Ensure DATA_ROOT resolves from workspace
if not os.path.isdir(radar_io.DATA_ROOT):
    radar_io.DATA_ROOT = os.path.join(
        WORKSPACE, "竞赛题目",
        "A 题：单发多收下的雷达信号处理及成像问题", "附件"
    )

from q1_calibration_ranging import (
    list_labeled_folders, pulse_compress_analytic, suppress_direct_wave_channelwise
)
from q2_2d_imaging import (
    upsampled_pc_analytic, bp_2d_row, eval_backwall_metrics, fit_wall_segment
)
from plot_lib import draw_heatmap_panel, get_font, draw_centered_text

RES_DIR = os.path.join(ROOT, "results_A")
FIG_DIR = os.path.join(ROOT, "paper_A", "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def run_ablation_and_spatial_map():
    print("[1/3] Running Problem 1.3 Ablation Study & 63-Channel Spatial Calibration Map...")
    s_t, S_rfft, freqs, f_rf = get_reference_lfm()
    coords, dist_tx, rx_mask = get_array_geometry(x_sign=1.0)
    band = (freqs >= 0.3e9) & (freqs <= 1.7e9)

    cal = np.load(os.path.join(RES_DIR, "q1_calibration_params.npz"))
    free_template_rfft = cal["free_template_rfft"]
    H_cal_inv = cal["H_cal_inv"]
    W_band = cal["W_band"]
    p0_ref = int(cal["p0_ref"])
    REF_R, REF_K = int(cal["REF_R"]), int(cal["REF_K"])
    ch_weights = cal["ch_weights"]
    r_ref_perp = float(dist_tx[REF_R, REF_K])

    # --- 1A. Odd vs Even row residual phase analysis + 8x8 Spatial Map Figure ---
    df_cal = pd.read_csv(os.path.join(RES_DIR, "q1_channel_calibration_table.csv"))
    odd = df_cal[df_cal["行号"] % 2 == 1]
    even = df_cal[df_cal["行号"] % 2 == 0]
    odd_abs_psi = np.abs(odd["剩余相位均值_rad"].values)
    even_abs_psi = np.abs(even["剩余相位均值_rad"].values)
    row_stats = {
        "odd_rows_abs_psi_median_rad": round(float(np.median(odd_abs_psi)), 3),
        "odd_rows_abs_psi_range_rad": [round(float(odd_abs_psi.min()), 3), round(float(odd_abs_psi.max()), 3)],
        "even_rows_abs_psi_median_rad": round(float(np.median(even_abs_psi)), 3),
        "even_rows_abs_psi_range_rad": [round(float(even_abs_psi.min()), 3), round(float(even_abs_psi.max()), 3)],
    }
    print("  Row phase pattern:", row_stats)

    # Render 1x3 8x8 spatial heatmaps for Delay (ns), Mean Gain G, Circular Mean Phase (rad)
    mat_tau = np.full((8, 8), np.nan)
    mat_gain = np.full((8, 8), np.nan)
    mat_psi = np.full((8, 8), np.nan)
    for _, row in df_cal.iterrows():
        r, k = int(row["行号"]) - 1, int(row["行内序号"]) - 1
        mat_tau[r, k] = row["时延差_ns"]
        mat_gain[r, k] = row["频带平均幅度比G"]
        mat_psi[r, k] = row["剩余相位均值_rad"]

    # Render crisp 1x3 discrete 8x8 cell heatmaps (no bilinear blur!)
    from plot_lib import apply_colormap, draw_rotated_text, fmt_num, nice_ticks
    img_map = Image.new("RGB", (2160, 740), (255, 255, 255))
    draw = ImageDraw.Draw(img_map)
    panels = [
        (mat_tau, "(a) Relative Hardware Delay (ns)", "Delay (ns)", -0.24, 0.16, "turbo"),
        (mat_gain, "(b) Band-Mean Amplitude Ratio G", "Ratio G", 0.40, 1.10, "viridis"),
        (mat_psi, "(c) Circular-Mean Residual Phase (rad)", "Phase (rad)", -3.14, 3.14, "turbo"),
    ]
    f_title = get_font(22, bold=True)
    f_lbl = get_font(20)
    f_tick = get_font(17)
    f_cell = get_font(15, bold=True)
    for pi, (mat, title, clbl, vmin, vmax, cmap) in enumerate(panels):
        bx0 = 15 + pi * 710
        bx1 = bx0 + 695
        y0, y1 = 20, 710
        px0, py0, px1, py1 = bx0 + 82, y0 + 54, bx1 - 115, y1 - 68
        pw, ph = px1 - px0, py1 - py0
        cw, ch = pw / 8.0, ph / 8.0
        norm = np.clip((np.nan_to_num(mat, nan=0.0) - vmin) / (vmax - vmin + 1e-12), 0.0, 1.0)
        rgb = apply_colormap(norm, cmap=cmap)
        for r in range(8):
            for k in range(8):
                cx0, cy0 = px0 + k * cw, py0 + r * ch
                cx1, cy1 = px0 + (k + 1) * cw, py0 + (r + 1) * ch
                if r == TX_ROW and k == TX_COL_IN_ROW:
                    draw.rectangle([cx0, cy0, cx1, cy1], fill=(45, 50, 58), outline=(255, 255, 255), width=2)
                    draw_centered_text(draw, ((cx0 + cx1) / 2, (cy0 + cy1) / 2), "Tx", f_cell, (255, 255, 255))
                else:
                    col = tuple(int(v) for v in rgb[r, k])
                    draw.rectangle([cx0, cy0, cx1, cy1], fill=col, outline=(255, 255, 255), width=2)
                    if r == REF_R and k == REF_K:
                        draw.rectangle([cx0 + 2, cy0 + 2, cx1 - 2, cy1 - 2], outline=(255, 255, 120), width=3)
                        draw_centered_text(draw, ((cx0 + cx1) / 2, (cy0 + cy1) / 2), "Ref", f_cell, (255, 255, 255))
        draw.rectangle([px0, py0, px1, py1], outline=(40, 40, 40), width=2)
        for idx in range(8):
            gx = px0 + (idx + 0.5) * cw
            gy = py0 + (idx + 0.5) * ch
            draw_centered_text(draw, (gx, py1 + 20), str(idx + 1), f_tick, (30, 30, 30))
            draw_centered_text(draw, (px0 - 20, gy), str(idx + 1), f_tick, (30, 30, 30))
        # Colorbar
        cbx0, cbx1 = px1 + 16, px1 + 38
        cb_grad = np.linspace(1.0, 0.0, ph)[:, None]
        cb_rgb = apply_colormap(np.repeat(cb_grad, cbx1 - cbx0, axis=1), cmap=cmap)
        img_map.paste(Image.fromarray(cb_rgb), (cbx0, py0))
        draw.rectangle([cbx0, py0, cbx1, py1], outline=(50, 50, 50), width=1)
        for cv in nice_ticks(vmin, vmax, 6):
            gy = py1 - (cv - vmin) / (vmax - vmin + 1e-12) * ph
            draw.line([(cbx1, gy), (cbx1 + 5, gy)], fill=(40, 40, 40), width=1)
            draw.text((cbx1 + 8, gy - 9), fmt_num(cv), font=get_font(15), fill=(30, 30, 30))
        draw_rotated_text(img_map, (bx1 - 14, (py0 + py1) / 2), clbl, get_font(17), (30, 30, 30), angle=90)
        draw_centered_text(draw, ((px0 + px1) / 2, y0 + 26), title, f_title, (15, 25, 45))
        draw_centered_text(draw, ((px0 + px1) / 2, py1 + 48), "In-row antenna index k", f_lbl, (20, 20, 20))
        draw_rotated_text(img_map, (bx0 + 22, (py0 + py1) / 2), "Array row index r", f_lbl, (20, 20, 20), angle=90)
    out_map = os.path.join(RES_DIR, "fig_q1_0_array_cal_map.png")
    img_map.save(out_map, dpi=(300, 300))
    img_map.save(os.path.join(FIG_DIR, "fig_q1_0_array_cal_map.png"), dpi=(300, 300))
    print("  Saved crisp fig_q1_0_array_cal_map.png")

    # --- 1B. Ablation Study on Metal & Wall Calibration/Validation Splits ---
    metal_all = list_labeled_folders(os.path.join(radar_io.DATA_ROOT, "附件2-测距数据", "金属板数据"))
    wall_all = list_labeled_folders(os.path.join(radar_io.DATA_ROOT, "附件2-测距数据", "墙体数据"))
    splits = {
        "metal_cal": [metal_all[i] for i in range(0, len(metal_all), 2)],
        "metal_val": [metal_all[i] for i in range(1, len(metal_all), 2)],
        "wall_cal": [wall_all[i] for i in range(0, len(wall_all), 2)],
        "wall_val": [wall_all[i] for i in range(1, len(wall_all), 2)],
    }

    rx_idx = np.argwhere(rx_mask)
    r_perp_vec = np.array([dist_tx[r, k] for r, k in rx_idx])
    w_vec = np.array([ch_weights[r, k] for r, k in rx_idx])
    f_idx_sub = np.where(band)[0][::2]
    fR_sub = f_rf[f_idx_sub]
    S_conj_sub = np.conj(S_rfft[f_idx_sub])
    shift_p0_phase = np.exp(-1j * 2.0 * np.pi * fR_sub * (p0_ref * TS))
    d_grid = np.arange(30.0, 145.0, 0.2)

    # Precompute phase-focusing kernel E_list[ci] of shape (len(d_grid), len(fR_sub)) ONCE (100x faster!)
    E_kernels = []
    for ci in range(len(rx_idx)):
        rp = r_perp_vec[ci]
        taus = (np.sqrt(rp ** 2 + (2.0 * d_grid) ** 2) - r_ref_perp) / C_CM_S
        E_kernels.append(np.exp(-1j * 2.0 * np.pi * np.outer(taus, fR_sub)).astype(np.complex64))
    ref_ci = int(np.where((rx_idx[:, 0] == REF_R) & (rx_idx[:, 1] == REF_K))[0][0])

    def pick_peak(p):
        pk = int(np.argmax(p))
        if 0 < pk < len(d_grid) - 1:
            y1, y2, y3 = p[pk - 1], p[pk], p[pk + 1]
            dd = 0.5 * (y1 - y3) / (y1 - 2 * y2 + y3 + 1e-30)
            return float(d_grid[pk] + dd * 0.2)
        return float(d_grid[pk])

    def estimate_variants(items):
        out = {"full_63": [], "uncal_63": [], "single_ref": []}
        d_trues = []
        W_b_sub = W_band[f_idx_sub]
        H_sub = np.array([H_cal_inv[r, k, f_idx_sub] for r, k in rx_idx], dtype=np.complex64)
        common_f = (S_conj_sub * shift_p0_phase).astype(np.complex64)
        for name, d_true, fp in items:
            cube = load_group_cube(fp)
            X_al, _ = align_cube_to_ref_nyq2(cube, free_template_rfft, freqs, f_rf)
            Y_rfft, _ = suppress_direct_wave_channelwise(
                X_al, free_template_rfft, None, p0_ref, S_rfft, freqs, f_rf, band
            )
            d_trues.append(d_true)
            Y_sub = np.array([Y_rfft[r, k, f_idx_sub] for r, k in rx_idx], dtype=np.complex64)
            M_cal = Y_sub * H_sub * common_f[None, :]
            M_uncal = Y_sub * W_b_sub[None, :].astype(np.float32) * common_f[None, :]

            coh_cal = np.zeros(len(d_grid), dtype=np.complex64)
            coh_uncal = np.zeros(len(d_grid), dtype=np.complex64)
            for ci in range(len(rx_idx)):
                E = E_kernels[ci]
                coh_cal += np.float32(w_vec[ci]) * (E @ M_cal[ci])
                v_u = E @ M_uncal[ci]
                coh_uncal += np.float32(w_vec[ci]) * v_u
                if ci == ref_ci:
                    p_ref = np.abs(v_u)
            out["full_63"].append(pick_peak(np.abs(coh_cal)))
            out["uncal_63"].append(pick_peak(np.abs(coh_uncal)))
            out["single_ref"].append(pick_peak(p_ref))
        return np.array(d_trues), {k: np.array(v) for k, v in out.items()}

    ablation = {}
    for target in ("metal", "wall"):
        dt_c, pred_c = estimate_variants(splits[f"{target}_cal"])
        dt_v, pred_v = estimate_variants(splits[f"{target}_val"])
        ablation[target] = {}
        for mode in ("uncal_63", "single_ref", "full_63"):
            d0 = float(np.mean(pred_c[mode] - dt_c))
            est_v = pred_v[mode] - d0
            err = est_v - dt_v
            ablation[target][mode] = {
                "d0_cm": round(d0, 3),
                "mae_cm": round(float(np.mean(np.abs(err))), 3),
                "rmse_cm": round(float(np.sqrt(np.mean(err ** 2))), 3),
                "max_err_cm": round(float(np.max(np.abs(err))), 3),
                "r2": round(float(np.corrcoef(dt_v, est_v)[0, 1] ** 2), 6),
            }
            print(f"  Ablation [{target:5s} | {mode:10s}]: MAE={ablation[target][mode]['mae_cm']:.3f} cm, RMSE={ablation[target][mode]['rmse_cm']:.3f} cm, Max={ablation[target][mode]['max_err_cm']:.3f} cm, R2={ablation[target][mode]['r2']:.6f}")
    return row_stats, ablation


def run_q2_gain_sensitivity():
    print("\n[2/3] Running Problem 2.1 SEC-TGC Gain Parameter Sensitivity Study (3x3 grid)...")
    s_t, S_rfft, freqs, f_rf = get_reference_lfm()
    band = (freqs >= 0.3e9) & (freqs <= 1.7e9)
    cal = np.load(os.path.join(RES_DIR, "q1_calibration_params.npz"))
    free_template_rfft = cal["free_template_rfft"]
    H_cal_inv = cal["H_cal_inv"]
    p0_ref = int(cal["p0_ref"])
    REF_R, REF_K = int(cal["REF_R"]), int(cal["REF_K"])
    d0_wall = float(cal["d0_wall"])

    coords, dist_tx, _ = get_array_geometry(x_sign=1.0)
    r_ref_perp = float(dist_tx[REF_R, REF_K])

    wall_img_dir = os.path.join(radar_io.DATA_ROOT, "附件3-成像数据", "墙体")
    prefixes = list_imaging_prefixes(wall_img_dir)
    x_scans = np.array([-20.0 + 5.0 * j for j in range(33)], dtype=np.float64)
    row_sel = 3
    up_factor = 8

    pc_row_scans = []
    for pref in prefixes:
        cube = load_group_cube(wall_img_dir, prefix=pref)
        X_al, _ = align_cube_to_ref_nyq2(cube, free_template_rfft, freqs, f_rf)
        Y_rfft, _ = suppress_direct_wave_channelwise(
            X_al, free_template_rfft, None, p0_ref, S_rfft, freqs, f_rf, band
        )
        Y_cal = Y_rfft * H_cal_inv
        pc_row_scans.append(upsampled_pc_analytic(Y_cal[row_sel], S_rfft, band, p0_ref, up_factor=up_factor))
    pc_row_scans = np.stack(pc_row_scans, axis=0)

    x_grid = np.arange(-20.0, 140.5, 1.0)
    y_grid = np.arange(0.0, 250.5, 1.0)
    dt_up = TS / up_factor
    L_up = pc_row_scans.shape[-1]
    r_oneway = 0.5 * (np.arange(L_up) * dt_up * C_CM_S + r_ref_perp) - d0_wall

    # Custom BP helper using explicit gain vector
    XX, YY = np.meshgrid(x_grid, y_grid)
    rx_ks = [k for k in range(8) if k != TX_COL_IN_ROW]
    rx_dx = np.array([coords[row_sel, k, 0] for k in rx_ks])

    # Precompute per-scan, per-channel geometric delays once for fast 9x sweep!
    taus_all = []
    i0_all = []
    frac_all = []
    valid_all = []
    ph_all = []
    for j, xj in enumerate(x_scans):
        R_tx = np.sqrt((XX - xj) ** 2 + (YY + d0_wall) ** 2)
        for ki, k in enumerate(rx_ks):
            xr = xj + rx_dx[ki]
            R_rx = np.sqrt((XX - xr) ** 2 + (YY + d0_wall) ** 2)
            tau = (R_tx + R_rx - r_ref_perp) / C_CM_S
            f_idx = tau / dt_up
            valid = (f_idx >= 1.0) & (f_idx < L_up - 2.0)
            i0 = np.clip(np.floor(f_idx).astype(np.int32), 0, L_up - 2)
            frac = (f_idx - i0).astype(np.float32)
            ph = np.exp(-1j * 2.0 * np.pi * FS * tau).astype(np.complex64)
            taus_all.append((j, k))
            i0_all.append(i0)
            frac_all.append(frac)
            valid_all.append(valid)
            ph_all.append(ph)

    pc_c64 = pc_row_scans.astype(np.complex64)
    rows = []
    for gamma in (0.8, 1.0, 1.2):
        for alpha in (0.0020, 0.0038, 0.0055):
            g_vec = (((np.maximum(r_oneway, 45.0) / 45.0) ** gamma)
                     * np.exp(alpha * np.maximum(0.0, r_oneway - 65.0))
                     / np.sqrt(1.0 + (np.maximum(r_oneway, 0.0) / 238.0) ** 10)).astype(np.float32)
            acc = np.zeros((len(y_grid), len(x_grid)), dtype=np.complex64)
            for idx_pair, (j, k) in enumerate(taus_all):
                sig = pc_c64[j, k] * g_vec
                i0 = i0_all[idx_pair]
                frac = frac_all[idx_pair]
                val = ((np.float32(1.0) - frac) * sig[i0] + frac * sig[i0 + 1]) * ph_all[idx_pair]
                acc += np.where(valid_all[idx_pair], val, np.complex64(0.0))
            im = np.abs(acc).astype(np.float64)
            m = eval_backwall_metrics(im, x_grid, y_grid)
            im_n = im / (np.max(im) + 1e-30)
            bp_y = np.max(im_n[y_grid >= 140, :], axis=1)
            yb = float(y_grid[y_grid >= 140][np.argmax(bp_y)])
            wb = fit_wall_segment(im_n, x_grid, y_grid, (-20, 140), (max(175.0, yb - 22.0), min(240.0, yb + 22.0)), q_thresh=0.28)
            rec = {
                "gamma": gamma,
                "alpha_cm": alpha,
                "gain_205cm_dB": round(float(20.0 * np.log10((((205.0/45.0)**gamma) * np.exp(alpha*(205.0-65.0)) / np.sqrt(1.0+(205.0/238.0)**10)))), 2),
                "back_to_front_shadow_dB": m["back_to_front_shadow_dB"],
                "back_SCR_shadow_dB": m["back_SCR_shadow_dB"],
                "back_CNR_shadow": m["back_CNR_shadow"],
                "rear_intercept_cm": round(wb["intercept"], 2),
                "rear_angle_deg": round(wb["angle_deg"], 2),
            }
            rows.append(rec)
            print(f"  gamma={gamma:.1f}, alpha={alpha:.4f} -> G(205)={rec['gain_205cm_dB']:5.2f}dB | R/F={rec['back_to_front_shadow_dB']:+5.2f}dB | SCR={rec['back_SCR_shadow_dB']:4.2f}dB | CNR={rec['back_CNR_shadow']:.2f} | rear y0={rec['rear_intercept_cm']:.2f}cm, ang={rec['rear_angle_deg']:+.2f}deg")
    pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, "q2_gain_sensitivity.csv"), index=False)
    return rows


def run_q3_shadow_analysis():
    print("\n[3/3] Quantifying Rear-Wall Electromagnetic Shadows in Problem 3.2 Metal Scene...")
    with np.load(os.path.join(RES_DIR, "q3_metal_vol.npz")) as v:
        vol_gain = v["vol_gain"]
        x, y, z = v["x"], v["y"], v["z"]
    mip_xy = np.max(vol_gain, axis=0)  # (Ny, Nx)
    ym = (y >= 196.0) & (y <= 216.0)
    rear_prof_x = np.max(mip_xy[ym, :], axis=0)  # peak rear-wall response along x

    def mean_band(x0, x1):
        m = (x >= x0) & (x <= x1)
        return float(np.mean(rear_prof_x[m]))

    clear_left = mean_band(44.0, 82.0)   # unobstructed corridor between pillar (29) and shovel (96)
    behind_pillar = mean_band(22.0, 36.0)
    behind_shovel = mean_band(88.0, 108.0)
    atten_pillar_db = float(20.0 * np.log10((behind_pillar + 1e-12) / (clear_left + 1e-12)))
    atten_shovel_db = float(20.0 * np.log10((behind_shovel + 1e-12) / (clear_left + 1e-12)))
    shadow = {
        "unobstructed_x_cm": [44.0, 82.0],
        "pillar_shadow_x_cm": [22.0, 36.0],
        "shovel_shadow_x_cm": [88.0, 108.0],
        "pillar_shadow_drop_dB": round(atten_pillar_db, 2),
        "shovel_shadow_drop_dB": round(atten_shovel_db, 2),
    }
    print("  Shadow attenuation:", shadow)
    return shadow


def main():
    row_stats, ablation = run_ablation_and_spatial_map()
    gain_sens = run_q2_gain_sensitivity()
    shadow = run_q3_shadow_analysis()
    out = {
        "row_phase_pattern": row_stats,
        "q1_ablation": ablation,
        "q2_gain_sensitivity": gain_sens,
        "q3_metal_shadow": shadow,
    }
    with open(os.path.join(RES_DIR, "extra_validation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved extra_validation_summary.json successfully.")


if __name__ == "__main__":
    main()
