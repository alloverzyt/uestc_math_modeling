# -*- coding: utf-8 -*-
"""
雷达信号处理与成像公共基础模块 (A题：单发多收下的雷达信号处理及成像问题)
提供：
  1. 二进制 .dat 文件高速解析（严格对应附件1 get_data_iq.m 协议）
  2. 多采样包 × 多完整发射周期相干累加
  3. 64 副 Vivaldi 天线交错阵列精确三维坐标与收发几何计算
  4. 数字参考 LFM 信号与第二奈奎斯特区物理射频频率映射 (f_R = f_s - f_D)
  5. 第二奈奎斯特区亚采样级全局时间/相位精确同步算法
"""
import os
import struct
import numpy as np

# 物理与系统常量
C_CM_S = 29979245800.0        # 光速 cm/s
C_CM_NS = 29.9792458          # 光速 cm/ns
FS = 4.0e9                    # 采样率 4 GHz
TS = 1.0 / FS                 # 采样间隔 0.25 ns
NP = 4000                     # 单周期采样点数
TP = NP * TS                  # 周期时长 1 us
F_START = 0.3e9               # 数字扫频起始频率 0.3 GHz
F_STOP = 1.7e9                # 数字扫频终止频率 1.7 GHz
BANDWIDTH = F_STOP - F_START  # 带宽 1.4 GHz
CHIRP_K = BANDWIDTH / TP      # 调频斜率

# 发射天线索引（0-based）：第4行第8列 -> 行索引3，行内索引3
TX_ROW = 3
TX_COL_IN_ROW = 3
TX_GLOBAL_COL = 8             # 1-based 列号 (1..16)

# 8 行高度 z (cm)，自上而下第 1~8 行
ROW_Z_CM = np.array([75.5, 68.5, 61.5, 54.5, 47.5, 40.5, 33.5, 26.5], dtype=np.float64)

DATA_ROOT = os.path.join(
    "竞赛题目",
    "A 题：单发多收下的雷达信号处理及成像问题",
    "附件",
)


def get_reference_lfm():
    """生成题目说明2给定的加汉明窗数字参考 LFM 序列 s[n] 及其频谱参数。"""
    n = np.arange(NP, dtype=np.float64)
    t_tx = n * TS
    win = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (NP - 1))
    phase = 2.0 * np.pi * (F_START * t_tx + 0.5 * CHIRP_K * t_tx ** 2)
    s_t = 30000.0 * np.cos(phase) * win
    freqs = np.fft.rfftfreq(NP, d=TS)        # 数字正频率 f_D in [0, 2 GHz]
    f_rf = FS - freqs                        # 第二奈奎斯特区物理射频频率 f_R in [4, 2 GHz]
    S_rfft = np.fft.rfft(s_t)
    return s_t, S_rfft, freqs, f_rf


def get_array_geometry(x_sign=1.0):
    """
    计算 64 副天线相对发射天线 (x_tx=0, y_tx=0) 的局部三维坐标 (8, 8, 3)，单位 cm。
    说明1：
      - 行号 r=1..8 (0-based 0..7)，z = ROW_Z_CM[r]
      - 奇数行 (r_1based=1,3,5,7) 位于奇数列 1,3,5,7,9,11,13,15
      - 偶数行 (r_1based=2,4,6,8) 位于偶数列 2,4,6,8,10,12,14,16
      - 相邻列距 3.5 cm；发射天线位于第4行第8列 (col=8, z=54.5 cm)
      - 阵列向左水平平移，第1列所在一侧为移动前端（沿 +x 方向），
        因此 x_sign=+1.0 表示 col=1 在 +x 侧：dx = x_sign * (8 - col) * 3.5 cm。
        (可在实测成像数据上直接检验 x_sign=+1 与 -1 的聚焦一致性。)
    返回：
      coords: (8, 8, 3) 数组，每个元素为 (dx_cm, dy_cm=0, z_cm)
      dist_tx: (8, 8) 数组，各天线到发射天线的直线距离 (cm)
      rx_mask: (8, 8) 布尔掩码，除发射天线外全为 True (共63个接收通道)
    """
    coords = np.zeros((8, 8, 3), dtype=np.float64)
    for r in range(8):
        z = ROW_Z_CM[r]
        is_odd_row = ((r + 1) % 2 == 1)
        for k in range(8):
            col_1based = (2 * k + 1) if is_odd_row else (2 * k + 2)
            dx = x_sign * (TX_GLOBAL_COL - col_1based) * 3.5
            coords[r, k, 0] = dx
            coords[r, k, 1] = 0.0
            coords[r, k, 2] = z
    tx_pos = coords[TX_ROW, TX_COL_IN_ROW]
    dist_tx = np.linalg.norm(coords - tx_pos[None, None, :], axis=2)
    rx_mask = np.ones((8, 8), dtype=bool)
    rx_mask[TX_ROW, TX_COL_IN_ROW] = False
    return coords, dist_tx, rx_mask


def read_dat_file(file_path):
    """
    严格按附件1 get_data_iq.m 协议解析单个 .dat 文件。
    返回：
      packets: list of ndarray, 每个元素形状为 (8, N_samples), float64
      sync_cnts: list of int, 包编号
    """
    with open(file_path, "rb") as f:
        raw = f.read()
    mv = memoryview(raw)
    pos = 0
    n = len(raw)
    packets = []
    sync_cnts = []
    while pos + 4 <= n:
        magic = struct.unpack_from("<I", mv, pos)[0]
        pos += 4
        if magic != 963072:
            continue
        if pos + 8 > n:
            break
        total_len, ptype = struct.unpack_from("<II", mv, pos)
        pos += 8
        if ptype != 102:
            pos += max(0, total_len - 4)
            continue
        if pos + 16 > n:
            break
        _freq, sync_cnt, num, plen = struct.unpack_from("<fIII", mv, pos)
        pos += 16
        n_int16 = (num * plen) // 2
        byte_len = n_int16 * 2
        if pos + byte_len > n:
            break
        arr = np.frombuffer(mv[pos:pos + byte_len], dtype="<i2").reshape(-1, 8).T.astype(np.float64)
        pos += byte_len
        packets.append(arr)
        sync_cnts.append(sync_cnt)
    return packets, sync_cnts


def fold_packets_to_period(packets):
    """
    将同一通道组的所有采样包及每个包内的全部 4000 点完整周期做相干平均。
    输入 packets: list of (8, 16000)
    返回: (8, 4000) float64
    """
    acc = np.zeros((8, NP), dtype=np.float64)
    cnt = 0
    for p in packets:
        n_per = p.shape[1] // NP
        for k in range(n_per):
            acc += p[:, k * NP:(k + 1) * NP]
            cnt += 1
    if cnt == 0:
        return acc
    return acc / cnt


def load_group_cube(folder_path, prefix=None):
    """
    加载一组 8 行天线数据（共 64 通道，折叠为单周期 4000 点）。
    若 prefix 为 None，自动读取 folder_path 下的 8 个 *_0.dat .. *_7.dat 文件。
    若提供 prefix（用于成像文件夹内多组扫描），则读取 {prefix}_0.dat .. {prefix}_7.dat。
    返回: cube (8, 8, 4000) float64
    """
    cube = np.zeros((8, 8, NP), dtype=np.float64)
    if prefix is None:
        files = [f for f in os.listdir(folder_path) if f.endswith(".dat")]
        for fn in files:
            fp = os.path.join(folder_path, fn)
            if os.path.getsize(fp) == 0:
                continue
            r = int(fn.rsplit("_", 1)[1].replace(".dat", ""))
            pkts, _ = read_dat_file(fp)
            if pkts:
                cube[r] = fold_packets_to_period(pkts)
    else:
        for r in range(8):
            fp = os.path.join(folder_path, f"{prefix}_{r}.dat")
            pkts, _ = read_dat_file(fp)
            if pkts:
                cube[r] = fold_packets_to_period(pkts)
    return cube


def list_imaging_prefixes(scene_folder):
    """
    按采集时间从早到晚列出成像目录下所有完整的 8 行扫描前缀（自动过滤残余 0 字节文件）。
    """
    from collections import defaultdict
    groups = defaultdict(set)
    for fn in os.listdir(scene_folder):
        if not fn.endswith(".dat"):
            continue
        fp = os.path.join(scene_folder, fn)
        if os.path.getsize(fp) == 0:
            continue
        prefix, tail = fn.rsplit("_", 1)
        r = int(tail.replace(".dat", ""))
        groups[prefix].add(r)
    valid = sorted([p for p, rows in groups.items() if len(rows) == 8])
    return valid


def shift_spectrum_nyq2(X_rfft, dt_sec, f_rf):
    """
    对 rfft 频谱施加第二奈奎斯特区精确物理时间平移：
      X_shifted(f_D) = X(f_D) * exp(-j 2pi f_R * dt_sec)
    将信号沿时间轴向左平移 dt_sec（即扣除 +dt_sec 的延迟）。
    """
    phase = np.exp(-1j * 2.0 * np.pi * f_rf * dt_sec)
    out = X_rfft * phase
    out[..., 0] = np.real(out[..., 0])
    out[..., -1] = np.real(out[..., -1])
    return out


def align_cube_to_ref_nyq2(cube, ref_cube_rfft, freqs, f_rf,
                           sync_channels=((3, 2), (3, 4), (2, 3), (4, 3))):
    """
    利用发射天线周边能量最强的若干近场直射波通道，联合估计本组数据相对参考模板的
    全局启动时间偏移 dt_sec，并对全部 64 通道施加完全一致的第二奈奎斯特区物理时间平移。
    返回：
      cube_aligned_rfft: (8, 8, NP//2+1) complex128
      dt_samples: float, 估计出的偏移采样点数
    """
    X_rfft = np.fft.rfft(cube, axis=-1)
    band = (freqs >= 0.35e9) & (freqs <= 1.65e9)
    fR_b = f_rf[band]

    # Step 1: 联合粗搜整数偏移（包络互相关求和）
    cross_sum = np.zeros(NP, dtype=np.complex128)
    xr_sum = np.zeros(np.sum(band), dtype=np.complex128)
    for (r, k) in sync_channels:
        prod = X_rfft[r, k, band] * np.conj(ref_cube_rfft[r, k, band])
        xr_sum += prod
        tmp = np.zeros(NP, dtype=np.complex128)
        tmp[:len(freqs)][band] = prod
        cross_sum += tmp
    env_corr = np.abs(np.fft.ifft(cross_sum))
    ishift = int(np.argmax(env_corr))
    if ishift > NP // 2:
        ishift -= NP

    # Step 2: 第二奈奎斯特区精确亚采样细搜（三级网格细化至 1e-5 采样点精度）
    dts = (ishift + np.linspace(-1.5, 1.5, 601)) * TS
    vals = np.real(np.exp(-1j * 2.0 * np.pi * np.outer(dts, fR_b)) @ xr_sum)
    dt0 = dts[int(np.argmax(vals))]

    dts2 = dt0 + np.linspace(-0.01, 0.01, 201) * TS
    vals2 = np.real(np.exp(-1j * 2.0 * np.pi * np.outer(dts2, fR_b)) @ xr_sum)
    dt1 = dts2[int(np.argmax(vals2))]

    dts3 = dt1 + np.linspace(-0.0002, 0.0002, 81) * TS
    vals3 = np.real(np.exp(-1j * 2.0 * np.pi * np.outer(dts3, fR_b)) @ xr_sum)
    dt_best = dts3[int(np.argmax(vals3))]

    X_aligned = shift_spectrum_nyq2(X_rfft, dt_best, f_rf)
    return X_aligned, dt_best * FS
