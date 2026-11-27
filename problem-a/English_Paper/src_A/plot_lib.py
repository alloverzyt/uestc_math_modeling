# -*- coding: utf-8 -*-
"""
科研论文级高清中英文绘图库 (纯 PIL + OpenCV + NumPy，无 matplotlib 依赖)
支持：
  - 高清微软雅黑/Arial 中英文排版，零乱码
  - 多子图网格、折线图、散点与回归拟合图、误差柱状图
  - 雷达 2D 剖面热力图 (Turbo/Inferno/Viridis/Jet 色图 + 连续 Colorbar + 辅助线标注)
  - 3D 立体等轴测散点/点云投影渲染图 + 正交三视图切片
"""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT_ZH_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_ZH_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_EN_REG = r"C:\Windows\Fonts\arial.ttf"


def get_font(size=22, bold=False):
    path = r"C:\Windows\Fonts\arialbd.ttf" if bold else FONT_EN_REG
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _text_size(draw, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(draw, xy, text, font, fill=(20, 20, 20)):
    w, h = _text_size(draw, text, font)
    draw.text((xy[0] - w / 2, xy[1] - h / 2), text, font=font, fill=fill)


def draw_rotated_text(img, xy, text, font, fill=(20, 20, 20), angle=90):
    dummy = ImageDraw.Draw(img)
    w, h = _text_size(dummy, text, font)
    txt_img = Image.new("RGBA", (w + 10, h + 10), (255, 255, 255, 0))
    td = ImageDraw.Draw(txt_img)
    td.text((5, 5), text, font=font, fill=fill + (255,) if len(fill) == 3 else fill)
    rot = txt_img.rotate(angle, expand=True)
    rw, rh = rot.size
    img.paste(rot, (int(xy[0] - rw / 2), int(xy[1] - rh / 2)), rot)


def apply_colormap(norm_img, cmap="turbo"):
    """norm_img in [0, 1], shape (H, W) -> RGB uint8 (H, W, 3)"""
    u8 = np.clip(norm_img * 255.0, 0, 255).astype(np.uint8)
    cmap_map = {
        "turbo": cv2.COLORMAP_TURBO,
        "inferno": cv2.COLORMAP_INFERNO,
        "viridis": cv2.COLORMAP_VIRIDIS,
        "jet": cv2.COLORMAP_JET,
        "hot": cv2.COLORMAP_HOT,
        "plasma": cv2.COLORMAP_PLASMA,
    }
    bgr = cv2.applyColorMap(u8, cmap_map.get(cmap, cv2.COLORMAP_TURBO))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def nice_ticks(vmin, vmax, n=6):
    span = vmax - vmin
    if span <= 0:
        return [vmin]
    raw_step = span / max(1, n - 1)
    mag = 10 ** np.floor(np.log10(raw_step))
    norm = raw_step / mag
    if norm < 1.5:
        step = 1.0 * mag
    elif norm < 3.5:
        step = 2.0 * mag
    elif norm < 7.5:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = np.ceil(vmin / step - 1e-9) * step
    ticks = []
    v = start
    while v <= vmax + 1e-9 * step:
        ticks.append(float(v))
        v += step
    return ticks


def fmt_num(v):
    if abs(v) < 1e-12:
        return "0"
    if abs(v) >= 1000 or abs(v) < 0.01:
        return f"{v:.2g}"
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


PALETTE = [
    (31, 119, 180),   # Blue
    (214, 39, 40),    # Red
    (44, 160, 44),    # Green
    (255, 127, 14),   # Orange
    (148, 103, 189),  # Purple
    (23, 190, 207),   # Cyan
    (140, 86, 75),    # Brown
]


def draw_line_panel(img, box, series_list, title="", xlabel="", ylabel="",
                    xlim=None, ylim=None, legend_pos="tr", grid=True):
    """
    在 img 的指定像素框 box=(x0, y0, x1, y1) 内绘制高质量折线/散点图。
    series_list: list of dict:
      { "x": array, "y": array, "label": str, "color": (r,g,b),
        "style": "line"|"scatter"|"dashed", "width": 3, "radius": 5 }
    """
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    ml, mr, mt, mb = 92, 28, 54, 68
    px0, py0, px1, py1 = x0 + ml, y0 + mt, x1 - mr, y1 - mb
    pw, ph = px1 - px0, py1 - py0

    # Background & border
    draw.rectangle([px0, py0, px1, py1], fill=(252, 253, 255), outline=(60, 60, 60), width=2)

    all_x = np.concatenate([np.asarray(s["x"], dtype=float) for s in series_list])
    all_y = np.concatenate([np.asarray(s["y"], dtype=float) for s in series_list])
    xmin, xmax = xlim if xlim is not None else (float(np.nanmin(all_x)), float(np.nanmax(all_x)))
    ymin, ymax = ylim if ylim is not None else (float(np.nanmin(all_y)), float(np.nanmax(all_y)))
    if ylim is None:
        pad = 0.08 * (ymax - ymin + 1e-12)
        ymin -= pad
        ymax += pad

    def map_x(v):
        return px0 + (v - xmin) / (xmax - xmin + 1e-12) * pw

    def map_y(v):
        return py1 - (v - ymin) / (ymax - ymin + 1e-12) * ph

    f_tick = get_font(17)
    f_lbl = get_font(20, bold=False)
    f_title = get_font(22, bold=True)

    # Ticks & grid
    xticks = nice_ticks(xmin, xmax, 6)
    yticks = nice_ticks(ymin, ymax, 6)
    for xv in xticks:
        gx = map_x(xv)
        if grid:
            draw.line([(gx, py0), (gx, py1)], fill=(225, 228, 234), width=1)
        draw.line([(gx, py1), (gx, py1 + 6)], fill=(40, 40, 40), width=2)
        draw_centered_text(draw, (gx, py1 + 20), fmt_num(xv), f_tick, (30, 30, 30))
    for yv in yticks:
        gy = map_y(yv)
        if grid:
            draw.line([(px0, gy), (px1, gy)], fill=(225, 228, 234), width=1)
        draw.line([(px0 - 6, gy), (px0, gy)], fill=(40, 40, 40), width=2)
        tw, th = _text_size(draw, fmt_num(yv), f_tick)
        draw.text((px0 - 12 - tw, gy - th / 2), fmt_num(yv), font=f_tick, fill=(30, 30, 30))

    # Plot data
    for idx, s in enumerate(series_list):
        col = s.get("color", PALETTE[idx % len(PALETTE)])
        style = s.get("style", "line")
        xs = np.asarray(s["x"], dtype=float)
        ys = np.asarray(s["y"], dtype=float)
        pts = [(map_x(a), map_y(b)) for a, b in zip(xs, ys)
               if np.isfinite(a) and np.isfinite(b)]
        if style == "scatter":
            r = s.get("radius", 6)
            for cx, cy in pts:
                if px0 <= cx <= px1 and py0 <= cy <= py1:
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(255, 255, 255), width=1)
        elif style == "dashed":
            w = s.get("width", 2)
            for i in range(0, len(pts) - 1, 2):
                p1, p2 = pts[i], pts[i + 1]
                draw.line([p1, p2], fill=col, width=w)
            if len(pts) == 2:
                # draw segmented dashed line between 2 endpoints
                (ax, ay), (bx, by) = pts[0], pts[1]
                nseg = 30
                for k in range(0, nseg, 2):
                    t1, t2 = k / nseg, min(1.0, (k + 1) / nseg)
                    draw.line([(ax + (bx - ax) * t1, ay + (by - ay) * t1),
                               (ax + (bx - ax) * t2, ay + (by - ay) * t2)], fill=col, width=w)
        else:
            w = s.get("width", 3)
            clipped = [(min(max(cx, px0), px1), min(max(cy, py0), py1)) for cx, cy in pts]
            if len(clipped) >= 2:
                draw.line(clipped, fill=col, width=w)

    # Re-draw crisp border
    draw.rectangle([px0, py0, px1, py1], outline=(50, 50, 50), width=2)

    # Labels & Title
    if title:
        draw_centered_text(draw, ((px0 + px1) / 2, y0 + 26), title, f_title, (15, 25, 45))
    if xlabel:
        draw_centered_text(draw, ((px0 + px1) / 2, py1 + 48), xlabel, f_lbl, (20, 20, 20))
    if ylabel:
        draw_rotated_text(img, (x0 + 22, (py0 + py1) / 2), ylabel, f_lbl, (20, 20, 20), angle=90)

    # Legend
    labeled = [(i, s) for i, s in enumerate(series_list) if s.get("label")]
    if labeled:
        f_leg = get_font(16)
        max_w = max(_text_size(draw, s["label"], f_leg)[0] for _, s in labeled)
        lh = 26
        box_w = max_w + 56
        box_h = len(labeled) * lh + 14
        if legend_pos == "tl":
            lx0, ly0 = px0 + 14, py0 + 12
        elif legend_pos == "bl":
            lx0, ly0 = px0 + 14, py1 - box_h - 12
        elif legend_pos == "br":
            lx0, ly0 = px1 - box_w - 14, py1 - box_h - 12
        else:
            lx0, ly0 = px1 - box_w - 14, py0 + 12
        draw.rectangle([lx0, ly0, lx0 + box_w, ly0 + box_h],
                       fill=(255, 255, 255), outline=(170, 175, 185), width=1)
        for row_i, (idx, s) in enumerate(labeled):
            col = s.get("color", PALETTE[idx % len(PALETTE)])
            cy = ly0 + 7 + row_i * lh + lh / 2
            if s.get("style") == "scatter":
                draw.ellipse([lx0 + 14, cy - 5, lx0 + 24, cy + 5], fill=col)
            else:
                draw.line([(lx0 + 10, cy), (lx0 + 34, cy)], fill=col, width=3)
            draw.text((lx0 + 42, cy - 10), s["label"], font=f_leg, fill=(25, 25, 25))


def draw_heatmap_panel(img, box, data_2d, extent, title="", xlabel="", ylabel="",
                       cbar_label="Magnitude (dB)", cmap="turbo", vmin=None, vmax=None,
                       overlays=None, origin="lower"):
    """
    绘制带 Colorbar 的科研 2D 热力图（用于雷达 2D/3D 切片成像）。
    data_2d: shape (Ny, Nx)
    extent: (xmin, xmax, ymin, ymax)
    overlays: list of dict, e.g. {"type":"line", "pts":[(x,y),...], "color":(255,255,255), "width":2, "label":...}
              or {"type":"point", "x":x, "y":y, "text":..., "color":...}
    """
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    ml, mr, mt, mb = 88, 118, 54, 68
    px0, py0, px1, py1 = x0 + ml, y0 + mt, x1 - mr, y1 - mb
    pw, ph = px1 - px0, py1 - py0

    arr = np.asarray(data_2d, dtype=np.float64)
    if vmin is None:
        vmin = float(np.nanmin(arr))
    if vmax is None:
        vmax = float(np.nanmax(arr))
    norm = (arr - vmin) / (vmax - vmin + 1e-12)
    norm = np.clip(norm, 0.0, 1.0)
    if origin == "lower":
        norm = norm[::-1, :]

    rgb = apply_colormap(norm, cmap=cmap)
    hm_pil = Image.fromarray(rgb).resize((pw, ph), Image.Resampling.BILINEAR)
    img.paste(hm_pil, (px0, py0))

    xmin, xmax, ymin, ymax = extent

    def map_x(v):
        return px0 + (v - xmin) / (xmax - xmin + 1e-12) * pw

    def map_y(v):
        if origin == "lower":
            return py1 - (v - ymin) / (ymax - ymin + 1e-12) * ph
        return py0 + (v - ymin) / (ymax - ymin + 1e-12) * ph

    # Overlays
    f_ov = get_font(16, bold=True)
    if overlays:
        for ov in overlays:
            col = ov.get("color", (255, 255, 255))
            if ov["type"] == "line":
                pts = [(map_x(a), map_y(b)) for a, b in ov["pts"]]
                draw.line(pts, fill=col, width=ov.get("width", 3))
            elif ov["type"] == "dashed_line":
                (ax, ay), (bx, by) = (map_x(ov["pts"][0][0]), map_y(ov["pts"][0][1])), \
                                     (map_x(ov["pts"][1][0]), map_y(ov["pts"][1][1]))
                nseg = 24
                for k in range(0, nseg, 2):
                    t1, t2 = k / nseg, min(1.0, (k + 1) / nseg)
                    draw.line([(ax + (bx - ax) * t1, ay + (by - ay) * t1),
                               (ax + (bx - ax) * t2, ay + (by - ay) * t2)], fill=col, width=ov.get("width", 2))
            elif ov["type"] == "rect":
                rx0, ry0, rx1, ry1 = ov["rect"]
                a, b = map_x(rx0), map_y(ry1)
                c, d = map_x(rx1), map_y(ry0)
                draw.rectangle([min(a, c), min(b, d), max(a, c), max(b, d)],
                               outline=col, width=ov.get("width", 2))
            elif ov["type"] == "point":
                cx, cy = map_x(ov["x"]), map_y(ov["y"])
                r = ov.get("radius", 6)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=3)
                if ov.get("text"):
                    tx, ty = cx + 10, cy - 12
                    draw.text((tx + 1, ty + 1), ov["text"], font=f_ov, fill=(0, 0, 0))
                    draw.text((tx, ty), ov["text"], font=f_ov, fill=col)
            elif ov["type"] == "text":
                cx, cy = map_x(ov["x"]), map_y(ov["y"])
                draw.text((cx + 1, cy + 1), ov["text"], font=f_ov, fill=(0, 0, 0))
                draw.text((cx, cy), ov["text"], font=f_ov, fill=col)

    draw.rectangle([px0, py0, px1, py1], outline=(40, 40, 40), width=2)

    # Ticks
    f_tick = get_font(17)
    f_lbl = get_font(20)
    f_title = get_font(22, bold=True)
    for xv in nice_ticks(xmin, xmax, 6):
        gx = map_x(xv)
        draw.line([(gx, py1), (gx, py1 + 6)], fill=(40, 40, 40), width=2)
        draw_centered_text(draw, (gx, py1 + 20), fmt_num(xv), f_tick, (30, 30, 30))
    for yv in nice_ticks(ymin, ymax, 6):
        gy = map_y(yv)
        draw.line([(px0 - 6, gy), (px0, gy)], fill=(40, 40, 40), width=2)
        tw, th = _text_size(draw, fmt_num(yv), f_tick)
        draw.text((px0 - 12 - tw, gy - th / 2), fmt_num(yv), font=f_tick, fill=(30, 30, 30))

    # Colorbar
    cbx0, cbx1 = px1 + 18, px1 + 40
    cb_grad = np.linspace(1.0, 0.0, ph)[:, None]
    cb_rgb = apply_colormap(np.repeat(cb_grad, cbx1 - cbx0, axis=1), cmap=cmap)
    img.paste(Image.fromarray(cb_rgb), (cbx0, py0))
    draw.rectangle([cbx0, py0, cbx1, py1], outline=(50, 50, 50), width=1)
    for cv in nice_ticks(vmin, vmax, 6):
        gy = py1 - (cv - vmin) / (vmax - vmin + 1e-12) * ph
        draw.line([(cbx1, gy), (cbx1 + 5, gy)], fill=(40, 40, 40), width=1)
        draw.text((cbx1 + 8, gy - 9), fmt_num(cv), font=get_font(15), fill=(30, 30, 30))
    if cbar_label:
        draw_rotated_text(img, (x1 - 16, (py0 + py1) / 2), cbar_label, get_font(17), (30, 30, 30), angle=90)

    if title:
        draw_centered_text(draw, ((px0 + px1) / 2, y0 + 26), title, f_title, (15, 25, 45))
    if xlabel:
        draw_centered_text(draw, ((px0 + px1) / 2, py1 + 48), xlabel, f_lbl, (20, 20, 20))
    if ylabel:
        draw_rotated_text(img, (x0 + 22, (py0 + py1) / 2), ylabel, f_lbl, (20, 20, 20), angle=90)


def draw_3d_scatter_panel(img, box, pts_xyz, vals, bounds, title="",
                          azim_deg=-55.0, elev_deg=26.0, cmap="turbo",
                          cbar_label="Normalized magnitude (dB)", vmin=None, vmax=None,
                          annotations=None):
    """
    绘制高质量 3D 透视/正交立体点云渲染图（带三维网格箱体、坐标轴刻度、深度排序渲染、色条）。
    pts_xyz: (N, 3) array of (x, y, z)
    vals: (N,) scalar intensity
    bounds: ((xmin, xmax), (ymin, ymax), (zmin, zmax))
    """
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    ml, mr, mt, mb = 30, 110, 54, 30
    px0, py0, px1, py1 = x0 + ml, y0 + mt, x1 - mr, y1 - mb
    cx_box, cy_box = (px0 + px1) / 2.0, (py0 + py1) / 2.0
    scale = min(px1 - px0, py1 - py0) * 0.32

    (xmin, xmax), (ymin, ymax), (zmin, zmax) = bounds
    xm, ym, zm = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, (zmin + zmax) / 2.0
    xr, yr, zr = max(1e-6, xmax - xmin), max(1e-6, ymax - ymin), max(1e-6, zmax - zmin)
    # Normalize box to [-1, 1] x [-1.2, 1.2] x [-0.6, 0.6] for pleasing aspect
    sx, sy, sz = 1.0 / (xr / 2.0), 1.15 / (yr / 2.0), 0.65 / (zr / 2.0)

    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    # Camera projection
    def project(pts):
        p = np.asarray(pts, dtype=np.float64)
        nx = (p[..., 0] - xm) * sx
        ny = (p[..., 1] - ym) * sy
        nz = (p[..., 2] - zm) * sz
        # rotate around z by az
        rx = nx * np.cos(az) - ny * np.sin(az)
        ry = nx * np.sin(az) + ny * np.cos(az)
        rz = nz
        # rotate elevation
        u = rx
        v = ry * np.sin(el) + rz * np.cos(el)
        depth = -ry * np.cos(el) + rz * np.sin(el)
        px = cx_box + u * scale
        py = cy_box - v * scale
        return px, py, depth

    draw.rectangle([px0, py0, px1, py1], fill=(250, 251, 254), outline=(180, 185, 195), width=1)

    # Draw 3D bounding box wireframe & floor grid
    corners = np.array([
        [xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin],
        [xmin, ymin, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax], [xmin, ymax, zmax],
    ])
    cpx, cpy, _ = project(corners)
    edges = [(0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)]
    # Floor grid lines
    for xv in nice_ticks(xmin, xmax, 5):
        gpx, gpy, _ = project(np.array([[xv, ymin, zmin], [xv, ymax, zmin]]))
        draw.line([(gpx[0], gpy[0]), (gpx[1], gpy[1])], fill=(226, 230, 238), width=1)
    for yv in nice_ticks(ymin, ymax, 6):
        gpx, gpy, _ = project(np.array([[xmin, yv, zmin], [xmax, yv, zmin]]))
        draw.line([(gpx[0], gpy[0]), (gpx[1], gpy[1])], fill=(226, 230, 238), width=1)
    for a, b in edges:
        draw.line([(cpx[a], cpy[a]), (cpx[b], cpy[b])], fill=(120, 128, 140), width=2)

    # Axis ticks and labels along visible front edges
    f_tk = get_font(14)
    f_ax = get_font(17, bold=True)
    for xv in nice_ticks(xmin, xmax, 5):
        px, py, _ = project(np.array([[xv, ymin, zmin]]))
        draw_centered_text(draw, (px[0], py[0] + 14), fmt_num(xv), f_tk, (50, 50, 50))
    px_xl, py_xl, _ = project(np.array([[xm, ymin - 0.14 * yr, zmin]]))
    draw_centered_text(draw, (px_xl[0], py_xl[0] + 24), "x (cm)", f_ax, (20, 20, 20))

    for yv in nice_ticks(ymin, ymax, 5):
        px, py, _ = project(np.array([[xmax, yv, zmin]]))
        draw.text((px[0] + 8, py[0] - 6), fmt_num(yv), font=f_tk, fill=(50, 50, 50))
    px_yl, py_yl, _ = project(np.array([[xmax + 0.16 * xr, ym, zmin]]))
    draw_centered_text(draw, (px_yl[0] + 18, py_yl[0] + 10), "y (cm)", f_ax, (20, 20, 20))

    for zv in nice_ticks(zmin, zmax, 4):
        px, py, _ = project(np.array([[xmin, ymin, zv]]))
        draw.text((px[0] - 38, py[0] - 8), fmt_num(zv), font=f_tk, fill=(50, 50, 50))
    px_zl, py_zl, _ = project(np.array([[xmin, ymin, zmax + 0.12 * zr]]))
    draw_centered_text(draw, (px_zl[0] - 24, py_zl[0] - 6), "z (cm)", f_ax, (20, 20, 20))

    # Render depth-sorted points
    if len(pts_xyz) > 0:
        if vmin is None:
            vmin = float(np.min(vals))
        if vmax is None:
            vmax = float(np.max(vals))
        norm = np.clip((vals - vmin) / (vmax - vmin + 1e-12), 0.0, 1.0)
        cols_rgb = apply_colormap(norm[:, None], cmap=cmap)[:, 0, :]
        ppx, ppy, pdep = project(pts_xyz)
        # Painter's algorithm: far to near (larger depth is closer or farther? check: depth = -ry*cos + rz*sin; smaller depth is further away)
        order = np.argsort(pdep)
        for idx in order:
            r = int(2 + 4.5 * norm[idx])
            c = tuple(int(v) for v in cols_rgb[idx])
            px, py = float(ppx[idx]), float(ppy[idx])
            draw.ellipse([px - r, py - r, px + r, py + r], fill=c)

    # Annotations in 3D space
    if annotations:
        f_ann = get_font(16, bold=True)
        for ann in annotations:
            apx, apy, _ = project(np.array([ann["xyz"]]))
            ax, ay = float(apx[0]), float(apy[0])
            col = ann.get("color", (200, 20, 20))
            draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], outline=col, width=3)
            tx, ty = ax + ann.get("dx", 12), ay + ann.get("dy", -18)
            w, h = _text_size(draw, ann["text"], f_ann)
            attach_x = tx + w + 5 if tx < ax else tx
            draw.line([(ax, ay), (attach_x, ty + 0.5*h)], fill=col, width=2)
            draw.text((tx + 2, ty), ann["text"], font=f_ann, fill=col)

    # Colorbar
    cbx0, cbx1 = px1 + 16, px1 + 36
    cb_h = py1 - py0 - 40
    cby0, cby1 = py0 + 20, py1 - 20
    cb_grad = np.linspace(1.0, 0.0, cb_h)[:, None]
    cb_rgb = apply_colormap(np.repeat(cb_grad, cbx1 - cbx0, axis=1), cmap=cmap)
    img.paste(Image.fromarray(cb_rgb), (cbx0, cby0))
    draw.rectangle([cbx0, cby0, cbx1, cby1], outline=(50, 50, 50), width=1)
    vmin_c = vmin if vmin is not None else 0.0
    vmax_c = vmax if vmax is not None else 1.0
    for cv in nice_ticks(vmin_c, vmax_c, 6):
        gy = cby1 - (cv - vmin_c) / (vmax_c - vmin_c + 1e-12) * cb_h
        draw.line([(cbx1, gy), (cbx1 + 5, gy)], fill=(40, 40, 40), width=1)
        draw.text((cbx1 + 8, gy - 8), fmt_num(cv), font=get_font(14), fill=(30, 30, 30))
    if cbar_label:
        draw_rotated_text(img, (x1 - 16, (cby0 + cby1) / 2), cbar_label, get_font(16), (30, 30, 30), angle=90)

    if title:
        draw_centered_text(draw, ((px0 + px1) / 2, y0 + 26), title, get_font(22, bold=True), (15, 25, 45))
