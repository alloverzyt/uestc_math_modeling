from pathlib import Path
import csv, json
import numpy as np

NPZ_PATH = Path(__file__).resolve().parents[1] / "results_A" / "q3_metal_vol.npz"
OUT_CSV = Path(__file__).resolve().parents[1] / "results_A" / "q3_metal_threshold_sensitivity.csv"
OUT_JSON = Path(__file__).resolve().parents[1] / "results_A" / "q3_metal_threshold_sensitivity.json"

# Windows isolate the two foreground targets identified in the main reconstruction.
TARGETS = {
    "metal pillar": ((0, 60), (120, 175), (20, 80)),
    "metal shovel": ((70, 120), (45, 110), (20, 80)),
}
THRESHOLDS = (0.25, 0.35, 0.40, 0.45, 0.55, 0.65)


def summarize(vol, x, y, z, bounds, threshold):
    xm = (x >= bounds[0][0]) & (x <= bounds[0][1])
    ym = (y >= bounds[1][0]) & (y <= bounds[1][1])
    zm = (z >= bounds[2][0]) & (z <= bounds[2][1])
    sub = vol[np.ix_(zm, ym, xm)]
    xs, ys, zs = x[xm], y[ym], z[zm]
    peak = float(sub.max())
    mask = sub >= threshold * peak
    iz, iy, ix = np.where(mask)
    if len(ix) == 0:
        return {"n_voxels": 0, "peak": peak}
    vals = sub[iz, iy, ix]
    weights = vals ** 2
    sw = float(weights.sum())
    centroid = [float((weights * xs[ix]).sum() / sw),
                float((weights * ys[iy]).sum() / sw),
                float((weights * zs[iz]).sum() / sw)]
    return {
        "n_voxels": int(len(ix)),
        "peak": peak,
        "centroid_x_cm": centroid[0],
        "centroid_y_cm": centroid[1],
        "centroid_z_cm": centroid[2],
        "x_min_cm": float(xs[ix].min()), "x_max_cm": float(xs[ix].max()),
        "y_min_cm": float(ys[iy].min()), "y_max_cm": float(ys[iy].max()),
        "z_min_cm": float(zs[iz].min()), "z_max_cm": float(zs[iz].max()),
    }


def main():
    data = np.load(NPZ_PATH)
    vol = data["vol_raw"].astype(np.float64)
    x, y, z = data["x"], data["y"], data["z"]
    report = []
    for target, bounds in TARGETS.items():
        for threshold in THRESHOLDS:
            row = {"target": target, "threshold_fraction": threshold}
            row.update(summarize(vol, x, y, z, bounds, threshold))
            report.append(row)
    OUT_CSV.parent.mkdir(exist_ok=True)
    fields = list(report[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(report)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for target in TARGETS:
        print(target)
        for r in report:
            if r["target"] == target:
                print(f"  q={r['threshold_fraction']:.2f}: n={r['n_voxels']:4d}, "
                      f"centroid=({r.get('centroid_x_cm', float('nan')):.2f}, "
                      f"{r.get('centroid_y_cm', float('nan')):.2f}, "
                      f"{r.get('centroid_z_cm', float('nan')):.2f})")
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
