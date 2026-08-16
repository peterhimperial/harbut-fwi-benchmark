#!/usr/bin/env python3
"""Generate the frozen HARBUT/FWI benchmark results manifest."""

from pathlib import Path
import csv
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

H_RES = ROOT / "data/processed/resolution/harbut60/harbut60_width_sweep.npz"
F_RES = ROOT / "data/processed/resolution/fwi_lbfgs/fwi_width_sweep.npz"

H_DEPTH = {
    2: ROOT / "data/processed/depth/d2/harbut60/w080_d2_harbut60.npz",
    6: ROOT / "data/processed/depth/d6/harbut60/w080_d6_harbut60.npz",
}
F_DEPTH = {
    2: ROOT / "data/processed/depth/d2/fwi_lbfgs/w080_d2_fwi_lbfgs.npz",
    6: ROOT / "data/processed/depth/d6/fwi_lbfgs/w080_d6_fwi_lbfgs.npz",
}

H_THREE = (
    ROOT
    / "data/processed/three_blob/harbut60_homogeneous_start"
    / "three_blob_harbut60_homogeneous_start.npz"
)
F_THREE = (
    ROOT
    / "data/processed/three_blob/fwi_lbfgs"
    / "three_blob_fwi_lbfgs.npz"
)

F_WIDTH_CASE_ROOT = ROOT / "data/processed/resolution/fwi_lbfgs"

FWI_DEPTH_LOGS = {
    2: ROOT / "fwi_w080_d2_workstation_a.log",
    6: ROOT / "fwi_w080_d6_workstation_a.log",
}

PROVENANCE = ROOT / "RESULTS_PROVENANCE.txt"

OUT_MD = ROOT / "RESULTS.md"
OUT_CSV = ROOT / "RESULTS.csv"


def _commit(text, name):
    m = re.search(rf"^{re.escape(name)}\s+([0-9a-f]{{40}})$", text, re.MULTILINE)
    return m.group(1) if m else "UNKNOWN"


def _iterations_from_npz(path):
    """Return accepted iteration counts at 35 and 60 kHz."""
    with np.load(path, allow_pickle=False) as d:
        return {
            35: len(d["objective_35k"]),
            60: len(d["objective_60k"]),
        }


def _parse_iterations(path):
    """Return accepted iteration counts from a single-case production log."""
    out = {}
    complete_re = re.compile(
        r"^\s*(35|60)\s*kHz complete:\s*iterations=(\d+)"
    )
    for line in path.read_text().splitlines():
        m = complete_re.search(line)
        if m:
            out[int(m.group(1))] = int(m.group(2))
    if set(out) != {35, 60}:
        raise ValueError(f"Could not recover both iteration counts from {path}")
    return out


def _bilinear_xy(gx, gy, field, points):
    """Bilinear interpolation for x-first field[ix, iy]."""
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    field = np.asarray(field, dtype=float)
    points = np.asarray(points, dtype=float)

    values = []
    for x, y in points:
        ix = np.searchsorted(gx, x) - 1
        iy = np.searchsorted(gy, y) - 1

        ix = int(np.clip(ix, 0, len(gx) - 2))
        iy = int(np.clip(iy, 0, len(gy) - 2))

        x0, x1 = gx[ix], gx[ix + 1]
        y0, y1 = gy[iy], gy[iy + 1]

        tx = (x - x0) / (x1 - x0)
        ty = (y - y0) / (y1 - y0)

        f00 = field[ix, iy]
        f10 = field[ix + 1, iy]
        f01 = field[ix, iy + 1]
        f11 = field[ix + 1, iy + 1]

        value = (
            (1 - tx) * (1 - ty) * f00
            + tx * (1 - ty) * f10
            + (1 - tx) * ty * f01
            + tx * ty * f11
        )
        values.append(value)

    return np.asarray(values)


def _fmt_iters(d):
    return f"{d.get(35, '?')}/{d.get(60, '?')}"


def main():
    provenance = PROVENANCE.read_text()
    benchmark_commit = _commit(provenance, "benchmark")
    fwi_commit = _commit(provenance, "acoustic-fwi")
    harbut_commit = _commit(provenance, "harbut")

    width_rows = []
    with np.load(H_RES) as h, np.load(F_RES) as f:
        widths = h["widths_mm"]

        if not np.array_equal(widths, f["widths_mm"]):
            raise ValueError("HARBUT/FWI width arrays differ")

        for i, width in enumerate(widths):
            width_i = int(round(float(width)))
            iterations = _iterations_from_npz(
                F_WIDTH_CASE_ROOT / f"w{width_i:03d}_d4_fwi_lbfgs.npz"
            )

            h_time = float(h["harbut_wall_time_s"][i])
            tft_time = float(h["tft_wall_time_s"][i])
            f_time = float(f["wall_time_s"][i])

            width_rows.append(
                {
                    "case": f"W{width_i}",
                    "width_mm": float(width),
                    "depth_mm": 4.0,
                    "w_over_lambda": float(h["widths_over_lambda"][i]),
                    "h_centre_mm": 1e3 * float(
                        h["reconstructed_centre_thickness_m"][i]
                    ),
                    "f_centre_mm": 1e3 * float(
                        f["reconstructed_centre_thickness_m"][i]
                    ),
                    "h_recovery_pct": 100 * float(
                        h["recovered_depth_fraction"][i]
                    ),
                    "f_recovery_pct": 100 * float(
                        f["recovered_depth_fraction"][i]
                    ),
                    "h_rmse_mm": 1e3 * float(h["rmse_m"][i]),
                    "f_rmse_mm": 1e3 * float(f["rmse_m"][i]),
                    "h_time_s": h_time,
                    "tft_time_s": tft_time,
                    "f_time_s": f_time,
                    "f_over_h": f_time / h_time,
                    "f_over_h_plus_tft": f_time / (h_time + tft_time),
                    "f_iters": _fmt_iters(iterations),
                    "factorizations": int(f["model_factorizations"][i]),
                }
            )

    # D4 comes directly from the W80 width case.
    depth_rows = [
        dict(row)
        for row in width_rows
        if row["case"] == "W80"
    ]
    depth_rows[0]["case"] = "D4"

    for depth in (2, 6):
        iterations = _parse_iterations(FWI_DEPTH_LOGS[depth])

        with np.load(H_DEPTH[depth]) as h, np.load(F_DEPTH[depth]) as f:
            h_time = float(h["harbut_wall_time_s"][0])
            tft_time = float(h["tft_wall_time_s"][0])
            f_time = float(f["wall_time_s"][0])

            depth_rows.append(
                {
                    "case": f"D{depth}",
                    "width_mm": 80.0,
                    "depth_mm": float(depth),
                    "w_over_lambda": float(h["widths_over_lambda"][0]),
                    "h_centre_mm": 1e3 * float(
                        h["reconstructed_centre_thickness_m"][0]
                    ),
                    "f_centre_mm": 1e3 * float(
                        f["reconstructed_centre_thickness_m"][0]
                    ),
                    "h_recovery_pct": 100 * float(
                        h["recovered_depth_fraction"][0]
                    ),
                    "f_recovery_pct": 100 * float(
                        f["recovered_depth_fraction"][0]
                    ),
                    "h_rmse_mm": 1e3 * float(h["rmse_m"][0]),
                    "f_rmse_mm": 1e3 * float(f["rmse_m"][0]),
                    "h_time_s": h_time,
                    "tft_time_s": tft_time,
                    "f_time_s": f_time,
                    "f_over_h": f_time / h_time,
                    "f_over_h_plus_tft": f_time / (h_time + tft_time),
                    "f_iters": _fmt_iters(iterations),
                    "factorizations": int(f["model_factorizations"][0]),
                }
            )

    depth_rows.sort(key=lambda row: row["depth_mm"])

    three_iters = _iterations_from_npz(F_THREE)

    with np.load(H_THREE) as h, np.load(F_THREE) as f:
        h_centres = np.asarray(h["blob_centres_m"])
        f_centres = np.asarray(f["blob_centres_m"])

        if not np.allclose(h_centres, f_centres, rtol=0, atol=1e-12):
            raise ValueError("HARBUT/FWI blob centres differ")

        depths = np.asarray(h["blob_depths_m"], dtype=float)
        if not np.allclose(depths, f["blob_depths_m"], rtol=0, atol=1e-12):
            raise ValueError("HARBUT/FWI blob depths differ")

        # Evaluate both reconstructions at the exact prescribed blob centres.
        h_rec = _bilinear_xy(
            h["gx"], h["gy"], h["final_thickness"], h_centres
        )
        f_rec = _bilinear_xy(
            f["gx"], f["gy"], f["final_thickness"], f_centres
        )

        nominal_thickness = 0.010
        true_centre = nominal_thickness - depths

        h_recovery = (
            nominal_thickness - h_rec
        ) / depths
        f_recovery = (
            nominal_thickness - f_rec
        ) / depths

        h_three_time = float(np.sum(h["wall_time_history_s"]))
        f_three_time = float(np.sum(f["stage_wall_time_s"]))

        three_rows = []
        for i in range(3):
            three_rows.append(
                {
                    "blob": i + 1,
                    "true_mm": 1e3 * true_centre[i],
                    "h_mm": 1e3 * h_rec[i],
                    "f_mm": 1e3 * f_rec[i],
                    "h_recovery_pct": 100 * h_recovery[i],
                    "f_recovery_pct": 100 * f_recovery[i],
                }
            )

        h_three_rmse = 1e3 * float(h["rmse_history"][-1])
        f_three_rmse = float(f["rmse_mm"][-1])
        three_ratio = f_three_time / h_three_time
        three_factorizations = int(np.sum(f["model_factorizations"]))

    # Machine-readable combined table.
    fieldnames = [
        "case",
        "width_mm",
        "depth_mm",
        "w_over_lambda",
        "h_centre_mm",
        "f_centre_mm",
        "h_recovery_pct",
        "f_recovery_pct",
        "h_rmse_mm",
        "f_rmse_mm",
        "h_time_s",
        "tft_time_s",
        "f_time_s",
        "f_over_h",
        "f_over_h_plus_tft",
        "f_iters",
        "factorizations",
    ]

    with OUT_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(width_rows + depth_rows)

    lines = []
    lines.append("# Frozen HARBUT–FWI benchmark results")
    lines.append("")
    lines.append(
        "Generated automatically from the frozen NPZ results, production logs "
        "and provenance record."
    )
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append(f"- Benchmark: `{benchmark_commit}`")
    lines.append(f"- acoustic-fwi: `{fwi_commit}`")
    lines.append(f"- harbut: `{harbut_commit}`")
    lines.append("- Timing machine: `workstation A`")
    lines.append("- Full hardware record: `timing_workstation_a_system.txt`")
    lines.append("")
    lines.append(
        "Primary HARBUT timing is the eight-stage iterative reconstruction only. "
        "TFT initialisation is reported separately. FWI time is the complete "
        "35→60 kHz inversion time stored by the production runs."
    )
    lines.append("")
    lines.append("## Width sweep — D = 4 mm")
    lines.append("")
    lines.append(
        "| W (mm) | W/λ60 | H centre (mm) | FWI centre (mm) | "
        "H recovery (%) | FWI recovery (%) | H RMSE (mm) | FWI RMSE (mm) | "
        "H time (s) | TFT (s) | FWI (min) | FWI/H | FWI/(TFT+H) | FWI iters 35/60 |"
    )
    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    )

    for r in width_rows:
        lines.append(
            f"| {r['width_mm']:.0f} | {r['w_over_lambda']:.3f} | "
            f"{r['h_centre_mm']:.3f} | {r['f_centre_mm']:.3f} | "
            f"{r['h_recovery_pct']:.1f} | {r['f_recovery_pct']:.1f} | "
            f"{r['h_rmse_mm']:.3f} | {r['f_rmse_mm']:.3f} | "
            f"{r['h_time_s']:.2f} | {r['tft_time_s']:.2f} | "
            f"{r['f_time_s']/60:.1f} | {r['f_over_h']:.0f}× | "
            f"{r['f_over_h_plus_tft']:.0f}× | {r['f_iters']} |"
        )

    lines.append("")
    lines.append("## Depth sweep — W = 80 mm")
    lines.append("")
    lines.append(
        "| D (mm) | H centre (mm) | FWI centre (mm) | "
        "H recovery (%) | FWI recovery (%) | H RMSE (mm) | FWI RMSE (mm) | "
        "H time (s) | TFT (s) | FWI (min) | FWI/H | FWI/(TFT+H) | FWI iters 35/60 |"
    )
    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    )

    for r in depth_rows:
        lines.append(
            f"| {r['depth_mm']:.0f} | "
            f"{r['h_centre_mm']:.3f} | {r['f_centre_mm']:.3f} | "
            f"{r['h_recovery_pct']:.1f} | {r['f_recovery_pct']:.1f} | "
            f"{r['h_rmse_mm']:.3f} | {r['f_rmse_mm']:.3f} | "
            f"{r['h_time_s']:.2f} | {r['tft_time_s']:.2f} | "
            f"{r['f_time_s']/60:.1f} | {r['f_over_h']:.0f}× | "
            f"{r['f_over_h_plus_tft']:.0f}× | {r['f_iters']} |"
        )

    lines.append("")
    lines.append("## Three-blob case")
    lines.append("")
    lines.append(
        "Centre values below use bilinear interpolation of both reconstructed "
        "fields at the exact prescribed blob centres; analytical centre truths "
        "are therefore 6, 7 and 5 mm."
    )
    lines.append("")
    lines.append(
        "| Blob | True (mm) | HARBUT (mm) | FWI (mm) | "
        "H recovery (%) | FWI recovery (%) |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|")

    for r in three_rows:
        lines.append(
            f"| {r['blob']} | {r['true_mm']:.3f} | "
            f"{r['h_mm']:.3f} | {r['f_mm']:.3f} | "
            f"{r['h_recovery_pct']:.1f} | {r['f_recovery_pct']:.1f} |"
        )

    lines.append("")
    lines.append(
        f"- HARBUT final RMSE: **{h_three_rmse:.3f} mm**"
    )
    lines.append(
        f"- FWI final RMSE: **{f_three_rmse:.3f} mm**"
    )
    lines.append(
        f"- HARBUT reconstruction time: **{h_three_time:.2f} s**"
    )
    lines.append(
        f"- FWI inversion time: **{f_three_time/60:.1f} min**"
    )
    lines.append(
        f"- FWI/HARBUT inversion-time ratio: **{three_ratio:.0f}×**"
    )
    lines.append(
        f"- FWI iterations 35/60 kHz: **{_fmt_iters(three_iters)}**"
    )
    lines.append(
        f"- FWI model factorisations: **{three_factorizations}**"
    )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- The Pogo transient is a 5-cycle Hann toneburst centred at 50 kHz. "
        "The headline HARBUT reconstruction uses its 60 kHz component."
    )
    lines.append(
        "- Acoustic FWI uses 35→60 kHz continuation; 60 kHz sets the final "
        "spatial bandwidth in the controlled comparison."
    )
    lines.append(
        "- Three-blob FWI stage 1 met the prescribed relative-change threshold "
        "on its final permitted iteration. The saved `stage_converged=False` "
        "is a known reporting edge case, not a failed reconstruction."
    )
    lines.append(
        "- Timing ratios use same-machine production runs on `workstation A`."
    )

    OUT_MD.write_text("\n".join(lines) + "\n")

    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
