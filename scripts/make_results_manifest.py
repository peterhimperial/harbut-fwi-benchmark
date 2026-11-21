#!/usr/bin/env python3
"""Generate the frozen HARBUT/FWI benchmark results manifest."""

from pathlib import Path
import csv
import re

from harbut_fwi_benchmark.paper_results import (
    load_depth_results,
    load_three_blob_results,
    load_width_results,
)


ROOT = Path(__file__).resolve().parents[1]

PAPER_RESULTS = ROOT / "data/paper_results"

PROVENANCE = ROOT / "RESULTS_PROVENANCE.txt"

OUT_MD = ROOT / "RESULTS.md"
OUT_CSV = ROOT / "RESULTS.csv"


def _commit(text, name):
    m = re.search(rf"^{re.escape(name)}\s+([0-9a-f]{{40}})$", text, re.MULTILINE)
    return m.group(1) if m else "UNKNOWN"


def _fmt_iters(d):
    return f"{d.get(35, '?')}/{d.get(60, '?')}"


def main():
    provenance = PROVENANCE.read_text()
    benchmark_commit = _commit(provenance, "benchmark")
    fwi_commit = _commit(provenance, "acoustic-fwi")
    harbut_commit = _commit(provenance, "harbut")
    eikonal_commit = _commit(provenance, "eikonal-solver")

    width = load_width_results(PAPER_RESULTS / "width_sweep.npz")
    depth = load_depth_results(PAPER_RESULTS / "depth_sweep.npz")
    three = load_three_blob_results(PAPER_RESULTS / "three_blob.npz")

    def row_from(data, i, case, width_mm, depth_mm, wavelength_ratio):
        h_time = float(data["harbut_time_s"][i])
        tft_time = float(data["tft_time_s"][i])
        f_time = float(data["fwi_time_s"][i])
        iterations = data["fwi_iterations"][i]
        return {
            "case": case, "width_mm": float(width_mm), "depth_mm": float(depth_mm),
            "w_over_lambda": float(wavelength_ratio),
            "h_centre_mm": 1e3 * float(data["harbut_centre_thickness_m"][i]),
            "f_centre_mm": 1e3 * float(data["fwi_centre_thickness_m"][i]),
            "h_recovery_pct": 100 * float(data["harbut_recovered_depth_fraction"][i]),
            "f_recovery_pct": 100 * float(data["fwi_recovered_depth_fraction"][i]),
            "h_rmse_mm": 1e3 * float(data["harbut_rmse_m"][i]),
            "f_rmse_mm": 1e3 * float(data["fwi_rmse_m"][i]),
            "h_time_s": h_time, "tft_time_s": tft_time, "f_time_s": f_time,
            "f_over_h": f_time / h_time,
            "f_over_h_plus_tft": f_time / (h_time + tft_time),
            "f_iters": f"{int(iterations[0])}/{int(iterations[1])}",
            "factorizations": int(data["fwi_factorizations"][i]),
        }

    width_rows = [
        row_from(width, i, f"W{int(w)}", w, width["depth_mm"], width["widths_over_lambda"][i])
        for i, w in enumerate(width["widths_mm"])
    ]
    depth_rows = [
        row_from(depth, i, f"D{int(d)}", depth["width_mm"], d, depth["width_over_lambda"])
        for i, d in enumerate(depth["depths_mm"])
    ]

    three_rows = []
    for i in range(three["defect_depths_m"].size):
        three_rows.append({
            "blob": i + 1,
            "true_mm": 1e3 * three["true_centre_thickness_m"][i],
            "h_mm": 1e3 * three["harbut_centre_thickness_m"][i],
            "f_mm": 1e3 * three["fwi_centre_thickness_m"][i],
            "h_recovery_pct": 100 * three["harbut_recovered_depth_fraction"][i],
            "f_recovery_pct": 100 * three["fwi_recovered_depth_fraction"][i],
        })
    h_three_time = float(three["harbut_time_s"])
    f_three_time = float(three["fwi_time_s"])
    h_three_rmse = 1e3 * float(three["harbut_rmse_m"])
    f_three_rmse = 1e3 * float(three["fwi_rmse_m"])
    three_ratio = f_three_time / h_three_time
    three_factorizations = int(three["fwi_factorizations"])
    three_iters = {35: int(three["fwi_iterations"][0]), 60: int(three["fwi_iterations"][1])}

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
    lines.append("Historical baseline for the earlier scalar-calibrated HARBUT and three-blob runs.")
    lines.append("The current manuscript uses the [paper figure snapshot](data/paper_results/README.md).")
    lines.append("")
    lines.append(
        "Generated automatically from the frozen NPZ results, production logs "
        "and provenance record."
    )
    lines.append("")
    lines.append("## Production-run provenance")
    lines.append("")
    lines.append(
        "See `SOFTWARE_VERSIONS.md` for the corresponding public reproducibility versions."
    )
    lines.append("")
    lines.append(f"- Benchmark: `{benchmark_commit}`")
    lines.append(f"- acoustic-fwi: `{fwi_commit}`")
    lines.append(f"- harbut: `{harbut_commit}`")
    lines.append(f"- eikonal-solver: `{eikonal_commit}`")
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
