#!/usr/bin/env python3
"""Generate the frozen HARBUT/FWI benchmark results manifest."""

from pathlib import Path
import csv
import re

from harbut_fwi_benchmark.paper_results import (
    load_depth_results,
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


def main():
    provenance = PROVENANCE.read_text()
    benchmark_commit = _commit(provenance, "benchmark")
    fwi_commit = _commit(provenance, "acoustic-fwi")
    harbut_commit = _commit(provenance, "harbut")
    eikonal_commit = _commit(provenance, "eikonal-solver")

    width = load_width_results(PAPER_RESULTS / "width_sweep.npz")
    depth = load_depth_results(PAPER_RESULTS / "depth_sweep.npz")

    def row_from(data, i, case, width_mm, depth_mm, wavelength_ratio):
        h_time = float(data["harbut_time_s"][i])
        ray_tomography_time = float(data["ray_tomography_time_s"][i])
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
            "h_time_s": h_time, "ray_tomography_time_s": ray_tomography_time, "f_time_s": f_time,
            "f_over_h": f_time / h_time,
            "f_over_h_plus_ray_tomography": f_time / (h_time + ray_tomography_time),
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
        "ray_tomography_time_s",
        "f_time_s",
        "f_over_h",
        "f_over_h_plus_ray_tomography",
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
    lines.append("Historical baseline for the earlier scalar-calibrated HARBUT runs.")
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
    lines.append("- Timing machine: workstation A")
    lines.append("- Full hardware record: `timing_workstation_a_system.txt`")
    lines.append("")
    lines.append(
        "Primary HARBUT timing is the eight-stage iterative reconstruction only. "
        "Ray tomography initialisation is reported separately. FWI time is the complete "
        "35→60 kHz inversion time stored by the production runs."
    )
    lines.append("")
    lines.append("## Width sweep — D = 4 mm")
    lines.append("")
    lines.append(
        "| W (mm) | W/λ60 | H centre (mm) | FWI centre (mm) | "
        "H recovery (%) | FWI recovery (%) | H RMSE (mm) | FWI RMSE (mm) | "
        "H time (s) | Ray tomography (s) | FWI (min) | FWI/H | FWI/(ray tomography+H) | FWI iters 35/60 |"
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
            f"{r['h_time_s']:.2f} | {r['ray_tomography_time_s']:.2f} | "
            f"{r['f_time_s']/60:.1f} | {r['f_over_h']:.0f}× | "
            f"{r['f_over_h_plus_ray_tomography']:.0f}× | {r['f_iters']} |"
        )

    lines.append("")
    lines.append("## Depth sweep — W = 80 mm")
    lines.append("")
    lines.append(
        "| D (mm) | H centre (mm) | FWI centre (mm) | "
        "H recovery (%) | FWI recovery (%) | H RMSE (mm) | FWI RMSE (mm) | "
        "H time (s) | Ray tomography (s) | FWI (min) | FWI/H | FWI/(ray tomography+H) | FWI iters 35/60 |"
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
            f"{r['h_time_s']:.2f} | {r['ray_tomography_time_s']:.2f} | "
            f"{r['f_time_s']/60:.1f} | {r['f_over_h']:.0f}× | "
            f"{r['f_over_h_plus_ray_tomography']:.0f}× | {r['f_iters']} |"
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
        "- Timing ratios use same-machine production runs on workstation A."
    )

    OUT_MD.write_text("\n".join(lines) + "\n")

    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
