#!/usr/bin/env python3
"""Retest HARBUT with common per-path calibration on one timing machine."""

import argparse
import csv
import os
import platform
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat

from harbut_fwi_benchmark import production_harbut as harbut
from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.measurements import load_measurements
from harbut_fwi_benchmark.paper_results import load_depth_results, load_width_results
from harbut_fwi_benchmark.production_harbut_full import run_full_acquisition


DEFAULT_OUTPUT = Path("data/processed/harbut_retime_v19")
FROZEN = Path("data/paper_results")
MEASUREMENTS = Path("data/measurements")
ECHO_TRUTH = Path("data/measurements/echo_truth.mat")


def axisymmetric(root, **settings):
    summary = root / "summary.npz"
    harbut.run_axisymmetric_cases(
        output_root=root,
        plot_root=root,
        summary_file=summary,
        resolution_plot_file=root / "resolution.png",
        profile_plot_file=root / "profiles.png",
        arrival_plot_file=root / "arrivals.png",
        **settings,
    )
    with np.load(summary) as data:
        return dict(data)


def comparison_row(before, old_index, after, new_index, width, depth):
    return {
        "width_mm": width,
        "depth_mm": depth,
        "centre_thickness_before_mm": 1000 * before["harbut_centre_thickness_m"][old_index],
        "centre_thickness_after_mm": 1000 * after["reconstructed_centre_thickness_m"][new_index],
        "depth_recovery_before_pct": 100 * before["harbut_recovered_depth_fraction"][old_index],
        "depth_recovery_after_pct": 100 * after["recovered_depth_fraction"][new_index],
        "rmse_before_mm": 1000 * before["harbut_rmse_m"][old_index],
        "rmse_after_mm": 1000 * after["rmse_m"][new_index],
        "diffraction_s": after["harbut_wall_time_s"][new_index],
        "ray_tomography_s": after["ray_tomography_wall_time_s"][new_index],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-only", action="store_true",
                        help="Run the width and depth sweeps without re-timing Echo.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="New output directory for this run.")
    args = parser.parse_args()
    out = args.output

    before_width = load_width_results(FROZEN / "width_sweep.npz")
    before_depth = load_depth_results(FROZEN / "depth_sweep.npz")
    registers = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    print(f"Python: {platform.python_version()}; NumPy: {np.__version__}")
    print(f"CPU load at start: {os.getloadavg()}; thread limits: "
          + ", ".join(f"{key}={os.environ.get(key, 'unset')}" for key in registers))
    out.mkdir(parents=True, exist_ok=False)
    width = axisymmetric(out / "width")
    rows = [
        comparison_row(before_width, i, width, i, int(w), 4)
        for i, w in enumerate(width["widths_mm"])
    ]
    for depth in (2, 6):
        path = MEASUREMENTS / "depth" / f"w080_d{depth}.npz"
        after = axisymmetric(
            out / f"depth_{depth}", widths_mm=(80,), defect_depth=depth * 1e-3,
            measurement_path=lambda _width: path,
            minimum_thickness=3.5e-3, ray_tomography_thickness_bounds=(3.5e-3, 10.5e-3),
        )
        i = int(np.flatnonzero(before_depth["depths_mm"] == depth).item())
        rows.append(comparison_row(before_depth, i, after, 0, 80, depth))

    with (out / "sweep_before_after.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if args.sweeps_only:
        print(f"Saved sweep comparison in {out / 'sweep_before_after.csv'}")
        return

    data = loadmat(ECHO_TRUTH, squeeze_me=True)
    truth = RegularGridInterpolator(
        (data["x"], data["y"]), data["thickness_m"],
        bounds_error=False, fill_value=DEFAULT_CASE.thickness,
    )

    def evaluate(x, y, _case, *, variant):
        return truth((x, y))

    result, arrival_s = run_full_acquisition(
        load_measurements(MEASUREMENTS / "echo.npz"), evaluate,
        out / "echo", width_mm=200, depth_m=0.005,
    )
    with np.load(result["output_file"]) as echo:
        diffraction_s = echo["harbut_wall_time_history_s"].sum()
        ray_tomography_s = echo["ray_tomography_wall_time_s"].item()
        rmse_mm = 1000 * echo["rmse_history"][-1]
    with (out / "echo_timing.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("diffraction_s", "ray_tomography_s", "arrival_extraction_s", "rmse_mm"))
        writer.writerow((diffraction_s, ray_tomography_s, arrival_s, rmse_mm))
    print(f"Echo diffraction {diffraction_s:.3f} s; ray tomography {ray_tomography_s:.3f} s; "
          f"arrival extraction {arrival_s:.3f} s; RMSE {rmse_mm:.3f} mm")
    print(f"CPU load at end: {os.getloadavg()}")
    print(f"Saved comparison tables in {out}")


if __name__ == "__main__":
    main()
