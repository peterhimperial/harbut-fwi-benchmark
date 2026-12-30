#!/usr/bin/env python3
"""Reconstruct the full-aperture Echo acquisition and report paper metrics."""

from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt

from acoustic_fwi import FWIConfig, Grid2D
from harbut_fwi_benchmark import fwi_support, production_fwi
from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.measurements import load_measurements
from harbut_fwi_benchmark.production_harbut_full import run_full_acquisition

ROOT = Path("data/processed/echo")
TRUTH = Path("data/measurements/echo_truth.mat")
MEASUREMENT = Path("data/measurements/echo.npz")
WIDTH_MM = 200
DEPTH_M = 0.005
STEM = f"w{WIDTH_MM:03d}_d{DEPTH_M * 1000:g}"


def main():
    measurement = load_measurements(MEASUREMENT)
    homogeneous = load_measurements("data/measurements/homogeneous.npz")
    np.testing.assert_array_equal(measurement.array_xy_m, homogeneous.array_xy_m)

    data = loadmat(TRUTH, squeeze_me=True)
    truth = RegularGridInterpolator(
        (data["x"], data["y"]), data["thickness_m"],
        bounds_error=False, fill_value=DEFAULT_CASE.thickness,
    )

    def evaluate(x, y, _case, *, variant):
        return truth((x, y))

    h_root = ROOT / "harbut60"
    h_file = h_root / f"{STEM}_harbut60.npz"
    if not h_file.is_file():
        run_full_acquisition(
            measurement, evaluate, h_root, width_mm=WIDTH_MM, depth_m=DEPTH_M,
        )

    f_root = ROOT / "fwi_lbfgs"
    f_file = f_root / f"w{WIDTH_MM:03d}_d4_fwi_lbfgs.npz"
    if not f_file.is_file():
        f_root.mkdir(parents=True, exist_ok=True)
        grid = Grid2D.from_config(FWIConfig(
            nx=fwi_support.GRID_POINTS, ny=fwi_support.GRID_POINTS,
            spacing=fwi_support.GRID_SPACING, pml_cells=fwi_support.PML_CELLS,
        ))
        radius = np.hypot(grid.x[:, None], grid.y[None, :])
        inversion_radius = DEFAULT_CASE.array_radius - (
            fwi_support.INVERSION_EDGE_MARGIN_CELLS * fwi_support.GRID_SPACING
        )
        q, valid = production_fwi.load_calibration()
        production_fwi._run_case(
            WIDTH_MM, measurement.exact_at(production_fwi.FREQUENCIES),
            measurement.array_xy_m, q, valid, grid.x, grid.y,
            radius <= inversion_radius, radius <= 0.75 * DEFAULT_CASE.array_radius,
            defect_depth=DEPTH_M, truth_evaluator=evaluate, output_root=f_root,
        )

    with np.load(h_file) as h, np.load(f_file) as f:
        harbut = RegularGridInterpolator((h["gx"], h["gy"]), h["thickness_stages"][-1])
        fwi = RegularGridInterpolator((f["gx"], f["gy"]), f["thickness"][-1])
        report_metrics(
            data, truth, harbut, fwi, (0.0, h["rmse_history"][-1]*1000, f["rmse_mm"][-1]),
        )
        print(f"HARBUT diffraction (s): {np.sum(h['harbut_wall_time_history_s']):.2f}")
        # Runs saved before v1.0.1 use the earlier key name.
        start_key = "ray_tomography_wall_time_s" if "ray_tomography_wall_time_s" in h else "tft_wall_time_s"
        print(f"HARBUT starting model (s): {float(h[start_key]):.2f}")
        print(f"FWI inversion (min): {np.sum(f['stage_wall_time_s']) / 60:.2f}")
        print(f"FWI accepted iterations (35/60 kHz): {len(f['alpha_35k'])}/{len(f['alpha_60k'])}")
        print(f"FWI factorisations: {np.sum(f['model_factorizations'])}")


def report_metrics(data, truth, harbut, fwi, rmse_mm):
    nominal = DEFAULT_CASE.thickness
    deepest_index = np.unravel_index(np.argmin(data["thickness_m"]), data["thickness_m"].shape)
    deepest = np.array([data["x"][deepest_index[0]], data["y"][deepest_index[1]]])
    axis = np.arange(-300, 301) * 1e-3
    x, y = np.meshgrid(axis, axis, indexing="ij")
    models = (truth, harbut, fwi)
    names = ("True", "HARBUT", "FWI")
    fields = [model((x, y)) for model in models]
    footprint = fields[0] < nominal - 0.00025
    dilated = distance_transform_edt(~footprint, sampling=0.001) <= 0.010
    print("Method, loss at true deepest point (mm), max footprint loss (mm), "
          "areas above 1/2/3 mm (mm²), whole-field RMSE (mm)")
    for name, model, field, rmse in zip(names, models, fields, rmse_mm):
        loss = (nominal - field) * 1000
        areas = [np.count_nonzero(dilated & (loss > depth)) for depth in (1, 2, 3)]
        print(f"{name}, {(nominal - model(deepest).item())*1000:.3f}, "
              f"{np.max(loss[dilated]):.3f}, {areas}, {rmse:.3f}")


if __name__ == "__main__":
    main()
