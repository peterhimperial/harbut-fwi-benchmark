#!/usr/bin/env python3
"""Reconstruct the full-aperture Echo acquisition and report paper metrics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt

from acoustic_fwi import FWIConfig, Grid2D
from harbut_fwi_benchmark import fwi_support, production_fwi
from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.measurements import load_measurements
from harbut_fwi_benchmark.production_fwi_three_blob import calibration
from harbut_fwi_benchmark.production_harbut_three_blob import run_full_acquisition

ROOT = Path("data/processed/echo")
TRUTH = Path("data/pogo/echo/full/a0_50k_echo_full_truth.mat")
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
        q, valid = calibration()
        production_fwi._run_case(
            WIDTH_MM, measurement.exact_at(production_fwi.FREQUENCIES),
            measurement.array_xy_m, q, valid, grid.x, grid.y,
            radius <= inversion_radius, radius <= 0.75 * DEFAULT_CASE.array_radius,
            defect_depth=DEPTH_M, truth_evaluator=evaluate, output_root=f_root,
        )

    with np.load(h_file) as h, np.load(f_file) as f:
        harbut = RegularGridInterpolator((h["gx"], h["gy"]), h["thickness_stages"][-1])
        fwi = RegularGridInterpolator((f["gx"], f["gy"]), f["thickness"][-1])
        metrics_and_figures(
            data, truth, harbut, fwi, (0.0, h["rmse_history"][-1]*1000, f["rmse_mm"][-1]),
        )
        print(f"HARBUT diffraction (s): {np.sum(h['harbut_wall_time_history_s']):.2f}")
        print(f"HARBUT starting model (s): {float(h['tft_wall_time_s']):.2f}")
        print(f"FWI inversion (min): {np.sum(f['stage_wall_time_s']) / 60:.2f}")
        print(f"FWI accepted iterations (35/60 kHz): {len(f['alpha_35k'])}/{len(f['alpha_60k'])}")
        print(f"FWI factorisations: {np.sum(f['model_factorizations'])}")


def metrics_and_figures(data, truth, harbut, fwi, rmse_mm):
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

    visible = np.flatnonzero(np.abs(axis) <= 0.14)
    patch = np.ix_(visible, visible)
    plot_axis = axis[visible] * 1000
    errors = [field - fields[0] for field in fields[1:]]
    max_error = max(np.max(np.abs(error[patch])) for error in errors) * 1000
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    for ax, title, field in zip(axes.flat, (*names, "HARBUT error", "FWI error"), (*fields, *errors)):
        error_map = "error" in title
        limits = (-max_error, max_error) if error_map else (5, 10)
        image = ax.imshow(
            field[patch].T * 1000, origin="lower",
            extent=(plot_axis[0] - 0.5, plot_axis[-1] + 0.5,
                    plot_axis[0] - 0.5, plot_axis[-1] + 0.5),
            interpolation="nearest", cmap="RdBu_r" if error_map else "viridis",
            vmin=limits[0], vmax=limits[1],
        )
        ax.set(xlim=(-140, 140), ylim=(-140, 140), aspect="equal", title=title,
               xlabel="x (mm)", ylabel="y (mm)")
        fig.colorbar(image, ax=ax, label="mm")
    axes.flat[-1].axis("off")
    fig.savefig(ROOT / "echo_maps.pdf", dpi=300)
    plt.close(fig)

    positions = np.column_stack((x[footprint], y[footprint]))
    _, vectors = np.linalg.eigh(np.cov(positions.T))
    offsets = np.linspace(-0.14, 0.14, 561)
    line = deepest + offsets[:, None] * vectors[:, -1]
    fig, ax = plt.subplots(layout="constrained")
    for name, model in zip(names, models):
        ax.plot(offsets*1000, model(line)*1000, label=name)
    ax.set(xlabel="Distance from true deepest point (mm)", ylabel="Remaining thickness (mm)")
    ax.legend()
    fig.savefig(ROOT / "echo_profile.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
