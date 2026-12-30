#!/usr/bin/env python3
"""Calibrate the 50 kHz FE data and run the first HARBUT stage.

This is the non-iterated HARBUT update using the converged ray-tomography-derived A0 phase-
velocity map as the distorted background.  Iterative HARBUT will be layered on
this only after calibration and the first residual reconstruction have been
inspected.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import harbut
from harbut import guided_wave as gw

from harbut_fwi_benchmark.case import DEFAULT_CASE, remaining_thickness_xy, tomography_grid
from harbut_fwi_benchmark.diagnostics import axisymmetric_half_profile
from harbut_fwi_benchmark.harbut_data import (
    calibrate_fe_to_incident,
    complex_relative_rms,
    homogeneous_incident_field,
    near_pair_taper,
    pair_distances,
)

RUN_MODE = "axisymmetric"
DATA_ROOT = Path("data/processed")
PROCESSED_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
RAY_TOMOGRAPHY_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_ray_tomography.npz"
OUTPUT_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_harbut_stage1.npz"
PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_harbut_stage1.png"
CALIBRATION_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_harbut_calibration.png"

# The maintained HARBUT example uses a grid extending 20% beyond the array and
# k-space taper [1.7, 1.95].  Four millimetres is sufficient for this first
# full-256x256 development reconstruction; the production grid can later be
# tightened without changing the acquisition.
GRID_SPACING = 4e-3
GRID_EXTENT = 1.2 * DEFAULT_CASE.array_radius
K_LIMITS = (1.7, 1.95)

# Suppress the singular/near-source part of the full matrix with the historical
# cosine distance window: zero below 5% of array radius and unity above 10%.
NEAR_INNER_DISTANCE = 0.05 * DEFAULT_CASE.array_radius
NEAR_OUTER_DISTANCE = 0.10 * DEFAULT_CASE.array_radius

# A0 phase-velocity to thickness branch used for diagnostics/results.
THICKNESS_BOUNDS = (5.5e-3, 10.5e-3)

# Historical HARBUT output taper around the transducer region, scaled from the
# maintained cylinder example (0.75R -> 0.85R).
INTERIOR_TAPER_START = 0.75 * DEFAULT_CASE.array_radius
INTERIOR_TAPER_END = 0.85 * DEFAULT_CASE.array_radius


def _material_kwargs() -> dict[str, float]:
    return {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }


def _interior_taper(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    window = np.ones(radius.shape, dtype=float)
    window[radius >= INTERIOR_TAPER_END] = 0.0
    transition = (radius > INTERIOR_TAPER_START) & (radius < INTERIOR_TAPER_END)
    window[transition] = 0.5 * (
        1.0
        + np.cos(
            np.pi
            * (radius[transition] - INTERIOR_TAPER_START)
            / (INTERIOR_TAPER_END - INTERIOR_TAPER_START)
        )
    )
    return window


def _phase_velocity_to_thickness(phase_velocity: np.ndarray, frequency: float, material: dict) -> np.ndarray:
    """Use the maintained inverse when available; retain compatibility with older installs."""
    if hasattr(gw, "thickness_from_phase_velocity"):
        return np.asarray(
            gw.thickness_from_phase_velocity(
                phase_velocity,
                frequency,
                "A0",
                THICKNESS_BOUNDS,
                **material,
            ),
            dtype=float,
        )

    thickness_curve = np.linspace(THICKNESS_BOUNDS[0], THICKNESS_BOUNDS[1], 501)
    phase_curve, _ = gw.velocities(frequency, thickness_curve, "A0", **material)
    phase_curve = np.asarray(phase_curve, dtype=float)
    if phase_curve[0] > phase_curve[-1]:
        phase_curve = phase_curve[::-1]
        thickness_curve = thickness_curve[::-1]
    flat = np.asarray(phase_velocity, dtype=float).reshape(-1)
    mapped = np.interp(flat, phase_curve, thickness_curve, left=np.nan, right=np.nan)
    mapped[~np.isfinite(flat)] = np.nan
    return mapped.reshape(np.asarray(phase_velocity).shape)


def _plot_field(ax, gx, gy, field, title, label, *, vmin=None, vmax=None):
    image = ax.imshow(
        np.asarray(field).T,
        origin="lower",
        extent=[gx[0]*1e3, gx[-1]*1e3, gy[0]*1e3, gy[-1]*1e3],
        aspect="equal",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, label=label)


def main() -> None:
    processed = np.load(PROCESSED_FILE, allow_pickle=False)
    ray_tomography = np.load(RAY_TOMOGRAPHY_FILE, allow_pickle=False)

    array_xy = np.asarray(processed["array_xy"], dtype=float)
    homogeneous_fe = np.asarray(processed["harbut_incident"], dtype=np.complex128)
    total_fe = np.asarray(processed["harbut_total"], dtype=np.complex128)
    frequency = float(np.asarray(processed["harbut_frequency_hz"]))

    cp0 = float(np.asarray(ray_tomography["nominal_phase_velocity"]))
    ray_tomography_phase_velocity = np.asarray(ray_tomography["phase_velocity"], dtype=float)
    ray_tomography_gx = np.asarray(ray_tomography["gx"], dtype=float)
    ray_tomography_gy = np.asarray(ray_tomography["gy"], dtype=float)

    # The bounded group->thickness mapping deliberately left genuinely
    # out-of-range ray tomography pixels as NaN.  For propagation, those pixels carry no
    # justified contrast, so revert them to the homogeneous A0 phase velocity.
    background_phase_velocity = np.where(
        np.isfinite(ray_tomography_phase_velocity), ray_tomography_phase_velocity, cp0
    )

    theoretical_incident = homogeneous_incident_field(
        array_xy, array_xy, frequency, cp0
    )
    distance = pair_distances(array_xy, array_xy)
    calibration_mask = (
        (distance >= NEAR_OUTER_DISTANCE)
        & np.isfinite(theoretical_incident)
        & np.isfinite(homogeneous_fe)
    )
    calibrated_homogeneous, calibrated_total, alpha = calibrate_fe_to_incident(
        homogeneous_fe,
        total_fe,
        theoretical_incident,
        calibration_mask,
    )
    calibration_error = complex_relative_rms(
        calibrated_homogeneous, theoretical_incident, calibration_mask
    )

    data_taper = near_pair_taper(
        array_xy,
        array_xy,
        inner_distance=NEAR_INNER_DISTANCE,
        outer_distance=NEAR_OUTER_DISTANCE,
    )
    harbut_data = calibrated_total * data_taper
    harbut_data[~np.isfinite(harbut_data)] = 0.0

    print(f"Nominal 50 kHz A0 phase velocity: {cp0:.3f} m/s")
    print(
        "FE -> HARBUT calibration: "
        f"|alpha|={abs(alpha):.6e}, phase={np.angle(alpha):.6f} rad"
    )
    print(
        "Homogeneous calibration complex relative RMS "
        f"(pairs >= {NEAR_OUTER_DISTANCE*1e3:.1f} mm): {calibration_error:.3e}"
    )
    print(
        "Near-pair taper: "
        f"0 below {NEAR_INNER_DISTANCE*1e3:.1f} mm, "
        f"1 above {NEAR_OUTER_DISTANCE*1e3:.1f} mm"
    )

    gx, gy = tomography_grid(
        DEFAULT_CASE, spacing=GRID_SPACING, extent=GRID_EXTENT
    )
    print(
        f"HARBUT grid: {gx.size} x {gy.size}, dx={GRID_SPACING*1e3:.1f} mm, "
        f"extent=+/-{GRID_EXTENT*1e3:.0f} mm"
    )
    print(f"HARBUT k-space taper: {K_LIMITS[0]:.2f} -> {K_LIMITS[1]:.2f} k0")
    print("Running first background-corrected HARBUT stage with all 256 x 256 data ...")

    start = perf_counter()
    phase_velocity_raw, object_function, beamformed = harbut.reconstruct(
        harbut_data,
        frequency,
        cp0,
        array_xy,
        array_xy,
        gx,
        gy,
        K_LIMITS,
        background_velocity=background_phase_velocity,
        background_gx=ray_tomography_gx,
        background_gy=ray_tomography_gy,
    )
    elapsed = perf_counter() - start
    phase_velocity_raw = np.asarray(phase_velocity_raw, dtype=float)

    output_taper = _interior_taper(gx, gy)
    phase_velocity = phase_velocity_raw * output_taper + cp0 * (1.0 - output_taper)
    thickness = _phase_velocity_to_thickness(phase_velocity, frequency, _material_kwargs())

    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    true_thickness = remaining_thickness_xy(xx, yy, DEFAULT_CASE, variant="defect")
    radius = np.hypot(xx, yy)
    useful = (radius <= INTERIOR_TAPER_START) & np.isfinite(thickness)

    centre = np.unravel_index(np.argmin(radius), radius.shape)
    print(f"HARBUT stage wall time: {elapsed:.2f} s")
    print(
        "Raw reconstructed phase-velocity range: "
        f"{np.nanmin(phase_velocity_raw):.3f} to {np.nanmax(phase_velocity_raw):.3f} m/s"
    )
    finite_thickness = thickness[np.isfinite(thickness)]
    if finite_thickness.size:
        print(
            "Mapped HARBUT thickness range: "
            f"{finite_thickness.min()*1e3:.3f} to {finite_thickness.max()*1e3:.3f} mm"
        )
    if np.any(useful):
        rmse = np.sqrt(np.mean((thickness[useful] - true_thickness[useful])**2))
        print(f"Thickness RMSE inside 0.75R: {rmse*1e3:.3f} mm")
    print(
        "Centre pixel: "
        f"cp={phase_velocity[centre]:.3f} m/s, "
        f"thickness={thickness[centre]*1e3:.3f} mm, "
        f"true={true_thickness[centre]*1e3:.3f} mm"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        gx=gx,
        gy=gy,
        phase_velocity_raw=phase_velocity_raw,
        phase_velocity=phase_velocity,
        thickness=thickness,
        true_thickness=true_thickness,
        object_function=np.asarray(object_function),
        beamformed=np.asarray(beamformed),
        calibrated_homogeneous=calibrated_homogeneous,
        calibrated_total=calibrated_total,
        theoretical_incident=theoretical_incident,
        calibration_mask=calibration_mask,
        calibration_alpha=np.asarray(alpha),
        calibration_relative_rms=np.asarray(calibration_error),
        data_taper=data_taper,
        output_taper=output_taper,
        nominal_phase_velocity=np.asarray(cp0),
        k_limits=np.asarray(K_LIMITS),
        wall_time_s=np.asarray(elapsed),
    )
    print(f"Saved {OUTPUT_FILE}")

    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    _plot_field(
        axes[0, 0], gx, gy, true_thickness*1e3,
        "True remaining thickness", "thickness (mm)", vmin=5.5, vmax=10.5,
    )
    _plot_field(
        axes[0, 1], ray_tomography_gx, ray_tomography_gy, np.asarray(ray_tomography["thickness"])*1e3,
        "30-iteration ray tomography background", "thickness (mm)", vmin=5.5, vmax=10.5,
    )
    _plot_field(
        axes[1, 0], gx, gy, thickness*1e3,
        "First HARBUT stage", "thickness (mm)", vmin=5.5, vmax=10.5,
    )
    _plot_field(
        axes[1, 1], gx, gy, phase_velocity - cp0,
        "HARBUT A0 phase-velocity perturbation", "cp - cp0 (m/s)",
    )
    fig.savefig(PLOT_FILE, dpi=180)
    plt.close(fig)
    print(f"Saved {PLOT_FILE}")

    separation, calibrated_profile = axisymmetric_half_profile(calibrated_homogeneous)
    _, theoretical_profile = axisymmetric_half_profile(theoretical_incident)
    valid_profile = np.isfinite(calibrated_profile) & np.isfinite(theoretical_profile)
    magnitude_residual = np.full(separation.shape, np.nan, dtype=float)
    phase_residual = np.full(separation.shape, np.nan, dtype=float)
    magnitude_residual[valid_profile] = 20.0 * np.log10(
        np.abs(calibrated_profile[valid_profile]) / np.abs(theoretical_profile[valid_profile])
    )
    phase_residual[valid_profile] = np.angle(
        calibrated_profile[valid_profile] * np.conj(theoretical_profile[valid_profile])
    )

    calibration_figure, calibration_axes = plt.subplots(
        2, 1, figsize=(8, 7), constrained_layout=True
    )
    calibration_axes[0].plot(separation, phase_residual)
    calibration_axes[0].axhline(0.0, linewidth=0.8)
    calibration_axes[0].set_ylabel("phase residual (rad)")
    calibration_axes[0].set_title("Calibrated homogeneous FE relative to HARBUT incident field")
    calibration_axes[1].plot(separation, magnitude_residual)
    calibration_axes[1].axhline(0.0, linewidth=0.8)
    calibration_axes[1].set_xlabel("source-receiver angular separation (degrees)")
    calibration_axes[1].set_ylabel("magnitude residual (dB)")
    calibration_figure.savefig(CALIBRATION_PLOT_FILE, dpi=180)
    plt.close(calibration_figure)
    print(f"Saved {CALIBRATION_PLOT_FILE}")


if __name__ == "__main__":
    main()
