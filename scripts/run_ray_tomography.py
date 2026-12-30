#!/usr/bin/env python3
"""Run the first bent-ray tomography reconstruction for the processed FE data.

This runs the reference bent-ray tomography background used before HARBUT.  It uses
the relative group-delay matrix extracted from the defect/homogeneous Pogo
spectra, reconstructs A0 group velocity, maps that explicitly to thickness,
then maps the thickness to the 50 kHz A0 phase velocity needed as a HARBUT
background.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import harbut
from harbut import guided_wave as gw

from harbut_fwi_benchmark.brt_background import (
    DEFAULT_TAPER_END_FRACTION,
    DEFAULT_TAPER_START_FRACTION,
    condition_brt_background,
)
from harbut_fwi_benchmark.case import (
    DEFAULT_CASE,
    remaining_thickness_xy,
    tomography_grid,
)

RUN_MODE = "axisymmetric"
DATA_ROOT = Path("data/processed")
INPUT_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
OUTPUT_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_ray_tomography.npz"
PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_ray_tomography.png"
PROFILE_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_ray_tomography_radial_profile.png"

# Coarse development grid.  tomography_grid() adds a 10% radial margin beyond
# the array so the eikonal sources/receivers are not placed on the travel-time
# grid boundary.  Once the workflow is established we can reduce the spacing to
# 2 mm without changing any data conventions.
GRID_SPACING = 4e-3

# Density-paper-era BRT settings from harbut.m.  The background is deliberately
# smooth: ten iterations with first- and second-derivative regularisation scaled
# by the RMS measured delay.
N_ITERATIONS = 10
GRADIENT_SCALE = 2.0
TV_WEIGHT = 0.0
FIRST_WEIGHT_RMS_SCALE = 1.8e-3
SECOND_WEIGHT_RMS_SCALE = 1.8e-4

# The true case spans 6--10 mm.  Give the inversion a little physical margin
# while staying on a single A0 group-velocity branch.
THICKNESS_BOUNDS = (5.5e-3, 10.5e-3)
DISPERSION_LOOKUP_POINTS = 501

# Historical density-paper BRT taper, scaled to the present array radius.
# The background is left untouched over the central two-thirds of the aperture
# and then returned smoothly to nominal thickness before the transducer ring.
BRT_TAPER_START_FRACTION = DEFAULT_TAPER_START_FRACTION
BRT_TAPER_END_FRACTION = DEFAULT_TAPER_END_FRACTION

# Historical default is the 25% first-envelope crossing.  Set to "cog" for
# the centre-of-gravity diagnostic without changing the processing stage.
ARRIVAL_METHOD = "threshold"


def _material_kwargs() -> dict[str, float]:
    return {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }


def _interpolate_dispersion_field(thickness, thickness_curve, velocity_curve):
    """Map a thickness field through a precomputed 1-D dispersion curve."""
    thickness = np.asarray(thickness, dtype=float)
    result = np.full(thickness.shape, np.nan, dtype=float)
    finite = np.isfinite(thickness)
    if np.any(finite):
        result[finite] = np.interp(
            thickness[finite], thickness_curve, velocity_curve,
            left=np.nan, right=np.nan,
        )
    return result


def _radial_mean(radius, field, *, dr):
    """Return annular means for an axisymmetric diagnostic profile."""
    radius = np.asarray(radius, dtype=float)
    field = np.asarray(field, dtype=float)
    if radius.shape != field.shape:
        raise ValueError("radius and field must have the same shape")
    if not np.isfinite(dr) or dr <= 0.0:
        raise ValueError("dr must be positive and finite")

    finite = np.isfinite(field)
    max_radius = float(np.max(radius[finite])) if np.any(finite) else 0.0
    edges = np.arange(0.0, max_radius + 2.0*dr, dr)
    centres = 0.5 * (edges[:-1] + edges[1:])
    profile = np.full(centres.shape, np.nan, dtype=float)
    for i in range(centres.size):
        mask = finite & (radius >= edges[i]) & (radius < edges[i + 1])
        if np.any(mask):
            profile[i] = np.mean(field[mask])
    return centres, profile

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
    data = np.load(INPUT_FILE, allow_pickle=False)
    if ARRIVAL_METHOD == "threshold":
        delay = np.asarray(data["brt_delay_s"], dtype=float)
    elif ARRIVAL_METHOD == "cog":
        delay = np.asarray(data["brt_cog_delay_s"], dtype=float)
    else:
        raise ValueError(f"unknown ARRIVAL_METHOD {ARRIVAL_METHOD!r}")
    print(f"BRT arrival estimator: {ARRIVAL_METHOD}")
    array_xy = np.asarray(data["array_xy"], dtype=float)

    expected_shape = (DEFAULT_CASE.n_transducers, DEFAULT_CASE.n_transducers)
    if delay.shape != expected_shape:
        raise ValueError(f"group-delay matrix has shape {delay.shape}, expected {expected_shape}")
    if array_xy.shape != (DEFAULT_CASE.n_transducers, 2):
        raise ValueError("array coordinates do not match benchmark transducer count")

    gx, gy = tomography_grid(DEFAULT_CASE, spacing=GRID_SPACING)
    margin_x = min(array_xy[:, 0].min() - gx[0], gx[-1] - array_xy[:, 0].max())
    margin_y = min(array_xy[:, 1].min() - gy[0], gy[-1] - array_xy[:, 1].max())
    boundary_margin = min(margin_x, margin_y)
    if boundary_margin < GRID_SPACING:
        raise RuntimeError(
            "Ray tomography grid must extend by at least one cell beyond all transducers; "
            f"current margin is {boundary_margin*1e3:.3f} mm"
        )
    material = _material_kwargs()
    frequency = DEFAULT_CASE.harbut_frequency

    cp0, cg0 = gw.velocities(frequency, DEFAULT_CASE.thickness, "A0", **material)
    cp0 = float(np.asarray(cp0))
    cg0 = float(np.asarray(cg0))
    print(f"Nominal A0 at {frequency/1e3:.0f} kHz: cp={cp0:.3f} m/s, cg={cg0:.3f} m/s")
    print(
        f"Ray tomography grid: {gx.size} x {gy.size}, dx={GRID_SPACING*1e3:.1f} mm, "
        f"transducer boundary margin={boundary_margin*1e3:.1f} mm"
    )
    finite_delay = delay[np.isfinite(delay)]
    delay_rms = float(np.sqrt(np.mean(finite_delay**2)))
    first_weight = FIRST_WEIGHT_RMS_SCALE * delay_rms
    second_weight = SECOND_WEIGHT_RMS_SCALE * delay_rms
    print(
        f"Running {N_ITERATIONS} ray tomography iterations; delay RMS={delay_rms*1e6:.3f} us; "
        f"first={first_weight:.3e}, second={second_weight:.3e}"
    )

    raw_group_velocity = harbut.tft_reconstruct(
        delay,
        cg0,
        array_xy,
        array_xy,
        gx,
        gy,
        n_iterations=N_ITERATIONS,
        gradient_scale=GRADIENT_SCALE,
        tv_weight=TV_WEIGHT,
        first_weight=first_weight,
        second_weight=second_weight,
    )
    raw_group_velocity = np.asarray(raw_group_velocity, dtype=float)

    # Build the fixed-frequency dispersion curve once.  gw.velocities() solves
    # the Rayleigh-Lamb root problem independently for every thickness value, so
    # calling it on a full 2-D image is unnecessarily expensive.
    print(f"Building {DISPERSION_LOOKUP_POINTS}-point A0 dispersion lookup ...")
    thickness_curve = np.linspace(
        THICKNESS_BOUNDS[0], THICKNESS_BOUNDS[1], DISPERSION_LOOKUP_POINTS
    )
    phase_curve, group_curve = gw.velocities(
        frequency, thickness_curve, "A0", **material
    )
    phase_curve = np.asarray(phase_curve, dtype=float)
    group_curve = np.asarray(group_curve, dtype=float)

    # Diagnose the unconstrained ray tomography result, then condition the background in
    # the same physical spirit as the historical HARBUT processing: clip to the
    # selected A0 branch, map to thickness, cap fictitious thickening at the
    # nominal plate thickness, and taper the perturbation back to nominal near
    # the array.
    admissible_min = float(np.min(group_curve))
    admissible_max = float(np.max(group_curve))
    finite_raw = np.isfinite(raw_group_velocity)
    if not np.any(finite_raw):
        raise RuntimeError("Ray tomography returned no finite group-velocity pixels")
    print(
        "Raw ray tomography group-velocity range: "
        f"{np.min(raw_group_velocity[finite_raw]):.3f} to "
        f"{np.max(raw_group_velocity[finite_raw]):.3f} m/s"
    )
    print(
        f"A0 group-velocity range for {THICKNESS_BOUNDS[0]*1e3:.1f}--"
        f"{THICKNESS_BOUNDS[1]*1e3:.1f} mm: "
        f"{admissible_min:.3f} to {admissible_max:.3f} m/s"
    )

    group_velocity, thickness, brt_taper, clipped = condition_brt_background(
        raw_group_velocity,
        gx,
        gy,
        thickness_curve=thickness_curve,
        group_velocity_curve=group_curve,
        nominal_thickness=DEFAULT_CASE.thickness,
        array_radius=DEFAULT_CASE.array_radius,
        taper_start_fraction=BRT_TAPER_START_FRACTION,
        taper_end_fraction=BRT_TAPER_END_FRACTION,
    )

    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    interior = radius <= (DEFAULT_CASE.array_radius - GRID_SPACING)
    clipped_interior = clipped & interior
    print(
        "Raw ray tomography pixels clipped to the A0 thickness branch: "
        f"{clipped.sum()}/{clipped.size} ({100*clipped.mean():.2f}%); "
        f"interior {clipped_interior.sum()}/{interior.sum()} "
        f"({100*clipped_interior.sum()/interior.sum():.2f}%)"
    )
    print(
        "BRT outer taper: "
        f"{BRT_TAPER_START_FRACTION*DEFAULT_CASE.array_radius*1e3:.1f}--"
        f"{BRT_TAPER_END_FRACTION*DEFAULT_CASE.array_radius*1e3:.1f} mm "
        f"({BRT_TAPER_START_FRACTION:.3f}--{BRT_TAPER_END_FRACTION:.3f} R)"
    )

    finite = np.isfinite(thickness)
    if np.any(finite):
        print(
            "Mapped thickness range: "
            f"{np.min(thickness[finite])*1e3:.3f} to "
            f"{np.max(thickness[finite])*1e3:.3f} mm"
        )
    else:
        print("Mapped thickness range: no finite pixels")
    print(f"Thickness mapping finite: {finite.sum()}/{finite.size} pixels")

    phase_velocity = _interpolate_dispersion_field(
        thickness, thickness_curve, phase_curve
    )

    true_thickness = remaining_thickness_xy(xx, yy, DEFAULT_CASE, variant="defect")
    true_phase_velocity = _interpolate_dispersion_field(
        true_thickness, thickness_curve, phase_curve
    )
    true_group_velocity = _interpolate_dispersion_field(
        true_thickness, thickness_curve, group_curve
    )

    finite_interior = finite & interior
    if np.any(finite_interior):
        rmse = np.sqrt(
            np.mean((thickness[finite_interior] - true_thickness[finite_interior])**2)
        )
        print(f"Thickness RMSE over finite interior pixels: {rmse*1e3:.3f} mm")

    centre_index = np.unravel_index(
        np.argmin(xx**2 + yy**2), thickness.shape
    )
    print(
        "Centre pixel: "
        f"cg={group_velocity[centre_index]:.3f} m/s, "
        f"thickness={thickness[centre_index]*1e3:.3f} mm, "
        f"true={true_thickness[centre_index]*1e3:.3f} mm"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        gx=gx,
        gy=gy,
        raw_group_velocity=raw_group_velocity,
        group_velocity=group_velocity,
        thickness=thickness,
        phase_velocity=phase_velocity,
        true_group_velocity=true_group_velocity,
        true_thickness=true_thickness,
        true_phase_velocity=true_phase_velocity,
        nominal_group_velocity=np.asarray(cg0),
        nominal_phase_velocity=np.asarray(cp0),
        thickness_bounds_m=np.asarray(THICKNESS_BOUNDS),
        brt_taper=brt_taper,
        brt_clipped_mask=clipped,
        brt_taper_start_fraction=np.asarray(BRT_TAPER_START_FRACTION),
        brt_taper_end_fraction=np.asarray(BRT_TAPER_END_FRACTION),
        arrival_method=np.asarray(ARRIVAL_METHOD),
        delay_rms_s=np.asarray(delay_rms),
        n_iterations=np.asarray(N_ITERATIONS),
        gradient_scale=np.asarray(GRADIENT_SCALE),
        first_weight=np.asarray(first_weight),
        second_weight=np.asarray(second_weight),
    )
    print(f"Saved {OUTPUT_FILE}")

    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    _plot_field(
        axes[0, 0], gx, gy, true_thickness*1e3,
        "True remaining thickness", "thickness (mm)", vmin=5.5, vmax=10.5,
    )
    _plot_field(
        axes[0, 1], gx, gy, thickness*1e3,
        "Ray-tomography-derived remaining thickness", "thickness (mm)", vmin=5.5, vmax=10.5,
    )
    _plot_field(
        axes[1, 0], gx, gy, group_velocity - cg0,
        "Ray tomography A0 group-velocity perturbation", "cg - cg0 (m/s)",
    )
    _plot_field(
        axes[1, 1], gx, gy, phase_velocity - cp0,
        "Mapped 50 kHz A0 phase-velocity perturbation", "cp - cp0 (m/s)",
    )
    fig.savefig(PLOT_FILE, dpi=180)
    plt.close(fig)
    print(f"Saved {PLOT_FILE}")

    radial_r, radial_thickness = _radial_mean(
        radius, thickness, dr=GRID_SPACING
    )
    _, radial_true_thickness = _radial_mean(
        radius, true_thickness, dr=GRID_SPACING
    )
    _, radial_group_velocity = _radial_mean(
        radius, group_velocity - cg0, dr=GRID_SPACING
    )

    profile_figure, profile_axes = plt.subplots(
        2, 1, figsize=(8, 7), constrained_layout=True
    )
    profile_axes[0].plot(radial_r*1e3, radial_true_thickness*1e3, label="true")
    profile_axes[0].plot(radial_r*1e3, radial_thickness*1e3, label="Ray tomography")
    profile_axes[0].set_xlim(0.0, DEFAULT_CASE.array_radius*1e3)
    profile_axes[0].set_xlabel("radius (mm)")
    profile_axes[0].set_ylabel("remaining thickness (mm)")
    profile_axes[0].set_title("Axisymmetric radial thickness profile")
    profile_axes[0].legend()

    profile_axes[1].plot(radial_r*1e3, radial_group_velocity)
    profile_axes[1].axhline(0.0, linewidth=0.8)
    profile_axes[1].set_xlim(0.0, DEFAULT_CASE.array_radius*1e3)
    profile_axes[1].set_xlabel("radius (mm)")
    profile_axes[1].set_ylabel("cg - cg0 (m/s)")
    profile_axes[1].set_title("Axisymmetric radial group-velocity perturbation")

    profile_figure.savefig(PROFILE_PLOT_FILE, dpi=180)
    plt.close(profile_figure)
    print(f"Saved {PROFILE_PLOT_FILE}")


if __name__ == "__main__":
    main()
