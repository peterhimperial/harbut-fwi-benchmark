#!/usr/bin/env python3
"""Run iterative HARBUT stages 2--8 from the validated first HARBUT stage.

Stage 1 is the standard background-corrected HARBUT reconstruction saved by
``scripts/run_harbut.py``.  Each subsequent stage Gaussian-smooths the preceding
thickness reconstruction with sigma=lambda/2, maps thickness to 50 kHz A0 phase
velocity, and re-runs HARBUT about that updated background.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import harbut
from harbut import guided_wave as gw

from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.harbut_data import convergence_q

RUN_MODE = "axisymmetric"
DATA_ROOT = Path("data/processed")
PROCESSED_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
RAY_TOMOGRAPHY_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_ray_tomography.npz"
STAGE1_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_harbut_stage1.npz"
OUTPUT_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_harbut_iterative.npz"
PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_harbut_iterative.png"
PROFILE_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_harbut_iterative_profiles.png"
CONVERGENCE_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_harbut_convergence.png"

N_STAGES = 8
SMOOTHING_SIGMA_WAVELENGTHS = 0.5
MINIMUM_THICKNESS = 4.5e-3
DAMAGE_THRESHOLD_FRACTION = 0.05
DISPERSION_LOOKUP_POINTS = 1001


def _material_kwargs() -> dict[str, float]:
    return {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }


def _dispersion_lookup(frequency: float):
    thickness = np.linspace(
        MINIMUM_THICKNESS, DEFAULT_CASE.thickness, DISPERSION_LOOKUP_POINTS
    )
    phase, _ = gw.velocities(frequency, thickness, "A0", **_material_kwargs())
    phase = np.asarray(phase, dtype=float)
    if not np.all(np.isfinite(phase)):
        raise RuntimeError("A0 phase-velocity lookup contains non-finite values")
    difference = np.diff(phase)
    if not (np.all(difference > 0.0) or np.all(difference < 0.0)):
        raise RuntimeError("A0 phase velocity is not monotonic over the thickness branch")
    return thickness, phase


def _phase_from_thickness(field, thickness_curve, phase_curve):
    field = np.asarray(field, dtype=float)
    clipped = np.clip(field, thickness_curve[0], thickness_curve[-1])
    return np.interp(clipped, thickness_curve, phase_curve)


def _thickness_from_phase(field, thickness_curve, phase_curve):
    field = np.asarray(field, dtype=float)
    if phase_curve[0] < phase_curve[-1]:
        xp = phase_curve
        fp = thickness_curve
    else:
        xp = phase_curve[::-1]
        fp = thickness_curve[::-1]
    result = np.interp(field, xp, fp, left=fp[0], right=fp[-1])
    result[~np.isfinite(field)] = DEFAULT_CASE.thickness
    return result


def _radial_mean(gx, gy, field, *, dr):
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    field = np.asarray(field, dtype=float)
    edges = np.arange(0.0, DEFAULT_CASE.array_radius + 2.0*dr, dr)
    centres = 0.5 * (edges[:-1] + edges[1:])
    radial = np.full(centres.shape, np.nan, dtype=float)
    for index in range(centres.size):
        selected = (
            (radius >= edges[index])
            & (radius < edges[index + 1])
            & np.isfinite(field)
        )
        if np.any(selected):
            radial[index] = np.mean(field[selected])
    return centres, radial


def _plot_field(ax, gx, gy, field, title, *, vmin=4.5, vmax=10.0):
    image = ax.imshow(
        np.asarray(field).T * 1e3,
        origin="lower",
        extent=[gx[0]*1e3, gx[-1]*1e3, gy[0]*1e3, gy[-1]*1e3],
        aspect="equal",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, label="remaining thickness (mm)")


def main() -> None:
    processed = np.load(PROCESSED_FILE, allow_pickle=False)
    ray_tomography = np.load(RAY_TOMOGRAPHY_FILE, allow_pickle=False)
    stage1 = np.load(STAGE1_FILE, allow_pickle=False)

    array_xy = np.asarray(processed["array_xy"], dtype=float)
    frequency = float(np.asarray(processed["harbut_frequency_hz"]))
    calibrated_total = np.asarray(stage1["calibrated_total"], dtype=np.complex128)
    data_taper = np.asarray(stage1["data_taper"], dtype=float)
    harbut_data = calibrated_total * data_taper
    harbut_data[~np.isfinite(harbut_data)] = 0.0

    gx = np.asarray(stage1["gx"], dtype=float)
    gy = np.asarray(stage1["gy"], dtype=float)
    cp0 = float(np.asarray(stage1["nominal_phase_velocity"]))
    k_limits = tuple(np.asarray(stage1["k_limits"], dtype=float))
    true_thickness = np.asarray(stage1["true_thickness"], dtype=float)
    stage1_thickness = np.asarray(stage1["thickness"], dtype=float)
    output_taper = np.asarray(stage1["output_taper"], dtype=float)

    dx = float(np.mean(np.diff(gx)))
    wavelength = cp0 / frequency
    sigma_m = SMOOTHING_SIGMA_WAVELENGTHS * wavelength
    sigma_cells = sigma_m / dx

    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    if output_taper.shape != radius.shape:
        raise ValueError("stage-1 output taper does not match the HARBUT grid")
    analysis_mask = output_taper >= (1.0 - 1e-12)
    centre = np.unravel_index(np.argmin(radius), radius.shape)

    thickness_curve, phase_curve = _dispersion_lookup(frequency)

    # Stage 1 already carries the smooth outer transducer-region taper used by
    # the original HARBUT workflow.  Do not impose an additional binary spatial
    # inversion mask: the reconstruction is free to evolve everywhere, with only
    # the smooth outer taper suppressing the known near-array artefact region.
    previous = np.where(np.isfinite(stage1_thickness), stage1_thickness, DEFAULT_CASE.thickness)
    previous = np.clip(previous, MINIMUM_THICKNESS, DEFAULT_CASE.thickness)

    thickness_stages = np.empty((N_STAGES,) + previous.shape, dtype=float)
    thickness_stages[0] = previous
    q_history = np.full(N_STAGES, np.nan, dtype=float)
    rmse_history = np.full(N_STAGES, np.nan, dtype=float)
    centre_history = np.full(N_STAGES, np.nan, dtype=float)
    wall_time_history = np.zeros(N_STAGES, dtype=float)

    rmse_history[0] = np.sqrt(
        np.mean((previous[analysis_mask] - true_thickness[analysis_mask])**2)
    )
    centre_history[0] = previous[centre]

    print(f"Iterative HARBUT: stages 1--{N_STAGES} at {frequency/1e3:.0f} kHz")
    print(
        f"Gaussian background smoothing: sigma={sigma_m*1e3:.3f} mm "
        f"= {sigma_cells:.3f} cells = {SMOOTHING_SIGMA_WAVELENGTHS:.2f} lambda"
    )
    full_taper_radius = float(np.max(radius[analysis_mask]))
    nonzero_taper_radius = float(np.max(radius[output_taper > 0.0]))
    print(
        "No binary interior inversion mask; smooth outer HARBUT taper is "
        f"fully open to about {full_taper_radius*1e3:.0f} mm and reaches zero "
        f"at about {nonzero_taper_radius*1e3:.0f} mm"
    )
    print(
        f"Physical thickness bounds: {MINIMUM_THICKNESS*1e3:.1f}--"
        f"{DEFAULT_CASE.thickness*1e3:.1f} mm"
    )
    print(
        f"Stage 1: centre={centre_history[0]*1e3:.3f} mm, "
        f"RMSE={rmse_history[0]*1e3:.3f} mm"
    )

    for stage_number in range(2, N_STAGES + 1):
        smoothed = gaussian_filter(previous, sigma=sigma_cells, mode="nearest")
        smoothed = np.clip(smoothed, MINIMUM_THICKNESS, DEFAULT_CASE.thickness)
        background_phase_velocity = _phase_from_thickness(
            smoothed, thickness_curve, phase_curve
        )

        start = perf_counter()
        phase_velocity, _, _ = harbut.reconstruct(
            harbut_data,
            frequency,
            cp0,
            array_xy,
            array_xy,
            gx,
            gy,
            k_limits,
            background_velocity=background_phase_velocity,
            background_gx=gx,
            background_gy=gy,
        )
        elapsed = perf_counter() - start
        phase_velocity = np.asarray(phase_velocity, dtype=float)
        phase_velocity = phase_velocity * output_taper + cp0 * (1.0 - output_taper)
        updated = _thickness_from_phase(phase_velocity, thickness_curve, phase_curve)
        updated = np.clip(updated, MINIMUM_THICKNESS, DEFAULT_CASE.thickness)

        q_value = convergence_q(
            updated,
            previous,
            analysis_mask,
            DEFAULT_CASE.thickness,
            damage_threshold_fraction=DAMAGE_THRESHOLD_FRACTION,
        )
        rmse = np.sqrt(
            np.mean((updated[analysis_mask] - true_thickness[analysis_mask])**2)
        )

        index = stage_number - 1
        thickness_stages[index] = updated
        q_history[index] = q_value
        rmse_history[index] = rmse
        centre_history[index] = updated[centre]
        wall_time_history[index] = elapsed

        print(
            f"Stage {stage_number}: Q={q_value:.4g}, "
            f"centre={updated[centre]*1e3:.3f} mm, "
            f"RMSE={rmse*1e3:.3f} mm, time={elapsed:.2f} s"
        )
        previous = updated

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        gx=gx,
        gy=gy,
        thickness_stages=thickness_stages,
        true_thickness=true_thickness,
        q_history=q_history,
        rmse_history=rmse_history,
        centre_thickness_history=centre_history,
        wall_time_history_s=wall_time_history,
        output_taper=output_taper,
        analysis_mask=analysis_mask,
        smoothing_sigma_m=np.asarray(sigma_m),
        smoothing_sigma_cells=np.asarray(sigma_cells),
        smoothing_sigma_wavelengths=np.asarray(SMOOTHING_SIGMA_WAVELENGTHS),
        minimum_thickness=np.asarray(MINIMUM_THICKNESS),
        damage_threshold_fraction=np.asarray(DAMAGE_THRESHOLD_FRACTION),
        frequency_hz=np.asarray(frequency),
    )
    print(f"Saved {OUTPUT_FILE}")

    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ray_tomography_gx = np.asarray(ray_tomography["gx"], dtype=float)
    ray_tomography_gy = np.asarray(ray_tomography["gy"], dtype=float)
    ray_tomography_thickness = np.asarray(ray_tomography["thickness"], dtype=float)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    _plot_field(axes[0, 0], gx, gy, true_thickness, "True thickness")
    _plot_field(axes[0, 1], ray_tomography_gx, ray_tomography_gy, ray_tomography_thickness, "30-iteration ray tomography")
    _plot_field(axes[0, 2], gx, gy, thickness_stages[0], "HARBUT stage 1")
    _plot_field(axes[1, 0], gx, gy, thickness_stages[1], "HARBUT stage 2")
    _plot_field(axes[1, 1], gx, gy, thickness_stages[3], "HARBUT stage 4")
    _plot_field(axes[1, 2], gx, gy, thickness_stages[7], "HARBUT stage 8")
    fig.savefig(PLOT_FILE, dpi=180)
    plt.close(fig)
    print(f"Saved {PLOT_FILE}")

    dr = dx
    r_true, true_profile = _radial_mean(gx, gy, true_thickness, dr=dr)
    r_ray_tomography, ray_tomography_profile = _radial_mean(ray_tomography_gx, ray_tomography_gy, ray_tomography_thickness, dr=dr)
    profile_figure, profile_axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    profile_axis.plot(r_true*1e3, true_profile*1e3, label="true")
    profile_axis.plot(r_ray_tomography*1e3, ray_tomography_profile*1e3, label="Ray tomography")
    for stage_index in (0, 1, 3, 7):
        radius_stage, profile = _radial_mean(
            gx, gy, thickness_stages[stage_index], dr=dr
        )
        profile_axis.plot(
            radius_stage*1e3,
            profile*1e3,
            label=f"HARBUT {stage_index + 1}",
        )
    profile_axis.set_xlim(0.0, DEFAULT_CASE.array_radius*1e3)
    profile_axis.set_xlabel("radius (mm)")
    profile_axis.set_ylabel("remaining thickness (mm)")
    profile_axis.set_title("Iterative HARBUT radial thickness profiles")
    profile_axis.legend()
    profile_figure.savefig(PROFILE_PLOT_FILE, dpi=180)
    plt.close(profile_figure)
    print(f"Saved {PROFILE_PLOT_FILE}")

    stages = np.arange(1, N_STAGES + 1)
    convergence_figure, convergence_axes = plt.subplots(
        3, 1, figsize=(7, 8), constrained_layout=True, sharex=True
    )
    convergence_axes[0].plot(stages, centre_history*1e3, marker="o")
    convergence_axes[0].axhline(true_thickness[centre]*1e3, linewidth=0.8)
    convergence_axes[0].set_ylabel("centre thickness (mm)")
    convergence_axes[1].plot(stages, rmse_history*1e3, marker="o")
    convergence_axes[1].set_ylabel("RMSE (mm)")
    convergence_axes[2].semilogy(stages[1:], q_history[1:], marker="o")
    convergence_axes[2].axhline(1e-3, linewidth=0.8)
    convergence_axes[2].set_ylabel("Q")
    convergence_axes[2].set_xlabel("HARBUT stage")
    convergence_figure.savefig(CONVERGENCE_PLOT_FILE, dpi=180)
    plt.close(convergence_figure)
    print(f"Saved {CONVERGENCE_PLOT_FILE}")


if __name__ == "__main__":
    main()
