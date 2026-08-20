#!/usr/bin/env python3
"""Three-blob HARBUT starting from a homogeneous background.

Stage 1 is the conventional homogeneous-background diffraction reconstruction.
Stages 2..N are iterative HARBUT updates using the same production settings as
run_harbut_width_sweep.py.  Thickness is constrained to <= nominal thickness.
"""

from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

import harbut
from harbut import guided_wave as gw

from harbut_fwi_benchmark.case import DEFAULT_CASE, tomography_grid
from harbut_fwi_benchmark.harbut_data import (
    calibrate_fe_to_incident,
    complex_relative_rms,
    convergence_q,
    homogeneous_incident_field,
    near_pair_taper,
    pair_distances,
)

from harbut_fwi_benchmark import production_harbut as sweep


PROCESSED_FILE = Path(
    "data/processed/three_blob/a0_50k_three_blob_full_processed.npz"
)
OUTPUT_ROOT = Path("data/processed/three_blob/harbut60_homogeneous_start")
OUTPUT_FILE = OUTPUT_ROOT / "three_blob_harbut60_homogeneous_start.npz"
PLOT_FILE = Path(
    "data/processed/plots/three_blob_harbut_homogeneous_start.png"
)

# Same permissive lower bound used for the depth study.  The upper bound is the
# nominal 10 mm wall thickness: corrosion is not allowed to create material.
MINIMUM_THICKNESS = 3.5e-3


def _truth_interpolator(processed):
    x = np.asarray(processed["truth_x"], dtype=float)
    y = np.asarray(processed["truth_y"], dtype=float)
    t = np.asarray(processed["true_thickness_m"], dtype=float)
    if x.ndim != 1 or y.ndim != 1 or t.shape != (x.size, y.size):
        raise ValueError(
            f"Expected x-first truth grid ({x.size}, {y.size}); got {t.shape}"
        )
    interp = RegularGridInterpolator(
        (x, y), t, method="linear", bounds_error=False,
        fill_value=DEFAULT_CASE.thickness,
    )

    def evaluate(xx, yy):
        pts = np.column_stack(
            (np.asarray(xx).ravel(), np.asarray(yy).ravel())
        )
        return interp(pts).reshape(np.asarray(xx).shape)

    return evaluate


def _sample_blob_centres(field, gx, gy, centres):
    values = []
    for x, y in centres:
        ix = int(np.argmin(np.abs(gx - x)))
        iy = int(np.argmin(np.abs(gy - y)))
        values.append(field[ix, iy])
    return np.asarray(values, dtype=float)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with np.load(PROCESSED_FILE, allow_pickle=False) as p:
        frequencies = np.asarray(p["frequencies_hz"], dtype=float)
        defect_all = np.asarray(p["defect"], dtype=np.complex128)
        array_xy = np.asarray(p["array_xy"], dtype=float)
        blob_centres = np.asarray(p["blob_centres_m"], dtype=float)
        blob_widths = np.asarray(p["blob_widths_m"], dtype=float)
        blob_depths = np.asarray(p["blob_depths_m"], dtype=float)
        truth_eval = _truth_interpolator(p)

    i60 = int(np.argmin(np.abs(frequencies - sweep.HARBUT_FREQUENCY)))
    if not np.isclose(frequencies[i60], sweep.HARBUT_FREQUENCY):
        raise ValueError("Processed data do not contain 60 kHz")
    total_fe = defect_all[i60]

    # Expand the axisymmetric homogeneous FE reference to the full array.
    hom_dir, hom_stem, hom_acq = sweep._homogeneous_paths()
    homogeneous_raw, hom_sources, hom_xy = sweep._load_exact(
        hom_dir, hom_stem, hom_acq
    )
    homogeneous = sweep._expand_axisymmetric(
        homogeneous_raw, hom_sources
    )
    if not np.allclose(array_xy, hom_xy, rtol=0.0, atol=0.0):
        raise ValueError("Three-blob and homogeneous array coordinates differ")

    cp0 = float(
        np.asarray(
            gw.velocities(
                sweep.HARBUT_FREQUENCY,
                DEFAULT_CASE.thickness,
                "A0",
                **sweep._material_kwargs(),
            )[0]
        )
    )
    wavelength = cp0 / sweep.HARBUT_FREQUENCY

    theoretical_incident = homogeneous_incident_field(
        array_xy, array_xy, sweep.HARBUT_FREQUENCY, cp0
    )
    distance = pair_distances(array_xy, array_xy)
    calibration_mask = (
        (distance >= sweep.NEAR_OUTER_DISTANCE)
        & np.isfinite(theoretical_incident)
        & np.isfinite(homogeneous)
    )
    calibrated_homogeneous, _, alpha = calibrate_fe_to_incident(
        homogeneous,
        homogeneous,
        theoretical_incident,
        calibration_mask,
    )
    calibration_error = complex_relative_rms(
        calibrated_homogeneous, theoretical_incident, calibration_mask
    )

    data_taper = near_pair_taper(
        array_xy,
        array_xy,
        inner_distance=sweep.NEAR_INNER_DISTANCE,
        outer_distance=sweep.NEAR_OUTER_DISTANCE,
    )
    calibrated_total = alpha * total_fe
    harbut_data = calibrated_total * data_taper
    harbut_data[~np.isfinite(harbut_data)] = 0.0

    gx, gy = tomography_grid(
        DEFAULT_CASE,
        spacing=sweep.HARBUT_GRID_SPACING,
        extent=sweep.HARBUT_GRID_EXTENT,
    )
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    true_thickness = truth_eval(xx, yy)

    output_taper = sweep._interior_taper(gx, gy)
    analysis_mask = output_taper >= (1.0 - 1e-12)

    thickness_curve, phase_curve, _ = sweep._dispersion_lookup(
        sweep.HARBUT_FREQUENCY,
        MINIMUM_THICKNESS,
        DEFAULT_CASE.thickness,
    )

    sigma_m = sweep.SMOOTHING_SIGMA_WAVELENGTHS * wavelength
    sigma_cells = sigma_m / sweep.HARBUT_GRID_SPACING

    n_stages = sweep.N_STAGES
    thickness_stages = np.empty(
        (n_stages, gx.size, gy.size), dtype=float
    )
    q_history = np.full(n_stages, np.nan)
    rmse_history = np.full(n_stages, np.nan)
    wall_time_history = np.zeros(n_stages)

    # Stage 1: homogeneous-background diffraction tomography.
    background_phase = np.full(
        (gx.size, gy.size), cp0, dtype=float
    )

    for stage in range(n_stages):
        if stage > 0:
            smoothed = gaussian_filter(
                thickness_stages[stage - 1],
                sigma=sigma_cells,
                mode="nearest",
            )
            # Corrosion-only constraint.
            smoothed = np.clip(
                smoothed, MINIMUM_THICKNESS, DEFAULT_CASE.thickness
            )
            background_phase = sweep._phase_from_thickness(
                smoothed, thickness_curve, phase_curve
            )

        start = perf_counter()
        phase_velocity, _, _ = harbut.reconstruct(
            harbut_data,
            sweep.HARBUT_FREQUENCY,
            cp0,
            array_xy,
            array_xy,
            gx,
            gy,
            sweep.K_LIMITS,
            background_velocity=background_phase,
            background_gx=gx,
            background_gy=gy,
        )
        wall_time_history[stage] = perf_counter() - start

        phase_velocity = np.asarray(phase_velocity, dtype=float)
        phase_velocity = (
            phase_velocity * output_taper
            + cp0 * (1.0 - output_taper)
        )
        thickness = sweep._thickness_from_phase(
            phase_velocity, thickness_curve, phase_curve
        )

        # Physical corrosion-only constraint: no reconstructed thickening.
        thickness = np.clip(
            thickness, MINIMUM_THICKNESS, DEFAULT_CASE.thickness
        )
        thickness_stages[stage] = thickness

        rmse_history[stage] = np.sqrt(
            np.mean(
                (
                    thickness[analysis_mask]
                    - true_thickness[analysis_mask]
                ) ** 2
            )
        )
        if stage > 0:
            q_history[stage] = convergence_q(
                thickness,
                thickness_stages[stage - 1],
                analysis_mask,
                DEFAULT_CASE.thickness,
                damage_threshold_fraction=sweep.DAMAGE_THRESHOLD_FRACTION,
            )

        if stage == 0:
            print(
                f"stage 1 (homogeneous DT): "
                f"RMSE={rmse_history[stage]*1e3:.3f} mm, "
                f"time={wall_time_history[stage]:.2f} s"
            )
        else:
            print(
                f"stage {stage+1}: Q={q_history[stage]:.4g}, "
                f"RMSE={rmse_history[stage]*1e3:.3f} mm, "
                f"time={wall_time_history[stage]:.2f} s"
            )

    final = thickness_stages[-1]
    true_centres = _sample_blob_centres(
        true_thickness, gx, gy, blob_centres
    )
    reconstructed_centres = _sample_blob_centres(
        final, gx, gy, blob_centres
    )
    recovered = (
        DEFAULT_CASE.thickness - reconstructed_centres
    ) / blob_depths

    np.savez_compressed(
        OUTPUT_FILE,
        frequency_hz=np.asarray(sweep.HARBUT_FREQUENCY),
        gx=gx,
        gy=gy,
        true_thickness=true_thickness,
        thickness_stages=thickness_stages,
        dt_thickness=thickness_stages[0],
        final_thickness=final,
        analysis_mask=analysis_mask,
        q_history=q_history,
        rmse_history=rmse_history,
        wall_time_history_s=wall_time_history,
        calibration_alpha=np.asarray(alpha),
        calibration_relative_rms=np.asarray(calibration_error),
        k_limits=np.asarray(sweep.K_LIMITS),
        minimum_thickness_m=np.asarray(MINIMUM_THICKNESS),
        blob_centres_m=blob_centres,
        blob_widths_m=blob_widths,
        blob_depths_m=blob_depths,
        true_blob_centre_thickness_m=true_centres,
        reconstructed_blob_centre_thickness_m=reconstructed_centres,
        recovered_blob_depth_fraction=recovered,
    )

    fields = [
        true_thickness,
        thickness_stages[0],
        thickness_stages[1],
        final,
    ]
    titles = [
        "Truth",
        "DT: homogeneous background",
        "HARBUT stage 2",
        f"HARBUT stage {n_stages}",
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 9), constrained_layout=True
    )
    for ax, field, title in zip(axes.ravel(), fields, titles):
        im = ax.imshow(
            (field * 1e3).T,
            origin="lower",
            extent=[
                gx[0] * 1e3, gx[-1] * 1e3,
                gy[0] * 1e3, gy[-1] * 1e3,
            ],
            vmin=5.0,
            vmax=10.0,
            aspect="equal",
        )
        ax.plot(
            blob_centres[:, 0] * 1e3,
            blob_centres[:, 1] * 1e3,
            "kx",
        )
        ax.set_title(title)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
    fig.colorbar(
        im, ax=axes, label="remaining thickness (mm)"
    )
    fig.savefig(PLOT_FILE, dpi=180)
    plt.close(fig)

    print("\nFinal centre values:")
    for i, (tc, rc, rr) in enumerate(
        zip(true_centres, reconstructed_centres, recovered), 1
    ):
        print(
            f"  blob {i}: true={tc*1e3:.3f} mm, "
            f"reconstructed={rc*1e3:.3f} mm, "
            f"depth recovery={100*rr:.1f}%"
        )
    print(f"Saved {OUTPUT_FILE}")
    print(f"Saved {PLOT_FILE}")


if __name__ == "__main__":
    main()
