#!/usr/bin/env python3
"""Run the 2 mm production-grid 35 kHz acoustic-FWI checkpoint.

This is the last isolated low-frequency check before the full 35 -> 46 -> 60 kHz
continuation.  It uses the complete 256 x 256 acquisition, Rao source-receiver-wise
homogeneous FE-to-acoustic calibration, a 2 mm / 1100 mm physical FD grid, and
five 35 kHz iterations from the homogeneous A0 phase velocity.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

try:
    from acoustic_fwi import AcousticFWI, FWIConfig, Grid2D
except ImportError as exc:  # pragma: no cover - environment/setup issue
    raise ImportError(
        "The separate acoustic-fwi package is required. Install its repository "
        "into this environment with `python -m pip install -e <path-to-acoustic-fwi>`."
    ) from exc

from harbut import guided_wave as gw

from harbut_fwi_benchmark.case import DEFAULT_CASE, remaining_thickness_xy
from harbut_fwi_benchmark.diagnostics import axisymmetric_half_profile
from harbut_fwi_benchmark.fwi_data import calibrate_homogeneous_paths
from harbut_fwi_benchmark.harbut_data import complex_relative_rms, near_pair_taper

RUN_MODE = "axisymmetric"
DATA_ROOT = Path("data/processed")
PROCESSED_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
OUTPUT_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_fwi_35k_2mm_check.npz"
CALIBRATION_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_fwi_calibration_2mm.png"
FWI_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_fwi_35k_2mm_check.png"
FWI_PROFILE_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_fwi_35k_2mm_profile.png"

# Production spatial discretisation.  The 551 x 551 physical grid gives the same
# 1100 mm domain and 2 mm spacing used in Rao's Chapter-3 calculations, while
# retaining the benchmark's denser 400 mm-radius / 256-position acquisition.
GRID_SPACING = 2e-3
GRID_POINTS = 551  # physical grid: -550 ... +550 mm; PML is added outside it
PML_CELLS = 20
BATCH_SIZE = 16
DEVELOPMENT_ITERATIONS = 5

# The data taper is identical to the one used for HARBUT: self/very-near pairs
# are not meaningful for the point-source equivalent-acoustic model.
NEAR_INNER_DISTANCE = 0.05 * DEFAULT_CASE.array_radius
NEAR_OUTER_DISTANCE = 0.10 * DEFAULT_CASE.array_radius

# Do not impose an object-scale prior.  The FWI model is free almost to the
# transducer ring; only two grid cells next to the source ring are fixed to the
# homogeneous background to avoid updating the source singularity itself.
INVERSION_EDGE_MARGIN_CELLS = 2
MINIMUM_THICKNESS = 4.5e-3
DISPERSION_LOOKUP_POINTS = 1001


def _material_kwargs() -> dict[str, float]:
    return {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }


def _dispersion_lookup(frequency: float) -> tuple[np.ndarray, np.ndarray]:
    thickness = np.linspace(
        MINIMUM_THICKNESS, DEFAULT_CASE.thickness, DISPERSION_LOOKUP_POINTS
    )
    phase, _ = gw.velocities(frequency, thickness, "A0", **_material_kwargs())
    phase = np.asarray(phase, dtype=float)
    if not np.all(np.isfinite(phase)):
        raise RuntimeError("A0 phase-velocity lookup contains non-finite values")
    differences = np.diff(phase)
    if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
        raise RuntimeError("A0 phase velocity is not monotonic over the thickness branch")
    return thickness, phase


def _thickness_from_phase(
    phase_velocity: np.ndarray,
    thickness_curve: np.ndarray,
    phase_curve: np.ndarray,
) -> np.ndarray:
    if phase_curve[0] < phase_curve[-1]:
        xp, fp = phase_curve, thickness_curve
    else:
        xp, fp = phase_curve[::-1], thickness_curve[::-1]
    field = np.asarray(phase_velocity, dtype=float)
    result = np.interp(field, xp, fp, left=fp[0], right=fp[-1])
    result[~np.isfinite(field)] = np.nan
    return result


def _frequency_index(all_frequencies: np.ndarray, frequency: float) -> int:
    indices = np.flatnonzero(np.isclose(all_frequencies, frequency, rtol=0.0, atol=1e-9))
    if indices.size != 1:
        raise ValueError(f"expected exactly one {frequency:g} Hz component")
    return int(indices[0])


def _plot_calibration(
    frequency_results: list[dict[str, object]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True, sharex=True)
    for row in frequency_results:
        angle, q = axisymmetric_half_profile(np.asarray(row["q"]))
        valid = np.isfinite(q)
        phase = np.full(angle.shape, np.nan, dtype=float)
        magnitude = np.full(angle.shape, np.nan, dtype=float)
        if np.any(valid):
            phase_values = np.unwrap(np.angle(q[valid]))
            phase_values -= np.median(phase_values)
            magnitude_values = 20.0 * np.log10(np.abs(q[valid]))
            magnitude_values -= np.median(magnitude_values)
            phase[valid] = phase_values
            magnitude[valid] = magnitude_values
        label = f"{float(row['frequency'])/1e3:.0f} kHz"
        axes[0].plot(angle, phase, label=label)
        axes[1].plot(angle, magnitude, label=label)

    axes[0].axhline(0.0, linewidth=0.8)
    axes[0].set_ylabel("Q phase - median (rad)")
    axes[0].set_title("Rao source-receiver-wise homogeneous FE -> acoustic calibration")
    axes[0].legend()
    axes[1].axhline(0.0, linewidth=0.8)
    axes[1].set_xlabel("source-receiver angular separation (degrees)")
    axes[1].set_ylabel("20 log10(|Q|/median|Q|) (dB)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_fwi(
    gx: np.ndarray,
    gy: np.ndarray,
    true_thickness: np.ndarray,
    thickness: np.ndarray,
    velocity: np.ndarray,
    cp0: float,
    objective_history: np.ndarray,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    extent = [gx[0]*1e3, gx[-1]*1e3, gy[0]*1e3, gy[-1]*1e3]

    im = axes[0, 0].imshow(
        true_thickness.T*1e3, origin="lower", extent=extent, aspect="equal",
        vmin=4.5, vmax=10.0,
    )
    axes[0, 0].set_title("True remaining thickness")
    fig.colorbar(im, ax=axes[0, 0], label="thickness (mm)")

    im = axes[0, 1].imshow(
        thickness.T*1e3, origin="lower", extent=extent, aspect="equal",
        vmin=4.5, vmax=10.0,
    )
    axes[0, 1].set_title(f"35 kHz acoustic FWI, 2 mm ({DEVELOPMENT_ITERATIONS} iterations)")
    fig.colorbar(im, ax=axes[0, 1], label="thickness (mm)")

    im = axes[1, 0].imshow(
        (velocity-cp0).T, origin="lower", extent=extent, aspect="equal",
    )
    axes[1, 0].set_title("35 kHz A0 phase-velocity perturbation")
    fig.colorbar(im, ax=axes[1, 0], label="cp - cp0 (m/s)")

    iterations = np.arange(1, objective_history.size + 1)
    axes[1, 1].plot(iterations, objective_history, marker="o")
    axes[1, 1].set_xlabel("FWI iteration")
    axes[1, 1].set_ylabel("weighted objective")
    axes[1, 1].set_title("Objective after line search")
    axes[1, 1].set_yscale("log")

    for ax in axes.flat[:3]:
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_radial_profile(
    gx: np.ndarray,
    gy: np.ndarray,
    true_thickness: np.ndarray,
    thickness: np.ndarray,
    output_path: Path,
) -> None:
    iy0 = int(np.argmin(np.abs(gy)))
    radial = gx >= 0.0

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(gx[radial] * 1e3, true_thickness[radial, iy0] * 1e3, label="true")
    ax.plot(gx[radial] * 1e3, thickness[radial, iy0] * 1e3, label="FWI, 35 kHz")
    ax.set_xlim(0.0, DEFAULT_CASE.array_radius * 1e3)
    ax.set_ylim(MINIMUM_THICKNESS * 1e3, DEFAULT_CASE.thickness * 1e3 + 0.15)
    ax.set_xlabel("radius (mm)")
    ax.set_ylabel("remaining thickness (mm)")
    ax.set_title("35 kHz acoustic-FWI radial thickness profile")
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    processed = np.load(PROCESSED_FILE, allow_pickle=False)
    frequencies = np.asarray(processed["frequencies_hz"], dtype=float)
    fwi_frequencies = np.asarray(processed["fwi_frequencies_hz"], dtype=float)
    homogeneous = np.asarray(processed["homogeneous"], dtype=np.complex128)
    defect = np.asarray(processed["defect"], dtype=np.complex128)
    array_xy = np.asarray(processed["array_xy"], dtype=float)

    if homogeneous.shape != defect.shape:
        raise ValueError("homogeneous and defect frequency data shapes differ")
    expected_data_shape = (DEFAULT_CASE.n_transducers, DEFAULT_CASE.n_transducers)
    if homogeneous.shape[1:] != expected_data_shape:
        raise ValueError(f"expected full receiver/source matrices {expected_data_shape}")

    config = FWIConfig(
        nx=GRID_POINTS,
        ny=GRID_POINTS,
        spacing=GRID_SPACING,
        pml_cells=PML_CELLS,
        batch_size=BATCH_SIZE,
    )
    # The FD domain extends well beyond the 400 mm source ring.  Only a two-cell
    # guard immediately inside that ring is fixed; no object-sized support is imposed.
    grid = Grid2D.from_config(config)
    gx = grid.x
    gy = grid.y
    inversion_radius = DEFAULT_CASE.array_radius - INVERSION_EDGE_MARGIN_CELLS*GRID_SPACING
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    inversion_mask = np.hypot(xx, yy) <= inversion_radius

    weights = near_pair_taper(
        array_xy,
        array_xy,
        inner_distance=NEAR_INNER_DISTANCE,
        outer_distance=NEAR_OUTER_DISTANCE,
    )
    calibration_mask = weights > 0.0

    print(
        f"Acoustic-FWI 2 mm checkpoint grid: {GRID_POINTS} x {GRID_POINTS}, "
        f"dx={GRID_SPACING*1e3:.1f} mm, physical extent={gx[0]*1e3:.0f} to {gx[-1]*1e3:.0f} mm, "
        f"PML={PML_CELLS} cells"
    )
    print(
        f"Full 256 x 256 acquisition; inversion free to r={inversion_radius*1e3:.1f} mm "
        f"(only {INVERSION_EDGE_MARGIN_CELLS} cells inside the source ring fixed)"
    )

    calibration_results: list[dict[str, object]] = []
    calibrated_defect_by_frequency: dict[float, np.ndarray] = {}
    fwi_weights_by_frequency: dict[float, np.ndarray] = {}

    # Homogeneous numerical forwards are both the physical calibration target and
    # a direct check that the FE data and acoustic solver share phase convention.
    for frequency in fwi_frequencies:
        data_index = _frequency_index(frequencies, float(frequency))
        thickness_curve, phase_curve = _dispersion_lookup(float(frequency))
        cp0 = float(phase_curve[-1])
        velocity_min = float(np.min(phase_curve))
        velocity_max = float(np.max(phase_curve))
        config_f = FWIConfig(
            nx=GRID_POINTS,
            ny=GRID_POINTS,
            spacing=GRID_SPACING,
            pml_cells=PML_CELLS,
            batch_size=BATCH_SIZE,
            gaussian_length_wavelength_fraction=0.5,
            max_velocity_step_fraction=0.03,
            velocity_min=velocity_min,
            velocity_max=velocity_max,
        )
        fwi = AcousticFWI(config_f, array_xy, receiver_xy=array_xy,
                          inversion_mask=inversion_mask)
        try:
            start = perf_counter()
            acoustic_homogeneous = fwi.forward(cp0, float(frequency), background_velocity=cp0)
            forward_seconds = perf_counter() - start
        finally:
            fwi.close()

        fe_homogeneous = homogeneous[data_index]
        fe_defect = defect[data_index]
        calibrated_homogeneous, calibrated_defect, q, valid = calibrate_homogeneous_paths(
            fe_homogeneous,
            fe_defect,
            acoustic_homogeneous,
            calibration_mask,
        )
        calibration_error = complex_relative_rms(
            calibrated_homogeneous, acoustic_homogeneous, valid
        )
        frequency_weights = weights.copy()
        frequency_weights[~valid] = 0.0
        calibrated_defect_by_frequency[float(frequency)] = calibrated_defect
        fwi_weights_by_frequency[float(frequency)] = frequency_weights
        q_abs = np.abs(q[valid])
        q_phase = np.angle(q[valid])
        calibration_results.append({
            "frequency": float(frequency),
            "cp0": cp0,
            "q": q,
            "valid": valid,
            "calibration_error": calibration_error,
            "forward_seconds": forward_seconds,
            "acoustic_homogeneous": acoustic_homogeneous,
            "calibrated_homogeneous": calibrated_homogeneous,
        })
        print(
            f"{frequency/1e3:.0f} kHz: cp0={cp0:.3f} m/s, "
            f"Rao path calibration valid={np.count_nonzero(valid)}/{valid.size}, "
            f"median|Q|={np.median(q_abs):.6e}, "
            f"phase(Q)=[{np.min(q_phase):.3f}, {np.max(q_phase):.3f}] rad, "
            f"post-cal RMS={calibration_error:.3e}, forward={forward_seconds:.2f} s"
        )

    _plot_calibration(calibration_results, CALIBRATION_PLOT_FILE)
    print(f"Saved {CALIBRATION_PLOT_FILE}")

    # Production-grid low-frequency checkpoint: homogeneous start and five
    # iterations.  If this remains well behaved the next script will continue
    # 20 iterations/frequency through 35 -> 46 -> 60 kHz.
    frequency = float(fwi_frequencies[0])
    thickness_curve, phase_curve = _dispersion_lookup(frequency)
    cp0 = float(phase_curve[-1])
    config_35 = FWIConfig(
        nx=GRID_POINTS,
        ny=GRID_POINTS,
        spacing=GRID_SPACING,
        pml_cells=PML_CELLS,
        batch_size=BATCH_SIZE,
        gaussian_length_wavelength_fraction=0.5,
        max_velocity_step_fraction=0.03,
        velocity_min=float(np.min(phase_curve)),
        velocity_max=float(np.max(phase_curve)),
    )
    fwi = AcousticFWI(config_35, array_xy, receiver_xy=array_xy,
                      inversion_mask=inversion_mask)
    try:
        start = perf_counter()
        result = fwi.reconstruct(
            calibrated_defect_by_frequency[frequency],
            frequency,
            initial_velocity=cp0,
            max_iterations=DEVELOPMENT_ITERATIONS,
            background_velocity=cp0,
            weights=fwi_weights_by_frequency[frequency],
            verbose=True,
        )
        inversion_seconds = perf_counter() - start
    finally:
        fwi.close()

    velocity = np.asarray(result.velocity, dtype=float)
    thickness = _thickness_from_phase(velocity, thickness_curve, phase_curve)
    true_thickness = remaining_thickness_xy(xx, yy, DEFAULT_CASE, variant="defect")
    centre = np.unravel_index(np.argmin(np.hypot(xx, yy)), xx.shape)
    analysis_mask = np.hypot(xx, yy) <= 0.75 * DEFAULT_CASE.array_radius
    rmse = np.sqrt(np.mean((thickness[analysis_mask] - true_thickness[analysis_mask])**2))
    objectives = result.objective_history()

    print(f"35 kHz 2 mm checkpoint inversion wall time: {inversion_seconds:.2f} s")
    if objectives.size:
        print(
            f"35 kHz objective after iterations: "
            + " -> ".join(f"{value:.6e}" for value in objectives)
        )
    print(
        f"35 kHz centre: cp={velocity[centre]:.3f} m/s, "
        f"thickness={thickness[centre]*1e3:.3f} mm, true={true_thickness[centre]*1e3:.3f} mm"
    )
    print(f"35 kHz thickness RMSE inside 0.75R: {rmse*1e3:.3f} mm")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        gx=gx,
        gy=gy,
        inversion_mask=inversion_mask,
        analysis_mask=analysis_mask,
        weights=fwi_weights_by_frequency[frequency],
        frequency_hz=np.asarray(frequency),
        nominal_phase_velocity=np.asarray(cp0),
        velocity=velocity,
        thickness=thickness,
        true_thickness=true_thickness,
        objective_history=objectives,
        inversion_wall_time_s=np.asarray(inversion_seconds),
        calibration_frequencies_hz=fwi_frequencies,
        calibration_factor=np.asarray([row["q"] for row in calibration_results]),
        calibration_valid=np.asarray([row["valid"] for row in calibration_results]),
        calibration_relative_rms=np.asarray([row["calibration_error"] for row in calibration_results]),
        homogeneous_forward_time_s=np.asarray([row["forward_seconds"] for row in calibration_results]),
    )
    print(f"Saved {OUTPUT_FILE}")

    _plot_fwi(gx, gy, true_thickness, thickness, velocity, cp0, objectives, FWI_PLOT_FILE)
    print(f"Saved {FWI_PLOT_FILE}")
    _plot_radial_profile(gx, gy, true_thickness, thickness, FWI_PROFILE_PLOT_FILE)
    print(f"Saved {FWI_PROFILE_PLOT_FILE}")


if __name__ == "__main__":
    main()
