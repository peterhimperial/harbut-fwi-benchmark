#!/usr/bin/env python3
"""Run the full 2 mm acoustic-FWI continuation from the validated 35 kHz checkpoint.

The existing five-iteration 35 kHz checkpoint is resumed to 20 total iterations,
then the reconstructed A0 phase velocity is mapped through remaining thickness to
46 kHz and 60 kHz.  Each higher frequency receives up to 20 iterations.  The
complete 256 x 256 acquisition and the previously validated Rao path-wise
homogeneous FE-to-acoustic calibration are reused without recomputing the three
homogeneous acoustic forward fields.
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
from harbut_fwi_benchmark.harbut_data import near_pair_taper

RUN_MODE = "axisymmetric"
DATA_ROOT = Path("data/processed")
PROCESSED_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
CHECKPOINT_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_fwi_35k_2mm_check.npz"
OUTPUT_FILE = DATA_ROOT / f"a0_50k_{RUN_MODE}_fwi_2mm_35_46_60k.npz"
IMAGE_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_fwi_2mm_35_46_60k.png"
PROFILE_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_fwi_2mm_35_46_60k_profiles.png"
CONVERGENCE_PLOT_FILE = DATA_ROOT / "plots" / f"a0_50k_{RUN_MODE}_fwi_2mm_35_46_60k_convergence.png"

GRID_SPACING = 2e-3
GRID_POINTS = 551
PML_CELLS = 20
BATCH_SIZE = 16
CHECKPOINT_ITERATIONS_35K = 5
TARGET_ITERATIONS_35K = 20
ITERATIONS_46K = 20
ITERATIONS_60K = 20

NEAR_INNER_DISTANCE = 0.05 * DEFAULT_CASE.array_radius
NEAR_OUTER_DISTANCE = 0.10 * DEFAULT_CASE.array_radius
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


def _phase_from_thickness(
    thickness: np.ndarray,
    thickness_curve: np.ndarray,
    phase_curve: np.ndarray,
) -> np.ndarray:
    field = np.asarray(thickness, dtype=float)
    result = np.interp(
        field,
        thickness_curve,
        phase_curve,
        left=phase_curve[0],
        right=phase_curve[-1],
    )
    result[~np.isfinite(field)] = np.nan
    return result


def _frequency_index(all_frequencies: np.ndarray, frequency: float) -> int:
    indices = np.flatnonzero(np.isclose(all_frequencies, frequency, rtol=0.0, atol=1e-9))
    if indices.size != 1:
        raise ValueError(f"expected exactly one {frequency:g} Hz component")
    return int(indices[0])


def _make_config(frequency: float) -> tuple[FWIConfig, float, np.ndarray, np.ndarray]:
    thickness_curve, phase_curve = _dispersion_lookup(frequency)
    cp0 = float(phase_curve[-1])
    config = FWIConfig(
        nx=GRID_POINTS,
        ny=GRID_POINTS,
        spacing=GRID_SPACING,
        pml_cells=PML_CELLS,
        batch_size=BATCH_SIZE,
        hessian_damping_fraction=0.05,
        gaussian_length_wavelength_fraction=0.5,
        max_velocity_step_fraction=0.03,
        velocity_min=float(np.min(phase_curve)),
        velocity_max=float(np.max(phase_curve)),
    )
    return config, cp0, thickness_curve, phase_curve


def _plot_images(
    gx: np.ndarray,
    gy: np.ndarray,
    true_thickness: np.ndarray,
    stage_thickness: list[np.ndarray],
    frequencies: np.ndarray,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    extent = [gx[0]*1e3, gx[-1]*1e3, gy[0]*1e3, gy[-1]*1e3]
    fields = [true_thickness, *stage_thickness]
    titles = ["True remaining thickness"] + [
        f"Acoustic FWI after {frequency/1e3:.0f} kHz"
        for frequency in frequencies
    ]
    for ax, field, title in zip(axes.flat, fields, titles):
        im = ax.imshow(
            field.T * 1e3,
            origin="lower",
            extent=extent,
            aspect="equal",
            vmin=4.5,
            vmax=10.0,
        )
        ax.set_title(title)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        fig.colorbar(im, ax=ax, label="thickness (mm)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_profiles(
    gx: np.ndarray,
    gy: np.ndarray,
    true_thickness: np.ndarray,
    stage_thickness: list[np.ndarray],
    frequencies: np.ndarray,
    output_path: Path,
) -> None:
    iy0 = int(np.argmin(np.abs(gy)))
    radial = (gx >= 0.0) & (gx <= DEFAULT_CASE.array_radius)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(gx[radial] * 1e3, true_thickness[radial, iy0] * 1e3, label="true", linewidth=2)
    for field, frequency in zip(stage_thickness, frequencies):
        ax.plot(
            gx[radial] * 1e3,
            field[radial, iy0] * 1e3,
            label=f"FWI {frequency/1e3:.0f} kHz",
        )
    ax.set_xlim(0.0, 160.0)
    ax.set_ylim(MINIMUM_THICKNESS * 1e3, DEFAULT_CASE.thickness * 1e3 + 0.15)
    ax.set_xlabel("radius (mm)")
    ax.set_ylabel("remaining thickness (mm)")
    ax.set_title("Acoustic-FWI radial thickness profiles")
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_convergence(
    objective_histories: list[np.ndarray],
    frequencies: np.ndarray,
    centre_thickness_mm: np.ndarray,
    rmse_mm: np.ndarray,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), constrained_layout=True)
    for objectives, frequency in zip(objective_histories, frequencies):
        if objectives.size:
            axes[0].plot(
                np.arange(1, objectives.size + 1),
                objectives,
                marker="o",
                label=f"{frequency/1e3:.0f} kHz",
            )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("iteration within frequency")
    axes[0].set_ylabel("weighted objective")
    axes[0].set_title("FWI objective histories")
    axes[0].legend()

    labels = [f"{frequency/1e3:.0f}" for frequency in frequencies]
    axes[1].plot(labels, centre_thickness_mm, marker="o")
    axes[1].axhline(6.0, linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("final frequency (kHz)")
    axes[1].set_ylabel("centre thickness (mm)")
    axes[1].set_title("Centre-thickness progression")

    axes[2].plot(labels, rmse_mm, marker="o")
    axes[2].set_xlabel("final frequency (kHz)")
    axes[2].set_ylabel("RMSE inside 0.75R (mm)")
    axes[2].set_title("Thickness RMSE progression")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {CHECKPOINT_FILE}; run scripts/run_fwi_first.py successfully first."
        )

    processed = np.load(PROCESSED_FILE, allow_pickle=False)
    checkpoint = np.load(CHECKPOINT_FILE, allow_pickle=False)

    frequencies_all = np.asarray(processed["frequencies_hz"], dtype=float)
    fwi_frequencies = np.asarray(processed["fwi_frequencies_hz"], dtype=float)
    defect = np.asarray(processed["defect"], dtype=np.complex128)
    array_xy = np.asarray(processed["array_xy"], dtype=float)
    if fwi_frequencies.shape != (3,) or not np.allclose(
        fwi_frequencies, np.asarray([35e3, 46e3, 60e3]), rtol=0.0, atol=1e-9
    ):
        raise ValueError("expected FWI frequencies [35, 46, 60] kHz")

    gx = np.asarray(checkpoint["gx"], dtype=float)
    gy = np.asarray(checkpoint["gy"], dtype=float)
    velocity_35_checkpoint = np.asarray(checkpoint["velocity"], dtype=float)
    checkpoint_objectives = np.asarray(checkpoint["objective_history"], dtype=float)
    calibration_q = np.asarray(checkpoint["calibration_factor"], dtype=np.complex128)
    calibration_valid = np.asarray(checkpoint["calibration_valid"], dtype=bool)
    checkpoint_calibration_frequencies = np.asarray(
        checkpoint["calibration_frequencies_hz"], dtype=float
    )

    expected_shape = (GRID_POINTS, GRID_POINTS)
    if gx.size != GRID_POINTS or gy.size != GRID_POINTS or velocity_35_checkpoint.shape != expected_shape:
        raise ValueError("35 kHz checkpoint is not the expected 551 x 551 / 2 mm result")
    if checkpoint_objectives.size != CHECKPOINT_ITERATIONS_35K:
        raise ValueError(
            f"expected a {CHECKPOINT_ITERATIONS_35K}-iteration 35 kHz checkpoint, "
            f"got {checkpoint_objectives.size} iterations"
        )
    if not np.allclose(checkpoint_calibration_frequencies, fwi_frequencies, rtol=0.0, atol=1e-9):
        raise ValueError("checkpoint calibration frequencies do not match processed data")
    if calibration_q.shape != (3, DEFAULT_CASE.n_transducers, DEFAULT_CASE.n_transducers):
        raise ValueError("unexpected checkpoint calibration-factor shape")

    grid = Grid2D.from_config(FWIConfig(
        nx=GRID_POINTS, ny=GRID_POINTS, spacing=GRID_SPACING, pml_cells=PML_CELLS
    ))
    if not (np.allclose(grid.x, gx) and np.allclose(grid.y, gy)):
        raise ValueError("checkpoint grid coordinates do not match current 2 mm configuration")

    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    inversion_radius = DEFAULT_CASE.array_radius - INVERSION_EDGE_MARGIN_CELLS * GRID_SPACING
    inversion_mask = np.hypot(xx, yy) <= inversion_radius
    analysis_mask = np.hypot(xx, yy) <= 0.75 * DEFAULT_CASE.array_radius
    true_thickness = remaining_thickness_xy(xx, yy, DEFAULT_CASE, variant="defect")
    centre = np.unravel_index(np.argmin(np.hypot(xx, yy)), xx.shape)

    base_weights = near_pair_taper(
        array_xy,
        array_xy,
        inner_distance=NEAR_INNER_DISTANCE,
        outer_distance=NEAR_OUTER_DISTANCE,
    )

    observed_by_frequency: dict[float, np.ndarray] = {}
    weights_by_frequency: dict[float, np.ndarray] = {}
    for i, frequency in enumerate(fwi_frequencies):
        data_index = _frequency_index(frequencies_all, float(frequency))
        valid = calibration_valid[i]
        observed = np.zeros((DEFAULT_CASE.n_transducers, DEFAULT_CASE.n_transducers), dtype=np.complex128)
        observed[valid] = calibration_q[i][valid] * defect[data_index][valid]
        frequency_weights = base_weights.copy()
        frequency_weights[~valid] = 0.0
        observed_by_frequency[float(frequency)] = observed
        weights_by_frequency[float(frequency)] = frequency_weights

    print(
        f"Full acoustic-FWI continuation on {GRID_POINTS} x {GRID_POINTS}, "
        f"dx={GRID_SPACING*1e3:.1f} mm; all 256 x 256 data"
    )
    print(
        f"Resume 35 kHz from validated iteration {CHECKPOINT_ITERATIONS_35K}; "
        f"target {TARGET_ITERATIONS_35K} total, then 20 iterations at 46 and 60 kHz"
    )

    stage_velocity: list[np.ndarray] = []
    stage_thickness: list[np.ndarray] = []
    objective_histories: list[np.ndarray] = []
    wall_times: list[float] = []
    centre_thickness_mm: list[float] = []
    rmse_mm: list[float] = []

    initial_velocity = velocity_35_checkpoint.copy()

    for stage_index, frequency in enumerate(fwi_frequencies):
        frequency = float(frequency)
        config, cp0, thickness_curve, phase_curve = _make_config(frequency)

        if stage_index == 0:
            max_iterations = TARGET_ITERATIONS_35K - CHECKPOINT_ITERATIONS_35K
            prior_objectives = checkpoint_objectives
            print(
                f"\n35 kHz: resuming with {max_iterations} additional iterations "
                f"({CHECKPOINT_ITERATIONS_35K} already complete)"
            )
        else:
            previous_frequency = float(fwi_frequencies[stage_index - 1])
            previous_thickness = stage_thickness[-1].copy()
            previous_thickness[~inversion_mask] = DEFAULT_CASE.thickness
            initial_velocity = _phase_from_thickness(
                previous_thickness, thickness_curve, phase_curve
            )
            initial_velocity[~inversion_mask] = cp0
            max_iterations = ITERATIONS_46K if np.isclose(frequency, 46e3) else ITERATIONS_60K
            prior_objectives = np.empty(0, dtype=float)
            print(
                f"\n{frequency/1e3:.0f} kHz: mapped {previous_frequency/1e3:.0f} kHz "
                f"velocity -> thickness -> {frequency/1e3:.0f} kHz phase velocity; "
                f"max {max_iterations} iterations"
            )

        fwi = AcousticFWI(
            config,
            array_xy,
            receiver_xy=array_xy,
            inversion_mask=inversion_mask,
        )
        try:
            start = perf_counter()
            result = fwi.reconstruct(
                observed_by_frequency[frequency],
                frequency,
                initial_velocity=initial_velocity,
                max_iterations=max_iterations,
                background_velocity=cp0,
                weights=weights_by_frequency[frequency],
                verbose=True,
            )
            seconds = perf_counter() - start
        finally:
            fwi.close()

        velocity = np.asarray(result.velocity, dtype=float)
        thickness = _thickness_from_phase(velocity, thickness_curve, phase_curve)
        objectives = np.concatenate((prior_objectives, result.objective_history()))
        rmse = float(np.sqrt(np.mean(
            (thickness[analysis_mask] - true_thickness[analysis_mask]) ** 2
        )))
        centre_mm = float(thickness[centre] * 1e3)

        stage_velocity.append(velocity)
        stage_thickness.append(thickness)
        objective_histories.append(objectives)
        wall_times.append(seconds)
        centre_thickness_mm.append(centre_mm)
        rmse_mm.append(rmse * 1e3)

        print(
            f"{frequency/1e3:.0f} kHz stage complete: {objectives.size} total iterations, "
            f"wall time={seconds/60:.1f} min, centre={centre_mm:.3f} mm, "
            f"RMSE={rmse*1e3:.3f} mm"
        )
        if objectives.size:
            print(f"  final objective={objectives[-1]:.6e}")

        # The next frequency starts from the current reconstructed physical
        # thickness, not numerically identical velocity, because A0 is dispersive.
        initial_velocity = velocity

    centre_array = np.asarray(centre_thickness_mm)
    rmse_array = np.asarray(rmse_mm)
    wall_time_array = np.asarray(wall_times)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        gx=gx,
        gy=gy,
        frequencies_hz=fwi_frequencies,
        inversion_mask=inversion_mask,
        analysis_mask=analysis_mask,
        true_thickness=true_thickness,
        velocity=np.asarray(stage_velocity),
        thickness=np.asarray(stage_thickness),
        objective_35k=objective_histories[0],
        objective_46k=objective_histories[1],
        objective_60k=objective_histories[2],
        centre_thickness_mm=centre_array,
        rmse_mm=rmse_array,
        inversion_wall_time_s=wall_time_array,
        calibration_factor=calibration_q,
        calibration_valid=calibration_valid,
    )
    print(f"\nSaved {OUTPUT_FILE}")

    _plot_images(gx, gy, true_thickness, stage_thickness, fwi_frequencies, IMAGE_PLOT_FILE)
    print(f"Saved {IMAGE_PLOT_FILE}")
    _plot_profiles(gx, gy, true_thickness, stage_thickness, fwi_frequencies, PROFILE_PLOT_FILE)
    print(f"Saved {PROFILE_PLOT_FILE}")
    _plot_convergence(
        objective_histories,
        fwi_frequencies,
        centre_array,
        rmse_array,
        CONVERGENCE_PLOT_FILE,
    )
    print(f"Saved {CONVERGENCE_PLOT_FILE}")


if __name__ == "__main__":
    main()
