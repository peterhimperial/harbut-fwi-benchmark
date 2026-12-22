"""Shared production L-BFGS acoustic-FWI implementation.

Every case starts from the homogeneous 35 kHz model and uses the same
35 -> 60 kHz continuation, calibration, masks and optimiser settings.
Stages stop when the relative velocity update is small after a minimum number
of iterations, or when the robust L-BFGS line search cannot reduce the
objective. A generous iteration cap is retained as a safety limit and is
reported explicitly rather than silently labelled convergence.
"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from acoustic_fwi import AcousticFWI, FWIConfig, Grid2D
from .case import DEFAULT_CASE, remaining_thickness_xy
from .fwi_data import apply_path_calibration
from .fwi_reporting import stage_converged as reconstruction_converged
from .harbut_data import near_pair_taper
from .measurements import load_measurements
from .production_harbut import radial_mean
from . import fwi_support


WIDTHS_MM = (30, 40, 50, 60, 70, 80, 100, 120)
VALIDATE_80_AGAINST_PROCESSED = True
DEFECT_DEPTH = 4e-3
FREQUENCIES = np.asarray((35e3, 60e3), dtype=float)
MAX_ITERATIONS = {35e3: 30, 60e3: 60}

LBFGS_HISTORY_SIZE = 8
LINE_SEARCH_BACKTRACKS = 16
LINE_SEARCH_MIN_ALPHA = 1.0e-4
MAX_VELOCITY_STEP_FRACTION = 0.03
MINIMUM_ITERATIONS = 8
CONVERGENCE_RELATIVE_VELOCITY = 1.0e-6

OUTPUT_ROOT = Path("data/processed/resolution/fwi_lbfgs")
PLOT_ROOT = Path("data/processed/plots")
SUMMARY_FILE = OUTPUT_ROOT / "fwi_width_sweep.npz"
PERFORMANCE_PLOT_FILE = PLOT_ROOT / "fwi_width_sweep_performance.png"
PROFILE_PLOT_FILE = PLOT_ROOT / "fwi_width_sweep_profiles.png"


def _load_case_frequency_data(
    width_mm: int, measurement_path
) -> tuple[np.ndarray, np.ndarray]:
    measurement = load_measurements(measurement_path(width_mm))
    return measurement.exact_at(FREQUENCIES), measurement.array_xy_m


def load_calibration():
    """Load the saved per-path calibration at the production frequencies."""
    with np.load(fwi_support.CHECKPOINT_FILE,allow_pickle=False) as c:
        qall=np.asarray(c["calibration_factor"],complex)
        vall=np.asarray(c["calibration_valid"],bool)
        fall=np.asarray(c["calibration_frequencies_hz"],float)
        idx=[fwi_support.frequency_index(fall,float(f)) for f in FREQUENCIES]
        return qall[idx],vall[idx]


def _production_config(frequency: float):
    config, cp0, thickness_curve, phase_curve = fwi_support.make_config(frequency)
    return (
        replace(
            config,
            optimizer="lbfgs",
            lbfgs_history_size=LBFGS_HISTORY_SIZE,
            line_search_backtracks=LINE_SEARCH_BACKTRACKS,
            line_search_min_alpha=LINE_SEARCH_MIN_ALPHA,
            max_velocity_step_fraction=MAX_VELOCITY_STEP_FRACTION,
            minimum_iterations=MINIMUM_ITERATIONS,
            convergence_relative_velocity=CONVERGENCE_RELATIVE_VELOCITY,
        ),
        cp0,
        thickness_curve,
        phase_curve,
    )


def _run_case(
    width_mm: int,
    defect: np.ndarray,
    array_xy: np.ndarray,
    calibration_q: np.ndarray,
    calibration_valid: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    inversion_mask: np.ndarray,
    analysis_mask: np.ndarray,
    *,
    defect_depth: float = DEFECT_DEPTH,
    truth_evaluator=remaining_thickness_xy,
    output_root: Path = OUTPUT_ROOT,
):
    case = replace(
        DEFAULT_CASE,
        defect_width=width_mm * 1e-3,
        defect_depth=defect_depth,
    )
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    true_thickness = truth_evaluator(xx, yy, case, variant="defect")
    centre = np.unravel_index(np.argmin(np.hypot(xx, yy)), xx.shape)

    base_weights = near_pair_taper(
        array_xy,
        array_xy,
        inner_distance=fwi_support.NEAR_INNER_DISTANCE,
        outer_distance=fwi_support.NEAR_OUTER_DISTANCE,
    )

    observed_by_frequency: dict[float, np.ndarray] = {}
    weights_by_frequency: dict[float, np.ndarray] = {}
    for i, frequency in enumerate(FREQUENCIES):
        valid = calibration_valid[i]
        observed = apply_path_calibration(defect[i], calibration_q[i], valid)
        weights = base_weights.copy()
        weights[~valid] = 0.0
        observed_by_frequency[float(frequency)] = observed
        weights_by_frequency[float(frequency)] = weights

    stage_velocity = []
    stage_thickness = []
    objective_histories = []
    alpha_histories = []
    relative_change_histories = []
    line_search_histories = []
    stage_wall_time_s = []
    stage_centre_mm = []
    stage_rmse_mm = []
    stage_converged = []

    initial_velocity = None
    for stage_index, frequency_value in enumerate(FREQUENCIES):
        frequency = float(frequency_value)
        config, cp0, thickness_curve, phase_curve = _production_config(frequency)
        if stage_index == 0:
            initial_velocity = np.full((gx.size, gy.size), cp0, dtype=float)
            initial_velocity[~inversion_mask] = cp0
        else:
            previous_thickness = stage_thickness[-1].copy()
            previous_thickness[~inversion_mask] = DEFAULT_CASE.thickness
            initial_velocity = fwi_support.phase_from_thickness(
                previous_thickness, thickness_curve, phase_curve
            )
            initial_velocity[~inversion_mask] = cp0

        maximum_iterations = MAX_ITERATIONS[frequency]
        print(
            f"\n  {frequency/1e3:.0f} kHz: L-BFGS, max {maximum_iterations} iterations"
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
                max_iterations=maximum_iterations,
                background_velocity=cp0,
                weights=weights_by_frequency[frequency],
                verbose=True,
            )
            elapsed = perf_counter() - start
        finally:
            fwi.close()

        velocity = np.asarray(result.velocity, dtype=float)
        thickness = fwi_support.thickness_from_phase(
            velocity, thickness_curve, phase_curve
        )
        centre_mm = float(thickness[centre] * 1e3)
        rmse_mm = float(
            np.sqrt(np.mean((thickness[analysis_mask] - true_thickness[analysis_mask]) ** 2))
            * 1e3
        )
        converged = reconstruction_converged(
            result,
            minimum_iterations=MINIMUM_ITERATIONS,
            convergence_relative_velocity=CONVERGENCE_RELATIVE_VELOCITY,
        )

        stage_velocity.append(velocity)
        stage_thickness.append(thickness)
        objective_histories.append(result.objective_history())
        alpha_histories.append(np.asarray([row.alpha for row in result.history], dtype=float))
        relative_change_histories.append(
            np.asarray([row.relative_velocity_change for row in result.history], dtype=float)
        )
        line_search_histories.append(
            np.asarray([row.line_search_evaluations for row in result.history], dtype=int)
        )
        stage_wall_time_s.append(elapsed)
        stage_centre_mm.append(centre_mm)
        stage_rmse_mm.append(rmse_mm)
        stage_converged.append(converged)

        final_objective = objective_histories[-1][-1] if objective_histories[-1].size else np.nan
        print(
            f"  {frequency/1e3:.0f} kHz complete: iterations={len(result.history)}, "
            f"converged={converged}, objective={final_objective:.6e}, "
            f"centre={centre_mm:.3f} mm, RMSE={rmse_mm:.3f} mm, "
            f"wall={elapsed/60:.1f} min"
        )
        if not converged:
            print(
                "  WARNING: iteration cap reached while objective was still reducible; "
                "this stage is not labelled converged."
            )

    final_thickness = stage_thickness[-1]
    true_centre = float(true_thickness[centre])
    reconstructed_centre = float(final_thickness[centre])
    recovered_depth_fraction = (
        DEFAULT_CASE.thickness - reconstructed_centre
    ) / defect_depth

    # Each gradient evaluation includes one forward and one adjoint solve.  Each
    # line-search evaluation is forward-only, and reconstruct() performs one
    # additional final forward prediction at the end of every frequency stage.
    gradient_evaluations = np.asarray([len(x) for x in objective_histories], dtype=int)
    line_search_evaluations = np.asarray(
        [int(np.sum(x)) for x in line_search_histories], dtype=int
    )
    final_forward_evaluations = np.ones(FREQUENCIES.size, dtype=int)
    model_factorizations = (
        gradient_evaluations + line_search_evaluations + final_forward_evaluations
    )

    # Preserve the established detailed-output filename. The freezing layer
    # contains the historical depth-case mapping explicitly.
    output_file = output_root / f"w{width_mm:03d}_d4_fwi_lbfgs.npz"
    np.savez_compressed(
        output_file,
        width_m=np.asarray(width_mm * 1e-3),
        defect_depth_m=np.asarray(defect_depth),
        frequencies_hz=FREQUENCIES,
        gx=gx,
        gy=gy,
        inversion_mask=inversion_mask,
        analysis_mask=analysis_mask,
        true_thickness=true_thickness,
        velocity=np.asarray(stage_velocity),
        thickness=np.asarray(stage_thickness),
        centre_thickness_mm=np.asarray(stage_centre_mm),
        rmse_mm=np.asarray(stage_rmse_mm),
        stage_converged=np.asarray(stage_converged, dtype=bool),
        stage_wall_time_s=np.asarray(stage_wall_time_s),
        gradient_evaluations=gradient_evaluations,
        line_search_evaluations=line_search_evaluations,
        final_forward_evaluations=final_forward_evaluations,
        model_factorizations=model_factorizations,
        objective_35k=objective_histories[0],
        objective_60k=objective_histories[1],
        alpha_35k=alpha_histories[0],
        alpha_60k=alpha_histories[1],
        relative_change_35k=relative_change_histories[0],
        relative_change_60k=relative_change_histories[1],
        calibration_factor=calibration_q,
        calibration_valid=calibration_valid,
    )

    cp60 = _production_config(60e3)[1]
    wavelength60 = cp60 / 60e3
    return {
        "width_mm": float(width_mm),
        "wavelength60_m": float(wavelength60),
        "true_centre_m": true_centre,
        "reconstructed_centre_m": reconstructed_centre,
        "recovered_depth_fraction": float(recovered_depth_fraction),
        "rmse_m": float(stage_rmse_mm[-1] * 1e-3),
        "all_stages_converged": bool(np.all(stage_converged)),
        "wall_time_s": float(np.sum(stage_wall_time_s)),
        "gradient_evaluations": int(np.sum(gradient_evaluations)),
        "line_search_evaluations": int(np.sum(line_search_evaluations)),
        "final_forward_evaluations": int(np.sum(final_forward_evaluations)),
        "model_factorizations": int(np.sum(model_factorizations)),
        "gx": gx,
        "gy": gy,
        "true_thickness": true_thickness,
        "final_thickness": final_thickness,
        "output_file": output_file,
    }


def _plot_results(
    results,
    performance_plot_file: Path = PERFORMANCE_PLOT_FILE,
    profile_plot_file: Path = PROFILE_PLOT_FILE,
) -> None:
    widths_mm = np.asarray([r["width_mm"] for r in results])
    wavelength = float(results[0]["wavelength60_m"])
    x = widths_mm * 1e-3 / wavelength
    centre_mm = np.asarray([r["reconstructed_centre_m"] for r in results]) * 1e3
    depth_recovery = np.asarray([r["recovered_depth_fraction"] for r in results]) * 100.0

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 8), constrained_layout=True)
    axes[0].plot(x, centre_mm, marker="o", label="acoustic FWI")
    axes[0].axhline(6.0, linestyle="--", linewidth=1.0, label="true centre")
    axes[0].set_xlabel(r"defect width / $\lambda_{60}$")
    axes[0].set_ylabel("centre remaining thickness (mm)")
    axes[0].legend()
    axes[1].plot(x, depth_recovery, marker="o")
    axes[1].axhline(100.0, linestyle="--", linewidth=1.0)
    axes[1].set_xlabel(r"defect width / $\lambda_{60}$")
    axes[1].set_ylabel("recovered wall-loss depth (%)")
    performance_plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(performance_plot_file, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    first = results[0]
    radius, true_profile = radial_mean(
        first["gx"], first["gy"], first["true_thickness"], dr=fwi_support.GRID_SPACING
    )
    # Each width has a different true profile, so plot reconstructed profiles and
    # use thin dotted true profiles with matching width labels.
    for result in results:
        radius, reconstructed = radial_mean(
            result["gx"], result["gy"], result["final_thickness"], dr=fwi_support.GRID_SPACING
        )
        _, true_profile = radial_mean(
            result["gx"], result["gy"], result["true_thickness"], dr=fwi_support.GRID_SPACING
        )
        selected = radius <= 160e-3
        label = f"W={result['width_mm']:.0f} mm"
        ax.plot(radius[selected] * 1e3, reconstructed[selected] * 1e3, label=label)
        ax.plot(radius[selected] * 1e3, true_profile[selected] * 1e3, ":", linewidth=0.8)
    ax.set_xlim(0.0, 160.0)
    ax.set_ylim(fwi_support.MINIMUM_THICKNESS * 1e3, DEFAULT_CASE.thickness * 1e3 + 0.15)
    ax.set_xlabel("radius (mm)")
    ax.set_ylabel("remaining thickness (mm)")
    ax.set_title("Acoustic-FWI radial profiles (dotted: true)")
    ax.legend(ncol=2)
    profile_plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(profile_plot_file, dpi=180)
    plt.close(fig)


def run_axisymmetric_cases(
    *,
    widths_mm=WIDTHS_MM,
    defect_depth: float = DEFECT_DEPTH,
    measurement_path=lambda width_mm: Path("data/measurements/width")
    / f"w{width_mm:03d}_d4.npz",
    truth_evaluator=remaining_thickness_xy,
    output_root: Path = OUTPUT_ROOT,
    plot_root: Path = PLOT_ROOT,
    summary_file: Path = SUMMARY_FILE,
    performance_plot_file: Path = PERFORMANCE_PLOT_FILE,
    profile_plot_file: Path = PROFILE_PLOT_FILE,
    validate_80_against_processed: bool = VALIDATE_80_AGAINST_PROCESSED,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    plot_root.mkdir(parents=True, exist_ok=True)

    checkpoint = np.load(fwi_support.CHECKPOINT_FILE, allow_pickle=False)
    calibration_q_all = np.asarray(checkpoint["calibration_factor"], dtype=np.complex128)
    calibration_valid_all = np.asarray(checkpoint["calibration_valid"], dtype=bool)
    calibration_frequencies = np.asarray(
        checkpoint["calibration_frequencies_hz"], dtype=float
    )
    calibration_indices = [
        fwi_support.frequency_index(calibration_frequencies, float(f))
        for f in FREQUENCIES
    ]
    calibration_q = calibration_q_all[calibration_indices]
    calibration_valid = calibration_valid_all[calibration_indices]

    processed = np.load(fwi_support.PROCESSED_FILE, allow_pickle=False)
    reference_array_xy = np.asarray(processed["array_xy"], dtype=float)
    processed_frequencies = np.asarray(processed["frequencies_hz"], dtype=float)
    processed_defect = np.asarray(processed["defect"], dtype=np.complex128)

    grid = Grid2D.from_config(
        FWIConfig(
            nx=fwi_support.GRID_POINTS,
            ny=fwi_support.GRID_POINTS,
            spacing=fwi_support.GRID_SPACING,
            pml_cells=fwi_support.PML_CELLS,
        )
    )
    gx, gy = grid.x, grid.y
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    inversion_radius = (
        DEFAULT_CASE.array_radius
        - fwi_support.INVERSION_EDGE_MARGIN_CELLS * fwi_support.GRID_SPACING
    )
    inversion_mask = np.hypot(xx, yy) <= inversion_radius
    analysis_mask = np.hypot(xx, yy) <= 0.75 * DEFAULT_CASE.array_radius

    cp60 = _production_config(60e3)[1]
    wavelength60 = cp60 / 60e3
    print(
        f"Production acoustic-FWI width sweep: L-BFGS, {fwi_support.GRID_POINTS} x "
        f"{fwi_support.GRID_POINTS}, dx={fwi_support.GRID_SPACING*1e3:.1f} mm"
    )
    print(
        f"60 kHz cp0={cp60:.3f} m/s, lambda={wavelength60*1e3:.3f} mm; "
        f"widths={widths_mm}"
    )

    results = []
    for width_mm in widths_mm:
        print("\n" + "=" * 78)
        print(f"W={width_mm} mm = {width_mm*1e-3/wavelength60:.3f} lambda_60")
        defect, array_xy = _load_case_frequency_data(width_mm, measurement_path)
        if not np.allclose(array_xy, reference_array_xy, rtol=0.0, atol=0.0):
            raise ValueError(f"W={width_mm}: array coordinates differ from calibration")
        if width_mm == 80 and validate_80_against_processed:
            # The 80 mm raw-history path must reproduce the already validated
            # processed matrices exactly.  This guards the Fourier sign, source
            # ordering and axisymmetric expansion used by the weekend sweep.
            reference = np.empty_like(defect)
            for i, frequency in enumerate(FREQUENCIES):
                j = fwi_support.frequency_index(processed_frequencies, float(frequency))
                reference[i] = processed_defect[j]
            denom = max(float(np.linalg.norm(reference)), np.finfo(float).tiny)
            relative = float(np.linalg.norm(defect - reference) / denom)
            print(f"  raw-to-processed 80 mm data check: relative error={relative:.3e}")
            if relative > 1.0e-12:
                raise ValueError(
                    "80 mm raw frequency extraction does not reproduce validated processed data"
                )
        result = _run_case(
            width_mm,
            defect,
            array_xy,
            calibration_q,
            calibration_valid,
            gx,
            gy,
            inversion_mask,
            analysis_mask,
            defect_depth=defect_depth,
            truth_evaluator=truth_evaluator,
            output_root=output_root,
        )
        results.append(result)
        print(
            f"  final centre={result['reconstructed_centre_m']*1e3:.3f} mm "
            f"(true {result['true_centre_m']*1e3:.3f}), "
            f"depth recovery={100*result['recovered_depth_fraction']:.1f}%, "
            f"all stages converged={result['all_stages_converged']}, "
            f"time={result['wall_time_s']/60:.1f} min"
        )
        print(f"  saved {result['output_file']}")

    widths_mm = np.asarray([r["width_mm"] for r in results])
    widths_over_lambda = widths_mm * 1e-3 / wavelength60
    np.savez_compressed(
        summary_file,
        widths_mm=widths_mm,
        widths_over_lambda=widths_over_lambda,
        frequency_hz=np.asarray(60e3),
        wavelength_m=np.asarray(wavelength60),
        true_centre_thickness_m=np.asarray([r["true_centre_m"] for r in results]),
        reconstructed_centre_thickness_m=np.asarray(
            [r["reconstructed_centre_m"] for r in results]
        ),
        recovered_depth_fraction=np.asarray(
            [r["recovered_depth_fraction"] for r in results]
        ),
        rmse_m=np.asarray([r["rmse_m"] for r in results]),
        all_stages_converged=np.asarray(
            [r["all_stages_converged"] for r in results], dtype=bool
        ),
        wall_time_s=np.asarray([r["wall_time_s"] for r in results]),
        gradient_evaluations=np.asarray(
            [r["gradient_evaluations"] for r in results], dtype=int
        ),
        line_search_evaluations=np.asarray(
            [r["line_search_evaluations"] for r in results], dtype=int
        ),
        final_forward_evaluations=np.asarray(
            [r["final_forward_evaluations"] for r in results], dtype=int
        ),
        model_factorizations=np.asarray(
            [r["model_factorizations"] for r in results], dtype=int
        ),
    )
    print(f"\nSaved {summary_file}")
    _plot_results(results, performance_plot_file, profile_plot_file)
    print(f"Saved {performance_plot_file}")
    print(f"Saved {profile_plot_file}")

    unconverged = [
        int(r["width_mm"]) for r in results if not r["all_stages_converged"]
    ]
    if unconverged:
        print(
            "WARNING: the following widths hit an iteration cap before all stages "
            f"converged: {unconverged}"
        )
    else:
        print("All frequency stages for all widths stopped by the robust convergence search.")
