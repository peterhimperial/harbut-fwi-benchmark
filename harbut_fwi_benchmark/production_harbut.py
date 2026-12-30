"""Shared 60 kHz iterative-HARBUT production implementation.

The axisymmetric measurement files are read from ``data/measurements`` and the
common homogeneous measurement is reused for every case.

For each width this script:

1. extracts the 60 kHz complex field and a procHistTt-style 50 kHz arrival delay;
2. expands the one-shot axisymmetric profile to the full 256 x 256 matrix;
3. runs the density-paper-style 10-iteration regularised ray tomography background at 50 kHz;
4. maps that ray tomography thickness background to 60 kHz A0 phase velocity;
5. calibrates the 60 kHz FE field to the homogeneous HARBUT Green field;
6. runs eight iterative HARBUT stages at 60 kHz;
7. writes per-case data plus arrival-time, resolution and radial-profile figures.

The ray tomography background uses the density-paper-style dispersion-corrected arrival
measurement from the existing 50 kHz Hann-pulse FE data.  Only its inferred
thickness is carried to 60 kHz; the HARBUT waveform inversion itself uses the
60 kHz complex data throughout.
"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import harbut
from harbut import guided_wave as gw

from harbut_fwi_benchmark.arrival_times import dispersion_corrected_threshold_arrival_times
from harbut_fwi_benchmark.brt_background import (
    DEFAULT_TAPER_END_FRACTION,
    DEFAULT_TAPER_START_FRACTION,
    condition_brt_background,
)
from harbut_fwi_benchmark.axisymmetry import axisymmetric_profile, expand_circulant_profile
from harbut_fwi_benchmark.case import DEFAULT_CASE, remaining_thickness_xy, tomography_grid
from harbut_fwi_benchmark.fwi_data import calibrate_homogeneous_paths
from harbut_fwi_benchmark.harbut_data import (
    complex_relative_rms,
    convergence_q,
    homogeneous_incident_field,
    near_pair_taper,
)
from harbut_fwi_benchmark.measurements import load_measurements

# Widths already generated for the elastic resolution sweep.  The 80 mm case
# is the original benchmark and therefore lives in a different input directory.
WIDTHS_MM = (30, 40, 50, 60, 70, 80, 100, 120)
DEFECT_DEPTH = 4e-3

PLOT_ROOT = Path("data/processed/plots")
OUTPUT_ROOT = Path("data/processed/resolution/harbut60")
SUMMARY_FILE = OUTPUT_ROOT / "harbut60_width_sweep.npz"
RESOLUTION_PLOT_FILE = PLOT_ROOT / "harbut60_width_sweep_resolution.png"
PROFILE_PLOT_FILE = PLOT_ROOT / "harbut60_width_sweep_profiles.png"
ARRIVAL_PLOT_FILE = PLOT_ROOT / "harbut60_width_sweep_arrivals.png"

# Headline comparison frequency.  The lower FWI frequencies are continuation
# frequencies; 60 kHz sets the final spatial bandwidth for the controlled test.
HARBUT_FREQUENCY = 60e3
RAY_TOMOGRAPHY_FREQUENCY = DEFAULT_CASE.ray_tomography_frequency
BRT_RESYNTHESIS_BAND = DEFAULT_CASE.brt_resynthesis_band
BRT_ARRIVAL_METHOD = "threshold"

# Established HARBUT settings from the validated 50 kHz workflow.
RAY_TOMOGRAPHY_GRID_SPACING = 4e-3
RAY_TOMOGRAPHY_GRID_EXTENT = 1.1 * DEFAULT_CASE.array_radius
RAY_TOMOGRAPHY_ITERATIONS = 10
RAY_TOMOGRAPHY_GRADIENT_SCALE = 2.0
RAY_TOMOGRAPHY_TV_WEIGHT = 0.0
RAY_TOMOGRAPHY_FIRST_WEIGHT_RMS_SCALE = 1.8e-3
RAY_TOMOGRAPHY_SECOND_WEIGHT_RMS_SCALE = 1.8e-4
RAY_TOMOGRAPHY_THICKNESS_BOUNDS = (5.5e-3, 10.5e-3)
RAY_TOMOGRAPHY_TAPER_START_FRACTION = DEFAULT_TAPER_START_FRACTION
RAY_TOMOGRAPHY_TAPER_END_FRACTION = DEFAULT_TAPER_END_FRACTION

HARBUT_GRID_SPACING = 4e-3
HARBUT_GRID_EXTENT = 1.2 * DEFAULT_CASE.array_radius
# Use only the transmission-side object-wavenumber support for the elastic-data
# benchmark. The taper starts below the transmission/reflection boundary and
# reaches zero at K/k0 = sqrt(2), corresponding to a 90 degree scattering angle.
K_LIMITS = (1.30, math.sqrt(2.0))
N_STAGES = 8
SMOOTHING_SIGMA_WAVELENGTHS = 0.5
MINIMUM_THICKNESS = 4.5e-3
DAMAGE_THRESHOLD_FRACTION = 0.05
DISPERSION_LOOKUP_POINTS = 1001
STRAIGHT_RAY_LINE_SAMPLES = 2001

NEAR_INNER_DISTANCE = 0.05 * DEFAULT_CASE.array_radius
NEAR_OUTER_DISTANCE = 0.10 * DEFAULT_CASE.array_radius
INTERIOR_TAPER_START = 0.75 * DEFAULT_CASE.array_radius
INTERIOR_TAPER_END = 0.85 * DEFAULT_CASE.array_radius

def _material_kwargs() -> dict[str, float]:
    return {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }


def _case_path(width_mm: int) -> Path:
    return Path("data/measurements/width") / f"w{width_mm:03d}_d4.npz"


def _homogeneous_path() -> Path:
    return Path("data/measurements/homogeneous.npz")


def _load_measurement(path: Path):
    measurement = load_measurements(path)
    return (
        measurement.exact_at([HARBUT_FREQUENCY])[0],
        measurement.band_frequencies_hz,
        measurement.field_band,
        measurement.source_indices,
        measurement.array_xy_m,
    )


def _expand_axisymmetric(data: np.ndarray, source_indices: np.ndarray) -> np.ndarray:
    profile = axisymmetric_profile(data, source_indices, enforce_reciprocity=True)
    return expand_circulant_profile(profile)


def _dispersion_lookup(frequency: float, lo: float, hi: float, n: int = DISPERSION_LOOKUP_POINTS):
    thickness = np.linspace(lo, hi, n)
    phase, group = gw.velocities(frequency, thickness, "A0", **_material_kwargs())
    phase = np.asarray(phase, dtype=float)
    group = np.asarray(group, dtype=float)
    if not np.all(np.isfinite(phase)) or not np.all(np.isfinite(group)):
        raise RuntimeError("A0 dispersion lookup contains non-finite values")
    return thickness, phase, group


def _phase_from_thickness(field: np.ndarray, thickness_curve: np.ndarray, phase_curve: np.ndarray) -> np.ndarray:
    field = np.asarray(field, dtype=float)
    clipped = np.clip(field, thickness_curve[0], thickness_curve[-1])
    return np.interp(clipped, thickness_curve, phase_curve)


def _thickness_from_phase(field: np.ndarray, thickness_curve: np.ndarray, phase_curve: np.ndarray) -> np.ndarray:
    field = np.asarray(field, dtype=float)
    if phase_curve[0] < phase_curve[-1]:
        xp, fp = phase_curve, thickness_curve
    else:
        xp, fp = phase_curve[::-1], thickness_curve[::-1]
    result = np.interp(field, xp, fp, left=fp[0], right=fp[-1])
    result[~np.isfinite(field)] = DEFAULT_CASE.thickness
    return result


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


def radial_mean(gx: np.ndarray, gy: np.ndarray, field: np.ndarray, *, dr: float):
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    field = np.asarray(field, dtype=float)
    edges = np.arange(0.0, DEFAULT_CASE.array_radius + 2.0 * dr, dr)
    centres = 0.5 * (edges[:-1] + edges[1:])
    radial = np.full(centres.shape, np.nan, dtype=float)
    for i in range(centres.size):
        selected = (
            (radius >= edges[i])
            & (radius < edges[i + 1])
            & np.isfinite(field)
        )
        if np.any(selected):
            radial[i] = np.mean(field[selected])
    return centres, radial


def _straight_ray_delay_matrix(
    case, array_xy: np.ndarray, *, thickness_bounds=RAY_TOMOGRAPHY_THICKNESS_BOUNDS
) -> np.ndarray:
    """Straight-ray A0 group-delay reference for the known axisymmetric model."""
    thickness_curve, _, group_curve = _dispersion_lookup(
        RAY_TOMOGRAPHY_FREQUENCY, thickness_bounds[0], thickness_bounds[1]
    )
    _, cg0 = gw.velocities(
        RAY_TOMOGRAPHY_FREQUENCY, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
    )
    cg0 = float(np.asarray(cg0))

    source = np.asarray(array_xy[0], dtype=float)
    u = np.linspace(0.0, 1.0, STRAIGHT_RAY_LINE_SAMPLES)
    profile = np.full(array_xy.shape[0], np.nan, dtype=float)
    for receiver_index, receiver in enumerate(np.asarray(array_xy, dtype=float)):
        length = float(np.linalg.norm(receiver - source))
        if length == 0.0:
            continue
        xy = source[None, :] + u[:, None] * (receiver - source)[None, :]
        thickness = remaining_thickness_xy(
            xy[:, 0], xy[:, 1], case, variant="defect"
        )
        thickness = np.clip(
            thickness, thickness_curve[0], thickness_curve[-1]
        )
        cg = np.interp(thickness, thickness_curve, group_curve)
        profile[receiver_index] = np.trapezoid(
            1.0 / cg - 1.0 / cg0, u * length
        )

    # The benchmark defects are axisymmetric, so the source-0 profile defines
    # the complete receiver-by-source straight-ray reference matrix.
    return expand_circulant_profile(profile)


def _source0_half_profile(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Source-0 values from zero to diametric source-receiver separation."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("arrival-time matrix must be square")
    n = matrix.shape[0]
    if n % 2:
        raise ValueError("arrival-time plot requires an even transducer count")
    receiver_indices = np.arange(n // 2 + 1)
    separation_deg = 360.0 * receiver_indices / n
    return separation_deg, matrix[receiver_indices, 0]


def _run_ray_tomography(
    group_delay: np.ndarray,
    array_xy: np.ndarray,
    *,
    thickness_bounds=RAY_TOMOGRAPHY_THICKNESS_BOUNDS,
):
    gx, gy = tomography_grid(
        DEFAULT_CASE, spacing=RAY_TOMOGRAPHY_GRID_SPACING, extent=RAY_TOMOGRAPHY_GRID_EXTENT
    )
    _, cg50 = gw.velocities(
        RAY_TOMOGRAPHY_FREQUENCY, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
    )
    cg50 = float(np.asarray(cg50))

    finite_delay = group_delay[np.isfinite(group_delay)]
    if finite_delay.size == 0:
        raise ValueError("Ray tomography delay matrix contains no finite measurements")
    delay_rms = float(np.sqrt(np.mean(finite_delay**2)))
    first_weight = RAY_TOMOGRAPHY_FIRST_WEIGHT_RMS_SCALE * delay_rms
    second_weight = RAY_TOMOGRAPHY_SECOND_WEIGHT_RMS_SCALE * delay_rms

    start = perf_counter()
    raw_group_velocity = np.asarray(
        harbut.tft_reconstruct(
            group_delay,
            cg50,
            array_xy,
            array_xy,
            gx,
            gy,
            n_iterations=RAY_TOMOGRAPHY_ITERATIONS,
            gradient_scale=RAY_TOMOGRAPHY_GRADIENT_SCALE,
            tv_weight=RAY_TOMOGRAPHY_TV_WEIGHT,
            first_weight=first_weight,
            second_weight=second_weight,
        ),
        dtype=float,
    )
    elapsed = perf_counter() - start

    thickness_curve, _, group_curve = _dispersion_lookup(
        RAY_TOMOGRAPHY_FREQUENCY, thickness_bounds[0], thickness_bounds[1]
    )
    group_velocity, thickness, _, clipped = condition_brt_background(
        raw_group_velocity,
        gx,
        gy,
        thickness_curve=thickness_curve,
        group_velocity_curve=group_curve,
        nominal_thickness=DEFAULT_CASE.thickness,
        array_radius=DEFAULT_CASE.array_radius,
        taper_start_fraction=RAY_TOMOGRAPHY_TAPER_START_FRACTION,
        taper_end_fraction=RAY_TOMOGRAPHY_TAPER_END_FRACTION,
    )
    print(
        f"  Ray tomography: delay RMS={delay_rms*1e6:.3f} us, "
        f"first={first_weight:.3e}, second={second_weight:.3e}, "
        f"clipped={clipped.sum()}/{clipped.size}, "
        f"outer taper={RAY_TOMOGRAPHY_TAPER_START_FRACTION:.3f}--"
        f"{RAY_TOMOGRAPHY_TAPER_END_FRACTION:.3f} R"
    )
    return gx, gy, thickness, group_velocity, elapsed


def _run_harbut_case(
    width_mm: int,
    calibrated_total: np.ndarray,
    group_delay: np.ndarray,
    array_xy: np.ndarray,
    calibrated_homogeneous: np.ndarray,
    theoretical_incident: np.ndarray,
    calibration_factor: np.ndarray,
    calibration_valid: np.ndarray,
    data_taper: np.ndarray,
    calibration_error: float,
    *,
    defect_depth: float = DEFECT_DEPTH,
    truth_evaluator=remaining_thickness_xy,
    output_root: Path = OUTPUT_ROOT,
    minimum_thickness: float = MINIMUM_THICKNESS,
    ray_tomography_thickness_bounds=RAY_TOMOGRAPHY_THICKNESS_BOUNDS,
    k_limits=K_LIMITS,
    brt_threshold_delay: np.ndarray | None = None,
    brt_cog_delay: np.ndarray | None = None,
    brt_straight_ray_delay: np.ndarray | None = None,
):
    case = replace(
        DEFAULT_CASE,
        defect_width=width_mm * 1e-3,
        defect_depth=defect_depth,
    )

    # Low-spatial-frequency background from the density-paper-style 50 kHz
    # dispersion-corrected ray tomography.  Carry thickness, not phase
    # velocity, into the 60 kHz HARBUT stage.
    (
        ray_tomography_gx,
        ray_tomography_gy,
        ray_tomography_thickness,
        ray_tomography_group_velocity,
        ray_tomography_time,
    ) = _run_ray_tomography(
        group_delay, array_xy, thickness_bounds=ray_tomography_thickness_bounds
    )

    thickness_curve, phase_curve, _ = _dispersion_lookup(
        HARBUT_FREQUENCY, minimum_thickness, DEFAULT_CASE.thickness
    )
    cp0 = float(
        np.asarray(
            gw.velocities(
                HARBUT_FREQUENCY,
                DEFAULT_CASE.thickness,
                "A0",
                **_material_kwargs(),
            )[0]
        )
    )
    background_thickness = np.where(
        np.isfinite(ray_tomography_thickness), ray_tomography_thickness, DEFAULT_CASE.thickness
    )
    background_thickness = np.clip(
        background_thickness, minimum_thickness, DEFAULT_CASE.thickness
    )
    background_phase = _phase_from_thickness(
        background_thickness, thickness_curve, phase_curve
    )

    harbut_data = calibrated_total * data_taper
    harbut_data[~np.isfinite(harbut_data)] = 0.0

    gx, gy = tomography_grid(
        DEFAULT_CASE, spacing=HARBUT_GRID_SPACING, extent=HARBUT_GRID_EXTENT
    )
    output_taper = _interior_taper(gx, gy)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    analysis_mask = output_taper >= (1.0 - 1e-12)
    centre = np.unravel_index(np.argmin(radius), radius.shape)
    true_thickness = truth_evaluator(xx, yy, case, variant="defect")

    wavelength = cp0 / HARBUT_FREQUENCY
    sigma_m = SMOOTHING_SIGMA_WAVELENGTHS * wavelength
    sigma_cells = sigma_m / HARBUT_GRID_SPACING

    thickness_stages = np.empty((N_STAGES, gx.size, gy.size), dtype=float)
    q_history = np.full(N_STAGES, np.nan, dtype=float)
    rmse_history = np.full(N_STAGES, np.nan, dtype=float)
    centre_history = np.full(N_STAGES, np.nan, dtype=float)
    wall_time_history = np.zeros(N_STAGES, dtype=float)

    start = perf_counter()
    phase_velocity, _, _ = harbut.reconstruct(
        harbut_data,
        HARBUT_FREQUENCY,
        cp0,
        array_xy,
        array_xy,
        gx,
        gy,
        k_limits,
        background_velocity=background_phase,
        background_gx=ray_tomography_gx,
        background_gy=ray_tomography_gy,
    )
    wall_time_history[0] = perf_counter() - start
    phase_velocity = np.asarray(phase_velocity, dtype=float)
    phase_velocity = phase_velocity * output_taper + cp0 * (1.0 - output_taper)
    previous = _thickness_from_phase(phase_velocity, thickness_curve, phase_curve)
    previous = np.clip(previous, minimum_thickness, DEFAULT_CASE.thickness)
    thickness_stages[0] = previous
    centre_history[0] = previous[centre]
    rmse_history[0] = np.sqrt(
        np.mean((previous[analysis_mask] - true_thickness[analysis_mask]) ** 2)
    )

    print(
        f"  stage 1: centre={centre_history[0]*1e3:.3f} mm, "
        f"RMSE={rmse_history[0]*1e3:.3f} mm, "
        f"time={wall_time_history[0]:.2f} s"
    )

    for stage_number in range(2, N_STAGES + 1):
        smoothed = gaussian_filter(previous, sigma=sigma_cells, mode="nearest")
        smoothed = np.clip(smoothed, minimum_thickness, DEFAULT_CASE.thickness)
        background_phase = _phase_from_thickness(
            smoothed, thickness_curve, phase_curve
        )

        start = perf_counter()
        phase_velocity, _, _ = harbut.reconstruct(
            harbut_data,
            HARBUT_FREQUENCY,
            cp0,
            array_xy,
            array_xy,
            gx,
            gy,
            k_limits,
            background_velocity=background_phase,
            background_gx=gx,
            background_gy=gy,
        )
        elapsed = perf_counter() - start
        phase_velocity = np.asarray(phase_velocity, dtype=float)
        phase_velocity = phase_velocity * output_taper + cp0 * (1.0 - output_taper)
        updated = _thickness_from_phase(
            phase_velocity, thickness_curve, phase_curve
        )
        updated = np.clip(updated, minimum_thickness, DEFAULT_CASE.thickness)

        index = stage_number - 1
        q_history[index] = convergence_q(
            updated,
            previous,
            analysis_mask,
            DEFAULT_CASE.thickness,
            damage_threshold_fraction=DAMAGE_THRESHOLD_FRACTION,
        )
        rmse_history[index] = np.sqrt(
            np.mean((updated[analysis_mask] - true_thickness[analysis_mask]) ** 2)
        )
        centre_history[index] = updated[centre]
        wall_time_history[index] = elapsed
        thickness_stages[index] = updated
        previous = updated

        print(
            f"  stage {stage_number}: Q={q_history[index]:.3g}, "
            f"centre={centre_history[index]*1e3:.3f} mm, "
            f"RMSE={rmse_history[index]*1e3:.3f} mm, time={elapsed:.2f} s"
        )

    final = thickness_stages[-1]
    true_centre = float(true_thickness[centre])
    reconstructed_centre = float(final[centre])
    centre_error = reconstructed_centre - true_centre
    recovered_depth_fraction = (
        (DEFAULT_CASE.thickness - reconstructed_centre) / defect_depth
    )

    depth_tag = f"{defect_depth * 1e3:g}"
    output_file = output_root / f"w{width_mm:03d}_d{depth_tag}_harbut60.npz"
    save_data = dict(
        width_m=np.asarray(width_mm * 1e-3),
        defect_depth_m=np.asarray(defect_depth),
        frequency_hz=np.asarray(HARBUT_FREQUENCY),
        nominal_phase_velocity=np.asarray(cp0),
        wavelength_m=np.asarray(wavelength),
        gx=gx,
        gy=gy,
        true_thickness=true_thickness,
        thickness_stages=thickness_stages,
        centre_thickness_history=centre_history,
        rmse_history=rmse_history,
        q_history=q_history,
        harbut_wall_time_history_s=wall_time_history,
        ray_tomography_wall_time_s=np.asarray(ray_tomography_time),
        ray_tomography_gx=ray_tomography_gx,
        ray_tomography_gy=ray_tomography_gy,
        ray_tomography_thickness=ray_tomography_thickness,
        ray_tomography_group_velocity=ray_tomography_group_velocity,
        ray_tomography_delay_s=np.asarray(group_delay, dtype=float),
        ray_tomography_iterations=np.asarray(RAY_TOMOGRAPHY_ITERATIONS),
        ray_tomography_gradient_scale=np.asarray(RAY_TOMOGRAPHY_GRADIENT_SCALE),
        ray_tomography_first_weight_rms_scale=np.asarray(RAY_TOMOGRAPHY_FIRST_WEIGHT_RMS_SCALE),
        ray_tomography_second_weight_rms_scale=np.asarray(RAY_TOMOGRAPHY_SECOND_WEIGHT_RMS_SCALE),
        ray_tomography_taper_start_fraction=np.asarray(RAY_TOMOGRAPHY_TAPER_START_FRACTION),
        ray_tomography_taper_end_fraction=np.asarray(RAY_TOMOGRAPHY_TAPER_END_FRACTION),
        brt_arrival_method=np.asarray(BRT_ARRIVAL_METHOD),
        brt_arrival_threshold=np.asarray(DEFAULT_CASE.brt_arrival_threshold),
        calibrated_homogeneous=calibrated_homogeneous,
        theoretical_incident=theoretical_incident,
        calibration_factor=calibration_factor,
        calibration_valid=calibration_valid,
        calibration_relative_rms=np.asarray(calibration_error),
        output_taper=output_taper,
        analysis_mask=analysis_mask,
        smoothing_sigma_m=np.asarray(sigma_m),
        smoothing_sigma_cells=np.asarray(sigma_cells),
    )
    if brt_threshold_delay is not None:
        save_data["brt_threshold_delay_s"] = np.asarray(
            brt_threshold_delay, dtype=float
        )
    if brt_cog_delay is not None:
        save_data["brt_cog_delay_s"] = np.asarray(brt_cog_delay, dtype=float)
    if brt_straight_ray_delay is not None:
        save_data["brt_straight_ray_delay_s"] = np.asarray(
            brt_straight_ray_delay, dtype=float
        )
    np.savez_compressed(output_file, **save_data)

    return {
        "width_mm": float(width_mm),
        "wavelength_m": wavelength,
        "true_centre_m": true_centre,
        "reconstructed_centre_m": reconstructed_centre,
        "centre_error_m": centre_error,
        "recovered_depth_fraction": recovered_depth_fraction,
        "rmse_m": float(rmse_history[-1]),
        "q": float(q_history[-1]),
        "ray_tomography_time_s": float(ray_tomography_time),
        "harbut_time_s": float(np.sum(wall_time_history)),
        "gx": gx,
        "gy": gy,
        "true_thickness": true_thickness,
        "final_thickness": final,
        "ray_tomography_delay_s": np.asarray(group_delay, dtype=float),
        "brt_threshold_delay_s": (
            None
            if brt_threshold_delay is None
            else np.asarray(brt_threshold_delay, dtype=float)
        ),
        "brt_cog_delay_s": (
            None
            if brt_cog_delay is None
            else np.asarray(brt_cog_delay, dtype=float)
        ),
        "brt_straight_ray_delay_s": (
            None
            if brt_straight_ray_delay is None
            else np.asarray(brt_straight_ray_delay, dtype=float)
        ),
        "output_file": output_file,
    }


def run_axisymmetric_cases(
    *,
    widths_mm=WIDTHS_MM,
    defect_depth: float = DEFECT_DEPTH,
    measurement_path=_case_path,
    truth_evaluator=remaining_thickness_xy,
    output_root: Path = OUTPUT_ROOT,
    plot_root: Path = PLOT_ROOT,
    summary_file: Path = SUMMARY_FILE,
    resolution_plot_file: Path = RESOLUTION_PLOT_FILE,
    profile_plot_file: Path = PROFILE_PLOT_FILE,
    arrival_plot_file: Path = ARRIVAL_PLOT_FILE,
    minimum_thickness: float = MINIMUM_THICKNESS,
    ray_tomography_thickness_bounds=RAY_TOMOGRAPHY_THICKNESS_BOUNDS,
    k_limits=K_LIMITS,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    plot_root.mkdir(parents=True, exist_ok=True)

    homogeneous, band_f_h, homogeneous_band_raw, hom_sources, array_xy = _load_measurement(
        _homogeneous_path()
    )

    phase_velocity_band = np.asarray([
        float(np.asarray(gw.velocities(
            frequency, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
        )[0]))
        for frequency in band_f_h
    ])
    cp_brt = float(np.asarray(gw.velocities(
        RAY_TOMOGRAPHY_FREQUENCY, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
    )[0]))
    brt_source_xy = array_xy[hom_sources]
    brt_path_distance = np.linalg.norm(
        array_xy[:, None, :] - brt_source_xy[None, :, :], axis=2
    )

    cp0 = float(
        np.asarray(
            gw.velocities(
                HARBUT_FREQUENCY,
                DEFAULT_CASE.thickness,
                "A0",
                **_material_kwargs(),
            )[0]
        )
    )
    wavelength = cp0 / HARBUT_FREQUENCY
    theoretical_incident = homogeneous_incident_field(
        array_xy, array_xy, HARBUT_FREQUENCY, cp0
    )
    data_taper = near_pair_taper(
        array_xy,
        array_xy,
        inner_distance=NEAR_INNER_DISTANCE,
        outer_distance=NEAR_OUTER_DISTANCE,
    )

    print(
        f"60 kHz iterative-HARBUT width sweep; cp0={cp0:.3f} m/s, "
        f"lambda={wavelength*1e3:.3f} mm"
    )
    print(f"Widths: {', '.join(str(w) for w in widths_mm)} mm")

    results = []
    for width_mm in widths_mm:
        print("\n" + "=" * 72)
        print(
            f"W={width_mm:3d} mm = {width_mm*1e-3/wavelength:.3f} lambda_60"
        )
        defect, band_f_d, defect_band_raw, defect_sources, defect_xy = _load_measurement(
            measurement_path(width_mm)
        )
        if not np.array_equal(defect_sources, hom_sources):
            raise ValueError(f"W={width_mm}: defect and homogeneous source selections differ")
        if not np.allclose(defect_xy, array_xy, rtol=0.0, atol=0.0):
            raise ValueError(f"W={width_mm}: defect and homogeneous coordinates differ")
        if not np.array_equal(band_f_d, band_f_h):
            raise ValueError(f"W={width_mm}: defect and homogeneous FFT axes differ")

        if BRT_ARRIVAL_METHOD != "threshold":
            raise ValueError(
                "Production HARBUT uses the threshold BRT arrival. "
                "Use dispersion_corrected_relative_arrival_times directly "
                "for the CoG diagnostic."
            )

        brt_delay_raw = dispersion_corrected_threshold_arrival_times(
            defect_band_raw,
            homogeneous_band_raw,
            band_f_h,
            brt_path_distance,
            phase_velocity_band,
            reference_phase_velocity=cp_brt,
            sample_dt=DEFAULT_CASE.dt,
            n_time_samples=DEFAULT_CASE.nt,
            threshold=DEFAULT_CASE.brt_arrival_threshold,
        )
        for local_source, global_source in enumerate(defect_sources):
            brt_delay_raw[global_source, local_source] = np.nan
        brt_delay = _expand_axisymmetric(brt_delay_raw, defect_sources)
        finite_brt = brt_delay[np.isfinite(brt_delay)]
        if finite_brt.size:
            print(
                f"  {100*DEFAULT_CASE.brt_arrival_threshold:.0f}% "
                "dispersion-corrected arrival delay: "
                f"min={finite_brt.min()*1e6:.2f}, "
                f"median={np.median(finite_brt)*1e6:.2f}, "
                f"max={finite_brt.max()*1e6:.2f} us"
            )

        ray_tomography_delay = brt_delay

        case = replace(
            DEFAULT_CASE,
            defect_width=width_mm * 1e-3,
            defect_depth=defect_depth,
        )
        straight_ray_delay = _straight_ray_delay_matrix(
            case, array_xy, thickness_bounds=ray_tomography_thickness_bounds
        )

        calibrated_homogeneous, calibrated_defect, q, valid = calibrate_homogeneous_paths(
            homogeneous, defect, theoretical_incident, data_taper > 0
        )
        calibration_error = complex_relative_rms(
            calibrated_homogeneous, theoretical_incident, valid
        )
        print(
            f"  path calibration: {np.count_nonzero(valid)} pairs, "
            f"complex RMS={calibration_error:.3e}"
        )
        result = _run_harbut_case(
            width_mm,
            calibrated_defect,
            ray_tomography_delay,
            array_xy,
            calibrated_homogeneous,
            theoretical_incident,
            q,
            valid,
            data_taper,
            calibration_error,
            defect_depth=defect_depth,
            truth_evaluator=truth_evaluator,
            output_root=output_root,
            minimum_thickness=minimum_thickness,
            ray_tomography_thickness_bounds=ray_tomography_thickness_bounds,
            k_limits=k_limits,
            brt_threshold_delay=brt_delay,
            brt_straight_ray_delay=straight_ray_delay,
        )
        results.append(result)
        print(
            "  final: "
            f"true centre={result['true_centre_m']*1e3:.3f} mm, "
            f"reconstructed centre={result['reconstructed_centre_m']*1e3:.3f} mm, "
            f"centre error={result['centre_error_m']*1e3:+.3f} mm, "
            f"depth recovery={100*result['recovered_depth_fraction']:.1f}%, "
            f"HARBUT={result['harbut_time_s']:.2f} s, "
            f"ray tomography={result['ray_tomography_time_s']:.2f} s"
        )
        print(f"  saved {result['output_file']}")

    widths_mm = np.asarray([r["width_mm"] for r in results])
    widths_over_lambda = widths_mm * 1e-3 / wavelength
    true_centre = np.asarray([r["true_centre_m"] for r in results])
    reconstructed_centre = np.asarray([r["reconstructed_centre_m"] for r in results])
    centre_error = np.asarray([r["centre_error_m"] for r in results])
    depth_recovery = np.asarray([r["recovered_depth_fraction"] for r in results])
    rmse = np.asarray([r["rmse_m"] for r in results])
    q = np.asarray([r["q"] for r in results])
    ray_tomography_time = np.asarray([r["ray_tomography_time_s"] for r in results])
    harbut_time = np.asarray([r["harbut_time_s"] for r in results])
    np.savez_compressed(
        summary_file,
        widths_mm=widths_mm,
        widths_over_lambda=widths_over_lambda,
        frequency_hz=np.asarray(HARBUT_FREQUENCY),
        nominal_phase_velocity=np.asarray(cp0),
        wavelength_m=np.asarray(wavelength),
        defect_depth_m=np.asarray(defect_depth),
        true_centre_thickness_m=true_centre,
        reconstructed_centre_thickness_m=reconstructed_centre,
        centre_thickness_error_m=centre_error,
        recovered_depth_fraction=depth_recovery,
        rmse_m=rmse,
        q=q,
        ray_tomography_wall_time_s=ray_tomography_time,
        harbut_wall_time_s=harbut_time,
    )
    print("\n" + "=" * 72)
    print(f"Saved {summary_file}")

    print("\nSummary")
    print(" W(mm)  W/lambda   centre(mm)  centre error(mm)  depth(%)")
    for i in range(len(results)):
        print(
            f" {widths_mm[i]:5.0f}   {widths_over_lambda[i]:7.3f}   "
            f"{reconstructed_centre[i]*1e3:10.3f}  "
            f"{centre_error[i]*1e3:+16.3f}  "
            f"{100*depth_recovery[i]:8.1f}"
        )

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.5), constrained_layout=True, sharex=True)
    for result in results:
        separation_deg, measured = _source0_half_profile(
            result["brt_threshold_delay_s"]
        )
        _, straight = _source0_half_profile(
            result["brt_straight_ray_delay_s"]
        )
        line, = axes[0].plot(
            separation_deg,
            measured * 1e6,
            label=f"{result['width_mm']:.0f} mm",
        )
        axes[1].plot(
            separation_deg, straight * 1e6, color=line.get_color()
        )

    axes[0].axhline(0.0, linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("measured relative delay (us)")
    axes[0].set_title(
        f"{100*DEFAULT_CASE.brt_arrival_threshold:.0f}% dispersion-corrected "
        "source-0 arrivals"
    )
    axes[0].legend(ncol=2, fontsize="small")
    axes[0].grid(True, alpha=0.25)

    axes[1].axhline(0.0, linewidth=0.8, linestyle="--")
    axes[1].set_xlabel("source-receiver angular separation (deg)")
    axes[1].set_ylabel("straight-ray reference (us)")
    axes[1].set_title("Known-model straight-ray A0 group-delay reference")
    axes[1].grid(True, alpha=0.25)
    fig.savefig(arrival_plot_file, dpi=180)
    plt.close(fig)
    print(f"Saved {arrival_plot_file}")

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.5), constrained_layout=True, sharex=True)
    axes[0].plot(widths_over_lambda, reconstructed_centre * 1e3, marker="o", label="HARBUT")
    axes[0].axhline(true_centre[0] * 1e3, linewidth=0.9, linestyle="--", label="true")
    axes[0].set_ylabel("centre remaining thickness (mm)")
    axes[0].set_title("60 kHz iterative HARBUT: elastic-data width sweep")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(widths_over_lambda, 100.0 * depth_recovery, marker="o")
    axes[1].axhline(100.0, linewidth=0.9)
    axes[1].set_xlabel(r"Hann width / $\lambda_{60}$")
    axes[1].set_ylabel("recovered depth (%)")
    axes[1].grid(True, alpha=0.25)
    fig.savefig(resolution_plot_file, dpi=180)
    plt.close(fig)
    print(f"Saved {resolution_plot_file}")

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True, sharex=True, sharey=True)
    for ax, result in zip(axes.flat, results):
        r_true, p_true = radial_mean(
            result["gx"], result["gy"], result["true_thickness"], dr=HARBUT_GRID_SPACING
        )
        r_rec, p_rec = radial_mean(
            result["gx"], result["gy"], result["final_thickness"], dr=HARBUT_GRID_SPACING
        )
        ax.plot(r_true * 1e3, p_true * 1e3, label="true")
        ax.plot(r_rec * 1e3, p_rec * 1e3, label="HARBUT 8")
        ax.set_xlim(0.0, 140.0)
        ax.set_ylim(MINIMUM_THICKNESS * 1e3, DEFAULT_CASE.thickness * 1e3 + 0.1)
        ax.set_title(
            f"W={result['width_mm']:.0f} mm "
            f"({result['width_mm']*1e-3/wavelength:.2f}λ)"
        )
        ax.grid(True, alpha=0.2)
    axes[0, 0].legend()
    for ax in axes[-1, :]:
        ax.set_xlabel("radius (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("remaining thickness (mm)")
    fig.savefig(profile_plot_file, dpi=180)
    plt.close(fig)
    print(f"Saved {profile_plot_file}")
