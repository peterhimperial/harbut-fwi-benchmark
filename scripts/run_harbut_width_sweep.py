#!/usr/bin/env python3
"""Run the 60 kHz iterative-HARBUT resolution sweep on axisymmetric Pogo cases.

The seven additional Pogo cases are expected under
``data/pogo/resolution/wXXX_d4`` using the stems generated for the width sweep.
The already-validated 80 mm case is read from the original axisymmetric defect
run.  The homogeneous Pogo history is reused for every case.

For each width this script:

1. extracts the 60 kHz complex field and a procHistTt-style 50 kHz arrival delay;
2. expands the one-shot axisymmetric profile to the full 256 x 256 matrix;
3. runs the density-paper-style 10-iteration regularised TFT background at 50 kHz;
4. maps that TFT thickness background to 60 kHz A0 phase velocity;
5. calibrates the 60 kHz FE field to the homogeneous HARBUT Green field;
6. runs eight iterative HARBUT stages at 60 kHz;
7. writes per-case data plus arrival-time, resolution and radial-profile figures.

The TFT background uses the density-paper-style dispersion-corrected arrival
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

from harbut_fwi_benchmark.arrival_times import dispersion_corrected_relative_arrival_times
from harbut_fwi_benchmark.brt_background import (
    DEFAULT_TAPER_END_FRACTION,
    DEFAULT_TAPER_START_FRACTION,
    condition_brt_background,
)
from harbut_fwi_benchmark.axisymmetry import axisymmetric_profile, expand_circulant_profile
from harbut_fwi_benchmark.case import DEFAULT_CASE, remaining_thickness_xy, tomography_grid
from harbut_fwi_benchmark.harbut_data import (
    calibrate_fe_to_incident,
    complex_relative_rms,
    convergence_q,
    homogeneous_incident_field,
    near_pair_taper,
    pair_distances,
)
from harbut_fwi_benchmark.pogo_data import load_frequency_band_data, load_frequency_data
from harbut_fwi_benchmark.spectra import PHASOR_FOURIER_SIGN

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
TFT_FREQUENCY = DEFAULT_CASE.harbut_frequency  # 50 kHz low-frequency background
BRT_RESYNTHESIS_BAND = DEFAULT_CASE.brt_resynthesis_band
BRT_ARRIVAL_METHOD = "threshold"  # or "cog"

# Established HARBUT settings from the validated 50 kHz workflow.
TFT_GRID_SPACING = 4e-3
TFT_GRID_EXTENT = 1.1 * DEFAULT_CASE.array_radius
TFT_ITERATIONS = 10
TFT_GRADIENT_SCALE = 2.0
TFT_TV_WEIGHT = 0.0
TFT_FIRST_WEIGHT_RMS_SCALE = 1.8e-3
TFT_SECOND_WEIGHT_RMS_SCALE = 1.8e-4
TFT_THICKNESS_BOUNDS = (5.5e-3, 10.5e-3)
TFT_TAPER_START_FRACTION = DEFAULT_TAPER_START_FRACTION
TFT_TAPER_END_FRACTION = DEFAULT_TAPER_END_FRACTION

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


def _case_paths(width_mm: int) -> tuple[Path, str, Path]:
    if width_mm == 80:
        run_dir = Path("data/pogo/axisymmetric/defect")
        stem = "a0_50k_defect_axisymmetric"
    else:
        run_dir = Path("data/pogo/resolution") / f"w{width_mm:03d}_d4"
        stem = f"a0_50k_hann_w{width_mm:03d}_d4_axisymmetric"
    return run_dir, stem, run_dir / f"{stem}_acquisition.npz"


def _homogeneous_paths() -> tuple[Path, str, Path]:
    run_dir = Path("data/pogo/axisymmetric/homogeneous")
    stem = "a0_50k_homogeneous_axisymmetric"
    return run_dir, stem, run_dir / f"{stem}_acquisition.npz"


def _expand_axisymmetric(data: np.ndarray, source_indices: np.ndarray) -> np.ndarray:
    profile = axisymmetric_profile(data, source_indices, enforce_reciprocity=True)
    return expand_circulant_profile(profile)


def _load_exact(run_dir: Path, stem: str, acquisition_file: Path):
    data, sources, array_xy = load_frequency_data(
        run_dir,
        stem,
        acquisition_file,
        [HARBUT_FREQUENCY],
        fourier_sign=PHASOR_FOURIER_SIGN,
    )
    return data[0], sources, array_xy


def _load_band(run_dir: Path, stem: str, acquisition_file: Path):
    return load_frequency_band_data(
        run_dir,
        stem,
        acquisition_file,
        BRT_RESYNTHESIS_BAND,
        fourier_sign=PHASOR_FOURIER_SIGN,
    )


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


def _radial_mean(gx: np.ndarray, gy: np.ndarray, field: np.ndarray, *, dr: float):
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


def _straight_ray_delay_matrix(case, array_xy: np.ndarray) -> np.ndarray:
    """Straight-ray A0 group-delay reference for the known axisymmetric model."""
    thickness_curve, _, group_curve = _dispersion_lookup(
        TFT_FREQUENCY, TFT_THICKNESS_BOUNDS[0], TFT_THICKNESS_BOUNDS[1]
    )
    _, cg0 = gw.velocities(
        TFT_FREQUENCY, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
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


def _run_tft(group_delay: np.ndarray, array_xy: np.ndarray):
    gx, gy = tomography_grid(
        DEFAULT_CASE, spacing=TFT_GRID_SPACING, extent=TFT_GRID_EXTENT
    )
    _, cg50 = gw.velocities(
        TFT_FREQUENCY, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
    )
    cg50 = float(np.asarray(cg50))

    finite_delay = group_delay[np.isfinite(group_delay)]
    if finite_delay.size == 0:
        raise ValueError("TFT delay matrix contains no finite measurements")
    delay_rms = float(np.sqrt(np.mean(finite_delay**2)))
    first_weight = TFT_FIRST_WEIGHT_RMS_SCALE * delay_rms
    second_weight = TFT_SECOND_WEIGHT_RMS_SCALE * delay_rms

    start = perf_counter()
    raw_group_velocity = np.asarray(
        harbut.tft_reconstruct(
            group_delay,
            cg50,
            array_xy,
            array_xy,
            gx,
            gy,
            n_iterations=TFT_ITERATIONS,
            gradient_scale=TFT_GRADIENT_SCALE,
            tv_weight=TFT_TV_WEIGHT,
            first_weight=first_weight,
            second_weight=second_weight,
        ),
        dtype=float,
    )
    elapsed = perf_counter() - start

    thickness_curve, _, group_curve = _dispersion_lookup(
        TFT_FREQUENCY, TFT_THICKNESS_BOUNDS[0], TFT_THICKNESS_BOUNDS[1]
    )
    group_velocity, thickness, _, clipped = condition_brt_background(
        raw_group_velocity,
        gx,
        gy,
        thickness_curve=thickness_curve,
        group_velocity_curve=group_curve,
        nominal_thickness=DEFAULT_CASE.thickness,
        array_radius=DEFAULT_CASE.array_radius,
        taper_start_fraction=TFT_TAPER_START_FRACTION,
        taper_end_fraction=TFT_TAPER_END_FRACTION,
    )
    print(
        f"  TFT: delay RMS={delay_rms*1e6:.3f} us, "
        f"first={first_weight:.3e}, second={second_weight:.3e}, "
        f"clipped={clipped.sum()}/{clipped.size}, "
        f"outer taper={TFT_TAPER_START_FRACTION:.3f}--"
        f"{TFT_TAPER_END_FRACTION:.3f} R"
    )
    return gx, gy, thickness, group_velocity, elapsed


def _run_harbut_case(
    width_mm: int,
    total_fe: np.ndarray,
    group_delay: np.ndarray,
    array_xy: np.ndarray,
    calibrated_homogeneous: np.ndarray,
    theoretical_incident: np.ndarray,
    alpha: complex,
    data_taper: np.ndarray,
    calibration_error: float,
    *,
    brt_threshold_delay: np.ndarray | None = None,
    brt_cog_delay: np.ndarray | None = None,
    brt_straight_ray_delay: np.ndarray | None = None,
):
    case = replace(
        DEFAULT_CASE,
        defect_width=width_mm * 1e-3,
        defect_depth=DEFECT_DEPTH,
    )

    # Low-spatial-frequency background from the density-paper-style 50 kHz
    # dispersion-corrected arrival-time TFT.  Carry thickness, not phase
    # velocity, into the 60 kHz HARBUT stage.
    tft_gx, tft_gy, tft_thickness, tft_group_velocity, tft_time = _run_tft(
        group_delay, array_xy
    )

    thickness_curve, phase_curve, _ = _dispersion_lookup(
        HARBUT_FREQUENCY, MINIMUM_THICKNESS, DEFAULT_CASE.thickness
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
        np.isfinite(tft_thickness), tft_thickness, DEFAULT_CASE.thickness
    )
    background_thickness = np.clip(
        background_thickness, MINIMUM_THICKNESS, DEFAULT_CASE.thickness
    )
    background_phase = _phase_from_thickness(
        background_thickness, thickness_curve, phase_curve
    )

    calibrated_total = alpha * np.asarray(total_fe, dtype=np.complex128)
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
    true_thickness = remaining_thickness_xy(xx, yy, case, variant="defect")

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
        K_LIMITS,
        background_velocity=background_phase,
        background_gx=tft_gx,
        background_gy=tft_gy,
    )
    wall_time_history[0] = perf_counter() - start
    phase_velocity = np.asarray(phase_velocity, dtype=float)
    phase_velocity = phase_velocity * output_taper + cp0 * (1.0 - output_taper)
    previous = _thickness_from_phase(phase_velocity, thickness_curve, phase_curve)
    previous = np.clip(previous, MINIMUM_THICKNESS, DEFAULT_CASE.thickness)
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
        smoothed = np.clip(smoothed, MINIMUM_THICKNESS, DEFAULT_CASE.thickness)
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
            K_LIMITS,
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
        updated = np.clip(updated, MINIMUM_THICKNESS, DEFAULT_CASE.thickness)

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
        (DEFAULT_CASE.thickness - reconstructed_centre) / DEFECT_DEPTH
    )

    depth_tag = f"{DEFECT_DEPTH * 1e3:g}"
    output_file = OUTPUT_ROOT / f"w{width_mm:03d}_d{depth_tag}_harbut60.npz"
    save_data = dict(
        width_m=np.asarray(width_mm * 1e-3),
        defect_depth_m=np.asarray(DEFECT_DEPTH),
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
        tft_wall_time_s=np.asarray(tft_time),
        tft_gx=tft_gx,
        tft_gy=tft_gy,
        tft_thickness=tft_thickness,
        tft_group_velocity=tft_group_velocity,
        tft_delay_s=np.asarray(group_delay, dtype=float),
        tft_iterations=np.asarray(TFT_ITERATIONS),
        tft_gradient_scale=np.asarray(TFT_GRADIENT_SCALE),
        tft_first_weight_rms_scale=np.asarray(TFT_FIRST_WEIGHT_RMS_SCALE),
        tft_second_weight_rms_scale=np.asarray(TFT_SECOND_WEIGHT_RMS_SCALE),
        tft_taper_start_fraction=np.asarray(TFT_TAPER_START_FRACTION),
        tft_taper_end_fraction=np.asarray(TFT_TAPER_END_FRACTION),
        brt_arrival_method=np.asarray(BRT_ARRIVAL_METHOD),
        brt_arrival_threshold=np.asarray(DEFAULT_CASE.brt_arrival_threshold),
        calibrated_homogeneous=calibrated_homogeneous,
        theoretical_incident=theoretical_incident,
        calibration_alpha=np.asarray(alpha),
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
        "tft_time_s": float(tft_time),
        "harbut_time_s": float(np.sum(wall_time_history)),
        "gx": gx,
        "gy": gy,
        "true_thickness": true_thickness,
        "final_thickness": final,
        "tft_delay_s": np.asarray(group_delay, dtype=float),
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


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)

    hom_dir, hom_stem, hom_acq = _homogeneous_paths()
    homogeneous_raw, hom_sources, array_xy = _load_exact(
        hom_dir, hom_stem, hom_acq
    )
    homogeneous = _expand_axisymmetric(homogeneous_raw, hom_sources)

    band_f_h, homogeneous_band_raw, hom_band_sources, band_xy = _load_band(
        hom_dir, hom_stem, hom_acq
    )
    if not np.array_equal(hom_sources, hom_band_sources):
        raise ValueError("homogeneous exact-frequency and band source selections differ")
    if not np.allclose(array_xy, band_xy, rtol=0.0, atol=0.0):
        raise ValueError("homogeneous exact-frequency and band coordinates differ")

    phase_velocity_band = np.asarray([
        float(np.asarray(gw.velocities(
            frequency, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
        )[0]))
        for frequency in band_f_h
    ])
    cp_brt = float(np.asarray(gw.velocities(
        TFT_FREQUENCY, DEFAULT_CASE.thickness, "A0", **_material_kwargs()
    )[0]))
    brt_source_xy = array_xy[hom_band_sources]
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
    distance = pair_distances(array_xy, array_xy)
    calibration_mask = (
        (distance >= NEAR_OUTER_DISTANCE)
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
        inner_distance=NEAR_INNER_DISTANCE,
        outer_distance=NEAR_OUTER_DISTANCE,
    )

    print(
        f"60 kHz iterative-HARBUT width sweep; cp0={cp0:.3f} m/s, "
        f"lambda={wavelength*1e3:.3f} mm"
    )
    print(
        "Common homogeneous calibration: "
        f"|alpha|={abs(alpha):.6e}, phase={np.angle(alpha):.6f} rad, "
        f"complex RMS={calibration_error:.3e}"
    )
    print(f"Widths: {', '.join(str(w) for w in WIDTHS_MM)} mm")

    results = []
    for width_mm in WIDTHS_MM:
        print("\n" + "=" * 72)
        print(
            f"W={width_mm:3d} mm = {width_mm*1e-3/wavelength:.3f} lambda_60"
        )
        run_dir, stem, acquisition_file = _case_paths(width_mm)
        defect_raw, defect_sources, defect_xy = _load_exact(
            run_dir, stem, acquisition_file
        )
        if not np.array_equal(defect_sources, hom_sources):
            raise ValueError(f"W={width_mm}: defect and homogeneous source selections differ")
        if not np.allclose(defect_xy, array_xy, rtol=0.0, atol=0.0):
            raise ValueError(f"W={width_mm}: defect and homogeneous coordinates differ")
        defect = _expand_axisymmetric(defect_raw, defect_sources)

        band_f_d, defect_band_raw, defect_band_sources, defect_band_xy = _load_band(
            run_dir, stem, acquisition_file
        )
        if not np.array_equal(band_f_d, band_f_h):
            raise ValueError(f"W={width_mm}: defect and homogeneous FFT axes differ")
        if not np.array_equal(defect_band_sources, hom_band_sources):
            raise ValueError(f"W={width_mm}: exact-frequency and band source selections differ")
        if not np.allclose(defect_band_xy, array_xy, rtol=0.0, atol=0.0):
            raise ValueError(f"W={width_mm}: band coordinates differ")

        brt_delay_raw, cog_delay_raw = dispersion_corrected_relative_arrival_times(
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
            cog_delay_raw[global_source, local_source] = np.nan

        brt_delay = _expand_axisymmetric(brt_delay_raw, defect_sources)
        cog_delay = _expand_axisymmetric(cog_delay_raw, defect_sources)
        finite_brt = brt_delay[np.isfinite(brt_delay)]
        finite_cog = cog_delay[np.isfinite(cog_delay)]
        if finite_brt.size:
            print(
                f"  {100*DEFAULT_CASE.brt_arrival_threshold:.0f}% "
                "dispersion-corrected arrival delay: "
                f"min={finite_brt.min()*1e6:.2f}, "
                f"median={np.median(finite_brt)*1e6:.2f}, "
                f"max={finite_brt.max()*1e6:.2f} us"
            )
        if finite_cog.size:
            print(
                "  CoG delay (diagnostic): "
                f"min={finite_cog.min()*1e6:.2f}, "
                f"median={np.median(finite_cog)*1e6:.2f}, "
                f"max={finite_cog.max()*1e6:.2f} us"
            )

        if BRT_ARRIVAL_METHOD == "threshold":
            tft_delay = brt_delay
        elif BRT_ARRIVAL_METHOD == "cog":
            tft_delay = cog_delay
        else:
            raise ValueError(f"unknown BRT_ARRIVAL_METHOD {BRT_ARRIVAL_METHOD!r}")

        case = replace(
            DEFAULT_CASE,
            defect_width=width_mm * 1e-3,
            defect_depth=DEFECT_DEPTH,
        )
        straight_ray_delay = _straight_ray_delay_matrix(case, array_xy)

        result = _run_harbut_case(
            width_mm,
            defect,
            tft_delay,
            array_xy,
            calibrated_homogeneous,
            theoretical_incident,
            alpha,
            data_taper,
            calibration_error,
            brt_threshold_delay=brt_delay,
            brt_cog_delay=cog_delay,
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
            f"TFT={result['tft_time_s']:.2f} s"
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
    tft_time = np.asarray([r["tft_time_s"] for r in results])
    harbut_time = np.asarray([r["harbut_time_s"] for r in results])
    np.savez_compressed(
        SUMMARY_FILE,
        widths_mm=widths_mm,
        widths_over_lambda=widths_over_lambda,
        frequency_hz=np.asarray(HARBUT_FREQUENCY),
        nominal_phase_velocity=np.asarray(cp0),
        wavelength_m=np.asarray(wavelength),
        defect_depth_m=np.asarray(DEFECT_DEPTH),
        true_centre_thickness_m=true_centre,
        reconstructed_centre_thickness_m=reconstructed_centre,
        centre_thickness_error_m=centre_error,
        recovered_depth_fraction=depth_recovery,
        rmse_m=rmse,
        q=q,
        tft_wall_time_s=tft_time,
        harbut_wall_time_s=harbut_time,
    )
    print("\n" + "=" * 72)
    print(f"Saved {SUMMARY_FILE}")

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
    fig.savefig(ARRIVAL_PLOT_FILE, dpi=180)
    plt.close(fig)
    print(f"Saved {ARRIVAL_PLOT_FILE}")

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
    fig.savefig(RESOLUTION_PLOT_FILE, dpi=180)
    plt.close(fig)
    print(f"Saved {RESOLUTION_PLOT_FILE}")

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True, sharex=True, sharey=True)
    for ax, result in zip(axes.flat, results):
        r_true, p_true = _radial_mean(
            result["gx"], result["gy"], result["true_thickness"], dr=HARBUT_GRID_SPACING
        )
        r_rec, p_rec = _radial_mean(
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
    fig.savefig(PROFILE_PLOT_FILE, dpi=180)
    plt.close(fig)
    print(f"Saved {PROFILE_PLOT_FILE}")


if __name__ == "__main__":
    main()
