#!/usr/bin/env python3
"""Convert Pogo history files to compact common inversion data."""

from pathlib import Path

import numpy as np

from harbut import guided_wave as gw

from harbut_fwi_benchmark.arrival_times import (
    dispersion_corrected_relative_arrival_times,
    resynthesised_relative_arrival_times,
)
from harbut_fwi_benchmark.axisymmetry import (
    axisymmetric_profile,
    axisymmetry_relative_error,
    expand_circulant_profile,
    reciprocity_relative_error,
)
from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.harbut_data import homogeneous_incident_field
from pogo_data import load_frequency_band_data, load_frequency_data
from harbut_fwi_benchmark.spectra import (
    PHASOR_FOURIER_SIGN,
    group_delay_from_reference,
    phase_delay_from_reference,
)

RUN_MODE = "axisymmetric"
FOURIER_SIGN = PHASOR_FOURIER_SIGN
DATA_ROOT = Path("data/pogo")
OUTPUT_ROOT = Path("data/processed")


def _variant_paths(variant: str):
    run_dir = DATA_ROOT / RUN_MODE / variant
    stem = f"a0_50k_{variant}_{RUN_MODE}"
    acq = run_dir / f"{stem}_acquisition.npz"
    return run_dir, stem, acq


def _load_variant(variant: str):
    run_dir, stem, acq = _variant_paths(variant)
    return load_frequency_data(
        run_dir,
        stem,
        acq,
        DEFAULT_CASE.processing_frequencies,
        fourier_sign=FOURIER_SIGN,
    )


def _load_variant_band(variant: str):
    run_dir, stem, acq = _variant_paths(variant)
    return load_frequency_band_data(
        run_dir,
        stem,
        acq,
        DEFAULT_CASE.brt_resynthesis_band,
        fourier_sign=FOURIER_SIGN,
    )


def _expand_test_data(data: np.ndarray, source_indices: np.ndarray, label: str) -> np.ndarray:
    expanded = np.empty(
        (data.shape[0], DEFAULT_CASE.n_transducers, DEFAULT_CASE.n_transducers),
        dtype=np.complex128,
    )
    for fi, frequency in enumerate(DEFAULT_CASE.processing_frequencies):
        if len(source_indices) > 1:
            err = axisymmetry_relative_error(data[fi], source_indices)
            print(f"  {label:11s} {frequency/1e3:5.1f} kHz axisymmetry error: {err:.3e}")
        profile = axisymmetric_profile(data[fi], source_indices, enforce_reciprocity=True)
        expanded[fi] = expand_circulant_profile(profile)
    return expanded


def _expand_test_scalar(data: np.ndarray, source_indices: np.ndarray) -> np.ndarray:
    profile = axisymmetric_profile(data, source_indices, enforce_reciprocity=True)
    return expand_circulant_profile(profile)


def main() -> None:
    homogeneous, source_h, xy_h = _load_variant("homogeneous")
    defect, source_d, xy_d = _load_variant("defect")
    if not np.array_equal(source_h, source_d):
        raise ValueError("homogeneous and defect source selections differ")
    if not np.allclose(xy_h, xy_d, rtol=0.0, atol=0.0):
        raise ValueError("homogeneous and defect array coordinates differ")

    if RUN_MODE in ("axisymmetric", "axisymmetry_check"):
        print("Expanding rotationally symmetric test surrogate to full matrices.")
        homogeneous_out = _expand_test_data(homogeneous, source_h, "homogeneous")
        defect_out = _expand_test_data(defect, source_h, "defect")
        output_source_indices = np.arange(DEFAULT_CASE.n_transducers, dtype=np.int64)
        surrogate = True
    else:
        homogeneous_out = homogeneous
        defect_out = defect
        output_source_indices = source_h
        surrogate = False
        for fi, f in enumerate(DEFAULT_CASE.processing_frequencies):
            print(
                f"{f/1e3:.0f} kHz reciprocity: "
                f"hom={reciprocity_relative_error(homogeneous[fi]):.3e}, "
                f"defect={reciprocity_relative_error(defect[fi]):.3e}"
            )

    frequencies = np.asarray(DEFAULT_CASE.processing_frequencies, dtype=float)
    harbut_index = int(np.flatnonzero(np.isclose(frequencies, DEFAULT_CASE.harbut_frequency))[0])
    harbut_incident = homogeneous_out[harbut_index]
    harbut_total = defect_out[harbut_index]
    wrapped_phase_delay = phase_delay_from_reference(
        harbut_total,
        harbut_incident,
        DEFAULT_CASE.harbut_frequency,
        mask_diagonal=True,
    )

    # Bent-ray tomography (BRT) arrival times.  The density-paper-era processing operated on the
    # defect and homogeneous spectra separately: remove homogeneous A0 dispersion
    # relative to the 50 kHz phase velocity, inverse transform, then pick the
    # relative packet arrival.  This avoids dividing by the weak spectral tails
    # of the present 5-cycle Hann excitation.
    band_f_h, homogeneous_band, band_source_h, band_xy_h = _load_variant_band("homogeneous")
    band_f_d, defect_band, band_source_d, band_xy_d = _load_variant_band("defect")
    if not np.array_equal(band_f_h, band_f_d):
        raise ValueError("homogeneous and defect FFT frequency axes differ")
    if not np.array_equal(band_source_h, band_source_d) or not np.array_equal(band_source_h, source_h):
        raise ValueError("frequency-band and exact-frequency source selections differ")
    if not np.allclose(band_xy_h, band_xy_d, rtol=0.0, atol=0.0):
        raise ValueError("homogeneous and defect band array coordinates differ")

    material = {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }
    source_xy = xy_h[source_h]
    incident_band = np.empty_like(homogeneous_band)
    for fi, frequency in enumerate(band_f_h):
        cp = float(np.asarray(gw.velocities(
            frequency, DEFAULT_CASE.thickness, "A0", **material
        )[0]))
        incident_band[fi] = homogeneous_incident_field(
            source_xy, xy_h, frequency, cp
        )

    phase_velocity_band = np.asarray([
        float(np.asarray(gw.velocities(
            frequency, DEFAULT_CASE.thickness, "A0", **material
        )[0]))
        for frequency in band_f_h
    ])
    cp_brt = float(np.asarray(gw.velocities(
        DEFAULT_CASE.ray_tomography_frequency, DEFAULT_CASE.thickness, "A0", **material
    )[0]))
    path_distance = np.linalg.norm(
        xy_h[:, None, :] - source_xy[None, :, :], axis=2
    )

    threshold_delay_raw, cog_delay_raw = dispersion_corrected_relative_arrival_times(
        defect_band,
        homogeneous_band,
        band_f_h,
        path_distance,
        phase_velocity_band,
        reference_phase_velocity=cp_brt,
        sample_dt=DEFAULT_CASE.dt,
        n_time_samples=DEFAULT_CASE.nt,
        threshold=DEFAULT_CASE.brt_arrival_threshold,
    )

    # Keep the previous defect/homogeneous-ratio resynthesis as a diagnostic
    # while the BRT picking is being validated.
    resynth_delay_raw, resynth_cog_raw = resynthesised_relative_arrival_times(
        defect_band,
        homogeneous_band,
        incident_band,
        band_f_h,
        sample_dt=DEFAULT_CASE.dt,
        n_time_samples=DEFAULT_CASE.nt,
        centre_frequency=DEFAULT_CASE.ray_tomography_frequency,
        n_cycles=DEFAULT_CASE.n_cycles,
        threshold=DEFAULT_CASE.brt_arrival_threshold,
    )
    # Coincident source/receiver paths are not used by tomography.
    for local_source, global_source in enumerate(source_h):
        threshold_delay_raw[global_source, local_source] = np.nan
        cog_delay_raw[global_source, local_source] = np.nan
        resynth_delay_raw[global_source, local_source] = np.nan
        resynth_cog_raw[global_source, local_source] = np.nan

    # Retain the old 40--60 kHz phase-slope estimate as a diagnostic only.
    diagnostic_band = (
        (band_f_h >= DEFAULT_CASE.group_delay_band[0])
        & (band_f_h <= DEFAULT_CASE.group_delay_band[1])
    )
    phase_slope_raw, group_delay_fit_rms_raw = group_delay_from_reference(
        defect_band[diagnostic_band],
        homogeneous_band[diagnostic_band],
        band_f_h[diagnostic_band],
        mask_diagonal=False,
    )
    for local_source, global_source in enumerate(source_h):
        phase_slope_raw[global_source, local_source] = np.nan
        group_delay_fit_rms_raw[global_source, local_source] = np.nan

    if surrogate:
        brt_delay = _expand_test_scalar(threshold_delay_raw, source_h)
        cog_delay = _expand_test_scalar(cog_delay_raw, source_h)
        resynth_delay = _expand_test_scalar(resynth_delay_raw, source_h)
        resynth_cog_delay = _expand_test_scalar(resynth_cog_raw, source_h)
        phase_slope_delay = _expand_test_scalar(phase_slope_raw, source_h)
        group_delay_fit_rms = _expand_test_scalar(group_delay_fit_rms_raw, source_h)
    else:
        brt_delay = threshold_delay_raw
        cog_delay = cog_delay_raw
        resynth_delay = resynth_delay_raw
        resynth_cog_delay = resynth_cog_raw
        phase_slope_delay = phase_slope_raw
        group_delay_fit_rms = group_delay_fit_rms_raw

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
    np.savez_compressed(
        output,
        frequencies_hz=frequencies,
        fwi_frequencies_hz=np.asarray(DEFAULT_CASE.fwi_frequencies),
        harbut_frequency_hz=np.asarray(DEFAULT_CASE.harbut_frequency),
        brt_frequency_hz=np.asarray(DEFAULT_CASE.ray_tomography_frequency),
        brt_resynthesis_band_hz=np.asarray(DEFAULT_CASE.brt_resynthesis_band),
        brt_arrival_threshold=np.asarray(DEFAULT_CASE.brt_arrival_threshold),
        group_delay_band_hz=np.asarray(DEFAULT_CASE.group_delay_band),
        group_delay_fft_frequencies_hz=band_f_h[diagnostic_band],
        array_xy=xy_h,
        source_indices=output_source_indices,
        homogeneous=homogeneous_out,
        defect=defect_out,
        scattered=defect_out - homogeneous_out,
        harbut_incident=harbut_incident,
        harbut_total=harbut_total,
        harbut_wrapped_phase_delay_s=wrapped_phase_delay,
        brt_delay_s=brt_delay,
        brt_cog_delay_s=cog_delay,
        brt_resynth_delay_s=resynth_delay,
        brt_resynth_cog_delay_s=resynth_cog_delay,
        harbut_group_delay_s=phase_slope_delay,
        harbut_group_delay_fit_rms_rad=group_delay_fit_rms,
        axisymmetric_surrogate=np.asarray(surrogate),
        fourier_sign=np.asarray(FOURIER_SIGN),
    )
    print(f"Saved {output}")
    print(f"Frequency data shape: {defect_out.shape} = (frequency, receiver, source)")

    finite_phase = wrapped_phase_delay[np.isfinite(wrapped_phase_delay)]
    if finite_phase.size:
        print(
            "50 kHz wrapped phase-delay range (diagnostic only): "
            f"{finite_phase.min()*1e6:.3f} to {finite_phase.max()*1e6:.3f} us"
        )
    finite_brt = brt_delay[np.isfinite(brt_delay)]
    if finite_brt.size:
        print(
            f"{DEFAULT_CASE.ray_tomography_frequency/1e3:.0f} kHz dispersion-corrected "
            f"{100*DEFAULT_CASE.brt_arrival_threshold:.0f}% arrival-delay range (ray tomography input): "
            f"{finite_brt.min()*1e6:.3f} to {finite_brt.max()*1e6:.3f} us"
        )
    finite_cog = cog_delay[np.isfinite(cog_delay)]
    if finite_cog.size:
        print(
            "Dispersion-corrected CoG-delay range (diagnostic): "
            f"{finite_cog.min()*1e6:.3f} to {finite_cog.max()*1e6:.3f} us"
        )
    finite_resynth = resynth_delay[np.isfinite(resynth_delay)]
    if finite_resynth.size:
        print(
            "Ratio-resynthesised threshold delay range (diagnostic): "
            f"{finite_resynth.min()*1e6:.3f} to {finite_resynth.max()*1e6:.3f} us"
        )
    finite_group = phase_slope_delay[np.isfinite(phase_slope_delay)]
    if finite_group.size:
        print(
            f"{DEFAULT_CASE.group_delay_band[0]/1e3:.0f}-{DEFAULT_CASE.group_delay_band[1]/1e3:.0f} kHz "
            "phase-slope delay range (diagnostic): "
            f"{finite_group.min()*1e6:.3f} to {finite_group.max()*1e6:.3f} us"
        )
    finite_fit = group_delay_fit_rms[np.isfinite(group_delay_fit_rms)]
    if finite_fit.size:
        print(
            "Group-delay linear-phase fit RMS: "
            f"median={np.median(finite_fit):.3e} rad, "
            f"max={np.max(finite_fit):.3e} rad"
        )


if __name__ == "__main__":
    main()
