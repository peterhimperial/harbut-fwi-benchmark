#!/usr/bin/env python3
"""Convert Pogo history files to compact common inversion data."""

from pathlib import Path

import numpy as np

from harbut_fwi_benchmark.axisymmetry import (
    axisymmetric_profile,
    axisymmetry_relative_error,
    expand_circulant_profile,
    reciprocity_relative_error,
)
from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.pogo_data import load_frequency_data
from harbut_fwi_benchmark.spectra import phase_delay_from_reference

RUN_MODE = "axisymmetric"
FOURIER_SIGN = -1
DATA_ROOT = Path("data/pogo")
OUTPUT_ROOT = Path("data/processed")


def _load_variant(variant: str):
    run_dir = DATA_ROOT / RUN_MODE / variant
    stem = f"a0_50k_{variant}_{RUN_MODE}"
    acq = run_dir / f"{stem}_acquisition.npz"
    return load_frequency_data(
        run_dir,
        stem,
        acq,
        DEFAULT_CASE.processing_frequencies,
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
    phase_delay = phase_delay_from_reference(
        harbut_total,
        harbut_incident,
        DEFAULT_CASE.harbut_frequency,
        mask_diagonal=True,
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
    np.savez_compressed(
        output,
        frequencies_hz=frequencies,
        fwi_frequencies_hz=np.asarray(DEFAULT_CASE.fwi_frequencies),
        harbut_frequency_hz=np.asarray(DEFAULT_CASE.harbut_frequency),
        array_xy=xy_h,
        source_indices=output_source_indices,
        homogeneous=homogeneous_out,
        defect=defect_out,
        scattered=defect_out - homogeneous_out,
        harbut_incident=harbut_incident,
        harbut_total=harbut_total,
        harbut_phase_delay_s=phase_delay,
        axisymmetric_surrogate=np.asarray(surrogate),
        fourier_sign=np.asarray(FOURIER_SIGN),
    )
    print(f"Saved {output}")
    print(f"Frequency data shape: {defect_out.shape} = (frequency, receiver, source)")
    finite_delay = phase_delay[np.isfinite(phase_delay)]
    if finite_delay.size:
        print(
            "50 kHz wrapped phase-delay range: "
            f"{finite_delay.min()*1e6:.3f} to {finite_delay.max()*1e6:.3f} us"
        )


if __name__ == "__main__":
    main()
