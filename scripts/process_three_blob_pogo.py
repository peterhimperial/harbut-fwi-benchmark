#!/usr/bin/env python3
"""Extract compact frequency-domain data from the full 256-shot three-blob Pogo run."""

from pathlib import Path
import numpy as np

from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.pogo_data import (
    load_frequency_band_data,
    load_frequency_data,
)
from harbut_fwi_benchmark.spectra import PHASOR_FOURIER_SIGN


RUN_DIR = Path("data/pogo/three_blob/full")
STEM = "a0_50k_three_blob_full"
ACQUISITION_FILE = RUN_DIR / f"{STEM}_acquisition.npz"
TRUTH_FILE = RUN_DIR / f"{STEM}_truth.npz"
OUTPUT_DIR = Path("data/processed/three_blob")
OUTPUT_FILE = OUTPUT_DIR / f"{STEM}_processed.npz"

FWI_FREQUENCIES = np.asarray((35e3, 60e3), dtype=float)
GROUP_DELAY_BAND = tuple(DEFAULT_CASE.group_delay_band)


def main():
    missing = [
        RUN_DIR / f"{STEM}-{i:03d}.pogo-hist"
        for i in range(1, DEFAULT_CASE.n_transducers + 1)
        if not (RUN_DIR / f"{STEM}-{i:03d}.pogo-hist").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing Pogo histories:\n  " + "\n  ".join(str(p) for p in missing)
        )
    if not ACQUISITION_FILE.is_file():
        raise FileNotFoundError(ACQUISITION_FILE)
    if not TRUTH_FILE.is_file():
        raise FileNotFoundError(TRUTH_FILE)

    print(f"Found all {DEFAULT_CASE.n_transducers} Pogo histories.")
    print(f"Extracting {FWI_FREQUENCIES/1e3} kHz ...", flush=True)

    exact, source_indices, array_xy = load_frequency_data(
        RUN_DIR,
        STEM,
        ACQUISITION_FILE,
        FWI_FREQUENCIES,
        fourier_sign=PHASOR_FOURIER_SIGN,
    )
    exact = np.asarray(exact, dtype=np.complex128)
    source_indices = np.asarray(source_indices, dtype=np.int64)
    array_xy = np.asarray(array_xy, dtype=float)

    expected_sources = np.arange(DEFAULT_CASE.n_transducers, dtype=np.int64)
    if not np.array_equal(source_indices, expected_sources):
        raise ValueError(
            f"Expected full source set 0..{DEFAULT_CASE.n_transducers-1}; "
            f"got {source_indices}"
        )
    expected_shape = (
        FWI_FREQUENCIES.size,
        DEFAULT_CASE.n_transducers,
        DEFAULT_CASE.n_transducers,
    )
    if exact.shape != expected_shape:
        raise ValueError(f"Exact-frequency data shape {exact.shape}, expected {expected_shape}")

    print(
        f"Extracting native FFT band "
        f"{GROUP_DELAY_BAND[0]/1e3:.0f}-{GROUP_DELAY_BAND[1]/1e3:.0f} kHz ...",
        flush=True,
    )
    band_f, band, band_sources, band_xy = load_frequency_band_data(
        RUN_DIR,
        STEM,
        ACQUISITION_FILE,
        GROUP_DELAY_BAND,
        fourier_sign=PHASOR_FOURIER_SIGN,
    )
    band_f = np.asarray(band_f, dtype=float)
    band = np.asarray(band, dtype=np.complex128)
    band_sources = np.asarray(band_sources, dtype=np.int64)
    band_xy = np.asarray(band_xy, dtype=float)

    if not np.array_equal(band_sources, source_indices):
        raise ValueError("Exact-frequency and band source selections differ")
    if not np.allclose(band_xy, array_xy, rtol=0.0, atol=0.0):
        raise ValueError("Exact-frequency and band array coordinates differ")
    if band.shape[1:] != (DEFAULT_CASE.n_transducers, DEFAULT_CASE.n_transducers):
        raise ValueError(f"Unexpected band-data shape {band.shape}")

    # Full acquisition should be reciprocal. This is only a diagnostic; do not
    # symmetrise the data here.
    for i, f in enumerate(FWI_FREQUENCIES):
        denom = max(float(np.linalg.norm(exact[i])), np.finfo(float).tiny)
        reciprocity = float(np.linalg.norm(exact[i] - exact[i].T) / denom)
        print(f"  {f/1e3:.0f} kHz reciprocity relative RMS: {reciprocity:.3e}")

    with np.load(TRUTH_FILE, allow_pickle=False) as truth:
        truth_x = np.asarray(truth["x"], dtype=float)
        truth_y = np.asarray(truth["y"], dtype=float)
        truth_thickness = np.asarray(truth["thickness_m"], dtype=float)
        blob_centres = np.asarray(truth["blob_centres_m"], dtype=float)
        blob_widths = np.asarray(truth["blob_widths_m"], dtype=float)
        blob_depths = np.asarray(truth["blob_depths_m"], dtype=float)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        frequencies_hz=FWI_FREQUENCIES,
        defect=exact,
        band_frequencies_hz=band_f,
        defect_band=band,
        source_indices=source_indices,
        array_xy=array_xy,
        fourier_sign=np.asarray(PHASOR_FOURIER_SIGN),
        truth_x=truth_x,
        truth_y=truth_y,
        true_thickness_m=truth_thickness,
        blob_centres_m=blob_centres,
        blob_widths_m=blob_widths,
        blob_depths_m=blob_depths,
    )

    print(f"Saved {OUTPUT_FILE}")
    print(f"  exact data: {exact.shape}")
    print(f"  band data:  {band.shape}, {band_f.size} frequencies")
    print(f"  truth:      {truth_thickness.shape}")


if __name__ == "__main__":
    main()
