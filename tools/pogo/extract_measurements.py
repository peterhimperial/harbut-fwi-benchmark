#!/usr/bin/env python3
"""Extract one solver-neutral measurement NPZ from existing Pogo histories."""

import argparse
from pathlib import Path

import numpy as np

from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.measurements import MeasurementSet, save_measurements
from harbut_fwi_benchmark.spectra import PHASOR_FOURIER_SIGN
from pogo_data import load_measurement_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("stem")
    parser.add_argument("output", type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--axisymmetric", action="store_true")
    args = parser.parse_args()

    acquisition = args.run_dir / f"{args.stem}_acquisition.npz"
    exact, band_frequencies, band, sources, xy = load_measurement_data(
        args.run_dir,
        args.stem,
        acquisition,
        DEFAULT_CASE.processing_frequencies,
        DEFAULT_CASE.brt_resynthesis_band,
        fourier_sign=PHASOR_FOURIER_SIGN,
    )

    measurements = MeasurementSet(
        case_id=args.case_id,
        frequencies_hz=np.asarray(DEFAULT_CASE.processing_frequencies, dtype=float),
        field_exact=exact,
        band_frequencies_hz=band_frequencies,
        field_band=band,
        array_xy_m=xy,
        source_indices=sources,
        receiver_indices=np.arange(xy.shape[0], dtype=np.int64),
        axisymmetric=args.axisymmetric,
    )
    save_measurements(args.output, measurements)
    print(f"Saved {args.output}")
    print(f"  exact: {measurements.field_exact.shape}")
    print(f"  band:  {measurements.field_band.shape}")


if __name__ == "__main__":
    main()
