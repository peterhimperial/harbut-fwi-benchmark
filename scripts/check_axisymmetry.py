#!/usr/bin/env python3
"""Report FE rotational-symmetry error from an axisymmetry_check run."""

from pathlib import Path

from harbut_fwi_benchmark.axisymmetry import axisymmetry_relative_error
from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.pogo_data import load_frequency_data

RUN_MODE = "axisymmetry_check"
DATA_ROOT = Path("data/pogo")


def main() -> None:
    for variant in ("homogeneous", "defect"):
        run_dir = DATA_ROOT / RUN_MODE / variant
        stem = f"a0_50k_{variant}_{RUN_MODE}"
        data, source_indices, _ = load_frequency_data(
            run_dir,
            stem,
            run_dir / f"{stem}_acquisition.npz",
            DEFAULT_CASE.processing_frequencies,
        )
        print(f"{variant}; sources {source_indices.tolist()}")
        for fi, frequency in enumerate(DEFAULT_CASE.processing_frequencies):
            print(
                f"  {frequency/1e3:5.1f} kHz: "
                f"relative rotational-symmetry error = "
                f"{axisymmetry_relative_error(data[fi], source_indices):.3e}"
            )


if __name__ == "__main__":
    main()
