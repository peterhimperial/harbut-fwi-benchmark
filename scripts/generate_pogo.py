#!/usr/bin/env python3
"""Generate homogeneous and defect Pogo inputs for the benchmark.

There are deliberately no command-line options.  Edit RUN_MODE below.

RUN_MODE = "axisymmetric"
    One source, all receivers.  Fast end-to-end test.  The processing script can
    rotate the one measured angular-offset profile into a full circulant matrix.

RUN_MODE = "axisymmetry_check"
    Eight source angles, all receivers.  Tests how closely the Cartesian FE mesh
    and square SRM reproduce the physically axisymmetric problem.

RUN_MODE = "full"
    All 256 sources.  Production data; no rotational-symmetry assumption.
"""

from pathlib import Path

from harbut_fwi_benchmark.case import DEFAULT_CASE, source_indices_for_mode
from harbut_fwi_benchmark.pogo_model import save_input

RUN_MODE = "axisymmetric"
VARIANTS = ("homogeneous", "defect")
OUTPUT_ROOT = Path("data/pogo")


def main() -> None:
    case = DEFAULT_CASE
    source_indices = source_indices_for_mode(RUN_MODE, case)
    print(f"Run mode: {RUN_MODE}; global source indices: {source_indices.tolist()}")

    for variant in VARIANTS:
        out = OUTPUT_ROOT / RUN_MODE / variant
        stem = f"a0_50k_{variant}_{RUN_MODE}"
        generated = save_input(
            out,
            case=case,
            variant=variant,
            source_indices=source_indices,
            stem=stem,
            preview=True,
        )
        print(f"\n{variant}: {generated.input_file}")
        print("Run Pogo in that directory so the .pogo-hist files remain beside the input.")


if __name__ == "__main__":
    main()
