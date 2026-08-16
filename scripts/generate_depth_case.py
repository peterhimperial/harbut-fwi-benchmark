#!/usr/bin/env python3

from dataclasses import replace
from pathlib import Path

from harbut_fwi_benchmark.case import DEFAULT_CASE, source_indices_for_mode
from harbut_fwi_benchmark.pogo_model import save_input


WIDTH_MM = 80
DEPTH_MM = 6

case = replace(
    DEFAULT_CASE,
    defect_width=WIDTH_MM * 1e-3,
    defect_depth=DEPTH_MM * 1e-3,
)

source_indices = source_indices_for_mode("axisymmetric", case)

out = Path("data/pogo/depth") / f"w{WIDTH_MM:03d}_d{DEPTH_MM}"
stem = f"a0_50k_hann_w{WIDTH_MM:03d}_d{DEPTH_MM}_axisymmetric"

generated = save_input(
    out,
    case=case,
    variant="defect",
    source_indices=source_indices,
    stem=stem,
    preview=True,
)

print()
print("Generated:")
print(" ", generated.input_file)
print(" ", generated.acquisition_file)
print("Run directory:")
print(" ", out)
