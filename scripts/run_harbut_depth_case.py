#!/usr/bin/env python3
import argparse
from pathlib import Path

from harbut_fwi_benchmark.production_harbut import run_axisymmetric_cases

WIDTH_MM = 80

def case_path(depth_mm):
    return Path("data/measurements/depth") / f"w080_d{depth_mm}.npz"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("depth_mm", type=int, choices=(2, 6))
    depth_mm = p.parse_args().depth_mm

    root = Path("data/processed/depth") / f"d{depth_mm}" / "harbut60"
    plot_root = Path("data/processed/plots/depth") / f"d{depth_mm}"
    print(f"Depth study: W={WIDTH_MM} mm, D={depth_mm} mm")
    print(f"Input: {case_path(depth_mm)}")
    run_axisymmetric_cases(
        widths_mm=(WIDTH_MM,),
        defect_depth=depth_mm * 1e-3,
        measurement_path=lambda _width_mm: case_path(depth_mm),
        output_root=root,
        plot_root=plot_root,
        summary_file=root / f"w080_d{depth_mm}_harbut60_summary.npz",
        resolution_plot_file=plot_root / f"w080_d{depth_mm}_harbut60_resolution.png",
        profile_plot_file=plot_root / f"w080_d{depth_mm}_harbut60_profile.png",
        arrival_plot_file=plot_root / f"w080_d{depth_mm}_harbut60_arrivals.png",
        minimum_thickness=3.5e-3,
        ray_tomography_thickness_bounds=(3.5e-3, 10.5e-3),
    )

if __name__ == "__main__":
    main()
