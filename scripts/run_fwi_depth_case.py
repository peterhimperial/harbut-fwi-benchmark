#!/usr/bin/env python3
import argparse
from pathlib import Path
import run_fwi_width_sweep as sweep

WIDTH_MM = 80

def case_path(depth_mm):
    return Path("data/measurements/depth") / f"w080_d{depth_mm}.npz"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("depth_mm", type=int, choices=(2, 6))
    depth_mm = p.parse_args().depth_mm

    sweep.WIDTHS_MM = (WIDTH_MM,)
    sweep.VALIDATE_80_AGAINST_PROCESSED = False
    sweep.DEFECT_DEPTH = depth_mm * 1e-3
    sweep.harbut_sweep._case_path = lambda width_mm: case_path(depth_mm)

    root = Path("data/processed/depth") / f"d{depth_mm}" / "fwi_lbfgs"
    plot_root = Path("data/processed/plots/depth") / f"d{depth_mm}"
    sweep.OUTPUT_ROOT = root
    if hasattr(sweep, "SUMMARY_FILE"):
        sweep.SUMMARY_FILE = root / f"w080_d{depth_mm}_fwi_lbfgs.npz"
    if hasattr(sweep, "PLOT_ROOT"):
        sweep.PLOT_ROOT = plot_root
    if hasattr(sweep, "PERFORMANCE_PLOT_FILE"):
        sweep.PERFORMANCE_PLOT_FILE = plot_root / f"w080_d{depth_mm}_fwi_performance.png"
    if hasattr(sweep, "PROFILE_PLOT_FILE"):
        sweep.PROFILE_PLOT_FILE = plot_root / f"w080_d{depth_mm}_fwi_profile.png"

    print(f"Depth study: W={WIDTH_MM} mm, D={depth_mm} mm")
    print(f"Input: {case_path(depth_mm)}")
    sweep.main()

if __name__ == "__main__":
    main()
