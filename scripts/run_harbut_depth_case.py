#!/usr/bin/env python3
import argparse
from pathlib import Path
import run_harbut_width_sweep as sweep

WIDTH_MM = 80

def case_path(depth_mm):
    return Path("data/measurements/depth") / f"w080_d{depth_mm}.npz"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("depth_mm", type=int, choices=(2, 6))
    depth_mm = p.parse_args().depth_mm

    sweep.WIDTHS_MM = (WIDTH_MM,)
    sweep.DEFECT_DEPTH = depth_mm * 1e-3
    sweep._case_path = lambda width_mm: case_path(depth_mm)

    # Common depth-study bounds: D=6 mm has true remaining thickness 4 mm.
    sweep.TFT_THICKNESS_BOUNDS = (3.5e-3, 10.5e-3)
    sweep.MINIMUM_THICKNESS = 3.5e-3

    root = Path("data/processed/depth") / f"d{depth_mm}" / "harbut60"
    plot_root = Path("data/processed/plots/depth") / f"d{depth_mm}"
    sweep.OUTPUT_ROOT = root
    if hasattr(sweep, "SUMMARY_FILE"):
        sweep.SUMMARY_FILE = root / f"w080_d{depth_mm}_harbut60_summary.npz"
    if hasattr(sweep, "PLOT_ROOT"):
        sweep.PLOT_ROOT = plot_root
    if hasattr(sweep, "RESOLUTION_PLOT_FILE"):
        sweep.RESOLUTION_PLOT_FILE = plot_root / f"w080_d{depth_mm}_harbut60_resolution.png"
    if hasattr(sweep, "PROFILE_PLOT_FILE"):
        sweep.PROFILE_PLOT_FILE = plot_root / f"w080_d{depth_mm}_harbut60_profile.png"
    if hasattr(sweep, "ARRIVAL_PLOT_FILE"):
        sweep.ARRIVAL_PLOT_FILE = plot_root / f"w080_d{depth_mm}_harbut60_arrivals.png"

    print(f"Depth study: W={WIDTH_MM} mm, D={depth_mm} mm")
    print(f"Input: {case_path(depth_mm)}")
    sweep.main()

if __name__ == "__main__":
    main()
