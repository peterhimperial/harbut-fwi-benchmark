#!/usr/bin/env python3
"""Diagnose sensitivity of narrow-defect HARBUT reconstructions to k-space cutoff.

This is intentionally a development diagnostic.  It reruns only the 30, 40 and
50 mm elastic Pogo cases for several HARBUT k-space tapers, while leaving the
validated width-sweep outputs untouched.

Run from the repository root:
    python scripts/run_harbut_klimit_sensitivity.py
"""

from pathlib import Path

import run_harbut_width_sweep as sweep


WIDTHS_MM = (30, 40, 50)

# HARBUT K_LIMITS define the start and end of the high-object-wavenumber taper,
# normalised by the background wavenumber k0.  Progressively lower the retained
# high-k content while leaving every other reconstruction setting unchanged.
K_LIMIT_SETS = (
    (1.70, 1.95),  # current production setting
    (1.50, 1.75),
    (1.30, 1.55),
    (1.10, 1.35),
)


def _tag(limits):
    lo, hi = limits
    return f"k{lo:.2f}_{hi:.2f}".replace(".", "p")


def main():
    original = {
        "WIDTHS_MM": sweep.WIDTHS_MM,
        "K_LIMITS": sweep.K_LIMITS,
        "OUTPUT_ROOT": sweep.OUTPUT_ROOT,
        "SUMMARY_FILE": sweep.SUMMARY_FILE,
        "RESOLUTION_PLOT_FILE": sweep.RESOLUTION_PLOT_FILE,
        "PROFILE_PLOT_FILE": sweep.PROFILE_PLOT_FILE,
    }

    root = Path("data/processed/diagnostics/harbut_klimits")
    plot_root = Path("data/processed/plots")

    try:
        for limits in K_LIMIT_SETS:
            tag = _tag(limits)
            out = root / tag

            sweep.WIDTHS_MM = WIDTHS_MM
            sweep.K_LIMITS = limits
            sweep.OUTPUT_ROOT = out
            sweep.SUMMARY_FILE = out / "summary.npz"
            sweep.RESOLUTION_PLOT_FILE = (
                plot_root / f"harbut60_klimit_{tag}_performance.png"
            )
            sweep.PROFILE_PLOT_FILE = (
                plot_root / f"harbut60_klimit_{tag}_profiles.png"
            )

            print("\n" + "#" * 78)
            print(
                f"HARBUT k-limit sensitivity: K_LIMITS={limits}; "
                f"widths={WIDTHS_MM} mm"
            )
            print("#" * 78)
            sweep.main()
    finally:
        for name, value in original.items():
            setattr(sweep, name, value)

    print("\nDiagnostic outputs:")
    print(f"  data:  {root}")
    print("  plots: data/processed/plots/harbut60_klimit_*_profiles.png")


if __name__ == "__main__":
    main()
