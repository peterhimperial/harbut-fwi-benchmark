#!/usr/bin/env python3
"""Diagnose sensitivity of narrow-defect HARBUT reconstructions to k-space cutoff.

This is intentionally a development diagnostic.  It reruns only the 30, 40 and
50 mm elastic Pogo cases for several HARBUT k-space tapers, while leaving the
validated width-sweep outputs untouched.

Run from the repository root:
    python scripts/run_harbut_klimit_sensitivity.py
"""

from pathlib import Path

from harbut_fwi_benchmark import production_harbut as sweep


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
    root = Path("data/processed/diagnostics/harbut_klimits")
    plot_root = Path("data/processed/plots")

    for limits in K_LIMIT_SETS:
        tag = _tag(limits)
        out = root / tag

        print("\n" + "#" * 78)
        print(
            f"HARBUT k-limit sensitivity: K_LIMITS={limits}; "
            f"widths={WIDTHS_MM} mm"
        )
        print("#" * 78)
        sweep.run_axisymmetric_cases(
            widths_mm=WIDTHS_MM,
            output_root=out,
            summary_file=out / "summary.npz",
            resolution_plot_file=plot_root / f"harbut60_klimit_{tag}_performance.png",
            profile_plot_file=plot_root / f"harbut60_klimit_{tag}_profiles.png",
            arrival_plot_file=plot_root / f"harbut60_klimit_{tag}_arrivals.png",
            k_limits=limits,
        )

    print("\nDiagnostic outputs:")
    print(f"  data:  {root}")
    print("  plots: data/processed/plots/harbut60_klimit_*_profiles.png")


if __name__ == "__main__":
    main()
