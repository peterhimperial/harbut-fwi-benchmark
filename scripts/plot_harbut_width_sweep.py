#!/usr/bin/env python3
"""Regenerate the 60 kHz HARBUT width-sweep figures from saved results only.

This deliberately treats resolution as a continuous reconstruction-performance
question rather than assigning a binary resolved/unresolved label.  It does not
rerun ray tomography or HARBUT.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SUMMARY_FILE = Path("data/processed/resolution/harbut60/harbut60_width_sweep.npz")
RESULT_ROOT = SUMMARY_FILE.parent
PLOT_ROOT = Path("data/processed/plots")
PERFORMANCE_PLOT = PLOT_ROOT / "harbut60_width_sweep_performance.png"
PROFILE_PLOT = PLOT_ROOT / "harbut60_width_sweep_profiles.png"


def _radial_mean(gx, gy, field, *, dr, r_max):
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    edges = np.arange(0.0, r_max + 2.0 * dr, dr)
    centres = 0.5 * (edges[:-1] + edges[1:])
    radial = np.full(centres.shape, np.nan, dtype=float)
    for i in range(centres.size):
        mask = (
            (radius >= edges[i])
            & (radius < edges[i + 1])
            & np.isfinite(field)
        )
        if np.any(mask):
            radial[i] = np.mean(field[mask])
    return centres, radial


def main():
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)

    with np.load(SUMMARY_FILE) as d:
        widths_mm = d["widths_mm"]
        x = d["widths_over_lambda"]
        true_centre = d["true_centre_thickness_m"] * 1e3
        rec_centre = d["reconstructed_centre_thickness_m"] * 1e3
        depth_recovery = 100.0 * d["recovered_depth_fraction"]
        rmse = d["rmse_m"] * 1e3
        wavelength_mm = float(d["wavelength_m"]) * 1e3

    fig, axes = plt.subplots(3, 1, figsize=(7.5, 9.5), constrained_layout=True, sharex=True)

    axes[0].plot(x, rec_centre, marker="o", label="HARBUT")
    axes[0].plot(x, true_centre, linestyle="--", label="true")
    axes[0].set_ylabel("centre remaining\nthickness (mm)")
    axes[0].set_title("60 kHz iterative HARBUT: elastic-data width sweep")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(x, depth_recovery, marker="o")
    axes[1].axhline(100.0, linewidth=0.9, linestyle="--")
    axes[1].set_ylabel("recovered depth (%)")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(x, rmse, marker="o")
    axes[2].set_xlabel(r"Hann width / $\lambda_{60}$")
    axes[2].set_ylabel("thickness RMSE (mm)")
    axes[2].grid(True, alpha=0.25)

    fig.savefig(PERFORMANCE_PLOT, dpi=180)
    plt.close(fig)
    print(f"Saved {PERFORMANCE_PLOT.resolve()}")

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True, sharex=True, sharey=True)
    for ax, width_mm, ratio in zip(axes.flat, widths_mm, x):
        file = RESULT_ROOT / f"w{int(round(width_mm)):03d}_d4_harbut60.npz"
        with np.load(file) as d:
            gx = d["gx"]
            gy = d["gy"]
            true = d["true_thickness"]
            rec = d["thickness_stages"][-1]

        dr = min(float(np.diff(gx).mean()), float(np.diff(gy).mean()))
        r_true, p_true = _radial_mean(gx, gy, true, dr=dr, r_max=0.14)
        r_rec, p_rec = _radial_mean(gx, gy, rec, dr=dr, r_max=0.14)
        ax.plot(r_true * 1e3, p_true * 1e3, label="true")
        ax.plot(r_rec * 1e3, p_rec * 1e3, label="HARBUT 8")
        ax.set_xlim(0.0, 140.0)
        ax.set_ylim(4.5, 10.1)
        ax.set_title(f"W={width_mm:.0f} mm ({ratio:.2f}λ)")
        ax.grid(True, alpha=0.2)

    axes[0, 0].legend()
    for ax in axes[-1, :]:
        ax.set_xlabel("radius (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("remaining thickness (mm)")

    fig.savefig(PROFILE_PLOT, dpi=180)
    plt.close(fig)
    print(f"Saved {PROFILE_PLOT.resolve()}")
    print(f"lambda_60 = {wavelength_mm:.3f} mm")


if __name__ == "__main__":
    main()
