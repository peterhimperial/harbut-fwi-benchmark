#!/usr/bin/env python3
"""Generate the paper figures from the frozen HARBUT/FWI benchmark outputs.

This script is deliberately read-only with respect to benchmark data. It does
not run Pogo, TFT, HARBUT or FWI. By default it reads only the stable publication-facing
NPZ files under ``data/paper_results`` and writes the six publication figures
to ``paper/figures``. The --echo-runtime option reads the local Echo
reconstruction timings and rebuilds only Fig. 6.

Spatial convention throughout the benchmark is x,y:
    field[ix, iy]
so map display uses field.T to put x on the horizontal axis and y on the
vertical axis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as path_effects
import numpy as np

from harbut_fwi_benchmark.paper_results import (
    load_depth_results,
    load_three_blob_results,
    load_width_results,
    profile_for_case,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "paper_results"
FIGURE_ROOT = ROOT / "paper" / "figures"

WIDTHS_MM = (30, 40, 50, 60, 70, 80, 100, 120)
DEPTHS_MM = (2, 4, 6)
NOMINAL_THICKNESS_M = 10e-3
PROFILE_HALF_WIDTH_M = 0.15
MAP_HALF_WIDTH_MM = 200.0

WIDTH_FILE = DATA / "width_sweep.npz"
DEPTH_FILE = DATA / "depth_sweep.npz"
THREE_FILE = DATA / "three_blob.npz"


plt.rcParams.update(
    {
        "font.size": 9.0,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.0,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _scalar(value) -> float:
    return float(np.asarray(value).reshape(()))


def _save(fig: plt.Figure, stem: str) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    pdf = FIGURE_ROOT / f"{stem}.pdf"
    png = FIGURE_ROOT / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf.relative_to(ROOT)}")
    print(f"Saved {png.relative_to(ROOT)}")


def _panel_label(ax, label: str) -> None:
    ax.text(
        0.01,
        0.99,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )


def _profile(data, method, index):
    x, profile = profile_for_case(data, method, index)
    return x * 1e3, profile * 1e3


def make_width_profiles_overlay_diagnostic() -> None:
    """Optional diagnostic: all width-sweep centreline profiles on one axes.

    This is retained for comparison, but is not part of the default paper figure set.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    data = load_width_results(WIDTH_FILE)

    width_handles = []
    for i, width_mm in enumerate(WIDTHS_MM):
        colour = colours[i % len(colours)]
        x_true, true = _profile(data, "true", i)
        x_h, h_rec = _profile(data, "harbut", i)
        x_f, f_rec = _profile(data, "fwi", i)

        ax.plot(x_true, true, linestyle=":", linewidth=1.0, color=colour)
        ax.plot(x_h, h_rec, linestyle="-", linewidth=1.35, color=colour)
        ax.plot(x_f, f_rec, linestyle="--", linewidth=1.2, color=colour)
        width_handles.append(Line2D([0], [0], color=colour, lw=1.5, label=f"{width_mm} mm"))

    method_handles = [
        Line2D([0], [0], color="black", linestyle=":", lw=1.1, label="true"),
        Line2D([0], [0], color="black", linestyle="-", lw=1.4, label="HARBUT"),
        Line2D([0], [0], color="black", linestyle="--", lw=1.2, label="FWI"),
    ]

    ax.set_xlabel("position, x (mm)")
    ax.set_ylabel("remaining thickness (mm)")
    ax.set_xlim(-PROFILE_HALF_WIDTH_M * 1e3, PROFILE_HALF_WIDTH_M * 1e3)
    ax.set_ylim(5.5, 10.15)
    ax.grid(True, alpha=0.2)

    first_legend = ax.legend(
        handles=width_handles,
        title="Hann width, W",
        ncol=2,
        loc="lower right",
        frameon=False,
    )
    ax.add_artist(first_legend)
    ax.legend(handles=method_handles, loc="lower left", frameon=False)

    _save(fig, "diagnostic_width_profiles_overlay")


def make_width_profiles() -> None:
    """Fig. 1: one width-sweep centreline profile per panel, common axes."""
    data = load_width_results(WIDTH_FILE)

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(9.0, 5.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for idx, (ax, width_mm) in enumerate(zip(axes.flat, WIDTHS_MM)):
        x_true, true = _profile(data, "true", idx)
        x_h, h_rec = _profile(data, "harbut", idx)
        x_f, f_rec = _profile(data, "fwi", idx)

        ax.plot(x_true, true, linestyle=":", linewidth=1.2, label="true")
        ax.plot(x_h, h_rec, linestyle="-", linewidth=1.35, label="HARBUT")
        ax.plot(x_f, f_rec, linestyle="--", linewidth=1.25, label="FWI")
        ratio = float(data["widths_over_lambda"][idx])
        panel = chr(ord("a") + idx)
        ax.set_title(f"({panel}) W={width_mm} mm ({ratio:.2f}$\\lambda_{{60}}$)")
        ax.grid(True, alpha=0.2)

    for ax in axes[-1, :]:
        ax.set_xlabel("x (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("remaining thickness (mm)")
    for ax in axes.flat:
        ax.set_xlim(-PROFILE_HALF_WIDTH_M * 1e3, PROFILE_HALF_WIDTH_M * 1e3)
        ax.set_ylim(5.5, 10.15)
    axes[0, 0].legend(frameon=False, loc="lower left")

    _save(fig, "fig01_width_profiles")


def make_width_summary() -> None:
    data = load_width_results(WIDTH_FILE)
    x = data["widths_over_lambda"]
    h_recovery = 100 * data["harbut_recovered_depth_fraction"]
    f_recovery = 100 * data["fwi_recovered_depth_fraction"]
    h_rmse = 1e3 * data["harbut_rmse_m"]
    f_rmse = 1e3 * data["fwi_rmse_m"]

    fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.2), sharex=True, constrained_layout=True)

    axes[0].plot(x, h_recovery, marker="o", label="HARBUT")
    axes[0].plot(x, f_recovery, marker="s", label="FWI")
    axes[0].axhline(100.0, linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("recovered wall-loss depth (%)")
    axes[0].set_ylim(0.0, 105.0)
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.2)
    _panel_label(axes[0], "(a)")

    axes[1].plot(x, h_rmse, marker="o", label="HARBUT")
    axes[1].plot(x, f_rmse, marker="s", label="FWI")
    axes[1].set_xlabel(r"Hann width, $W/\lambda_{60}$")
    axes[1].set_ylabel("thickness RMSE (mm)")
    axes[1].grid(True, alpha=0.2)
    _panel_label(axes[1], "(b)")

    _save(fig, "fig02_width_summary")


def make_depth_profiles() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    depth_handles = []
    data = load_depth_results(DEPTH_FILE)

    for i, depth_mm in enumerate(DEPTHS_MM):
        colour = colours[i % len(colours)]
        x_true, true = _profile(data, "true", i)
        x_h, h_rec = _profile(data, "harbut", i)
        x_f, f_rec = _profile(data, "fwi", i)

        ax.plot(x_true, true, linestyle=":", linewidth=1.0, color=colour)
        ax.plot(x_h, h_rec, linestyle="-", linewidth=1.4, color=colour)
        ax.plot(x_f, f_rec, linestyle="--", linewidth=1.25, color=colour)
        depth_handles.append(Line2D([0], [0], color=colour, lw=1.5, label=f"D={depth_mm} mm"))

    method_handles = [
        Line2D([0], [0], color="black", linestyle=":", lw=1.1, label="true"),
        Line2D([0], [0], color="black", linestyle="-", lw=1.4, label="HARBUT"),
        Line2D([0], [0], color="black", linestyle="--", lw=1.2, label="FWI"),
    ]

    ax.set_xlabel("position, x (mm)")
    ax.set_ylabel("remaining thickness (mm)")
    ax.set_xlim(-PROFILE_HALF_WIDTH_M * 1e3, PROFILE_HALF_WIDTH_M * 1e3)
    ax.set_ylim(3.5, 10.2)
    ax.grid(True, alpha=0.2)

    first_legend = ax.legend(handles=depth_handles, loc="lower right", frameon=False)
    ax.add_artist(first_legend)
    ax.legend(handles=method_handles, loc="lower left", frameon=False)

    _save(fig, "fig03_depth_profiles")


def make_depth_summary() -> None:
    data = load_depth_results(DEPTH_FILE)
    depth = data["depths_mm"]
    h_recovery = 100 * data["harbut_recovered_depth_fraction"]
    f_recovery = 100 * data["fwi_recovered_depth_fraction"]
    h_rmse = 1e3 * data["harbut_rmse_m"]
    f_rmse = 1e3 * data["fwi_rmse_m"]

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 6.0), sharex=True, constrained_layout=True)

    axes[0].plot(depth, h_recovery, marker="o", label="HARBUT")
    axes[0].plot(depth, f_recovery, marker="s", label="FWI")
    axes[0].axhline(100.0, linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("recovered wall-loss depth (%)")
    axes[0].set_ylim(65.0, 105.0)
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.2)
    _panel_label(axes[0], "(a)")

    axes[1].plot(depth, h_rmse, marker="o", label="HARBUT")
    axes[1].plot(depth, f_rmse, marker="s", label="FWI")
    axes[1].set_xlabel("true wall-loss depth, D (mm)")
    axes[1].set_ylabel("thickness RMSE (mm)")
    axes[1].set_xticks(depth)
    axes[1].grid(True, alpha=0.2)
    _panel_label(axes[1], "(b)")

    _save(fig, "fig04_depth_summary")


def _map_extent_mm(gx, gy):
    return [float(gx[0]) * 1e3, float(gx[-1]) * 1e3, float(gy[0]) * 1e3, float(gy[-1]) * 1e3]


def make_three_blob() -> None:
    data = load_three_blob_results(THREE_FILE)
    centres = data["defect_centres_m"]
    depths = data["defect_depths_m"]
    h_centres_mm = data["harbut_centre_thickness_m"] * 1e3
    f_centres_mm = data["fwi_centre_thickness_m"] * 1e3

    true_h = data["true_thickness_m"] * 1e3
    h_map = data["harbut_thickness_m"] * 1e3
    f_map = data["fwi_thickness_m"] * 1e3
    analytical_true_min_mm = (NOMINAL_THICKNESS_M - float(np.max(depths))) * 1e3
    vmin = float(min(analytical_true_min_mm, np.nanmin(h_map), np.nanmin(f_map)))
    vmax = NOMINAL_THICKNESS_M * 1e3

    h_rmse = _scalar(data["harbut_rmse_m"]) * 1e3
    f_rmse = _scalar(data["fwi_rmse_m"]) * 1e3

    fig = plt.figure(figsize=(10.0, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=(1.0, 0.72))
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax_centres = fig.add_subplot(gs[1, :])

    map_data = (
        (axes[0], data["true_x_m"], data["true_y_m"], true_h, "True thickness"),
        (axes[1], data["harbut_x_m"], data["harbut_y_m"], h_map, f"HARBUT   RMSE={h_rmse:.3f} mm"),
        (axes[2], data["fwi_x_m"], data["fwi_y_m"], f_map, f"FWI   RMSE={f_rmse:.3f} mm"),
    )

    image = None
    for idx, (ax, gx, gy, field_mm, title) in enumerate(map_data):
        image = ax.imshow(
            field_mm.T,
            origin="lower",
            extent=_map_extent_mm(gx, gy),
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        centre_x = centres[:, 0] * 1e3
        centre_y = centres[:, 1] * 1e3
        ax.plot(
            centre_x, centre_y, "+", color="black", markersize=8,
            markeredgewidth=2.4, linestyle="none",
        )
        ax.plot(
            centre_x, centre_y, "+", color="white", markersize=8,
            markeredgewidth=1.25, linestyle="none",
        )
        for blob_index, (x_mm, y_mm) in enumerate(zip(centre_x, centre_y), start=1):
            label = ax.annotate(
                str(blob_index),
                xy=(x_mm, y_mm),
                xytext=(6, 6),
                textcoords="offset points",
                color="white",
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="bottom",
            )
            label.set_path_effects([
                path_effects.Stroke(linewidth=2.0, foreground="black"),
                path_effects.Normal(),
            ])
        ax.set_xlim(-MAP_HALF_WIDTH_MM, MAP_HALF_WIDTH_MM)
        ax.set_ylim(-MAP_HALF_WIDTH_MM, MAP_HALF_WIDTH_MM)
        ax.set_title(title)
        ax.set_xlabel("x (mm)")
        if idx == 0:
            ax.set_ylabel("y (mm)")
        _panel_label(ax, f"({chr(ord('a') + idx)})")

    cbar = fig.colorbar(image, ax=axes, shrink=0.86, pad=0.02)
    cbar.set_label("remaining thickness (mm)")

    # The three blobs are independent test objects rather than samples from an
    # ordered sweep, so do not join their points.  Express the result as recovered
    # wall-loss depth, which puts all three defects on the same quantitative scale.
    blob = np.arange(1, 4, dtype=float)
    h_recovery_pct = (NOMINAL_THICKNESS_M * 1e3 - h_centres_mm) / (depths * 1e3) * 100.0
    f_recovery_pct = (NOMINAL_THICKNESS_M * 1e3 - f_centres_mm) / (depths * 1e3) * 100.0
    offset = 0.10
    ax_centres.axhline(100.0, linestyle=":", linewidth=1.0, label="exact recovery")
    ax_centres.plot(blob - offset, h_recovery_pct, marker="o", linestyle="none", label="HARBUT")
    ax_centres.plot(blob + offset, f_recovery_pct, marker="s", linestyle="none", label="FWI")
    ax_centres.set_xticks(blob, [f"blob {i}" for i in blob.astype(int)])
    ax_centres.set_ylabel("recovered wall-loss depth (%)")
    ax_centres.set_ylim(50.0, 105.0)
    ax_centres.grid(True, axis="y", alpha=0.2)
    ax_centres.legend(frameon=False, ncol=3)
    _panel_label(ax_centres, "(d)")

    _save(fig, "fig05_three_blob")



def make_runtime(*, echo: bool = False) -> None:
    """Fig. 6: width-sweep timings and one non-axisymmetric case."""
    width = load_width_results(WIDTH_FILE)
    if echo:
        echo_root = ROOT / "data" / "processed" / "echo"
        with np.load(echo_root / "harbut60" / "w200_d5_harbut60.npz") as h:
            diffraction_s = float(h["harbut_wall_time_history_s"].sum())
            initialisation_s = _scalar(h["tft_wall_time_s"])
        with np.load(echo_root / "fwi_lbfgs" / "w200_d4_fwi_lbfgs.npz") as f:
            inversion_s = float(f["stage_wall_time_s"].sum())
        case_label = "Echo reconstruction (workstation B)"
    else:
        three = load_three_blob_results(THREE_FILE)
        diffraction_s = _scalar(three["harbut_time_s"])
        initialisation_s = _scalar(three["tft_time_s"])
        inversion_s = _scalar(three["fwi_time_s"])
        case_label = "three-blob reconstruction"
    combined_s = diffraction_s + initialisation_s

    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    method_colours = colours[:3]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True, constrained_layout=True)

    x = np.arange(width["widths_mm"].size, dtype=float)
    width_labels = [f"{value:.0f}" for value in width["widths_mm"]]
    h_time = width["harbut_time_s"]
    tft_time = width["tft_time_s"]
    f_time = width["fwi_time_s"]

    axes[0].semilogy(
        x, h_time, marker="o", color=method_colours[0], label="iterative HARBUT"
    )
    axes[0].semilogy(
        x, h_time + tft_time, marker="s", color=method_colours[1], label="TFT + HARBUT"
    )
    axes[0].semilogy(
        x, f_time, marker="^", color=method_colours[2], label="FWI"
    )
    axes[0].set_xticks(x, width_labels)
    axes[0].set_xlabel("Hann width, W (mm)" + (" (workstation A)" if echo else ""))
    axes[0].set_ylabel("wall-clock time (s)")
    axes[0].grid(True, which="both", alpha=0.2)
    axes[0].legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        loc="upper left",
    )
    axes[0].text(
        0.99, 0.99, "(a)", transform=axes[0].transAxes,
        ha="right", va="top", fontweight="bold",
    )

    # Plot the three timing definitions as separate points.
    case_x = np.arange(3, dtype=float)
    case_times = np.asarray([diffraction_s, combined_s, inversion_s])
    case_labels = ["iterative\nHARBUT", "TFT +\nHARBUT", "FWI"]
    markers = ("o", "s", "^")
    for x_i, time_i, marker, colour in zip(case_x, case_times, markers, method_colours):
        axes[1].semilogy(
            [x_i],
            [time_i],
            marker=marker,
            markersize=7,
            linestyle="none",
            color=colour,
        )

    axes[1].set_xticks(case_x, case_labels)
    axes[1].set_xlabel(case_label)
    axes[1].grid(True, axis="y", which="both", alpha=0.2)
    axes[1].set_xlim(-0.55, 2.55)
    _panel_label(axes[1], "(b)")

    def format_time(seconds: float) -> str:
        if seconds >= 60.0:
            return f"{seconds / 60.0:.1f} min"
        return f"{seconds:.2f} s"

    for index, (x_i, time_i) in enumerate(zip(case_x, case_times)):
        below_marker = index == 2
        axes[1].annotate(
            format_time(float(time_i)),
            xy=(x_i, time_i),
            xytext=(0, -10 if below_marker else 8),
            textcoords="offset points",
            ha="center",
            va="top" if below_marker else "bottom",
            fontsize=8,
        )

    speedup = inversion_s / combined_s
    axes[1].text(
        0.98,
        0.04,
        f"FWI / (TFT + HARBUT) = {speedup:.0f}×",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )

    _save(fig, "fig06_runtime")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--echo-runtime", action="store_true",
                        help="Regenerate only Fig. 6, using the local Echo timings in panel (b).")
    args = parser.parse_args()
    if args.echo_runtime:
        make_runtime(echo=True)
        return
    print(f"Benchmark root: {ROOT}")
    print("Reading frozen results only; no inversion will be run.\n")

    # Final paper figure set.  The separate-panel width plot is intentionally
    # used because it makes the near-coincidence of HARBUT and FWI clearest.
    make_width_profiles()
    make_width_summary()
    make_depth_profiles()
    make_depth_summary()
    make_three_blob()
    make_runtime()

    print("\nDone.")


if __name__ == "__main__":
    main()
