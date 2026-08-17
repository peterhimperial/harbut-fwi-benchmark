#!/usr/bin/env python3
"""Generate the paper figures from the frozen HARBUT/FWI benchmark outputs.

This script is deliberately read-only with respect to benchmark data.  It does
not run Pogo, TFT, HARBUT or FWI.  It reads the frozen NPZ/CSV results already
present in the benchmark repository and writes the six publication figures to
``paper/figures``.  A small three-blob convergence CSV is also written under
``paper/figures/diagnostics``.

Spatial convention throughout the benchmark is x,y:
    field[ix, iy]
so map display uses field.T to put x on the horizontal axis and y on the
vertical axis.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS_CSV = ROOT / "RESULTS.csv"
FIGURE_ROOT = ROOT / "paper" / "figures"

WIDTHS_MM = (30, 40, 50, 60, 70, 80, 100, 120)
DEPTHS_MM = (2, 4, 6)
NOMINAL_THICKNESS_M = 10e-3
PROFILE_HALF_WIDTH_M = 0.15
MAP_HALF_WIDTH_MM = 200.0

H_WIDTH_ROOT = DATA / "resolution" / "harbut60"
F_WIDTH_ROOT = DATA / "resolution" / "fwi_lbfgs"
H_THREE_FILE = DATA / "three_blob" / "harbut60" / "three_blob_harbut60.npz"
F_THREE_FILE = DATA / "three_blob" / "fwi_lbfgs" / "three_blob_fwi_lbfgs.npz"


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


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required frozen result is missing: {path}")
    return path


def _load(path: Path, required=()) -> dict[str, np.ndarray]:
    _require(path)
    with np.load(path, allow_pickle=False) as d:
        missing = [key for key in required if key not in d.files]
        if missing:
            raise KeyError(f"{path}: missing required arrays {missing}")
        return {key: np.asarray(d[key]) for key in d.files}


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


def _centreline_x(gx, gy, field):
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    field = np.asarray(field, dtype=float)
    if field.shape != (gx.size, gy.size):
        raise ValueError(
            f"Field shape {field.shape} is incompatible with x,y grids "
            f"({gx.size}, {gy.size})"
        )
    iy = int(np.argmin(np.abs(gy)))
    if abs(float(gy[iy])) > 0.51 * abs(float(np.diff(gy).mean())):
        raise ValueError("Could not identify y=0 centreline")
    return gx, field[:, iy]


def _selected_profile(gx, gy, field):
    x, profile = _centreline_x(gx, gy, field)
    selected = np.abs(x) <= PROFILE_HALF_WIDTH_M
    return x[selected] * 1e3, profile[selected] * 1e3


def _width_files(width_mm: int):
    h = H_WIDTH_ROOT / f"w{width_mm:03d}_d4_harbut60.npz"
    f = F_WIDTH_ROOT / f"w{width_mm:03d}_d4_fwi_lbfgs.npz"
    return h, f


def _depth_files(depth_mm: int):
    if depth_mm == 4:
        return _width_files(80)

    h = (
        DATA
        / "depth"
        / f"d{depth_mm}"
        / "harbut60"
        / f"w080_d{depth_mm}_harbut60.npz"
    )

    # Historical naming wart in run_fwi_width_sweep.py: the detailed result is
    # always written with ``_d4_`` in its filename.  The embedded
    # defect_depth_m is therefore checked below before the field is accepted.
    f = (
        DATA
        / "depth"
        / f"d{depth_mm}"
        / "fwi_lbfgs"
        / "w080_d4_fwi_lbfgs.npz"
    )
    return h, f


def _load_pair(h_file: Path, f_file: Path, *, expected_width_mm=None, expected_depth_mm=None):
    h = _load(
        h_file,
        required=("gx", "gy", "true_thickness", "thickness_stages", "defect_depth_m"),
    )
    f = _load(
        f_file,
        required=("gx", "gy", "true_thickness", "thickness", "defect_depth_m"),
    )

    if expected_depth_mm is not None:
        expected = expected_depth_mm * 1e-3
        for label, d, path in (("HARBUT", h, h_file), ("FWI", f, f_file)):
            actual = _scalar(d["defect_depth_m"])
            if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
                raise ValueError(
                    f"{label} file {path} contains defect_depth_m={actual:g}, "
                    f"expected {expected:g}"
                )

    if expected_width_mm is not None:
        expected = expected_width_mm * 1e-3
        for label, d, path in (("HARBUT", h, h_file), ("FWI", f, f_file)):
            if "width_m" not in d:
                continue
            actual = _scalar(d["width_m"])
            if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
                raise ValueError(
                    f"{label} file {path} contains width_m={actual:g}, expected {expected:g}"
                )

    return h, f


def _final_harbut(d):
    return np.asarray(d["thickness_stages"], dtype=float)[-1]


def _final_fwi(d):
    if "final_thickness" in d:
        return np.asarray(d["final_thickness"], dtype=float)
    return np.asarray(d["thickness"], dtype=float)[-1]


def _read_results_csv():
    _require(RESULTS_CSV)
    with RESULTS_CSV.open(newline="") as f:
        return list(csv.DictReader(f))


def _float(row, key):
    return float(row[key])


def make_width_profiles_overlay_diagnostic() -> None:
    """Optional diagnostic: all width-sweep centreline profiles on one axes.

    This is retained for comparison, but is not part of the default paper figure set.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    width_handles = []
    for i, width_mm in enumerate(WIDTHS_MM):
        colour = colours[i % len(colours)]
        h_file, f_file = _width_files(width_mm)
        h, f = _load_pair(
            h_file,
            f_file,
            expected_width_mm=width_mm,
            expected_depth_mm=4,
        )

        x_true, true = _selected_profile(h["gx"], h["gy"], h["true_thickness"])
        x_h, h_rec = _selected_profile(h["gx"], h["gy"], _final_harbut(h))
        x_f, f_rec = _selected_profile(f["gx"], f["gy"], _final_fwi(f))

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
    rows = _read_results_csv()
    ratio_by_width = {
        int(round(_float(r, "width_mm"))): _float(r, "w_over_lambda")
        for r in rows
        if r["case"].startswith("W")
    }

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(9.0, 5.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for idx, (ax, width_mm) in enumerate(zip(axes.flat, WIDTHS_MM)):
        h_file, f_file = _width_files(width_mm)
        h, f = _load_pair(
            h_file,
            f_file,
            expected_width_mm=width_mm,
            expected_depth_mm=4,
        )
        x_true, true = _selected_profile(h["gx"], h["gy"], h["true_thickness"])
        x_h, h_rec = _selected_profile(h["gx"], h["gy"], _final_harbut(h))
        x_f, f_rec = _selected_profile(f["gx"], f["gy"], _final_fwi(f))

        ax.plot(x_true, true, linestyle=":", linewidth=1.2, label="true")
        ax.plot(x_h, h_rec, linestyle="-", linewidth=1.35, label="HARBUT")
        ax.plot(x_f, f_rec, linestyle="--", linewidth=1.25, label="FWI")
        ratio = ratio_by_width[width_mm]
        ax.set_title(f"W={width_mm} mm ({ratio:.2f}$\\lambda_{{60}}$)")
        ax.grid(True, alpha=0.2)
        _panel_label(ax, f"({chr(ord('a') + idx)})")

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
    rows = [r for r in _read_results_csv() if r["case"].startswith("W")]
    rows.sort(key=lambda r: _float(r, "width_mm"))

    x = np.asarray([_float(r, "w_over_lambda") for r in rows])
    h_recovery = np.asarray([_float(r, "h_recovery_pct") for r in rows])
    f_recovery = np.asarray([_float(r, "f_recovery_pct") for r in rows])
    h_rmse = np.asarray([_float(r, "h_rmse_mm") for r in rows])
    f_rmse = np.asarray([_float(r, "f_rmse_mm") for r in rows])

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

    for i, depth_mm in enumerate(DEPTHS_MM):
        colour = colours[i % len(colours)]
        h_file, f_file = _depth_files(depth_mm)
        h, f = _load_pair(
            h_file,
            f_file,
            expected_width_mm=80,
            expected_depth_mm=depth_mm,
        )

        x_true, true = _selected_profile(h["gx"], h["gy"], h["true_thickness"])
        x_h, h_rec = _selected_profile(h["gx"], h["gy"], _final_harbut(h))
        x_f, f_rec = _selected_profile(f["gx"], f["gy"], _final_fwi(f))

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
    rows = [r for r in _read_results_csv() if r["case"].startswith("D")]
    rows.sort(key=lambda r: _float(r, "depth_mm"))

    depth = np.asarray([_float(r, "depth_mm") for r in rows])
    h_recovery = np.asarray([_float(r, "h_recovery_pct") for r in rows])
    f_recovery = np.asarray([_float(r, "f_recovery_pct") for r in rows])
    h_rmse = np.asarray([_float(r, "h_rmse_mm") for r in rows])
    f_rmse = np.asarray([_float(r, "f_rmse_mm") for r in rows])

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
    h = _load(
        H_THREE_FILE,
        required=(
            "gx",
            "gy",
            "true_thickness",
            "final_thickness",
            "blob_centres_m",
            "blob_depths_m",
            "reconstructed_blob_centre_thickness_m",
            "rmse_history",
        ),
    )
    f = _load(
        F_THREE_FILE,
        required=(
            "gx",
            "gy",
            "true_thickness",
            "final_thickness",
            "blob_centres_m",
            "blob_depths_m",
            "reconstructed_blob_centre_thickness_m",
            "rmse_mm",
        ),
    )

    if not np.allclose(h["blob_centres_m"], f["blob_centres_m"], rtol=0.0, atol=1e-12):
        raise ValueError("Three-blob HARBUT/FWI centres differ")
    if not np.allclose(h["blob_depths_m"], f["blob_depths_m"], rtol=0.0, atol=1e-12):
        raise ValueError("Three-blob HARBUT/FWI depths differ")

    centres = np.asarray(h["blob_centres_m"], dtype=float)
    depths = np.asarray(h["blob_depths_m"], dtype=float)
    true_centres_mm = (NOMINAL_THICKNESS_M - depths) * 1e3
    h_centres_mm = np.asarray(h["reconstructed_blob_centre_thickness_m"], dtype=float) * 1e3
    f_centres_mm = np.asarray(f["reconstructed_blob_centre_thickness_m"], dtype=float) * 1e3

    true_h = np.asarray(h["true_thickness"], dtype=float) * 1e3
    h_map = np.asarray(h["final_thickness"], dtype=float) * 1e3
    f_map = np.asarray(f["final_thickness"], dtype=float) * 1e3
    analytical_true_min_mm = (NOMINAL_THICKNESS_M - float(np.max(depths))) * 1e3
    vmin = float(min(analytical_true_min_mm, np.nanmin(h_map), np.nanmin(f_map)))
    vmax = NOMINAL_THICKNESS_M * 1e3

    h_rmse = float(np.asarray(h["rmse_history"])[-1] * 1e3)
    f_rmse = float(np.asarray(f["rmse_mm"])[-1])

    fig = plt.figure(figsize=(10.0, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=(1.0, 0.72))
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax_centres = fig.add_subplot(gs[1, :])

    map_data = (
        (axes[0], h["gx"], h["gy"], true_h, "True thickness"),
        (axes[1], h["gx"], h["gy"], h_map, f"HARBUT   RMSE={h_rmse:.3f} mm"),
        (axes[2], f["gx"], f["gy"], f_map, f"FWI   RMSE={f_rmse:.3f} mm"),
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
        ax.plot(centres[:, 0] * 1e3, centres[:, 1] * 1e3, "+", markersize=6, markeredgewidth=1.0)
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



def report_three_blob_harbut_convergence() -> None:
    """Print and save a convergence diagnostic for the frozen three-blob HARBUT run.

    This does not create a paper figure.  It is a provenance/checking diagnostic so
    that the weak structure visible in the final three-blob reconstruction cannot
    be mistaken for an unconverged iterative solution.
    """
    d = _load(
        H_THREE_FILE,
        required=("thickness_stages", "analysis_mask", "q_history", "rmse_history"),
    )
    stages = np.asarray(d["thickness_stages"], dtype=float)
    mask = np.asarray(d["analysis_mask"], dtype=bool)
    q = np.asarray(d["q_history"], dtype=float)
    rmse_mm = np.asarray(d["rmse_history"], dtype=float) * 1e3

    if stages.ndim != 3 or stages.shape[0] != q.size or q.size != rmse_mm.size:
        raise ValueError("Unexpected three-blob HARBUT convergence-array shapes")
    if mask.shape != stages.shape[1:]:
        raise ValueError("Three-blob HARBUT analysis mask has the wrong shape")

    rows = []
    for i in range(stages.shape[0]):
        if i == 0:
            rms_change_mm = np.nan
            max_change_mm = np.nan
        else:
            delta = stages[i] - stages[i - 1]
            rms_change_mm = float(np.sqrt(np.mean(delta[mask] ** 2)) * 1e3)
            max_change_mm = float(np.max(np.abs(delta[mask])) * 1e3)
        rows.append((i + 1, q[i], rmse_mm[i], rms_change_mm, max_change_mm))

    print("\nThree-blob HARBUT convergence diagnostic")
    print("stage       Q          RMSE (mm)    RMS change (mm)   max change (mm)")
    for stage, q_i, rmse_i, rms_i, max_i in rows:
        q_text = "---" if stage == 1 or not np.isfinite(q_i) else f"{q_i:10.4g}"
        rms_text = "---" if not np.isfinite(rms_i) else f"{rms_i:9.5f}"
        max_text = "---" if not np.isfinite(max_i) else f"{max_i:9.5f}"
        print(f"{stage:5d}   {q_text:>10s}   {rmse_i:9.5f}      {rms_text:>9s}        {max_text:>9s}")

    diagnostic_root = FIGURE_ROOT / "diagnostics"
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    csv_file = diagnostic_root / "three_blob_harbut_convergence.csv"
    with csv_file.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["stage", "q", "rmse_mm", "rms_stage_change_mm", "max_stage_change_mm"]
        )
        writer.writerows(rows)
    print(f"Saved {csv_file.relative_to(ROOT)}")


def make_runtime() -> None:
    """Fig. 6: systematic width-sweep timings and representative three-blob cost.

    Panel (a) shows the ordered width sweep, where joining points is meaningful.
    Panel (b) treats the three-blob timings as three categorical alternatives and
    therefore uses unconnected points.
    """
    rows = _read_results_csv()
    width_rows = [r for r in rows if r["case"].startswith("W")]
    width_rows.sort(key=lambda r: _float(r, "width_mm"))

    h_three = _load(
        H_THREE_FILE,
        required=("harbut_wall_time_history_s", "tft_wall_time_s"),
    )
    f_three = _load(
        F_THREE_FILE,
        required=("stage_wall_time_s",),
    )

    h_three_s = float(np.sum(np.asarray(h_three["harbut_wall_time_history_s"], dtype=float)))
    tft_three_s = _scalar(h_three["tft_wall_time_s"])
    combined_three_s = h_three_s + tft_three_s
    f_three_s = float(np.sum(np.asarray(f_three["stage_wall_time_s"], dtype=float)))

    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    method_colours = colours[:3]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True, constrained_layout=True)

    x = np.arange(len(width_rows), dtype=float)
    width_labels = [f"{_float(r, 'width_mm'):.0f}" for r in width_rows]
    h_time = np.asarray([_float(r, "h_time_s") for r in width_rows])
    tft_time = np.asarray([_float(r, "tft_time_s") for r in width_rows])
    f_time = np.asarray([_float(r, "f_time_s") for r in width_rows])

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
    axes[0].set_xlabel("Hann width, W (mm)")
    axes[0].set_ylabel("wall-clock time (s)")
    axes[0].grid(True, which="both", alpha=0.2)
    axes[0].legend(frameon=False, loc="upper left")
    _panel_label(axes[0], "(a)")

    # The three timings below are categorical alternatives for the same
    # representative non-axisymmetric problem, not samples from an ordered
    # independent variable.  Do not connect them.
    blob_x = np.arange(3, dtype=float)
    blob_times = np.asarray([h_three_s, combined_three_s, f_three_s])
    blob_labels = ["iterative\nHARBUT", "TFT +\nHARBUT", "FWI"]
    markers = ("o", "s", "^")
    for x_i, time_i, marker, colour in zip(blob_x, blob_times, markers, method_colours):
        axes[1].semilogy(
            [x_i],
            [time_i],
            marker=marker,
            markersize=7,
            linestyle="none",
            color=colour,
        )

    axes[1].set_xticks(blob_x, blob_labels)
    axes[1].set_xlabel("three-blob reconstruction")
    axes[1].grid(True, axis="y", which="both", alpha=0.2)
    axes[1].set_xlim(-0.55, 2.55)
    _panel_label(axes[1], "(b)")

    def format_time(seconds: float) -> str:
        if seconds >= 60.0:
            return f"{seconds / 60.0:.1f} min"
        return f"{seconds:.2f} s"

    for x_i, time_i in zip(blob_x, blob_times):
        axes[1].annotate(
            format_time(float(time_i)),
            xy=(x_i, time_i),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    speedup = f_three_s / combined_three_s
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

    # Validation/provenance diagnostic only; no extra paper figure is made.
    report_three_blob_harbut_convergence()

    print("\nDone.")


if __name__ == "__main__":
    main()
