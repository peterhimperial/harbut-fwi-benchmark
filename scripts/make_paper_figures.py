"""Regenerate the paper figures and tables from saved arrays."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter


PAPER_INPUTS = Path("data/paper_results/figure_inputs.npz")
WIDTHS = (30, 40, 50, 60, 70, 80, 100, 120)
DEPTHS = (2, 4, 6)
METHODS = ("True", "HARBUT", "FWI")
COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c")
STEMS = (
    "fig01_width_profiles", "fig02_width_summary", "fig03_depth_profiles",
    "fig04_depth_summary", "fig05_echo_maps", "fig06_echo_profile", "fig07_runtime",
)
ACCURACY_COLUMNS = (
    "width_mm", "depth_mm", "harbut_centre_mm", "fwi_centre_mm",
    "harbut_recovery_pct", "fwi_recovery_pct", "harbut_rmse_mm", "fwi_rmse_mm",
)
ECHO_METRICS = (
    "loss_at_true_deepest_mm", "maximum_footprint_loss_mm", "area_over_1mm_mm2",
    "area_over_2mm_mm2", "area_over_3mm_mm2", "whole_field_rmse_mm",
)
PROFILE_COLUMNS = ("width_mm", "depth_mm", "method", "x_mm", "thickness_mm")


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        names = next(rows)
        return {
            key: np.asarray(values, dtype=str if key in {"method", "workstation"} else float)
            for key, values in zip(names, zip(*rows, strict=True), strict=True)
        }


def require_equal(actual, expected, label):
    if not np.array_equal(actual, expected):
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def read_sweep(path, comparison, rows, processed, *, width_sweep):
    data = {key: comparison[key][rows] for key in ("width_mm", "depth_mm")}
    for dest, src in (
        ("harbut_centre_mm", "centre_thickness_after_mm"),
        ("harbut_recovery_pct", "depth_recovery_after_pct"),
        ("harbut_rmse_mm", "rmse_after_mm"),
    ):
        data[dest] = comparison[src][rows]
    with np.load(path) as base:
        case_key = "width_mm" if width_sweep else "depth_mm"
        require_equal(data[case_key], base["widths_mm" if width_sweep else "depths_mm"], case_key)
        np.testing.assert_allclose(
            comparison["rmse_before_mm"][rows], base["harbut_rmse_m"] * 1000,
            rtol=0, atol=1e-10, err_msg=f"Historical HARBUT RMSE in {path}",
        )
        data.update(
            fwi_centre_mm=base["fwi_centre_thickness_m"] * 1000,
            fwi_recovery_pct=base["fwi_recovered_depth_fraction"] * 100,
            fwi_rmse_mm=base["fwi_rmse_m"] * 1000,
            tx=base["true_profile_x_m"] * 1000, fx=base["fwi_profile_x_m"] * 1000,
            true=base["true_profile_m"] * 1000, fwi=base["fwi_profile_m"] * 1000,
        )
        if width_sweep:
            data["ratio"] = base["widths_over_lambda"]
    profiles = []
    for i, (width, depth) in enumerate(zip(data["width_mm"], data["depth_mm"])):
        subdir = "width" if depth == 4 else f"depth_{depth:.0f}"
        result = processed / subdir / f"w{width:03.0f}_d{depth:.0f}_harbut60.npz"
        with np.load(result) as archive:
            np.testing.assert_allclose(
                [archive["width_m"].item(), archive["defect_depth_m"].item()],
                [width / 1000, depth / 1000], rtol=0, atol=1e-12, err_msg=str(result),
            )
            stages = archive["thickness_stages"]
            if stages.shape[0] != 8 or not np.isfinite(stages).all() or "calibration_factor" not in archive:
                raise ValueError(f"Invalid per-path HARBUT stages in {result}")
            gx, gy = archive["gx"], archive["gy"]
            section = stages[-1, :, np.abs(gy).argmin()]
            np.testing.assert_allclose(
                [section[np.abs(gx).argmin()] * 1000, archive["rmse_history"][-1] * 1000],
                [data["harbut_centre_mm"][i], data["harbut_rmse_mm"][i]],
                rtol=0, atol=1e-9, err_msg=str(result),
            )
            keep = np.abs(gx) <= 0.15
            grid = gx[keep] * 1000
            if i:
                require_equal(grid, data["hx"], "HARBUT profile grid")
            data["hx"] = grid
            profiles.append(section[keep] * 1000)
    data["h"] = np.stack(profiles)
    return data


def read_saved_runs(root):
    frozen = root / "data/paper_results"
    # Directory of the original per-path HARBUT reruns.
    processed = root / "data/processed/harbut_per_path"
    comparison = read_table(processed / "sweep_before_after.csv")
    # Runs saved before v1.0.1 use the earlier column name.
    comparison = {"ray_tomography_s" if key == "tft_s" else key: value for key, value in comparison.items()}
    require_equal(comparison["width_mm"], (*WIDTHS, 80, 80), "Sweep widths")
    require_equal(comparison["depth_mm"], (4,) * 8 + (2, 6), "Sweep depths")
    hann = read_table(frozen / "hann_historical_timings.csv")
    # Reuse the exact published Echo sampling and recorded timings.
    echo = load_snapshot(root / PAPER_INPUTS)["echo"]
    return {
        "width": read_sweep(frozen / "width_sweep.npz", comparison, slice(8), processed, width_sweep=True),
        "depth": read_sweep(frozen / "depth_sweep.npz", comparison, [8, 5, 9], processed, width_sweep=False),
        "echo": echo, "before_after": comparison, "hann": hann,
    }


def load_snapshot(path):
    groups = {}
    with np.load(path, allow_pickle=False) as snapshot:
        for key in snapshot.files:
            group, name = key.split("/", 1)
            groups.setdefault(group, {})[name] = snapshot[key]
    return groups


def check_values(data):
    width, depth, echo, hann = (data[key] for key in ("width", "depth", "echo", "hann"))
    require_equal(width["width_mm"], WIDTHS, "Width cases")
    require_equal(depth["depth_mm"], DEPTHS, "Depth cases")
    require_equal(hann["width_mm"][hann["depth_mm"] == 4], WIDTHS, "Hann timing widths")
    require_equal(hann["workstation"], np.full(hann["width_mm"].size, "A"), "Hann timing workstation")
    widths = np.column_stack([width[key][[0, 5, 7]] for key in ("harbut_recovery_pct", "fwi_recovery_pct")])
    depths = np.column_stack([depth[key] for key in ("harbut_recovery_pct", "fwi_recovery_pct")])
    rmse = [[depth[key].min(), depth[key].max()] for key in ("harbut_rmse_mm", "fwi_rmse_mm")]
    require_equal(np.rint(echo["deepest_point_mm"]), (-21, 57), "Echo deepest point in mm")
    direction = echo["profile_direction"]
    np.testing.assert_allclose(
        np.degrees(np.arctan2(direction[1], direction[0])) % 180, 172.0686,
        rtol=0, atol=0.001, err_msg="Echo profile angle in degrees",
    )
    ratios = hann["fwi_over_ray_tomography_plus_harbut"][hann["depth_mm"] == 4]
    checks = (
        ("Width recovery HARBUT/FWI (30, 80, 120 mm, %)", widths, 1,
         [[23.2, 22.8], [79.5, 74.9], [89.3, 90.3]]),
        ("Depth recovery HARBUT/FWI (2, 4, 6 mm, %)", depths, 1,
         [[81.6, 74.5], [79.5, 74.9], [75.4, 76.7]]),
        ("Depth RMSE ranges HARBUT/FWI (mm)", rmse, 3, [[0.045, 0.071], [0.022, 0.052]]),
        ("Echo metrics (True, HARBUT, FWI; deepest loss, max loss, areas >1/2/3 mm, RMSE)",
         echo["metrics"], 3, [[5, 5, 15499, 9337, 1831, 0],
                             [2.961, 3.330, 15369, 8491, 786, 0.134],
                             [2.834, 3.350, 15348, 8242, 839, 0.130]]),
        ("Runtime ratios (width min/max, Echo)", [ratios.min(), ratios.max(), echo["ratio"]], 0,
         [642, 952, 1547]),
        ("Echo runtime (HARBUT s, ray tomography + HARBUT s, FWI min)",
         [echo["diffraction_s"], echo["diffraction_s"] + echo["ray_tomography_s"], echo["fwi_s"] / 60],
         2, [9.98, 22.20, 572.25]),
    )
    for label, actual, decimals, expected in checks:
        require_equal(np.round(actual, decimals), expected, label)
        print(f"{label}: {np.round(actual, decimals).tolist()}")
    print("All paper value checks passed.")


def write_table(out, stem, columns, rows):
    with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([value if isinstance(value, str) else format(value, ".15g") for value in row])


def write_tables(data, out):
    width, depth, echo = (data[key] for key in ("width", "depth", "echo"))
    sweeps = [(width, i) for i in range(len(WIDTHS))] + [(depth, i) for i in (0, 2)]
    write_table(out, "sweep_accuracy", ACCURACY_COLUMNS,
                ([sweep[key][i] for key in ACCURACY_COLUMNS] for sweep, i in sweeps))
    write_table(out, "sweep_profiles", PROFILE_COLUMNS, (
        (sweep["width_mm"][i], sweep["depth_mm"][i], method, x, y)
        for sweep, i in sweeps
        for method, x_key, y_key in zip(METHODS, ("tx", "hx", "fx"), ("true", "h", "fwi"))
        for x, y in zip(sweep[x_key], sweep[y_key][i])
    ))
    for stem, group in (("sweep_before_after", "before_after"), ("hann_historical_timings", "hann")):
        columns = data[group]
        write_table(out, stem, columns, zip(*columns.values()))
    write_table(out, "echo_metrics", ("method", *ECHO_METRICS),
                ((method, *row) for method, row in zip(METHODS, echo["metrics"])))
    write_table(out, "echo_profile", ("distance_mm", "true_mm", "harbut_mm", "fwi_mm"),
                ((x, *row) for x, row in zip(echo["offset_mm"], echo["profile_mm"])))
    write_table(out, "echo_timings", (
        "workstation", "harbut_diffraction_s", "ray_tomography_s", "fwi_35khz_s",
        "fwi_60khz_s", "fwi_inversion_s", "fwi_over_ray_tomography_plus_harbut",
    ), [("B", echo["diffraction_s"], echo["ray_tomography_s"], *echo["fwi_stage_s"], echo["fwi_s"], echo["ratio"])])


def paper_style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ("Arial", "Liberation Sans", "Nimbus Sans", "Helvetica")
                   if name in installed), None)
    if family is None:
        raise RuntimeError("Install Arial, Liberation Sans, Nimbus Sans or Helvetica to regenerate the figures.")
    return {
        "font.family": family, "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.55,
        "axes.edgecolor": "#262626", "axes.labelcolor": "#262626",
        "xtick.color": "#262626", "ytick.color": "#262626",
        "xtick.major.width": 0.55, "ytick.major.width": 0.55,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "lines.dashed_pattern": (6, 4),
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#bfbfbf",
        "grid.alpha": 0.35, "grid.linewidth": 0.5, "xtick.direction": "in", "ytick.direction": "in",
        "pdf.fonttype": 42, "pdf.use14corefonts": False, "text.usetex": False,
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold", "mathtext.cal": family, "mathtext.fallback": None,
        "path.simplify": False, "savefig.bbox": None,
    }


def new_figure(height_cm):
    figure = Figure(figsize=(16 / 2.54, height_cm / 2.54), facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def panel(ax, i, *, y=0.885):
    ax.text(0.02, y, f"({chr(97 + i)})", transform=ax.transAxes, va="top", weight="bold")


def key(figure, handles, *, top=False):
    figure.legend(handles=handles, loc="upper center" if top else "lower center",
                  bbox_to_anchor=(0.52, 1.0 if top else 0.02), ncol=len(handles),
                  frameon=False, handlelength=4, columnspacing=0.8, handletextpad=0.35)


def profile(ax, data, row, true_style=":"):
    return [
        ax.plot(data[x], data[y][row], linestyle=ls, color=c, lw=1.2, label=name)[0]
        for x, y, ls, c, name in zip(("tx", "hx", "fx"), ("true", "h", "fwi"),
                                     (true_style, "-", "--"), ("black", *COLOURS[:2]), METHODS)
    ]


def width_profiles(width):
    fig = new_figure(9.5)
    axes = fig.subplots(2, 4)
    fig.subplots_adjust(left=0.07, right=0.945, top=0.965, bottom=0.20, hspace=0.21, wspace=0.18)
    handles = None
    for i, ax in enumerate(axes.flat):
        lines = profile(ax, width, i)
        if handles is None:
            handles = lines
        ax.set(xlim=(-150, 150), ylim=(5.5, 10.15), xticks=(-100, 0, 100), yticks=(6, 7, 8, 9, 10))
        ax.tick_params(length=1.2)
        ax.text(0.96, 0.04, f"{width['width_mm'][i]:.0f} mm\n"
                rf"{width['ratio'][i]:.2f} $\lambda_{{60}}$",
                transform=ax.transAxes, ha="right", va="bottom", size=8)
        panel(ax, i)
    fig.supxlabel("x (mm)", y=0.103, fontsize=9)
    fig.supylabel("Remaining thickness (mm)", x=0.012, y=0.58, fontsize=9)
    key(fig, handles)
    return fig


def summary(sweep, x, xlabel, xlim, xticks, ylim, yticks):
    fig = new_figure(10.7)
    top, bottom = fig.subplots(2, 1)
    fig.subplots_adjust(left=0.08, right=0.945, top=0.895, bottom=0.115, hspace=0.21)
    for i, (ax, metric) in enumerate(zip((top, bottom), ("recovery_pct", "rmse_mm"))):
        handles = [
            ax.plot(x, sweep[f"{method.lower()}_{metric}"], marker=marker, color=colour,
                    markerfacecolor="none", lw=1, ms=4, label=method, clip_on=False)[0]
            for method, marker, colour in zip(METHODS[1:], ("o", "s"), COLOURS)
        ]
        ax.set(xlim=xlim, xticks=xticks, ylim=ylim if i == 0 else (0.02, 0.08),
               yticks=yticks if i == 0 else (0.02, 0.04, 0.06, 0.08))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        panel(ax, i, y=0.855)
        if i == 0:
            key(fig, handles, top=True)
    top.axhline(100, color="#666666", lw=0.8, ls=":")
    top.set_ylabel("Recovered wall-loss depth (%)")
    bottom.set(xlabel=xlabel, ylabel="Thickness RMSE (mm)")
    return fig


def single_profile():
    fig = new_figure(8.5)
    ax = fig.add_subplot()
    fig.subplots_adjust(left=0.075, right=0.945, top=0.965, bottom=0.23)
    ax.set(ylabel="Remaining thickness (mm)", xticks=np.arange(-150, 151, 50))
    return fig, ax


def depth_profiles(depth):
    fig, ax = single_profile()
    handles = []
    for i, d in enumerate(depth["depth_mm"]):
        lines = profile(ax, depth, i)
        if not i:
            handles = lines
        ax.text(60, 10 - d, f"D = {d:.0f} mm", va="center")
    ax.set(xlabel="Position, x (mm)", xlim=(-150, 150), ylim=(3.5, 10.2), yticks=np.arange(4, 11))
    key(fig, handles)
    return fig


def echo_maps(echo):
    height_cm = 11.3
    fig = new_figure(height_cm)
    map_width = 0.255
    map_height = map_width * 16 / height_cm
    rows = ((6.55, (0.09, 0.37, 0.65)), (0.97, (0.23, 0.51)))
    anchors = [(left, bottom_cm / height_cm) for bottom_cm, columns in rows for left in columns]
    red_blue = np.array([
        [5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240],
        [247, 247, 247], [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31],
    ]) / 255
    error_map = ListedColormap(np.column_stack([
        np.interp(np.linspace(0, 10, 256), np.arange(11), channel) for channel in red_blue.T
    ]))
    true, harbut, fwi = echo["thickness_mm"]
    field_axis = echo["map_axis_mm"]
    half_step = (field_axis[1] - field_axis[0]) / 2
    extent = (field_axis[0] - half_step, field_axis[-1] + half_step) * 2
    limit = float(echo["error_limit"])
    for i, ((left, bottom), title, field) in enumerate(zip(
        anchors, (*METHODS, "HARBUT error", "FWI error"), (true, harbut, fwi, harbut - true, fwi - true)
    )):
        ax = fig.add_axes((left, bottom, map_width, map_height))
        ax.grid(False)
        bounds, cmap, ticks = ((5, 10), "viridis", (6, 8, 10)) if i < 3 else ((-limit, limit), error_map, (-2, 0, 2))
        image = ax.imshow(field.T, extent=extent, origin="lower", cmap=cmap,
                          vmin=bounds[0], vmax=bounds[1], interpolation="none")
        ax.set(title=title, xlabel="x (mm)", xlim=(-140, 140), ylim=(-140, 140),
               xticks=(-100, 0, 100), yticks=(-100, 0, 100))
        ax.title.set_weight("bold")
        first_in_row = i in (0, 3)
        if first_in_row:
            ax.set_ylabel("y (mm)")
        ax.tick_params(length=1, top=True, right=True, labelleft=first_in_row)
        ax.spines[["top", "right"]].set_visible(True)
        panel(ax, i, y=0.975)
        if i in (2, 4):
            # The maps in each row use the same colour limits and units.
            cax = fig.add_axes((left + map_width + 0.017, bottom, 0.016, map_height))
            cax.grid(False)
            bar = fig.colorbar(image, cax=cax, ticks=ticks)
            bar.solids.set_rasterized(True)
            bar.solids.set_edgecolor("face")
            cax.set_title("mm")
            cax.tick_params(length=1)
    return fig


def echo_profile(echo):
    fig, ax = single_profile()
    profiles = dict.fromkeys(("tx", "hx", "fx"), echo["offset_mm"])
    profiles.update(zip(("true", "h", "fwi"), echo["profile_mm"].T[:, None, :]))
    key(fig, profile(ax, profiles, 0, true_style="-"))
    ax.set(xlabel="Distance from true deepest point (mm)", xlim=(-154, 154),
           ylim=(4.75, 10.25), yticks=np.arange(5, 11))
    return fig


def runtime(hann, echo):
    fig = new_figure(8.5)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.915, bottom=0.16, wspace=0.17)
    names = ("Iterative HARBUT", "Ray tomography + HARBUT", "FWI")
    widths = hann["depth_mm"] == 4
    h = hann["harbut_diffraction_s"][widths]
    y = (h, h + hann["ray_tomography_s"][widths], hann["fwi_inversion_s"][widths])
    e = (float(echo["diffraction_s"]), float(echo["diffraction_s"] + echo["ray_tomography_s"]), float(echo["fwi_s"]))
    handles = []
    for i, (series, time, marker, colour, name) in enumerate(zip(y, e, ("o", "s", "^"), COLOURS, names)):
        style = dict(marker=marker, color=colour, markerfacecolor="none", lw=1, ms=4)
        handles.append(left.plot(np.arange(1, 9), series, label=name, **style)[0])
        right.plot(i + 1, time, linestyle="none", **style)
    for i, ax in enumerate((left, right)):
        ax.set(yscale="log", ylim=(3, 6e4))
        ax.tick_params(which="minor", length=1)
        ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
        panel(ax, i)
    left.set(xlabel="Hann width, W (mm) [workstation A]", ylabel="Wall-clock time (s)",
             xlim=(0.55, 8.45), xticks=np.arange(1, 9), xticklabels=WIDTHS)
    right.set(xlabel="Echo reconstruction [workstation B]", xlim=(0.45, 3.55),
              xticks=(1, 2, 3), xticklabels=("Iterative\nHARBUT", "Ray tomography\n+ HARBUT", "FWI"))
    right.text(1, e[0] * 1.3, f"{e[0]:.2f} s", ha="center", va="bottom")
    right.text(2, e[1] * 1.3, f"{e[1]:.2f} s", ha="center", va="bottom")
    right.text(3, e[2] / 1.5, f"{e[2] / 60:.1f} min", ha="center", va="center")
    right.text(0.985, 0.38, f"FWI / (Ray tomography + HARBUT) = {float(echo['ratio']):.0f}×",
               transform=right.transAxes, ha="right", va="bottom")
    key(fig, handles, top=True)
    return fig


def generate(data, out):
    check_values(data)
    style = paper_style()
    out.mkdir(parents=True, exist_ok=True)
    write_tables(data, out)
    np.savez_compressed(out / "figure_inputs.npz", **{
        f"{group}/{name}": value
        for group, columns in data.items() for name, value in columns.items()
    })
    width, depth, echo = (data[key] for key in ("width", "depth", "echo"))
    with mpl.rc_context(style):
        figures = (
            width_profiles(width),
            summary(width, width["ratio"], r"Hann width, W/$\lambda_{60}$", (0.5, 4),
                    np.arange(0.5, 4.01, 0.5), (0, 105), np.arange(0, 101, 20)),
            depth_profiles(depth),
            summary(depth, depth["depth_mm"], "True wall-loss depth, D (mm)",
                    (1.8, 6.2), DEPTHS, (65, 105), (70, 80, 90, 100)),
            echo_maps(echo), echo_profile(echo), runtime(data["hann"], echo),
        )
        for fig, name in zip(figures, STEMS):
            fig.savefig(out / f"{name}.pdf", metadata={"Title": name, "Creator": "Paper figure generator"})
            fig.savefig(out / f"{name}.png", dpi=300)
            print(f"Exported {name} (16 cm PDF, 300 dpi PNG).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Directory for figures, tables and input snapshot")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", type=Path, help="Use a previously exported figure_inputs.npz snapshot")
    source.add_argument("--saved-runs", action="store_true", help="Read the local per-path Hann run outputs")
    args = parser.parse_args(argv)
    here = Path(__file__).resolve().parent
    root = here.parent
    if args.saved_runs:
        data = read_saved_runs(root)
    else:
        portable = here / PAPER_INPUTS.name
        snapshot = args.inputs or (portable if portable.is_file() else root / PAPER_INPUTS)
        data = load_snapshot(snapshot)
    generate(data, args.out)


if __name__ == "__main__":
    main()
