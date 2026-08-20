#!/usr/bin/env python3
"""Freeze canonical detailed outputs into the publication-facing schema."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from harbut_fwi_benchmark.paper_results import (
    SCHEMA_VERSION,
    load_depth_results,
    load_three_blob_results,
    load_width_results,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUT = ROOT / "data" / "paper_results"
RESULTS_CSV = ROOT / "RESULTS.csv"

WIDTHS_MM = (30, 40, 50, 60, 70, 80, 100, 120)
DEPTHS_MM = (2, 4, 6)
PROFILE_HALF_WIDTH_M = 0.15

H_WIDTH_SUMMARY = PROCESSED / "resolution/harbut60/harbut60_width_sweep.npz"
F_WIDTH_SUMMARY = PROCESSED / "resolution/fwi_lbfgs/fwi_width_sweep.npz"
H_THREE = PROCESSED / "three_blob/harbut60/three_blob_harbut60.npz"
F_THREE = PROCESSED / "three_blob/fwi_lbfgs/three_blob_fwi_lbfgs.npz"


def _load(path: Path, required=()) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Required canonical source is missing: {path}")
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in required if key not in data.files]
        if missing:
            raise ValueError(f"{path}: missing required arrays {missing}")
        return {key: np.asarray(data[key]) for key in data.files}


def _profile(data: dict[str, np.ndarray], field: np.ndarray):
    gx = np.asarray(data["gx"], dtype=float)
    gy = np.asarray(data["gy"], dtype=float)
    field = np.asarray(field, dtype=float)
    if field.shape != (gx.size, gy.size):
        raise ValueError("x-first field does not match its source grid")
    iy = int(np.argmin(np.abs(gy)))
    selected = np.abs(gx) <= PROFILE_HALF_WIDTH_M
    return gx[selected], field[selected, iy]


def _final_harbut(data):
    return np.asarray(data["thickness_stages"], dtype=float)[-1]


def _final_fwi(data):
    return np.asarray(data["thickness"], dtype=float)[-1]


def _fwi_iterations(path: Path) -> np.ndarray:
    data = _load(path, ("objective_35k", "objective_60k"))
    return np.asarray([data["objective_35k"].size, data["objective_60k"].size])


def _width_detail(width_mm: int, method: str) -> Path:
    if method == "harbut":
        return PROCESSED / f"resolution/harbut60/w{width_mm:03d}_d4_harbut60.npz"
    return PROCESSED / f"resolution/fwi_lbfgs/w{width_mm:03d}_d4_fwi_lbfgs.npz"


def _depth_detail(depth_mm: int, method: str) -> Path:
    if depth_mm == 4:
        return _width_detail(80, method)
    if method == "harbut":
        return PROCESSED / f"depth/d{depth_mm}/harbut60/w080_d{depth_mm}_harbut60.npz"
    # Historical production filename; identity is validated from defect_depth_m.
    return PROCESSED / f"depth/d{depth_mm}/fwi_lbfgs/w080_d4_fwi_lbfgs.npz"


def _stack_profiles(cases, expected_width_mm=None, expected_depths_mm=None):
    values = {key: [] for key in (
        "true_profile_m", "harbut_profile_m", "fwi_profile_m"
    )}
    grids = {}
    for index, (h_path, f_path) in enumerate(cases):
        h = _load(h_path, ("gx", "gy", "true_thickness", "thickness_stages", "defect_depth_m"))
        f = _load(f_path, ("gx", "gy", "thickness", "defect_depth_m"))
        expected_depth = 4 if expected_depths_mm is None else expected_depths_mm[index]
        for label, data, path in (("HARBUT", h, h_path), ("FWI", f, f_path)):
            if not np.isclose(float(data["defect_depth_m"]), expected_depth * 1e-3, atol=1e-12, rtol=0):
                raise ValueError(f"{label} source {path} has the wrong defect depth")
            if expected_width_mm is not None and not np.isclose(float(data["width_m"]), expected_width_mm * 1e-3, atol=1e-12, rtol=0):
                raise ValueError(f"{label} source {path} has the wrong defect width")
        tx, true = _profile(h, h["true_thickness"])
        hx, h_profile = _profile(h, _final_harbut(h))
        fx, f_profile = _profile(f, _final_fwi(f))
        for key, grid in (("true_profile_x_m", tx), ("harbut_profile_x_m", hx), ("fwi_profile_x_m", fx)):
            if key in grids and not np.array_equal(grids[key], grid):
                raise ValueError(f"inconsistent {key} across cases")
            grids[key] = grid
        values["true_profile_m"].append(true)
        values["harbut_profile_m"].append(h_profile)
        values["fwi_profile_m"].append(f_profile)
    return {**grids, **{key: np.stack(value) for key, value in values.items()}}


def _bilinear_xy(gx, gy, field, points):
    gx = np.asarray(gx, dtype=float); gy = np.asarray(gy, dtype=float)
    field = np.asarray(field, dtype=float); points = np.asarray(points, dtype=float)
    values = []
    for x, y in points:
        ix = int(np.clip(np.searchsorted(gx, x) - 1, 0, gx.size - 2))
        iy = int(np.clip(np.searchsorted(gy, y) - 1, 0, gy.size - 2))
        tx = (x - gx[ix]) / (gx[ix + 1] - gx[ix])
        ty = (y - gy[iy]) / (gy[iy + 1] - gy[iy])
        values.append(
            (1-tx)*(1-ty)*field[ix, iy] + tx*(1-ty)*field[ix+1, iy]
            + (1-tx)*ty*field[ix, iy+1] + tx*ty*field[ix+1, iy+1]
        )
    return np.asarray(values)


def freeze_width() -> dict[str, np.ndarray]:
    h = _load(H_WIDTH_SUMMARY)
    f = _load(F_WIDTH_SUMMARY)
    widths = np.asarray(h["widths_mm"], dtype=float)
    if not np.array_equal(widths, np.asarray(WIDTHS_MM)) or not np.array_equal(widths, f["widths_mm"]):
        raise ValueError("canonical width summaries do not identify the expected cases")
    profiles = _stack_profiles([(_width_detail(w, "harbut"), _width_detail(w, "fwi")) for w in WIDTHS_MM])
    result = dict(
        schema_version=np.asarray(SCHEMA_VERSION), widths_mm=widths,
        widths_over_lambda=np.asarray(h["widths_over_lambda"]), depth_mm=np.asarray(4.0),
        **profiles,
        true_centre_thickness_m=np.asarray(h["true_centre_thickness_m"]),
        harbut_centre_thickness_m=np.asarray(h["reconstructed_centre_thickness_m"]),
        fwi_centre_thickness_m=np.asarray(f["reconstructed_centre_thickness_m"]),
        harbut_recovered_depth_fraction=np.asarray(h["recovered_depth_fraction"]),
        fwi_recovered_depth_fraction=np.asarray(f["recovered_depth_fraction"]),
        harbut_rmse_m=np.asarray(h["rmse_m"]), fwi_rmse_m=np.asarray(f["rmse_m"]),
        harbut_time_s=np.asarray(h["harbut_wall_time_s"]), tft_time_s=np.asarray(h["tft_wall_time_s"]),
        fwi_time_s=np.asarray(f["wall_time_s"]),
        fwi_iterations=np.stack([_fwi_iterations(_width_detail(w, "fwi")) for w in WIDTHS_MM]),
        fwi_factorizations=np.asarray(f["model_factorizations"]),
    )
    np.savez_compressed(OUTPUT / "width_sweep.npz", **result)
    return result


def freeze_depth(width):
    wi = WIDTHS_MM.index(80)
    metrics = {}
    for depth in (2, 6):
        h = _load(PROCESSED / f"depth/d{depth}/harbut60/w080_d{depth}_harbut60_summary.npz")
        f = _load(PROCESSED / f"depth/d{depth}/fwi_lbfgs/w080_d{depth}_fwi_lbfgs.npz")
        metrics[depth] = (h, f)
    profiles = _stack_profiles(
        [(_depth_detail(d, "harbut"), _depth_detail(d, "fwi")) for d in DEPTHS_MM],
        expected_width_mm=80, expected_depths_mm=DEPTHS_MM,
    )
    def h_values(source_key, width_key):
        return np.asarray([
            metrics[2][0][source_key][0], width[width_key][wi],
            metrics[6][0][source_key][0],
        ])

    def f_values(source_key, width_key):
        return np.asarray([
            metrics[2][1][source_key][0], width[width_key][wi],
            metrics[6][1][source_key][0],
        ])
    result = dict(
        schema_version=np.asarray(SCHEMA_VERSION), depths_mm=np.asarray(DEPTHS_MM, dtype=float),
        width_mm=np.asarray(80.0), width_over_lambda=np.asarray(width["widths_over_lambda"][wi]),
        **profiles,
        true_centre_thickness_m=h_values("true_centre_thickness_m", "true_centre_thickness_m"),
        harbut_centre_thickness_m=h_values("reconstructed_centre_thickness_m", "harbut_centre_thickness_m"),
        fwi_centre_thickness_m=f_values("reconstructed_centre_thickness_m", "fwi_centre_thickness_m"),
        harbut_recovered_depth_fraction=h_values("recovered_depth_fraction", "harbut_recovered_depth_fraction"),
        fwi_recovered_depth_fraction=f_values("recovered_depth_fraction", "fwi_recovered_depth_fraction"),
        harbut_rmse_m=h_values("rmse_m", "harbut_rmse_m"),
        fwi_rmse_m=f_values("rmse_m", "fwi_rmse_m"),
        harbut_time_s=h_values("harbut_wall_time_s", "harbut_time_s"),
        tft_time_s=h_values("tft_wall_time_s", "tft_time_s"),
        fwi_time_s=f_values("wall_time_s", "fwi_time_s"),
        fwi_iterations=np.stack([_fwi_iterations(_depth_detail(d, "fwi")) for d in DEPTHS_MM]),
        fwi_factorizations=f_values("model_factorizations", "fwi_factorizations").astype(np.int64),
    )
    np.savez_compressed(OUTPUT / "depth_sweep.npz", **result)
    return result


def freeze_three():
    h = _load(H_THREE); f = _load(F_THREE)
    centres = np.asarray(h["blob_centres_m"], dtype=float)
    depths = np.asarray(h["blob_depths_m"], dtype=float)
    for key in ("blob_centres_m", "blob_widths_m", "blob_depths_m"):
        if not np.allclose(h[key], f[key], rtol=0, atol=1e-12):
            raise ValueError(f"three-blob HARBUT/FWI {key} differ")
    h_final = np.asarray(h["final_thickness"], dtype=float)
    f_final = np.asarray(f["final_thickness"], dtype=float)
    h_centre = _bilinear_xy(h["gx"], h["gy"], h_final, centres)
    f_centre = _bilinear_xy(f["gx"], f["gy"], f_final, centres)
    nominal = 10e-3
    result = dict(
        schema_version=np.asarray(SCHEMA_VERSION),
        true_x_m=np.asarray(h["gx"]), true_y_m=np.asarray(h["gy"]), true_thickness_m=np.asarray(h["true_thickness"]),
        harbut_x_m=np.asarray(h["gx"]), harbut_y_m=np.asarray(h["gy"]), harbut_thickness_m=h_final,
        fwi_x_m=np.asarray(f["gx"]), fwi_y_m=np.asarray(f["gy"]), fwi_thickness_m=f_final,
        defect_centres_m=centres, defect_widths_m=np.asarray(h["blob_widths_m"]), defect_depths_m=depths,
        true_centre_thickness_m=nominal-depths, harbut_centre_thickness_m=h_centre, fwi_centre_thickness_m=f_centre,
        harbut_recovered_depth_fraction=(nominal-h_centre)/depths,
        fwi_recovered_depth_fraction=(nominal-f_centre)/depths,
        harbut_rmse_m=np.asarray(h["rmse_history"][-1]), fwi_rmse_m=np.asarray(f["rmse_mm"][-1]*1e-3),
        harbut_time_s=np.asarray(np.sum(h["harbut_wall_time_history_s"])),
        tft_time_s=np.asarray(h["tft_wall_time_s"]), fwi_time_s=np.asarray(np.sum(f["stage_wall_time_s"])),
        fwi_iterations=np.asarray([f["objective_35k"].size, f["objective_60k"].size]),
        fwi_factorizations=np.asarray(np.sum(f["model_factorizations"])),
    )
    np.savez_compressed(OUTPUT / "three_blob.npz", **result)
    return result


def validate_results_csv(width, depth, three):
    with RESULTS_CSV.open(newline="") as stream:
        rows = {row["case"]: row for row in csv.DictReader(stream)}
    mappings = {
        "w_over_lambda": ("widths_over_lambda", 1),
        "h_centre_mm": ("harbut_centre_thickness_m", 1e3), "f_centre_mm": ("fwi_centre_thickness_m", 1e3),
        "h_recovery_pct": ("harbut_recovered_depth_fraction", 100), "f_recovery_pct": ("fwi_recovered_depth_fraction", 100),
        "h_rmse_mm": ("harbut_rmse_m", 1e3), "f_rmse_mm": ("fwi_rmse_m", 1e3),
        "h_time_s": ("harbut_time_s", 1), "tft_time_s": ("tft_time_s", 1),
        "f_time_s": ("fwi_time_s", 1),
    }
    for prefix, result, labels in (("W", width, WIDTHS_MM), ("D", depth, DEPTHS_MM)):
        for i, label in enumerate(labels):
            row = rows[f"{prefix}{label}"]
            case_mappings = dict(mappings)
            if prefix == "D":
                case_mappings["w_over_lambda"] = ("width_over_lambda", 1)
            for column, (key, scale) in case_mappings.items():
                value = result[key] if np.asarray(result[key]).ndim == 0 else result[key][i]
                if not np.isclose(float(row[column]), value*scale, rtol=0, atol=1e-12):
                    raise ValueError(f"RESULTS.csv {prefix}{label} {column} differs from frozen results")
            expected_iterations = "/".join(str(int(v)) for v in result["fwi_iterations"][i])
            if row["f_iters"] != expected_iterations:
                raise ValueError(f"RESULTS.csv {prefix}{label} iteration counts differ")
            if int(row["factorizations"]) != int(result["fwi_factorizations"][i]):
                raise ValueError(f"RESULTS.csv {prefix}{label} factorisation count differs")
            h_time = float(result["harbut_time_s"][i])
            tft_time = float(result["tft_time_s"][i])
            f_time = float(result["fwi_time_s"][i])
            if not np.isclose(float(row["f_over_h"]), f_time/h_time, rtol=0, atol=1e-12):
                raise ValueError(f"RESULTS.csv {prefix}{label} FWI/HARBUT ratio differs")
            if not np.isclose(float(row["f_over_h_plus_tft"]), f_time/(h_time+tft_time), rtol=0, atol=1e-12):
                raise ValueError(f"RESULTS.csv {prefix}{label} combined timing ratio differs")
    print("Validated width/depth scalar metrics against RESULTS.csv")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    width = freeze_width(); depth = freeze_depth(width); three = freeze_three()
    load_width_results(OUTPUT / "width_sweep.npz")
    load_depth_results(OUTPUT / "depth_sweep.npz")
    load_three_blob_results(OUTPUT / "three_blob.npz")
    validate_results_csv(width, depth, three)
    print(f"Frozen paper results under {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
