from __future__ import annotations

from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1

WIDTH_REQUIRED = (
    "schema_version", "widths_mm", "widths_over_lambda", "depth_mm",
    "true_profile_x_m", "true_profile_m", "harbut_profile_x_m",
    "harbut_profile_m", "fwi_profile_x_m", "fwi_profile_m",
    "true_centre_thickness_m", "harbut_centre_thickness_m",
    "fwi_centre_thickness_m", "harbut_recovered_depth_fraction",
    "fwi_recovered_depth_fraction", "harbut_rmse_m", "fwi_rmse_m",
    "harbut_time_s", "tft_time_s", "fwi_time_s", "fwi_iterations",
    "fwi_factorizations",
)

DEPTH_REQUIRED = (
    "schema_version", "depths_mm", "width_mm", "width_over_lambda",
    "true_profile_x_m", "true_profile_m", "harbut_profile_x_m",
    "harbut_profile_m", "fwi_profile_x_m", "fwi_profile_m",
    "true_centre_thickness_m", "harbut_centre_thickness_m",
    "fwi_centre_thickness_m", "harbut_recovered_depth_fraction",
    "fwi_recovered_depth_fraction", "harbut_rmse_m", "fwi_rmse_m",
    "harbut_time_s", "tft_time_s", "fwi_time_s", "fwi_iterations",
    "fwi_factorizations",
)

THREE_REQUIRED = (
    "schema_version", "true_x_m", "true_y_m", "true_thickness_m",
    "harbut_x_m", "harbut_y_m", "harbut_thickness_m", "fwi_x_m",
    "fwi_y_m", "fwi_thickness_m", "defect_centres_m",
    "defect_widths_m", "defect_depths_m", "true_centre_thickness_m",
    "harbut_centre_thickness_m", "fwi_centre_thickness_m",
    "harbut_recovered_depth_fraction", "fwi_recovered_depth_fraction",
    "harbut_rmse_m", "fwi_rmse_m", "harbut_time_s", "tft_time_s",
    "fwi_time_s", "fwi_iterations", "fwi_factorizations",
)


def _load(path: str | Path, required: tuple[str, ...]) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required paper result is missing: {path}")
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in required if key not in data.files]
        if missing:
            raise ValueError(f"{path}: missing required arrays {missing}")
        result = {key: np.asarray(data[key]) for key in data.files}
    if int(result["schema_version"]) != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported paper-results schema version")
    return result


def load_width_results(path: str | Path) -> dict[str, np.ndarray]:
    data = _load(path, WIDTH_REQUIRED)
    n = data["widths_mm"].size
    _validate_profiles(data, n)
    for key in WIDTH_REQUIRED[10:]:
        expected = (n, 2) if key == "fwi_iterations" else (n,)
        if key not in ("depth_mm",) and data[key].shape != expected:
            raise ValueError(f"{path}: {key} must have shape ({n},)")
    return data


def load_depth_results(path: str | Path) -> dict[str, np.ndarray]:
    data = _load(path, DEPTH_REQUIRED)
    n = data["depths_mm"].size
    _validate_profiles(data, n)
    for key in DEPTH_REQUIRED[10:]:
        expected = (n, 2) if key == "fwi_iterations" else (n,)
        if data[key].shape != expected:
            raise ValueError(f"{path}: {key} must have shape ({n},)")
    return data


def load_three_blob_results(path: str | Path) -> dict[str, np.ndarray]:
    data = _load(path, THREE_REQUIRED)
    for prefix in ("true", "harbut", "fwi"):
        x = data[f"{prefix}_x_m"]
        y = data[f"{prefix}_y_m"]
        field = data[f"{prefix}_thickness_m"]
        if field.shape != (x.size, y.size):
            raise ValueError(f"{path}: {prefix} field does not match its x/y grid")
    n = data["defect_depths_m"].size
    if data["defect_centres_m"].shape != (n, 2):
        raise ValueError(f"{path}: defect_centres_m must have shape ({n}, 2)")
    for key in (
        "defect_widths_m", "true_centre_thickness_m",
        "harbut_centre_thickness_m", "fwi_centre_thickness_m",
        "harbut_recovered_depth_fraction", "fwi_recovered_depth_fraction",
    ):
        if data[key].shape != (n,):
            raise ValueError(f"{path}: {key} must have shape ({n},)")
    if data["fwi_iterations"].shape != (2,):
        raise ValueError(f"{path}: fwi_iterations must have shape (2,)")
    return data


def _validate_profiles(data: dict[str, np.ndarray], n: int) -> None:
    for prefix in ("true", "harbut", "fwi"):
        x = data[f"{prefix}_profile_x_m"]
        profile = data[f"{prefix}_profile_m"]
        if profile.shape != (n, x.size):
            raise ValueError(
                f"{prefix}_profile_m must have shape ({n}, {x.size})"
            )


def profile_for_case(
    data: dict[str, np.ndarray], method: str, index: int
) -> tuple[np.ndarray, np.ndarray]:
    if method not in ("true", "harbut", "fwi"):
        raise ValueError("method must be 'true', 'harbut' or 'fwi'")
    return data[f"{method}_profile_x_m"], data[f"{method}_profile_m"][index]
