"""Shared homogeneous path calibration for HARBUT and acoustic FWI."""

from __future__ import annotations

import numpy as np


def calibrate_homogeneous_paths(
    fe_homogeneous: np.ndarray,
    fe_data: np.ndarray,
    acoustic_homogeneous: np.ndarray,
    mask: np.ndarray,
    *,
    relative_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply Rao-style calibration using the homogeneous inversion model.

    The calibration factor is evaluated independently for each usable acquisition
    pair as ``Q = acoustic_homogeneous / fe_homogeneous``.  Applying the same Q to
    the defect/observed FE data removes the homogeneous propagation and
    transduction mismatch before inversion.

    Returns
    -------
    calibrated_homogeneous, calibrated_data, q, valid
        Calibrated matrices, complex path-wise factors, and the usable-pair mask.
        Values outside ``valid`` are zero in calibrated matrices and NaN in ``q``.
    """
    fe_homogeneous = np.asarray(fe_homogeneous, dtype=np.complex128)
    fe_data = np.asarray(fe_data, dtype=np.complex128)
    acoustic_homogeneous = np.asarray(acoustic_homogeneous, dtype=np.complex128)
    mask = np.asarray(mask, dtype=bool)

    if not (
        fe_homogeneous.shape
        == fe_data.shape
        == acoustic_homogeneous.shape
        == mask.shape
    ):
        raise ValueError("all calibration arrays and mask must have matching shapes")
    if not np.isfinite(relative_floor) or relative_floor < 0.0:
        raise ValueError("relative_floor must be non-negative and finite")

    finite = (
        mask
        & np.isfinite(fe_homogeneous)
        & np.isfinite(fe_data)
        & np.isfinite(acoustic_homogeneous)
    )
    if not np.any(finite):
        raise ValueError("calibration mask contains no finite samples")

    reference_amplitude = float(np.max(np.abs(fe_homogeneous[finite])))
    if not np.isfinite(reference_amplitude) or reference_amplitude <= 0.0:
        raise ValueError("homogeneous FE field is zero on the calibration mask")

    valid = finite & (
        np.abs(fe_homogeneous) > relative_floor * reference_amplitude
    )
    if not np.any(valid):
        raise ValueError("no homogeneous FE samples exceed the calibration floor")

    q = np.full(fe_homogeneous.shape, np.nan + 1j * np.nan, dtype=np.complex128)
    q[valid] = acoustic_homogeneous[valid] / fe_homogeneous[valid]

    calibrated_homogeneous = apply_path_calibration(fe_homogeneous, q, valid)
    calibrated_data = apply_path_calibration(fe_data, q, valid)
    return calibrated_homogeneous, calibrated_data, q, valid


def apply_path_calibration(
    fe_data: np.ndarray, q: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Apply complex path factors and zero excluded receiver-source pairs."""
    calibrated = np.zeros(q.shape, dtype=np.complex128)
    calibrated[valid] = q[valid] * fe_data[valid]
    return calibrated
