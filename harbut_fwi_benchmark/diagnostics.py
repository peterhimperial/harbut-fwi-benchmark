from __future__ import annotations

import numpy as np


def _matching_complex_matrices(total: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = np.asarray(total, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)
    if total.shape != reference.shape:
        raise ValueError("total and reference must have matching shapes")
    if total.ndim != 2:
        raise ValueError("total and reference must be receiver-by-source matrices")
    return total, reference


def relative_phase(
    total: np.ndarray,
    reference: np.ndarray,
    *,
    mask_diagonal: bool = True,
) -> np.ndarray:
    """Wrapped phase of ``total/reference`` in radians.

    The returned matrix follows the package convention ``(receiver, source)``.
    """
    total, reference = _matching_complex_matrices(total, reference)
    phase = np.angle(total * np.conj(reference))
    invalid = ~np.isfinite(total) | ~np.isfinite(reference) | (np.abs(reference) == 0.0)
    phase = np.where(invalid, np.nan, phase)
    if mask_diagonal and phase.shape[0] == phase.shape[1]:
        np.fill_diagonal(phase, np.nan)
    return phase


def relative_magnitude_db(
    total: np.ndarray,
    reference: np.ndarray,
    *,
    mask_diagonal: bool = True,
) -> np.ndarray:
    """Magnitude of ``total/reference`` in dB: ``20 log10(|total|/|reference|)``."""
    total, reference = _matching_complex_matrices(total, reference)
    numer = np.abs(total)
    denom = np.abs(reference)
    ratio = np.full(total.shape, np.nan, dtype=float)
    valid = np.isfinite(numer) & np.isfinite(denom) & (denom > 0.0) & (numer > 0.0)
    np.divide(numer, denom, out=ratio, where=valid)
    out = np.full(total.shape, np.nan, dtype=float)
    out[valid] = 20.0 * np.log10(ratio[valid])
    if mask_diagonal and out.shape[0] == out.shape[1]:
        np.fill_diagonal(out, np.nan)
    return out


def axisymmetric_half_profile(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return source-0 values for separations from 0 to pi.

    This helper is intended only for the circulant axisymmetric development
    surrogate.  The input must be a square receiver-by-source matrix whose
    transducers are uniformly ordered around the ring.

    Returns
    -------
    separation_deg:
        Angular source-receiver separation in degrees, from 0 to 180.
    values:
        Matrix values from receiver indices 0..N/2 for source 0.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square receiver-by-source data")
    n = matrix.shape[0]
    if n % 2:
        raise ValueError("axisymmetric_half_profile requires an even transducer count")
    inds = np.arange(n // 2 + 1)
    separation_deg = 360.0 * inds / n
    return separation_deg, matrix[inds, 0]
