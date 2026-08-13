from __future__ import annotations

import numpy as np


def _validate_selected_data(data: np.ndarray, source_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(data)
    source_indices = np.asarray(source_indices, dtype=np.int64)
    if data.ndim < 2:
        raise ValueError("data must have at least receiver and source dimensions")
    n_receivers, n_sources = data.shape[:2]
    if source_indices.shape != (n_sources,):
        raise ValueError("source_indices must have one entry per source column")
    if np.any(source_indices < 0) or np.any(source_indices >= n_receivers):
        raise ValueError("source index outside receiver/transducer range")
    return data, source_indices


def offset_profiles(data: np.ndarray, source_indices: np.ndarray) -> np.ndarray:
    """Rotate selected source columns into common relative-angle coordinates.

    Parameters
    ----------
    data:
        Receiver-first data, shape ``(n_transducers, n_selected_sources, ...)``.
    source_indices:
        Global transducer index represented by each source column.

    Returns
    -------
    ndarray
        Shape ``(n_selected_sources, n_offsets, ...)``.  Offset ``d`` means
        receiver index ``(source + d) mod n_transducers``.
    """
    data, source_indices = _validate_selected_data(data, source_indices)
    n = data.shape[0]
    trailing = data.shape[2:]
    profiles = np.empty((len(source_indices), n) + trailing, dtype=data.dtype)
    offsets = np.arange(n)
    for local_source, global_source in enumerate(source_indices):
        receiver_indices = (global_source + offsets) % n
        profiles[local_source] = data[receiver_indices, local_source]
    return profiles


def reciprocal_profile(profile: np.ndarray) -> np.ndarray:
    """Enforce p[d] = p[-d] on a rotationally symmetric reciprocal profile."""
    profile = np.asarray(profile)
    n = profile.shape[0]
    opposite = profile[(-np.arange(n)) % n]
    return 0.5 * (profile + opposite)


def axisymmetric_profile(
    data: np.ndarray,
    source_indices: np.ndarray,
    *,
    enforce_reciprocity: bool = True,
) -> np.ndarray:
    """Average selected shots at fixed angular offset.

    With a single selected shot this simply rotates that column so offset zero
    is the transmitting transducer.  For multiple selected shots it also
    averages over source angle, which is useful for testing the axisymmetry of
    the Cartesian FE discretisation.
    """
    profiles = offset_profiles(data, source_indices)
    profile = profiles.mean(axis=0)
    if enforce_reciprocity:
        profile = reciprocal_profile(profile)
    return profile


def expand_circulant_profile(profile: np.ndarray) -> np.ndarray:
    """Expand an offset profile into a full receiver-by-source circulant matrix.

    Intended for compact frequency-domain data during axisymmetric testing.
    Do not use this on a full time-history profile unless the resulting memory
    use is genuinely wanted.
    """
    profile = np.asarray(profile)
    n = profile.shape[0]
    r = np.arange(n)[:, None]
    s = np.arange(n)[None, :]
    offsets = (r - s) % n
    return profile[offsets]


def axisymmetry_relative_error(data: np.ndarray, source_indices: np.ndarray) -> float:
    """Relative RMS departure of selected shots from their common offset profile."""
    profiles = offset_profiles(data, source_indices)
    mean = profiles.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(mean) * np.sqrt(profiles.shape[0])
    if denom == 0.0:
        return 0.0 if np.linalg.norm(profiles) == 0.0 else np.inf
    return float(np.linalg.norm(profiles - mean) / denom)


def reciprocity_relative_error(data: np.ndarray) -> float:
    """Return ||D-D^T||/||D|| for a square receiver-by-source matrix."""
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        raise ValueError("data must be a square 2-D matrix")
    denom = np.linalg.norm(data)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(data - data.T) / denom)
