from __future__ import annotations

import numpy as np

from .spectra import best_complex_scale


def pair_distances(sources: np.ndarray, receivers: np.ndarray) -> np.ndarray:
    """Receiver-by-source Euclidean distances for point arrays."""
    sources = np.asarray(sources, dtype=float)
    receivers = np.asarray(receivers, dtype=float)
    if sources.ndim != 2 or sources.shape[1] != 2 or sources.shape[0] == 0:
        raise ValueError("sources must have shape (n_sources, 2)")
    if receivers.ndim != 2 or receivers.shape[1] != 2 or receivers.shape[0] == 0:
        raise ValueError("receivers must have shape (n_receivers, 2)")
    if not np.all(np.isfinite(sources)) or not np.all(np.isfinite(receivers)):
        raise ValueError("source and receiver coordinates must be finite")
    delta = receivers[:, None, :] - sources[None, :, :]
    return np.linalg.norm(delta, axis=2)


def homogeneous_incident_field(
    sources: np.ndarray,
    receivers: np.ndarray,
    frequency: float,
    velocity: float,
) -> np.ndarray:
    """Two-dimensional outgoing Green matrix ``-i/4 H0^(1)(k r)``.

    The output convention is receiver first, source second.  Coincident
    source/receiver entries are returned as NaN because the point-source Green
    function is singular there and those entries are not used by HARBUT.
    """
    if not np.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("frequency must be positive and finite")
    if not np.isfinite(velocity) or velocity <= 0.0:
        raise ValueError("velocity must be positive and finite")

    try:
        from scipy.special import hankel1
    except ImportError as exc:  # pragma: no cover - dependency declared by package
        raise ImportError("homogeneous_incident_field requires scipy") from exc

    distance = pair_distances(sources, receivers)
    k0 = 2.0 * np.pi * float(frequency) / float(velocity)
    field = np.full(distance.shape, np.nan + 1j*np.nan, dtype=np.complex128)
    nonzero = distance > 0.0
    field[nonzero] = -0.25j * hankel1(0, k0 * distance[nonzero])
    return field


def near_pair_taper(
    sources: np.ndarray,
    receivers: np.ndarray,
    *,
    inner_distance: float,
    outer_distance: float,
) -> np.ndarray:
    """Historical cosine taper used to suppress source-near receiver pairs."""
    inner_distance = float(inner_distance)
    outer_distance = float(outer_distance)
    if not (np.isfinite(inner_distance) and np.isfinite(outer_distance)):
        raise ValueError("taper distances must be finite")
    if not (0.0 <= inner_distance < outer_distance):
        raise ValueError("require 0 <= inner_distance < outer_distance")

    distance = pair_distances(sources, receivers)
    taper = np.ones(distance.shape, dtype=float)
    taper[distance <= inner_distance] = 0.0
    transition = (distance > inner_distance) & (distance < outer_distance)
    taper[transition] = 0.5 * (
        1.0 - np.cos(
            np.pi * (distance[transition] - inner_distance)
            / (outer_distance - inner_distance)
        )
    )
    return taper


def calibrate_fe_to_incident(
    homogeneous_fe: np.ndarray,
    total_fe: np.ndarray,
    theoretical_incident: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, complex]:
    """Calibrate FE homogeneous and total matrices with one complex scalar."""
    homogeneous_fe = np.asarray(homogeneous_fe, dtype=np.complex128)
    total_fe = np.asarray(total_fe, dtype=np.complex128)
    theoretical_incident = np.asarray(theoretical_incident, dtype=np.complex128)
    mask = np.asarray(mask, dtype=bool)
    if not (
        homogeneous_fe.shape == total_fe.shape == theoretical_incident.shape == mask.shape
    ):
        raise ValueError("all acquisition matrices and mask must have matching shapes")

    valid = (
        mask
        & np.isfinite(homogeneous_fe)
        & np.isfinite(total_fe)
        & np.isfinite(theoretical_incident)
    )
    if not np.any(valid):
        raise ValueError("calibration mask contains no finite samples")

    alpha = best_complex_scale(homogeneous_fe, theoretical_incident, valid)
    return alpha * homogeneous_fe, alpha * total_fe, alpha


def complex_relative_rms(
    values: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Relative complex RMS error on a selected acquisition subset."""
    values = np.asarray(values, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)
    mask = np.asarray(mask, dtype=bool)
    if values.shape != reference.shape or mask.shape != values.shape:
        raise ValueError("values, reference and mask must have matching shapes")
    valid = mask & np.isfinite(values) & np.isfinite(reference)
    if not np.any(valid):
        raise ValueError("mask contains no finite samples")
    denom = np.linalg.norm(reference[valid])
    if denom == 0.0:
        raise ValueError("reference is zero on selected samples")
    return float(np.linalg.norm(values[valid] - reference[valid]) / denom)

def convergence_q(
    updated_thickness: np.ndarray,
    previous_thickness: np.ndarray,
    inversion_mask: np.ndarray,
    nominal_thickness: float,
    *,
    damage_threshold_fraction: float = 0.05,
) -> float:
    """Published average relative thickness-change convergence parameter."""
    updated = np.asarray(updated_thickness, dtype=float)
    previous = np.asarray(previous_thickness, dtype=float)
    mask = np.asarray(inversion_mask, dtype=bool)
    if updated.shape != previous.shape or updated.shape != mask.shape:
        raise ValueError("updated_thickness, previous_thickness and mask must match")
    nominal = float(nominal_thickness)
    threshold = float(damage_threshold_fraction)
    if not np.isfinite(nominal) or nominal <= 0.0:
        raise ValueError("nominal_thickness must be positive and finite")
    if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError("damage_threshold_fraction must lie in [0, 1]")

    finite = np.isfinite(updated) & np.isfinite(previous)
    depth_fraction = (nominal - updated) / nominal
    damage = mask & finite & (depth_fraction >= threshold)
    if not np.any(damage):
        return 0.0
    return float(np.mean(np.abs(updated[damage] - previous[damage])) / nominal)
