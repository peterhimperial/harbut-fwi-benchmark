from __future__ import annotations

import numpy as np


# Density-paper-era BRT taper: r1=120 mm and r2=175 mm for an approximately
# 180 mm array radius.  Store the geometry as fractions so the same behaviour
# scales naturally to other circular arrays.
DEFAULT_TAPER_START_FRACTION = 120.0 / 180.0
DEFAULT_TAPER_END_FRACTION = 175.0 / 180.0


def radial_cosine_taper(
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    start_radius: float,
    end_radius: float,
) -> np.ndarray:
    """Return a radial raised-cosine taper which is one in the interior.

    Spatial arrays follow the benchmark x-first convention.  The taper is
    exactly one for ``r <= start_radius``, falls smoothly to zero between the
    two radii, and is zero for ``r >= end_radius``.
    """
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    start_radius = float(start_radius)
    end_radius = float(end_radius)

    if gx.ndim != 1 or gy.ndim != 1 or gx.size < 1 or gy.size < 1:
        raise ValueError("gx and gy must be non-empty one-dimensional grids")
    if not np.all(np.isfinite(gx)) or not np.all(np.isfinite(gy)):
        raise ValueError("gx and gy must be finite")
    if not (0.0 <= start_radius < end_radius):
        raise ValueError("taper radii must satisfy 0 <= start_radius < end_radius")

    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    radius = np.hypot(xx, yy)
    taper = np.ones(radius.shape, dtype=float)
    taper[radius >= end_radius] = 0.0
    transition = (radius > start_radius) & (radius < end_radius)
    taper[transition] = 0.5 * (
        1.0
        + np.cos(
            np.pi * (radius[transition] - start_radius)
            / (end_radius - start_radius)
        )
    )
    return taper


def _monotonic_inverse_curve(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError("dispersion lookup arrays must be matching one-dimensional arrays")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("dispersion lookup arrays must be finite")
    if not np.all(np.diff(x) > 0.0):
        raise ValueError("thickness lookup must be strictly increasing")

    dy = np.diff(y)
    if np.all(dy > 0.0):
        return y, x
    if np.all(dy < 0.0):
        return y[::-1], x[::-1]
    raise ValueError("group-velocity lookup must be monotonic on the selected thickness branch")


def condition_brt_background(
    raw_group_velocity: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    thickness_curve: np.ndarray,
    group_velocity_curve: np.ndarray,
    nominal_thickness: float,
    array_radius: float,
    taper_start_fraction: float = DEFAULT_TAPER_START_FRACTION,
    taper_end_fraction: float = DEFAULT_TAPER_END_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clip, map and taper a BRT group-velocity reconstruction.

    The ray tomography inverse problem is unconstrained and can produce small excursions
    outside the chosen A0 group-velocity/thickness branch, particularly close
    to the array.  This helper applies the same two physical post-processing
    ideas used in the historical HARBUT workflow:

    1. clip the reconstructed group velocity to the admissible dispersion
       branch before inverting it to thickness;
    2. taper the resulting thickness perturbation smoothly back to the nominal
       plate thickness as the transducer ring is approached.

    Because the benchmark represents wall loss, the final thickness is also
    capped at the nominal plate thickness.  The returned group-velocity field
    is recomputed from the final thickness, so all saved background quantities
    remain mutually consistent.

    Returns
    -------
    group_velocity : ndarray
        Conditioned group-velocity field, consistent with ``thickness``.
    thickness : ndarray
        Conditioned remaining-thickness field.
    taper : ndarray
        Applied radial taper.
    clipped_mask : ndarray of bool
        Pixels whose finite raw group velocity lay outside the admissible
        lookup range before clipping.
    """
    raw = np.asarray(raw_group_velocity, dtype=float)
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    thickness_curve = np.asarray(thickness_curve, dtype=float)
    group_curve = np.asarray(group_velocity_curve, dtype=float)
    nominal_thickness = float(nominal_thickness)
    array_radius = float(array_radius)
    taper_start_fraction = float(taper_start_fraction)
    taper_end_fraction = float(taper_end_fraction)

    if raw.shape != (gx.size, gy.size):
        raise ValueError("raw_group_velocity must have shape (len(gx), len(gy))")
    if not np.isfinite(nominal_thickness) or nominal_thickness <= 0.0:
        raise ValueError("nominal_thickness must be positive and finite")
    if not np.isfinite(array_radius) or array_radius <= 0.0:
        raise ValueError("array_radius must be positive and finite")
    if not (0.0 <= taper_start_fraction < taper_end_fraction <= 1.0):
        raise ValueError("taper fractions must satisfy 0 <= start < end <= 1")
    if nominal_thickness < thickness_curve[0] or nominal_thickness > thickness_curve[-1]:
        raise ValueError("nominal_thickness must lie inside the thickness lookup")

    inv_group, inv_thickness = _monotonic_inverse_curve(thickness_curve, group_curve)
    admissible_min = float(inv_group[0])
    admissible_max = float(inv_group[-1])

    taper = radial_cosine_taper(
        gx,
        gy,
        start_radius=taper_start_fraction * array_radius,
        end_radius=taper_end_fraction * array_radius,
    )

    finite = np.isfinite(raw)
    if np.any(np.isinf(raw)):
        raise ValueError("raw_group_velocity contains infinite values")
    # A non-finite value in the part of the image that contributes to the BRT
    # background is a reconstruction failure and should not be silently hidden.
    if np.any((~finite) & (taper > 0.0)):
        raise ValueError("raw_group_velocity contains non-finite values inside the BRT taper")

    nominal_group = float(np.interp(nominal_thickness, thickness_curve, group_curve))
    clipped_mask = finite & ((raw < admissible_min) | (raw > admissible_max))
    clipped_group = np.full(raw.shape, nominal_group, dtype=float)
    clipped_group[finite] = np.clip(raw[finite], admissible_min, admissible_max)

    raw_thickness = np.interp(clipped_group, inv_group, inv_thickness)
    # The benchmark contains wall loss only: do not allow BRT overshoot to
    # create fictitious material thicker than the nominal plate.
    raw_thickness = np.minimum(raw_thickness, nominal_thickness)

    thickness = nominal_thickness + taper * (raw_thickness - nominal_thickness)
    thickness = np.clip(thickness, thickness_curve[0], nominal_thickness)
    group_velocity = np.interp(thickness, thickness_curve, group_curve)

    return group_velocity, thickness, taper, clipped_mask
