"""Shared configuration and dispersion helpers for production acoustic FWI."""

from pathlib import Path

import numpy as np
from acoustic_fwi import FWIConfig
from harbut import guided_wave as gw

from .case import DEFAULT_CASE


PROCESSED_FILE = Path("data/processed/a0_50k_axisymmetric_processed.npz")
CHECKPOINT_FILE = Path("data/processed/a0_50k_axisymmetric_fwi_35k_2mm_check.npz")

GRID_SPACING = 2e-3
GRID_POINTS = 551
PML_CELLS = 20
BATCH_SIZE = 16
NEAR_INNER_DISTANCE = 0.05 * DEFAULT_CASE.array_radius
NEAR_OUTER_DISTANCE = 0.10 * DEFAULT_CASE.array_radius
INVERSION_EDGE_MARGIN_CELLS = 2
MINIMUM_THICKNESS = 4.5e-3
DISPERSION_LOOKUP_POINTS = 1001


def material_kwargs() -> dict[str, float]:
    return {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }


def dispersion_lookup(frequency: float) -> tuple[np.ndarray, np.ndarray]:
    thickness = np.linspace(
        MINIMUM_THICKNESS, DEFAULT_CASE.thickness, DISPERSION_LOOKUP_POINTS
    )
    phase, _ = gw.velocities(frequency, thickness, "A0", **material_kwargs())
    phase = np.asarray(phase, dtype=float)
    if not np.all(np.isfinite(phase)):
        raise RuntimeError("A0 phase-velocity lookup contains non-finite values")
    differences = np.diff(phase)
    if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
        raise RuntimeError("A0 phase velocity is not monotonic over the thickness branch")
    return thickness, phase


def thickness_from_phase(
    phase_velocity: np.ndarray,
    thickness_curve: np.ndarray,
    phase_curve: np.ndarray,
) -> np.ndarray:
    if phase_curve[0] < phase_curve[-1]:
        xp, fp = phase_curve, thickness_curve
    else:
        xp, fp = phase_curve[::-1], thickness_curve[::-1]
    field = np.asarray(phase_velocity, dtype=float)
    result = np.interp(field, xp, fp, left=fp[0], right=fp[-1])
    result[~np.isfinite(field)] = np.nan
    return result


def phase_from_thickness(
    thickness: np.ndarray,
    thickness_curve: np.ndarray,
    phase_curve: np.ndarray,
) -> np.ndarray:
    field = np.asarray(thickness, dtype=float)
    result = np.interp(
        field,
        thickness_curve,
        phase_curve,
        left=phase_curve[0],
        right=phase_curve[-1],
    )
    result[~np.isfinite(field)] = np.nan
    return result


def frequency_index(all_frequencies: np.ndarray, frequency: float) -> int:
    indices = np.flatnonzero(
        np.isclose(all_frequencies, frequency, rtol=0.0, atol=1e-9)
    )
    if indices.size != 1:
        raise ValueError(f"expected exactly one {frequency:g} Hz component")
    return int(indices[0])


def make_config(frequency: float) -> tuple[FWIConfig, float, np.ndarray, np.ndarray]:
    thickness_curve, phase_curve = dispersion_lookup(frequency)
    cp0 = float(phase_curve[-1])
    config = FWIConfig(
        nx=GRID_POINTS,
        ny=GRID_POINTS,
        spacing=GRID_SPACING,
        pml_cells=PML_CELLS,
        batch_size=BATCH_SIZE,
        hessian_damping_fraction=0.05,
        gaussian_length_wavelength_fraction=0.5,
        max_velocity_step_fraction=0.03,
        velocity_min=float(np.min(phase_curve)),
        velocity_max=float(np.max(phase_curve)),
    )
    return config, cp0, thickness_curve, phase_curve
