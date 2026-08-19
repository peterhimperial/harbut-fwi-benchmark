from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

RunMode = Literal["axisymmetric", "axisymmetry_check", "full"]
Variant = Literal["homogeneous", "defect"]

THREE_BLOB_DEFINITIONS = (
    (-100e-3, -60e-3, 80e-3, 4e-3),
    (70e-3, 70e-3, 60e-3, 3e-3),
    (80e-3, -90e-3, 100e-3, 5e-3),
)


@dataclass(frozen=True)
class BenchmarkCase:
    """Single source of truth for the initial A0 benchmark case.

    Spatial field arrays in this package use x first, y second: ``field[ix, iy]``.
    Acquisition matrices use receiver first, source second.
    """

    # Plate / material
    thickness: float = 10e-3
    youngs_modulus: float = 210e9
    poisson_ratio: float = 0.3125
    density: float = 8000.0

    # FE grid: 1170 x 1170 x 10 mm elements, 1 mm spacing.
    nx: int = 1171
    ny: int = 1171
    nz: int = 11
    dx: float = 1e-3
    dy: float = 1e-3
    dz: float = 1e-3

    # Explicit dynamics
    dt: float = 3e-8
    nt: int = 59761

    # Circular tomography array
    array_radius: float = 400e-3
    n_transducers: int = 256

    # Time-domain excitation
    excitation_frequency: float = 50e3
    n_cycles: int = 5

    # Axisymmetric Hann wall loss
    defect_width: float = 80e-3
    defect_depth: float = 4e-3

    # Lateral SRM
    srm_width: float = 60e-3
    srm_material_levels: int = 60

    # Measurement
    meas_freq: int = 1
    meas_start: int = 0
    measurement_set: str = "A0_uz"

    # Algorithm frequencies for the current paper comparison.
    tft_frequency: float = 50e3
    harbut_frequency: float = 60e3
    fwi_frequencies: tuple[float, ...] = (35e3, 60e3)

    # BRT/TFT arrival-time extraction.  The present Pogo excitation is already
    # a 5-cycle Hann pulse.  Following the density-paper-era processing, use a
    # band around 50 kHz, remove homogeneous A0 dispersion, inverse transform
    # defect and homogeneous spectra separately, then pick their relative arrival.
    # ``brt_resynthesis_band`` retains its historical name for file compatibility.
    brt_resynthesis_band: tuple[float, float] = (30e3, 70e3)
    brt_arrival_threshold: float = 0.25

    # Retain the former phase-slope estimate as a diagnostic only.
    group_delay_band: tuple[float, float] = (40e3, 60e3)

    @property
    def processing_frequencies(self) -> tuple[float, ...]:
        """All exact Fourier components needed by either inversion."""
        return tuple(sorted(set(self.fwi_frequencies + (self.harbut_frequency,))))

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.nx) - 0.5 * (self.nx - 1)) * self.dx

    @property
    def y(self) -> np.ndarray:
        return (np.arange(self.ny) - 0.5 * (self.ny - 1)) * self.dy

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.x[0], self.x[-1], self.y[0], self.y[-1]

    def validate(self) -> None:
        if not np.isclose((self.nz - 1) * self.dz, self.thickness):
            raise ValueError("(nz-1)*dz must equal the nominal plate thickness")
        if not (0.0 < self.defect_depth < self.thickness):
            raise ValueError("defect_depth must be between zero and nominal thickness")
        xmin, xmax, ymin, ymax = self.bounds
        if self.array_radius >= min(xmax - self.srm_width, ymax - self.srm_width):
            raise ValueError("transducer ring must lie inside the non-SRM region")
        if self.n_transducers < 4:
            raise ValueError("n_transducers must be at least 4")
        f_lo, f_hi = self.group_delay_band
        if not (0.0 < f_lo < self.tft_frequency < f_hi):
            raise ValueError(
                "group_delay_band must be positive and bracket tft_frequency"
            )
        f_lo, f_hi = self.brt_resynthesis_band
        if not (0.0 < f_lo < self.tft_frequency < f_hi):
            raise ValueError(
                "brt_resynthesis_band must be positive and bracket tft_frequency"
            )
        if not (0.0 < self.brt_arrival_threshold < 1.0):
            raise ValueError("brt_arrival_threshold must lie strictly between zero and one")


DEFAULT_CASE = BenchmarkCase()


def array_xy(case: BenchmarkCase = DEFAULT_CASE) -> np.ndarray:
    theta = 2.0 * np.pi * np.arange(case.n_transducers) / case.n_transducers
    return np.column_stack((
        case.array_radius * np.cos(theta),
        case.array_radius * np.sin(theta),
    ))


def remaining_thickness_xy(
    x: np.ndarray,
    y: np.ndarray,
    case: BenchmarkCase = DEFAULT_CASE,
    *,
    variant: Variant = "defect",
) -> np.ndarray:
    """Remaining thickness evaluated at arbitrary matching x/y arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have matching shapes")
    if variant == "homogeneous":
        return np.full(x.shape, case.thickness, dtype=float)
    if variant != "defect":
        raise ValueError(f"unknown variant {variant!r}")

    r = np.hypot(x, y)
    t = np.full(r.shape, case.thickness, dtype=float)
    inside = r < case.defect_width / 2.0
    t[inside] -= 0.5 * case.defect_depth * (
        1.0 + np.cos(2.0 * np.pi * r[inside] / case.defect_width)
    )
    return t


def three_blob_thickness_xy(
    x: np.ndarray,
    y: np.ndarray,
    case: BenchmarkCase = DEFAULT_CASE,
    *,
    variant: Variant = "defect",
) -> np.ndarray:
    """Remaining thickness for the paper's three non-overlapping Hann defects."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have matching shapes")
    if variant == "homogeneous":
        return np.full(x.shape, case.thickness, dtype=float)
    if variant != "defect":
        raise ValueError(f"unknown variant {variant!r}")
    thickness = np.full(x.shape, case.thickness, dtype=float)
    for x0, y0, width, depth in THREE_BLOB_DEFINITIONS:
        radius = np.hypot(x - x0, y - y0)
        inside = radius < width / 2.0
        thickness[inside] -= 0.5 * depth * (
            1.0 + np.cos(2.0 * np.pi * radius[inside] / width)
        )
    if np.any(thickness <= 0.0):
        raise RuntimeError("three-blob geometry produced non-positive thickness")
    return thickness


def thickness_map(
    case: BenchmarkCase = DEFAULT_CASE,
    *,
    variant: Variant = "defect",
) -> np.ndarray:
    """Thickness map with shape ``(nx, ny)`` and x as the first dimension."""
    xx, yy = np.meshgrid(case.x, case.y, indexing="ij")
    return remaining_thickness_xy(xx, yy, case, variant=variant)


def source_indices_for_mode(
    mode: RunMode,
    case: BenchmarkCase = DEFAULT_CASE,
    *,
    n_check_sources: int = 8,
) -> np.ndarray:
    """Global transducer indices to simulate for a run mode.

    ``axisymmetric`` uses one shot.  Its receiver profile can be rotated into a
    circulant acquisition matrix for fast end-to-end testing.

    ``axisymmetry_check`` uses several uniformly spaced shots.  Because every
    shot contains every receiver offset, these shots directly quantify the
    departure of the Cartesian FE model from ideal rotational symmetry.
    """
    n = case.n_transducers
    if mode == "axisymmetric":
        return np.asarray([0], dtype=np.int64)
    if mode == "full":
        return np.arange(n, dtype=np.int64)
    if mode == "axisymmetry_check":
        if n_check_sources < 2 or n_check_sources > n:
            raise ValueError("n_check_sources must lie between 2 and n_transducers")
        # Integer arithmetic gives distinct, nearly uniform indices even if the
        # requested count is not an exact divisor of n.
        inds = np.floor(np.arange(n_check_sources) * n / n_check_sources).astype(np.int64)
        return np.unique(inds)
    raise ValueError(f"unknown run mode {mode!r}")


def tomography_grid(
    case: BenchmarkCase = DEFAULT_CASE,
    *,
    spacing: float = 4e-3,
    extent: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform square grid for TFT/HARBUT development runs.

    ``extent`` is the positive coordinate limit.  By default the grid extends
    10% beyond the transducer radius, keeping sources and receivers away from
    the eikonal/ray-tracing boundary.  The returned x/y vectors use the same
    spacing and include both end points.
    """
    spacing = float(spacing)
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be positive and finite")
    if extent is None:
        extent = 1.1 * case.array_radius
    extent = float(extent)
    if not np.isfinite(extent) or extent < case.array_radius:
        raise ValueError("extent must be finite and at least the array radius")
    n_intervals = int(round(2.0 * extent / spacing))
    if not np.isclose(n_intervals * spacing, 2.0 * extent, rtol=0.0, atol=1e-12):
        raise ValueError("2*extent must be an integer multiple of spacing")
    grid = np.linspace(-extent, extent, n_intervals + 1)
    return grid, grid.copy()
