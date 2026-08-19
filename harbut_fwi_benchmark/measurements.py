from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .axisymmetry import axisymmetric_profile, expand_circulant_profile
from .spectra import PHASOR_FOURIER_SIGN

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class MeasurementSet:
    """Solver-neutral frequency-domain FE measurements.

    Fields use ``(frequency, receiver, stored_source)`` ordering. Axisymmetric
    datasets store one source and can be expanded to a full circulant acquisition.
    Coordinates are x/y pairs in metres and frequencies are in hertz.
    """

    case_id: str
    frequencies_hz: np.ndarray
    field_exact: np.ndarray
    band_frequencies_hz: np.ndarray
    field_band: np.ndarray
    array_xy_m: np.ndarray
    source_indices: np.ndarray
    receiver_indices: np.ndarray
    axisymmetric: bool
    fourier_sign: int = PHASOR_FOURIER_SIGN

    def validate(self) -> None:
        frequencies = np.asarray(self.frequencies_hz)
        band_frequencies = np.asarray(self.band_frequencies_hz)
        exact = np.asarray(self.field_exact)
        band = np.asarray(self.field_band)
        xy = np.asarray(self.array_xy_m)
        sources = np.asarray(self.source_indices)
        receivers = np.asarray(self.receiver_indices)
        if not self.case_id:
            raise ValueError("case_id must not be empty")
        if frequencies.ndim != 1 or band_frequencies.ndim != 1:
            raise ValueError("frequency arrays must be one-dimensional")
        if np.any(np.diff(frequencies) <= 0) or np.any(np.diff(band_frequencies) <= 0):
            raise ValueError("frequency arrays must be strictly increasing")
        if exact.shape != (frequencies.size, receivers.size, sources.size):
            raise ValueError("field_exact shape must be (frequency, receiver, source)")
        if band.shape != (band_frequencies.size, receivers.size, sources.size):
            raise ValueError("field_band shape must be (frequency, receiver, source)")
        if not np.iscomplexobj(exact) or not np.iscomplexobj(band):
            raise ValueError("measurement fields must be complex")
        if xy.shape != (receivers.size, 2):
            raise ValueError("array_xy_m must have shape (n_receivers, 2)")
        expected_receivers = np.arange(receivers.size)
        if not np.array_equal(receivers, expected_receivers):
            raise ValueError("receiver_indices must be ordered 0..n_receivers-1")
        if np.any(sources < 0) or np.any(sources >= receivers.size):
            raise ValueError("source_indices are outside the transducer array")
        if np.unique(sources).size != sources.size:
            raise ValueError("source_indices must be unique")
        if self.axisymmetric and sources.size != 1:
            raise ValueError("axisymmetric measurements must store one source")
        if not self.axisymmetric and sources.size != receivers.size:
            raise ValueError("non-axisymmetric measurements must store every source")
        if not self.axisymmetric and not np.array_equal(sources, expected_receivers):
            raise ValueError("non-axisymmetric source columns must be ordered 0..n_sources-1")
        if int(self.fourier_sign) != PHASOR_FOURIER_SIGN:
            raise ValueError(f"fourier_sign must be {PHASOR_FOURIER_SIGN}")

    def expanded_exact(self) -> np.ndarray:
        return self._expanded(self.field_exact)

    def expanded_band(self) -> np.ndarray:
        return self._expanded(self.field_band)

    def _expanded(self, field: np.ndarray) -> np.ndarray:
        self.validate()
        field = np.asarray(field)
        if not self.axisymmetric:
            return field.copy()
        return np.stack([
            expand_circulant_profile(
                axisymmetric_profile(component, self.source_indices, enforce_reciprocity=True)
            )
            for component in field
        ])

    def exact_at(self, frequencies_hz: np.ndarray) -> np.ndarray:
        requested = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        indices = []
        for frequency in requested:
            match = np.flatnonzero(np.isclose(self.frequencies_hz, frequency, rtol=0.0, atol=1e-9))
            if match.size != 1:
                raise KeyError(f"frequency {frequency:g} Hz is not present")
            indices.append(int(match[0]))
        return self.expanded_exact()[indices]


def save_measurements(path: str | Path, measurements: MeasurementSet) -> None:
    measurements.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=np.asarray(SCHEMA_VERSION, dtype=np.int64),
        case_id=np.asarray(measurements.case_id),
        frequencies_hz=np.asarray(measurements.frequencies_hz, dtype=float),
        field_exact=np.asarray(measurements.field_exact, dtype=np.complex128),
        band_frequencies_hz=np.asarray(measurements.band_frequencies_hz, dtype=float),
        field_band=np.asarray(measurements.field_band, dtype=np.complex128),
        array_xy_m=np.asarray(measurements.array_xy_m, dtype=float),
        source_indices=np.asarray(measurements.source_indices, dtype=np.int64),
        receiver_indices=np.asarray(measurements.receiver_indices, dtype=np.int64),
        axisymmetric=np.asarray(measurements.axisymmetric),
        fourier_sign=np.asarray(measurements.fourier_sign, dtype=np.int64),
    )


def load_measurements(path: str | Path) -> MeasurementSet:
    with np.load(path, allow_pickle=False) as data:
        version = int(np.asarray(data["schema_version"]))
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported measurement schema version {version}")
        result = MeasurementSet(
            case_id=str(np.asarray(data["case_id"])),
            frequencies_hz=np.asarray(data["frequencies_hz"], dtype=float),
            field_exact=np.asarray(data["field_exact"], dtype=np.complex128),
            band_frequencies_hz=np.asarray(data["band_frequencies_hz"], dtype=float),
            field_band=np.asarray(data["field_band"], dtype=np.complex128),
            array_xy_m=np.asarray(data["array_xy_m"], dtype=float),
            source_indices=np.asarray(data["source_indices"], dtype=np.int64),
            receiver_indices=np.asarray(data["receiver_indices"], dtype=np.int64),
            axisymmetric=bool(np.asarray(data["axisymmetric"])),
            fourier_sign=int(np.asarray(data["fourier_sign"])),
        )
    result.validate()
    return result
