import sys

import numpy as np
import pytest

from harbut_fwi_benchmark.measurements import (
    MeasurementSet,
    load_measurements,
    save_measurements,
)


def _axisymmetric_measurements():
    n = 6
    exact = np.arange(2 * n, dtype=float).reshape(2, n, 1).astype(complex)
    exact += 1j * (exact + 0.5)
    band = exact[:1].copy()
    theta = 2 * np.pi * np.arange(n) / n
    return MeasurementSet(
        case_id="tiny_axisymmetric",
        frequencies_hz=np.array([35e3, 60e3]),
        field_exact=exact,
        band_frequencies_hz=np.array([50e3]),
        field_band=band,
        array_xy_m=np.column_stack((np.cos(theta), np.sin(theta))),
        source_indices=np.array([0]),
        receiver_indices=np.arange(n),
        axisymmetric=True,
    )


def test_measurement_round_trip_preserves_complex_data(tmp_path):
    expected = _axisymmetric_measurements()
    path = tmp_path / "measurements.npz"
    save_measurements(path, expected)
    actual = load_measurements(path)
    assert actual.case_id == expected.case_id
    assert actual.axisymmetric
    np.testing.assert_array_equal(actual.field_exact, expected.field_exact)
    np.testing.assert_array_equal(actual.field_band, expected.field_band)


def test_axisymmetric_measurement_expands_receiver_source_order():
    measurement = _axisymmetric_measurements()
    full = measurement.expanded_exact()
    assert full.shape == (2, 6, 6)
    # Reciprocity averaging makes offset d equal offset -d before expansion.
    profile = 0.5 * (
        measurement.field_exact[0, :, 0]
        + measurement.field_exact[0, (-np.arange(6)) % 6, 0]
    )
    for receiver in range(6):
        for source in range(6):
            assert full[0, receiver, source] == profile[(receiver - source) % 6]


def test_non_axisymmetric_data_are_not_symmetrised():
    measurement = _axisymmetric_measurements()
    full = measurement.expanded_exact()
    non_axisymmetric = MeasurementSet(
        case_id="tiny_full",
        frequencies_hz=measurement.frequencies_hz,
        field_exact=full,
        band_frequencies_hz=measurement.band_frequencies_hz,
        field_band=measurement.expanded_band(),
        array_xy_m=measurement.array_xy_m,
        source_indices=np.arange(6),
        receiver_indices=np.arange(6),
        axisymmetric=False,
    )
    non_axisymmetric.field_exact[0, 0, 1] += 3j
    np.testing.assert_array_equal(non_axisymmetric.expanded_exact(), non_axisymmetric.field_exact)


def test_validation_rejects_wrong_source_dimension():
    measurement = _axisymmetric_measurements()
    invalid = MeasurementSet(**{**measurement.__dict__, "field_exact": measurement.field_exact[:, :, 0]})
    with pytest.raises(ValueError, match="field_exact shape"):
        invalid.validate()


def test_import_does_not_import_pogopy():
    assert "pogopy" not in sys.modules
