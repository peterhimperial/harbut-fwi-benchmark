import numpy as np

from harbut_fwi_benchmark.diagnostics import (
    axisymmetric_half_profile,
    relative_magnitude_db,
    relative_phase,
)


def test_relative_phase_and_magnitude_use_total_over_reference():
    reference = np.ones((2, 2), dtype=complex)
    total = 2.0 * np.exp(1j * 0.3) * reference

    phase = relative_phase(total, reference, mask_diagonal=False)
    magnitude_db = relative_magnitude_db(total, reference, mask_diagonal=False)

    assert np.allclose(phase, 0.3)
    assert np.allclose(magnitude_db, 20.0 * np.log10(2.0))


def test_relative_diagnostics_mask_diagonal():
    reference = np.ones((3, 3), dtype=complex)
    total = np.ones((3, 3), dtype=complex)

    phase = relative_phase(total, reference)
    magnitude_db = relative_magnitude_db(total, reference)

    assert np.all(np.isnan(np.diag(phase)))
    assert np.all(np.isnan(np.diag(magnitude_db)))
    assert np.allclose(phase[~np.eye(3, dtype=bool)], 0.0)
    assert np.allclose(magnitude_db[~np.eye(3, dtype=bool)], 0.0)


def test_axisymmetric_half_profile_uses_source_zero_to_180_degrees():
    matrix = np.arange(64, dtype=float).reshape(8, 8)
    angle, values = axisymmetric_half_profile(matrix)

    assert np.allclose(angle, [0.0, 45.0, 90.0, 135.0, 180.0])
    assert np.array_equal(values, matrix[:5, 0])
