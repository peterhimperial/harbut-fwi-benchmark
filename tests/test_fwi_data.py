import numpy as np

from harbut_fwi_benchmark.fwi_data import calibrate_homogeneous_paths


def test_pathwise_homogeneous_calibration_matches_model_and_preserves_ratio():
    fe_homogeneous = np.array(
        [[1.0 + 1.0j, 2.0 - 0.5j], [0.4 + 0.2j, 3.0 + 2.0j]],
        dtype=np.complex128,
    )
    relative_defect = np.array(
        [[1.1 + 0.05j, 0.8 - 0.1j], [1.25 + 0.2j, 0.9 + 0.03j]],
        dtype=np.complex128,
    )
    fe_data = fe_homogeneous * relative_defect
    q_true = np.array(
        [[2.0 - 0.5j, 0.2 + 1.5j], [-1.0 + 0.4j, 0.7 - 0.3j]],
        dtype=np.complex128,
    )
    acoustic_homogeneous = q_true * fe_homogeneous
    mask = np.ones(fe_homogeneous.shape, dtype=bool)

    calibrated_homogeneous, calibrated_data, q, valid = calibrate_homogeneous_paths(
        fe_homogeneous, fe_data, acoustic_homogeneous, mask
    )

    assert np.all(valid)
    assert np.allclose(q, q_true)
    assert np.allclose(calibrated_homogeneous, acoustic_homogeneous)
    assert np.allclose(calibrated_data / calibrated_homogeneous, relative_defect)


def test_pathwise_calibration_masks_tiny_or_excluded_paths():
    fe_homogeneous = np.array([[1.0 + 0.0j, 1e-15 + 0.0j]])
    fe_data = np.array([[2.0 + 0.0j, 3.0 + 0.0j]])
    acoustic_homogeneous = np.array([[4.0 + 0.0j, 5.0 + 0.0j]])
    mask = np.array([[True, True]])

    calibrated_homogeneous, calibrated_data, q, valid = calibrate_homogeneous_paths(
        fe_homogeneous,
        fe_data,
        acoustic_homogeneous,
        mask,
        relative_floor=1e-12,
    )

    assert np.array_equal(valid, [[True, False]])
    assert calibrated_homogeneous[0, 0] == 4.0
    assert calibrated_data[0, 0] == 8.0
    assert calibrated_homogeneous[0, 1] == 0.0
    assert calibrated_data[0, 1] == 0.0
    assert np.isnan(q[0, 1])
