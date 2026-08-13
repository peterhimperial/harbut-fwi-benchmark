import numpy as np

from harbut_fwi_benchmark.harbut_data import (
    calibrate_fe_to_incident,
    complex_relative_rms,
    convergence_q,
    homogeneous_incident_field,
    near_pair_taper,
    pair_distances,
)


def test_pair_distances_are_receiver_by_source():
    sources = np.array([[0.0, 0.0], [2.0, 0.0]])
    receivers = np.array([[0.0, 1.0], [2.0, 2.0], [3.0, 0.0]])
    distance = pair_distances(sources, receivers)
    assert distance.shape == (3, 2)
    assert np.allclose(distance[0], [1.0, np.sqrt(5.0)])
    assert np.allclose(distance[2], [3.0, 1.0])


def test_near_pair_taper_has_hann_transition():
    sources = np.array([[0.0, 0.0]])
    receivers = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    taper = near_pair_taper(
        sources, receivers, inner_distance=1.0, outer_distance=3.0
    )[:, 0]
    assert np.allclose(taper, [0.0, 0.0, 0.5, 1.0])


def test_complex_calibration_recovers_known_scale():
    sources = np.array([[0.0, 0.0], [1.0, 0.0]])
    incident = homogeneous_incident_field(sources, sources, 10.0, 2.0)
    mask = np.isfinite(incident)
    imposed = 2.3 * np.exp(0.7j)
    homogeneous = incident / imposed
    total = 1.2 * homogeneous
    calibrated_homogeneous, calibrated_total, alpha = calibrate_fe_to_incident(
        homogeneous, total, incident, mask
    )
    assert np.allclose(alpha, imposed)
    assert np.allclose(calibrated_homogeneous[mask], incident[mask])
    assert np.allclose(calibrated_total[mask], 1.2 * incident[mask])
    assert complex_relative_rms(calibrated_homogeneous, incident, mask) < 1e-12

def test_convergence_q_uses_updated_damage_area():
    previous = np.array([[1.0, 0.90], [0.80, 1.0]])
    updated = np.array([[1.0, 0.89], [0.78, 0.94]])
    mask = np.ones((2, 2), dtype=bool)
    q = convergence_q(
        updated, previous, mask, 1.0, damage_threshold_fraction=0.05
    )
    # Updated damaged pixels are 0.89, 0.78 and 0.94; mean changes are
    # (0.01 + 0.02 + 0.06)/3 = 0.03 relative to nominal thickness 1.
    assert np.isclose(q, 0.03)


def test_convergence_q_is_zero_without_damage():
    previous = np.ones((2, 2))
    updated = np.full((2, 2), 0.97)
    assert convergence_q(updated, previous, np.ones((2, 2), dtype=bool), 1.0) == 0.0
