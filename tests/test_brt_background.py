import numpy as np
import pytest

from harbut_fwi_benchmark.brt_background import (
    condition_brt_background,
    radial_cosine_taper,
)


def test_radial_cosine_taper_has_expected_limits():
    gx = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    gy = np.array([0.0])
    taper = radial_cosine_taper(gx, gy, start_radius=1.0, end_radius=2.0)[:, 0]
    np.testing.assert_allclose(taper[[1, 2, 3]], 1.0)
    np.testing.assert_allclose(taper[[0, 4]], 0.0)


def test_condition_brt_background_clips_wall_loss_and_tapers_to_nominal():
    gx = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    gy = np.array([0.0])
    thickness_curve = np.array([5.0, 10.0, 10.5])
    group_curve = np.array([2500.0, 3000.0, 3050.0])
    raw = np.array([[2400.0], [2800.0], [3100.0], [2800.0], [2400.0]])

    group, thickness, taper, clipped = condition_brt_background(
        raw,
        gx,
        gy,
        thickness_curve=thickness_curve,
        group_velocity_curve=group_curve,
        nominal_thickness=10.0,
        array_radius=2.0,
        taper_start_fraction=0.5,
        taper_end_fraction=1.0,
    )

    # The central super-nominal velocity is clipped to the lookup and then to
    # nominal thickness because this benchmark represents wall loss only.
    assert thickness[2, 0] == pytest.approx(10.0)
    assert group[2, 0] == pytest.approx(3000.0)
    assert clipped[2, 0]

    # Interior wall loss remains, while the field is exactly nominal at the
    # outer taper radius irrespective of the raw reconstruction there.
    assert thickness[1, 0] < 10.0
    assert thickness[0, 0] == pytest.approx(10.0)
    assert taper[0, 0] == pytest.approx(0.0)
    assert group[0, 0] == pytest.approx(3000.0)


def test_condition_brt_background_rejects_nonfinite_values_in_active_region():
    gx = np.array([-1.0, 0.0, 1.0])
    gy = np.array([0.0])
    raw = np.array([[2800.0], [np.nan], [2800.0]])
    with pytest.raises(ValueError, match="non-finite values inside"):
        condition_brt_background(
            raw,
            gx,
            gy,
            thickness_curve=np.array([5.0, 10.0]),
            group_velocity_curve=np.array([2500.0, 3000.0]),
            nominal_thickness=10.0,
            array_radius=2.0,
            taper_start_fraction=0.5,
            taper_end_fraction=1.0,
        )
