from dataclasses import replace

import numpy as np

from harbut_fwi_benchmark.case import DEFAULT_CASE, array_xy, source_indices_for_mode, thickness_map


def test_x_first_thickness_map():
    case = replace(DEFAULT_CASE, nx=11, ny=9, dx=1e-3, dy=1e-3, nz=11, srm_width=1e-3, array_radius=2e-3)
    t = thickness_map(case, variant="defect")
    assert t.shape == (11, 9)
    assert np.isclose(t[5, 4], case.thickness - case.defect_depth)


def test_array_is_exact_circle():
    xy = array_xy(DEFAULT_CASE)
    assert xy.shape == (DEFAULT_CASE.n_transducers, 2)
    np.testing.assert_allclose(np.hypot(xy[:, 0], xy[:, 1]), DEFAULT_CASE.array_radius, rtol=0, atol=1e-14)


def test_run_modes():
    assert source_indices_for_mode("axisymmetric").tolist() == [0]
    assert len(source_indices_for_mode("axisymmetry_check")) == 8
    assert len(source_indices_for_mode("full")) == DEFAULT_CASE.n_transducers
