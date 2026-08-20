import csv
from pathlib import Path

import numpy as np

from harbut_fwi_benchmark.paper_results import (
    load_depth_results,
    load_three_blob_results,
    load_width_results,
    profile_for_case,
)

ROOT = Path(__file__).resolve().parents[1] / "data" / "paper_results"
REPOSITORY = ROOT.parents[1]


def test_width_results_have_publication_profiles_and_canonical_metrics():
    data = load_width_results(ROOT / "width_sweep.npz")
    np.testing.assert_array_equal(data["widths_mm"], [30, 40, 50, 60, 70, 80, 100, 120])
    x, profile = profile_for_case(data, "harbut", 5)
    assert profile.shape == x.shape
    assert np.isclose(data["harbut_centre_thickness_m"][5], 6.811996381061497e-3)
    assert np.isclose(data["fwi_rmse_m"][5], 0.04086034806981546e-3)


def test_depth_results_preserve_canonical_d2_and_d6_metrics():
    data = load_depth_results(ROOT / "depth_sweep.npz")
    np.testing.assert_array_equal(data["depths_mm"], [2, 4, 6])
    assert np.isclose(data["harbut_recovered_depth_fraction"][0], 0.8093694447650597)
    assert np.isclose(data["fwi_rmse_m"][2], 0.05197986157592627e-3)


def test_three_blob_results_use_explicit_grids_and_exact_centres():
    data = load_three_blob_results(ROOT / "three_blob.npz")
    assert data["harbut_thickness_m"].shape == (241, 241)
    assert data["fwi_thickness_m"].shape == (551, 551)
    np.testing.assert_allclose(
        data["harbut_centre_thickness_m"] * 1e3,
        [6.9235837749787095, 8.129504388034764, 5.9230019386551715],
        rtol=0,
        atol=1e-12,
    )
    assert np.isclose(float(data["harbut_rmse_m"]) * 1e3, 0.079, atol=5e-4)
    assert np.isclose(float(data["fwi_rmse_m"]) * 1e3, 0.077, atol=5e-4)


def test_results_csv_is_a_projection_of_stable_width_metrics():
    data = load_width_results(ROOT / "width_sweep.npz")
    with (REPOSITORY / "RESULTS.csv").open(newline="") as stream:
        rows = {row["case"]: row for row in csv.DictReader(stream)}
    row = rows["W80"]
    index = 5
    assert float(row["h_centre_mm"]) == data["harbut_centre_thickness_m"][index] * 1e3
    assert float(row["f_time_s"]) == data["fwi_time_s"][index]
    assert row["f_iters"] == "21/17"
