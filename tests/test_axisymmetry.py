import numpy as np

from harbut_fwi_benchmark.axisymmetry import (
    axisymmetric_profile,
    axisymmetry_relative_error,
    expand_circulant_profile,
    reciprocity_relative_error,
)


def test_recover_and_expand_axisymmetric_profile():
    n = 16
    # Reciprocal profile, so the resulting circulant matrix is symmetric.
    rng = np.random.default_rng(2)
    p = rng.normal(size=n) + 1j * rng.normal(size=n)
    p = 0.5 * (p + p[(-np.arange(n)) % n])
    full = expand_circulant_profile(p)
    selected = np.array([0, 3, 8, 11])
    data = full[:, selected]
    recovered = axisymmetric_profile(data, selected)
    np.testing.assert_allclose(recovered, p, rtol=1e-14, atol=1e-14)
    assert axisymmetry_relative_error(data, selected) < 1e-14
    assert reciprocity_relative_error(full) < 1e-14
