import numpy as np

from harbut_fwi_benchmark.spectra import best_complex_scale, exact_frequency_components, phase_delay_from_reference


def test_exact_frequency_component_at_non_fft_api_frequency():
    f = 37.0
    dt = 1e-4
    # Exactly 37 cycles in one second; endpoint excluded.
    t = np.arange(0.0, 1.0, dt)
    phi = 0.43
    x = np.cos(2 * np.pi * f * t + phi)
    c = exact_frequency_components(x[None, :], t, [f])[0, 0]
    expected = 0.5 * np.exp(1j * phi)
    np.testing.assert_allclose(c, expected, rtol=2e-12, atol=2e-12)


def test_best_complex_scale():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7))
    a = 1.7 * np.exp(0.6j)
    assert abs(best_complex_scale(x, a * x) - a) < 1e-13


def test_phase_delay_matches_wrapped_ratio_definition():
    f = 50e3
    delay_true = 1.3e-6
    reference = np.ones((4, 4), dtype=complex)
    total = reference * np.exp(1j * 2*np.pi*f*delay_true)
    delay = phase_delay_from_reference(total, reference, f, mask_diagonal=True)
    offdiag = ~np.eye(4, dtype=bool)
    np.testing.assert_allclose(delay[offdiag], delay_true, rtol=0, atol=1e-15)
    assert np.all(np.isnan(np.diag(delay)))
