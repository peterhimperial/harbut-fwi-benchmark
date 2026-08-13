import numpy as np

from harbut_fwi_benchmark.spectra import (
    best_complex_scale,
    exact_frequency_components,
    fft_frequency_band_components,
    group_delay_from_reference,
    phase_delay_from_reference,
)


def test_exact_frequency_component_at_non_fft_api_frequency():
    f = 37.0
    dt = 1e-4
    # Exactly 37 cycles in one second; endpoint excluded.
    t = np.arange(0.0, 1.0, dt)
    phi = 0.43
    # Re{exp(i*phi) exp(-i*omega*t)} = cos(omega*t - phi).  The default
    # extraction must therefore return the +phi phasor.
    x = np.cos(2 * np.pi * f * t - phi)
    c = exact_frequency_components(x[None, :], t, [f])[0, 0]
    expected = 0.5 * np.exp(1j * phi)
    np.testing.assert_allclose(c, expected, rtol=2e-12, atol=2e-12)


def test_default_native_bin_is_conjugate_fft():
    dt = 1e-4
    n = 2048
    t = np.arange(n) * dt
    k = 137
    frequency = np.fft.rfftfreq(n, d=dt)[k]
    rng = np.random.default_rng(12)
    trace = rng.normal(size=n)

    component = exact_frequency_components(trace[None, :], t, [frequency])[0, 0]
    expected = dt * np.conj(np.fft.rfft(trace)[k])
    np.testing.assert_allclose(component, expected, rtol=2e-12, atol=2e-12)


def test_fft_band_matches_exact_dft_on_native_bins():
    dt = 2e-4
    t0 = 0.013
    t = t0 + np.arange(4096) * dt
    rng = np.random.default_rng(7)
    traces = rng.normal(size=(3, t.size))
    f, band = fft_frequency_band_components(traces, t, (40.0, 60.0))
    exact = exact_frequency_components(traces, t, f)
    np.testing.assert_allclose(band, exact, rtol=5e-12, atol=5e-12)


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


def test_group_delay_recovers_known_positive_time_shift():
    frequencies = np.linspace(40e3, 60e3, 41)
    delay_true = 1.7e-6
    amplitude = np.exp(-((frequencies - 50e3) / 9e3) ** 2)
    reference = amplitude[:, None, None] * np.ones((1, 4, 4), dtype=complex)
    # With the exp(i*k*x - i*omega*t) phasor convention, a positive additional
    # travel time has positive spectral phase slope.
    total = reference * np.exp(2j * np.pi * frequencies[:, None, None] * delay_true)
    delay, fit_rms = group_delay_from_reference(total, reference, frequencies)
    offdiag = ~np.eye(4, dtype=bool)
    np.testing.assert_allclose(delay[offdiag], delay_true, rtol=0, atol=2e-15)
    np.testing.assert_allclose(fit_rms[offdiag], 0.0, rtol=0, atol=2e-14)
    assert np.all(np.isnan(np.diag(delay)))
