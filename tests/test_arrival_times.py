import numpy as np

from harbut_fwi_benchmark.arrival_times import (
    hann_toneburst_phasor_spectrum,
    resynthesised_relative_arrival_times,
    dispersion_corrected_relative_arrival_times,
    dispersion_corrected_threshold_arrival_times,
)


def test_toneburst_spectrum_uses_conjugate_fft_convention():
    dt = 2.0e-7
    nt = 4096
    df = 1.0 / (nt * dt)
    bins = np.arange(20, 70)
    frequencies = bins * df

    selected = hann_toneburst_phasor_spectrum(
        frequencies,
        sample_dt=dt,
        n_time_samples=nt,
        centre_frequency=50e3,
        n_cycles=5,
    )

    t = np.arange(nt) * dt
    active = t <= 5 / 50e3
    w = np.zeros_like(t)
    w[active] = 0.5 * (1 - np.cos(2*np.pi*50e3*t[active]/5))
    signal = np.sin(2*np.pi*50e3*t) * w
    expected = np.conj(np.fft.fft(signal))[bins]
    np.testing.assert_allclose(selected, expected, rtol=0.0, atol=1e-12)


def test_resynthesis_recovers_known_extra_delay():
    dt = 1.0e-7
    nt = 8192
    df = 1.0 / (nt * dt)
    frequencies = np.arange(
        int(np.ceil(30e3 / df)),
        int(np.floor(70e3 / df)) + 1,
    ) * df

    base_delay = 180e-6
    extra_delay = 12e-6
    omega = 2*np.pi*frequencies

    incident = np.exp(1j * omega[:, None, None] * base_delay)
    reference = np.ones_like(incident)
    total = reference * np.exp(1j * omega[:, None, None] * extra_delay)

    threshold_delay, cog_delay = resynthesised_relative_arrival_times(
        total,
        reference,
        incident,
        frequencies,
        sample_dt=dt,
        n_time_samples=nt,
        centre_frequency=50e3,
        n_cycles=5,
        threshold=0.25,
        batch_paths=1,
    )

    np.testing.assert_allclose(threshold_delay[0, 0], extra_delay, atol=2*dt)
    np.testing.assert_allclose(cog_delay[0, 0], extra_delay, atol=3*dt)


def test_resynthesis_accepts_pogo_float32_dt_frequency_grid():
    # Pogo history metadata can contain dt at float32 precision even though the
    # nominal benchmark value is exactly 3e-8 s.  The native FFT frequencies
    # therefore differ very slightly from a grid reconstructed from the
    # nominal dt; this must not change or reject the arrival extraction.
    nominal_dt = 3.0e-8
    actual_dt = float(np.float32(nominal_dt))
    nt = 59761
    frequencies = np.fft.rfftfreq(nt, d=actual_dt)
    frequencies = frequencies[(frequencies >= 30e3) & (frequencies <= 70e3)]

    base_delay = 180e-6
    extra_delay = 8e-6
    omega = 2*np.pi*frequencies
    incident = np.exp(1j * omega[:, None, None] * base_delay)
    reference = np.ones_like(incident)
    total = np.exp(1j * omega[:, None, None] * extra_delay)

    threshold_delay, cog_delay = resynthesised_relative_arrival_times(
        total,
        reference,
        incident,
        frequencies,
        sample_dt=nominal_dt,
        n_time_samples=nt,
        centre_frequency=50e3,
        n_cycles=5,
        threshold=0.25,
        batch_paths=1,
    )

    np.testing.assert_allclose(threshold_delay[0, 0], extra_delay, atol=2*actual_dt)
    np.testing.assert_allclose(cog_delay[0, 0], extra_delay, atol=6*actual_dt)



def test_fast_dispersion_threshold_matches_full_ifft_reference():
    dt = 1.0e-7
    nt = 8192
    df = 1.0 / (nt * dt)

    bins = np.arange(
        int(np.ceil(30e3 / df)),
        int(np.floor(70e3 / df)) + 1,
    )
    frequencies = bins * df
    omega = 2.0 * np.pi * frequencies

    # Smooth finite-band packet with four different relative delays.
    amplitude = np.exp(-0.5 * ((frequencies - 50e3) / 8e3) ** 2)

    base_delay = 180e-6
    extra_delay = np.asarray([
        [4e-6, 12e-6],
        [18e-6, 25e-6],
    ])

    reference = (
        amplitude[:, None, None]
        * np.exp(1j * omega[:, None, None] * base_delay)
        * np.ones((1, 2, 2))
    )
    total = (
        amplitude[:, None, None]
        * np.exp(
            1j
            * omega[:, None, None]
            * (base_delay + extra_delay[None, :, :])
        )
    )

    distances = np.zeros((2, 2), dtype=float)
    phase_velocity = np.full(frequencies.shape, 2000.0)

    reference_delay, _ = dispersion_corrected_relative_arrival_times(
        total,
        reference,
        frequencies,
        distances,
        phase_velocity,
        reference_phase_velocity=2000.0,
        sample_dt=dt,
        n_time_samples=nt,
        threshold=0.25,
        batch_paths=4,
    )

    fast_delay = dispersion_corrected_threshold_arrival_times(
        total,
        reference,
        frequencies,
        distances,
        phase_velocity,
        reference_phase_velocity=2000.0,
        sample_dt=dt,
        n_time_samples=nt,
        threshold=0.25,
        batch_paths=4,
    )

    np.testing.assert_allclose(
        fast_delay,
        reference_delay,
        rtol=0.0,
        atol=1e-12,
    )
