from __future__ import annotations

import numpy as np
from scipy.fft import ifft


def hann_toneburst_phasor_spectrum(
    frequencies: np.ndarray,
    *,
    sample_dt: float,
    n_time_samples: int,
    centre_frequency: float,
    n_cycles: int = 5,
) -> np.ndarray:
    """Return selected native-bin phasors for a Hann-windowed sine toneburst.

    The benchmark convention is ``exp(i*k*x - i*omega*t)``.  Consequently the
    positive-frequency phasor spectrum of a real time history is
    ``conj(fft(signal))`` (apart from an irrelevant constant ``dt`` factor).
    ``frequencies`` must therefore be native DFT bins for the supplied ``dt``
    and record length.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    sample_dt = float(sample_dt)
    centre_frequency = float(centre_frequency)
    n_time_samples = int(n_time_samples)
    n_cycles = int(n_cycles)
    if frequencies.ndim != 1 or frequencies.size == 0:
        raise ValueError("frequencies must be a non-empty one-dimensional array")
    if not np.isfinite(sample_dt) or sample_dt <= 0.0:
        raise ValueError("sample_dt must be positive and finite")
    if n_time_samples < 2:
        raise ValueError("n_time_samples must be at least 2")
    if not np.isfinite(centre_frequency) or centre_frequency <= 0.0:
        raise ValueError("centre_frequency must be positive and finite")
    if n_cycles < 1:
        raise ValueError("n_cycles must be positive")

    df = 1.0 / (n_time_samples * sample_dt)
    bins = np.rint(frequencies / df).astype(np.int64)
    if np.any(bins < 0) or np.any(bins >= n_time_samples):
        raise ValueError("frequencies fall outside the DFT grid")
    if not np.allclose(frequencies, bins * df, rtol=0.0, atol=1e-8 * df):
        raise ValueError("frequencies must coincide with native DFT bins")

    # Starting at t=0 rather than t=dt changes only a common sub-sample phase
    # relative to the old MATLAB script; the defect-minus-reference arrival
    # time is unchanged.  Using t=0 is the natural NumPy DFT convention.
    time = np.arange(n_time_samples, dtype=float) * sample_dt
    duration = n_cycles / centre_frequency
    active = time <= duration
    window = np.zeros_like(time)
    window[active] = 0.5 * (
        1.0 - np.cos(2.0 * np.pi * centre_frequency * time[active] / n_cycles)
    )
    signal = np.sin(2.0 * np.pi * centre_frequency * time) * window

    # exp(i*k*x - i*omega*t) convention -> conj(FFT).
    full_phasor = np.conj(np.fft.fft(signal))
    return full_phasor[bins]


def _arrival_from_envelope(
    envelope: np.ndarray,
    sample_dt: float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return threshold-crossing and centre-of-gravity arrival times.

    ``envelope`` has shape ``(time, path)``.  Threshold crossing follows the
    historical ``procHistTt.m`` implementation: normalise each trace by its
    own maximum, find the first crossing, and linearly interpolate between the
    adjacent samples.
    """
    envelope = np.asarray(envelope, dtype=float)
    if envelope.ndim != 2:
        raise ValueError("envelope must have shape (time, path)")

    nt, n_paths = envelope.shape
    peak = np.max(envelope, axis=0)
    good = np.isfinite(peak) & (peak > 0.0)

    normalised = np.zeros_like(envelope)
    np.divide(envelope, peak[None, :], out=normalised, where=good[None, :])
    above = normalised > threshold
    has_crossing = good & np.any(above, axis=0)
    first = np.argmax(above, axis=0)
    has_crossing &= first >= 1

    threshold_time = np.full(n_paths, np.nan, dtype=float)
    cols = np.flatnonzero(has_crossing)
    if cols.size:
        idx1 = first[cols]
        idx0 = idx1 - 1
        y0 = normalised[idx0, cols]
        y1 = normalised[idx1, cols]
        denom = y1 - y0
        frac = np.zeros_like(y0)
        np.divide(threshold - y0, denom, out=frac, where=np.abs(denom) > 0.0)
        threshold_time[cols] = (idx0 + frac) * sample_dt

    time = np.arange(nt, dtype=float) * sample_dt
    weight_sum = np.sum(envelope, axis=0)
    cog_time = np.full(n_paths, np.nan, dtype=float)
    cog_good = np.isfinite(weight_sum) & (weight_sum > 0.0)
    np.divide(
        np.sum(envelope * time[:, None], axis=0),
        weight_sum,
        out=cog_time,
        where=cog_good,
    )
    return threshold_time, cog_time




_FAST_ARRIVAL_COARSE_N = 512
_FAST_ARRIVAL_N_BISECT = 10
_FAST_ARRIVAL_PEAK_NEWTON_ITERATIONS = 4
_FAST_ARRIVAL_PEAK_SAMPLE_OFFSETS = np.arange(-4, 5, dtype=np.int64)


def _baseband_envelope_at(
    coefficients: np.ndarray,
    omega_relative: np.ndarray,
    time: np.ndarray,
) -> np.ndarray:
    """Evaluate a consecutive-bin Fourier-series envelope with Horner's rule."""
    omega_step = float(omega_relative[1] - omega_relative[0])
    z = np.exp(-1j * omega_step * time)

    value = coefficients[-1].copy()
    for coefficient in coefficients[-2::-1]:
        value *= z
        value += coefficient

    return np.abs(value)


def _refine_baseband_peak(
    coefficients: np.ndarray,
    omega_relative: np.ndarray,
    initial_time: np.ndarray,
    period: float,
    coarse_dt: float,
) -> np.ndarray:
    """Refine the continuous baseband envelope maximum with Newton iteration."""
    time = np.asarray(initial_time, dtype=float).copy()
    omega_step = float(omega_relative[1] - omega_relative[0])
    omega_step_sq = omega_step * omega_step

    for _ in range(_FAST_ARRIVAL_PEAK_NEWTON_ITERATIONS):
        z = np.exp(-1j * omega_step * time)

        # Extended Horner evaluation of P(z), dP/dz and d2P/dz2.
        p = coefficients[-1].copy()
        dp = np.zeros_like(p)
        d2p = np.zeros_like(p)

        for coefficient in coefficients[-2::-1]:
            d2p = d2p * z + 2.0 * dp
            dp = dp * z + p
            p = p * z + coefficient

        dz_dt = -1j * omega_step * z
        d2z_dt2 = -omega_step_sq * z

        ds = dp * dz_dt
        d2s = d2p * dz_dt * dz_dt + dp * d2z_dt2

        dg = 2.0 * np.real(ds * np.conj(p))
        d2g = 2.0 * np.real(
            d2s * np.conj(p) + ds * np.conj(ds)
        )

        step = np.zeros_like(time)
        usable = (
            np.isfinite(dg)
            & np.isfinite(d2g)
            & (np.abs(d2g) > 0.0)
            & (d2g < 0.0)
        )
        np.divide(dg, d2g, out=step, where=usable)

        # Remain in the local coarse-grid maximum basin.
        step = np.clip(step, -0.5 * coarse_dt, 0.5 * coarse_dt)
        time = np.mod(time - step, period)

    return time


def _baseband_threshold_times(
    coefficients: np.ndarray,
    *,
    df: float,
    sample_dt: float,
    n_time_samples: int,
    threshold: float,
) -> np.ndarray:
    """Reproduce the full-IFFT first-threshold picker using the baseband series.

    The common lowest-frequency carrier has unit magnitude and therefore does
    not affect the envelope.  A short baseband IFFT locates the packet; the
    packet maximum and final threshold interpolation are then evaluated on the
    original temporal grid.
    """
    n_freq, n_paths = coefficients.shape

    period = 1.0 / df
    coarse_dt = period / _FAST_ARRIVAL_COARSE_N
    omega_relative = (
        2.0 * np.pi * df * np.arange(n_freq, dtype=float)
    )

    # Removing the carrier leaves only the consecutive-bin baseband series.
    # Multiply by N to undo the inverse-FFT amplitude normalisation so that
    # amplitudes match the direct Fourier-series evaluations below.
    coarse = ifft(
        np.conj(coefficients),
        n=_FAST_ARRIVAL_COARSE_N,
        axis=0,
        workers=-1,
    )
    coarse_envelope = np.abs(coarse) * _FAST_ARRIVAL_COARSE_N

    # Locate and refine the packet maximum.
    coarse_peak_index = np.argmax(coarse_envelope, axis=0)
    peak_time = coarse_peak_index.astype(float) * coarse_dt
    peak_time = _refine_baseband_peak(
        coefficients,
        omega_relative,
        peak_time,
        period,
        coarse_dt,
    )

    # Recover the actual maximum on the original temporal sample grid.
    centre_index = np.rint(peak_time / sample_dt).astype(np.int64)
    candidate_index = (
        centre_index[None, :]
        + _FAST_ARRIVAL_PEAK_SAMPLE_OFFSETS[:, None]
    ) % n_time_samples
    candidate_time = candidate_index.astype(float) * sample_dt

    candidate_envelope = np.empty(candidate_index.shape, dtype=float)
    for j in range(candidate_index.shape[0]):
        candidate_envelope[j] = _baseband_envelope_at(
            coefficients,
            omega_relative,
            candidate_time[j],
        )

    cols = np.arange(n_paths)
    best = np.argmax(candidate_envelope, axis=0)
    peak = candidate_envelope[best, cols]
    target = threshold * peak

    # Locate the first threshold crossing on the coarse baseband grid.
    above = coarse_envelope > target[None, :]
    has_crossing = np.any(above, axis=0)
    first = np.argmax(above, axis=0)
    has_crossing &= first >= 1

    result = np.full(n_paths, np.nan, dtype=float)
    active = np.flatnonzero(has_crossing)
    if active.size == 0:
        return result

    active_coefficients = coefficients[:, active]
    target_active = target[active]
    first_active = first[active]

    lo = (first_active - 1).astype(float) * coarse_dt
    hi = first_active.astype(float) * coarse_dt

    # Refine sufficiently to identify the two original temporal samples
    # straddling the crossing.
    for _ in range(_FAST_ARRIVAL_N_BISECT):
        mid = 0.5 * (lo + hi)
        value = _baseband_envelope_at(
            active_coefficients,
            omega_relative,
            mid,
        )
        is_above = value > target_active
        hi = np.where(is_above, mid, hi)
        lo = np.where(is_above, lo, mid)

    crossing = 0.5 * (lo + hi)
    index1 = np.ceil(crossing / sample_dt).astype(np.int64)
    index1 = np.clip(index1, 1, n_time_samples - 1)

    # Correct any one-sample ambiguity caused by floating-point roundoff.
    for _ in range(4):
        index0 = index1 - 1

        y0 = _baseband_envelope_at(
            active_coefficients,
            omega_relative,
            index0.astype(float) * sample_dt,
        )
        y1 = _baseband_envelope_at(
            active_coefficients,
            omega_relative,
            index1.astype(float) * sample_dt,
        )

        too_late = y0 > target_active
        too_early = y1 <= target_active

        if not np.any(too_late | too_early):
            break

        index1 = np.where(too_late, index1 - 1, index1)
        index1 = np.where(too_early, index1 + 1, index1)
        index1 = np.clip(index1, 1, n_time_samples - 1)

    index0 = index1 - 1

    y0 = _baseband_envelope_at(
        active_coefficients,
        omega_relative,
        index0.astype(float) * sample_dt,
    )
    y1 = _baseband_envelope_at(
        active_coefficients,
        omega_relative,
        index1.astype(float) * sample_dt,
    )

    denom = y1 - y0
    frac = np.zeros_like(y0)
    np.divide(
        target_active - y0,
        denom,
        out=frac,
        where=np.abs(denom) > 0.0,
    )

    result[active] = (index0 + frac) * sample_dt
    return result


def dispersion_corrected_threshold_arrival_times(
    total_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    frequencies: np.ndarray,
    distances: np.ndarray,
    phase_velocity: np.ndarray,
    *,
    reference_phase_velocity: float,
    sample_dt: float,
    n_time_samples: int,
    threshold: float = 0.05,
    batch_paths: int = 8192,
) -> np.ndarray:
    """Fast dispersion-corrected relative first-threshold arrivals.

    This is mathematically equivalent to the threshold component of
    ``dispersion_corrected_relative_arrival_times`` for consecutive native DFT
    bins.  It avoids constructing a full ``n_time_samples`` spectrum for every
    source-receiver path by removing the unit-magnitude carrier and evaluating
    the much lower-bandwidth baseband envelope.

    The existing full-IFFT routine is retained as the reference implementation
    and for the centre-of-gravity diagnostic.
    """
    total = np.asarray(total_spectrum, dtype=np.complex128)
    reference = np.asarray(reference_spectrum, dtype=np.complex128)
    frequencies = np.asarray(frequencies, dtype=float)
    distances = np.asarray(distances, dtype=float)
    phase_velocity = np.asarray(phase_velocity, dtype=float)

    if total.shape != reference.shape:
        raise ValueError("total and reference spectra must have matching shapes")
    if total.ndim != 3:
        raise ValueError("spectra must have shape (frequency, receiver, source)")
    if frequencies.shape != (total.shape[0],):
        raise ValueError("frequencies must match the first spectrum dimension")
    if phase_velocity.shape != frequencies.shape:
        raise ValueError("phase_velocity must have one value per frequency")
    if distances.shape != total.shape[1:]:
        raise ValueError("distances must have shape (receiver, source)")
    if np.any(~np.isfinite(phase_velocity)) or np.any(phase_velocity <= 0.0):
        raise ValueError("phase_velocity must be positive and finite")
    if (
        not np.isfinite(reference_phase_velocity)
        or reference_phase_velocity <= 0.0
    ):
        raise ValueError("reference_phase_velocity must be positive and finite")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must lie strictly between zero and one")
    if batch_paths < 1:
        raise ValueError("batch_paths must be positive")

    sample_dt = float(sample_dt)
    n_time_samples = int(n_time_samples)

    if frequencies.size < 2:
        raise ValueError("at least two native DFT frequencies are required")

    steps = np.diff(frequencies)
    df = float(np.median(steps))
    if not np.isfinite(df) or df <= 0.0:
        raise ValueError("frequencies must be strictly increasing")
    if not np.allclose(steps, df, rtol=1e-10, atol=1e-8 * df):
        raise ValueError("frequencies must be consecutive native DFT bins")

    bins = np.rint(frequencies / df).astype(np.int64)
    if np.any(bins < 0) or np.any(bins >= n_time_samples):
        raise ValueError("frequencies fall outside the DFT grid")
    if np.any(np.diff(bins) != 1):
        raise ValueError("frequencies must be consecutive native DFT bins")
    if not np.allclose(
        frequencies,
        bins * df,
        rtol=1e-10,
        atol=1e-8 * df,
    ):
        raise ValueError("frequencies must coincide with native DFT bins")

    effective_dt = 1.0 / (n_time_samples * df)
    if not np.isclose(effective_dt, sample_dt, rtol=1e-5, atol=0.0):
        raise ValueError(
            "frequency spacing is inconsistent with sample_dt and n_time_samples"
        )
    sample_dt = effective_dt

    n_freq, n_rec, n_src = total.shape
    n_paths = n_rec * n_src

    total_flat = total.reshape(n_freq, n_paths)
    reference_flat = reference.reshape(n_freq, n_paths)
    distance_flat = distances.reshape(n_paths)

    omega = 2.0 * np.pi * frequencies
    k = omega / phase_velocity
    k0 = omega / float(reference_phase_velocity)

    threshold_total = np.full(n_paths, np.nan, dtype=float)
    threshold_reference = np.full(n_paths, np.nan, dtype=float)

    path_valid = (
        np.all(np.isfinite(total_flat), axis=0)
        & np.all(np.isfinite(reference_flat), axis=0)
        & np.isfinite(distance_flat)
    )
    valid_paths = np.flatnonzero(path_valid)

    for start in range(0, valid_paths.size, batch_paths):
        path_idx = valid_paths[start:start + batch_paths]

        correction = np.exp(
            1j
            * (k0 - k)[:, None]
            * distance_flat[path_idx][None, :]
        )

        threshold_total[path_idx] = _baseband_threshold_times(
            total_flat[:, path_idx] * correction,
            df=df,
            sample_dt=sample_dt,
            n_time_samples=n_time_samples,
            threshold=threshold,
        )

        threshold_reference[path_idx] = _baseband_threshold_times(
            reference_flat[:, path_idx] * correction,
            df=df,
            sample_dt=sample_dt,
            n_time_samples=n_time_samples,
            threshold=threshold,
        )

    return (
        threshold_total - threshold_reference
    ).reshape(n_rec, n_src)


def dispersion_corrected_relative_arrival_times(
    total_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    frequencies: np.ndarray,
    distances: np.ndarray,
    phase_velocity: np.ndarray,
    *,
    reference_phase_velocity: float,
    sample_dt: float,
    n_time_samples: int,
    threshold: float = 0.05,
    batch_paths: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract relative arrivals after homogeneous A0 dispersion correction.

    This follows the density-paper-era ``processHist.m`` processing.  With the
    ``exp(i*k*x-i*omega*t)`` convention, each measured spectrum is multiplied by

        exp(i * (k0(f) - k(f)) * distance)

    where ``k(f)`` is the homogeneous dispersive A0 wavenumber and ``k0(f)``
    uses the phase velocity at the reference frequency.  This removes the
    homogeneous dispersion before transforming the defect and homogeneous
    packets separately back to time.  No defect/reference spectral division is
    performed.

    The supplied frequency band is itself the temporal band-pass filter.
    Threshold and centre-of-gravity delays are returned as defect minus
    homogeneous arrival time.
    """
    total = np.asarray(total_spectrum, dtype=np.complex128)
    reference = np.asarray(reference_spectrum, dtype=np.complex128)
    frequencies = np.asarray(frequencies, dtype=float)
    distances = np.asarray(distances, dtype=float)
    phase_velocity = np.asarray(phase_velocity, dtype=float)

    if total.shape != reference.shape:
        raise ValueError("total and reference spectra must have matching shapes")
    if total.ndim != 3:
        raise ValueError("spectra must have shape (frequency, receiver, source)")
    if frequencies.shape != (total.shape[0],):
        raise ValueError("frequencies must match the first spectrum dimension")
    if phase_velocity.shape != frequencies.shape:
        raise ValueError("phase_velocity must have one value per frequency")
    if distances.shape != total.shape[1:]:
        raise ValueError("distances must have shape (receiver, source)")
    if np.any(~np.isfinite(phase_velocity)) or np.any(phase_velocity <= 0.0):
        raise ValueError("phase_velocity must be positive and finite")
    if not np.isfinite(reference_phase_velocity) or reference_phase_velocity <= 0.0:
        raise ValueError("reference_phase_velocity must be positive and finite")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must lie strictly between zero and one")
    if batch_paths < 1:
        raise ValueError("batch_paths must be positive")

    sample_dt = float(sample_dt)
    n_time_samples = int(n_time_samples)
    if frequencies.size < 2:
        raise ValueError("at least two native DFT frequencies are required")
    steps = np.diff(frequencies)
    df = float(np.median(steps))
    if not np.isfinite(df) or df <= 0.0:
        raise ValueError("frequencies must be strictly increasing")
    if not np.allclose(steps, df, rtol=1e-10, atol=1e-8 * df):
        raise ValueError("frequencies must be consecutive native DFT bins")
    bins = np.rint(frequencies / df).astype(np.int64)
    if np.any(bins < 0) or np.any(bins >= n_time_samples):
        raise ValueError("frequencies fall outside the DFT grid")
    if not np.allclose(frequencies, bins * df, rtol=1e-10, atol=1e-8 * df):
        raise ValueError("frequencies must coincide with native DFT bins")
    effective_dt = 1.0 / (n_time_samples * df)
    if not np.isclose(effective_dt, sample_dt, rtol=1e-5, atol=0.0):
        raise ValueError("frequency spacing is inconsistent with sample_dt and n_time_samples")
    sample_dt = effective_dt

    n_freq, n_rec, n_src = total.shape
    n_paths = n_rec * n_src
    total_flat = total.reshape(n_freq, n_paths)
    reference_flat = reference.reshape(n_freq, n_paths)
    distance_flat = distances.reshape(n_paths)

    omega = 2.0 * np.pi * frequencies
    k = omega / phase_velocity
    k0 = omega / float(reference_phase_velocity)

    threshold_total = np.full(n_paths, np.nan, dtype=float)
    threshold_reference = np.full(n_paths, np.nan, dtype=float)
    cog_total = np.full(n_paths, np.nan, dtype=float)
    cog_reference = np.full(n_paths, np.nan, dtype=float)

    path_valid = (
        np.all(np.isfinite(total_flat), axis=0)
        & np.all(np.isfinite(reference_flat), axis=0)
        & np.isfinite(distance_flat)
    )
    valid_paths = np.flatnonzero(path_valid)
    for start in range(0, valid_paths.size, batch_paths):
        path_idx = valid_paths[start:start + batch_paths]
        correction = np.exp(
            1j * (k0 - k)[:, None] * distance_flat[path_idx][None, :]
        )

        full = np.zeros((n_time_samples, path_idx.size), dtype=np.complex128)
        full[bins, :] = total_flat[:, path_idx] * correction
        envelope = np.abs(np.fft.ifft(np.conj(full), axis=0))
        t_thresh, t_cog = _arrival_from_envelope(envelope, sample_dt, threshold)
        threshold_total[path_idx] = t_thresh
        cog_total[path_idx] = t_cog

        full.fill(0.0)
        full[bins, :] = reference_flat[:, path_idx] * correction
        envelope = np.abs(np.fft.ifft(np.conj(full), axis=0))
        t_thresh, t_cog = _arrival_from_envelope(envelope, sample_dt, threshold)
        threshold_reference[path_idx] = t_thresh
        cog_reference[path_idx] = t_cog

    threshold_delay = (threshold_total - threshold_reference).reshape(n_rec, n_src)
    cog_delay = (cog_total - cog_reference).reshape(n_rec, n_src)
    return threshold_delay, cog_delay

def resynthesised_relative_arrival_times(
    total_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    incident_spectrum: np.ndarray,
    frequencies: np.ndarray,
    *,
    sample_dt: float,
    n_time_samples: int,
    centre_frequency: float,
    n_cycles: int = 5,
    threshold: float = 0.25,
    batch_paths: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract relative arrivals using the historical HARBUT resynthesis.

    This reproduces the A0 branch of ``procHistTt.m`` conceptually:

    ``toneburst * (defect / homogeneous FE) * theoretical incident``

    is transformed back to time and compared with

    ``toneburst * theoretical incident``.

    Both a 25%-threshold delay and an envelope centre-of-gravity delay are
    returned.  Spectra use the benchmark convention ``exp(i*k*x-i*omega*t)``.

    Parameters
    ----------
    total_spectrum, reference_spectrum, incident_spectrum:
        Arrays of shape ``(frequency, receiver, source)``.
    frequencies:
        Positive native DFT-bin frequencies matching the first dimension.
    sample_dt, n_time_samples:
        Time-history sampling used to generate the native FFT bins.
    centre_frequency, n_cycles:
        Synthetic Hann toneburst parameters.
    threshold:
        Fraction of each individual envelope maximum used for first crossing.
    batch_paths:
        Number of source-receiver paths transformed at once.  This bounds the
        temporary ``n_time_samples x batch_paths`` complex array size.
    """
    total = np.asarray(total_spectrum, dtype=np.complex128)
    reference = np.asarray(reference_spectrum, dtype=np.complex128)
    incident = np.asarray(incident_spectrum, dtype=np.complex128)
    frequencies = np.asarray(frequencies, dtype=float)

    if total.shape != reference.shape or total.shape != incident.shape:
        raise ValueError("total, reference and incident spectra must have matching shapes")
    if total.ndim != 3:
        raise ValueError("spectra must have shape (frequency, receiver, source)")
    if frequencies.shape != (total.shape[0],):
        raise ValueError("frequencies must match the first spectrum dimension")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must lie strictly between zero and one")
    if batch_paths < 1:
        raise ValueError("batch_paths must be positive")

    sample_dt = float(sample_dt)
    n_time_samples = int(n_time_samples)

    # ``frequencies`` comes directly from the Pogo history FFT.  Pogo stores
    # dt with finite precision, so reconstructing the FFT grid from the
    # nominal BenchmarkCase.dt can differ by a few millihertz at 50 kHz.
    # Infer the native grid from the frequency axis itself, then recover the
    # effective sample interval for the IFFT.  This preserves the actual Pogo
    # sampling while still checking that it agrees with the nominal metadata.
    if frequencies.size < 2:
        raise ValueError("at least two native DFT frequencies are required")
    steps = np.diff(frequencies)
    df = float(np.median(steps))
    if not np.isfinite(df) or df <= 0.0:
        raise ValueError("frequencies must be strictly increasing")
    if not np.allclose(steps, df, rtol=1e-10, atol=1e-8 * df):
        raise ValueError("frequencies must be consecutive native DFT bins")

    bins = np.rint(frequencies / df).astype(np.int64)
    if np.any(bins < 0) or np.any(bins >= n_time_samples):
        raise ValueError("frequencies fall outside the DFT grid")
    if not np.allclose(frequencies, bins * df, rtol=1e-10, atol=1e-8 * df):
        raise ValueError("frequencies must coincide with native DFT bins")

    effective_dt = 1.0 / (n_time_samples * df)
    if not np.isclose(effective_dt, sample_dt, rtol=1e-5, atol=0.0):
        raise ValueError(
            "frequency spacing is inconsistent with sample_dt and n_time_samples"
        )
    sample_dt = effective_dt

    toneburst = hann_toneburst_phasor_spectrum(
        frequencies,
        sample_dt=sample_dt,
        n_time_samples=n_time_samples,
        centre_frequency=centre_frequency,
        n_cycles=n_cycles,
    )

    n_freq, n_rec, n_src = total.shape
    n_paths = n_rec * n_src
    total_flat = total.reshape(n_freq, n_paths)
    reference_flat = reference.reshape(n_freq, n_paths)
    incident_flat = incident.reshape(n_freq, n_paths)

    finite = (
        np.isfinite(total_flat)
        & np.isfinite(reference_flat)
        & np.isfinite(incident_flat)
    )
    # A path has to be usable across the complete resynthesis band.  The
    # coincident source/receiver Green term is NaN and is therefore excluded.
    ref_scale = np.max(np.abs(reference_flat), axis=0)
    ref_floor = np.finfo(float).eps * np.maximum(ref_scale, np.finfo(float).tiny)
    nonzero_reference = np.abs(reference_flat) > ref_floor[None, :]
    path_valid = np.all(finite & nonzero_reference, axis=0)

    threshold_total = np.full(n_paths, np.nan, dtype=float)
    threshold_reference = np.full(n_paths, np.nan, dtype=float)
    cog_total = np.full(n_paths, np.nan, dtype=float)
    cog_reference = np.full(n_paths, np.nan, dtype=float)

    valid_paths = np.flatnonzero(path_valid)
    for start in range(0, valid_paths.size, batch_paths):
        path_idx = valid_paths[start:start + batch_paths]
        ratio = total_flat[:, path_idx] / reference_flat[:, path_idx]
        ref_band = toneburst[:, None] * incident_flat[:, path_idx]
        total_band = ref_band * ratio

        # Old MATLAB: out = ifft(conj(fout)).  Only the selected positive
        # frequencies are populated, so the result is a complex/analytic-like
        # packet whose magnitude is the envelope used for picking.
        full = np.zeros((n_time_samples, path_idx.size), dtype=np.complex128)
        full[bins, :] = total_band
        envelope = np.abs(np.fft.ifft(np.conj(full), axis=0))
        t_thresh, t_cog = _arrival_from_envelope(envelope, sample_dt, threshold)
        threshold_total[path_idx] = t_thresh
        cog_total[path_idx] = t_cog

        full.fill(0.0)
        full[bins, :] = ref_band
        envelope = np.abs(np.fft.ifft(np.conj(full), axis=0))
        t_thresh, t_cog = _arrival_from_envelope(envelope, sample_dt, threshold)
        threshold_reference[path_idx] = t_thresh
        cog_reference[path_idx] = t_cog

    threshold_delay = (threshold_total - threshold_reference).reshape(n_rec, n_src)
    cog_delay = (cog_total - cog_reference).reshape(n_rec, n_src)
    return threshold_delay, cog_delay
