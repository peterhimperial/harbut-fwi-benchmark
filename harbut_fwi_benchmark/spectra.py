from __future__ import annotations

import numpy as np


# Physical phasor convention used throughout the benchmark: exp(i*k*x - i*omega*t).
# For real time histories this means frequency extraction is conj(FFT), i.e. the
# temporal projection kernel is exp(+i*omega*t).
PHASOR_FOURIER_SIGN = +1


def _uniform_sample_dt(time: np.ndarray) -> float:
    time = np.asarray(time, dtype=float)
    if time.ndim != 1:
        raise ValueError("time must be one-dimensional")
    if time.size < 2:
        raise ValueError("at least two time samples are required")
    dt = np.diff(time)
    if not np.allclose(dt, dt[0], rtol=1e-7, atol=1e-15):
        raise ValueError("time samples must be uniformly spaced")
    return float(dt[0])


def exact_frequency_components(
    traces: np.ndarray,
    time: np.ndarray,
    frequencies: np.ndarray | tuple[float, ...] | list[float],
    *,
    sign: int = PHASOR_FOURIER_SIGN,
) -> np.ndarray:
    """Evaluate the discrete Fourier integral at arbitrary frequencies.

    Parameters
    ----------
    traces:
        Array with time on the final dimension, e.g. ``(n_receivers, nt)``.
    time:
        Sample times, shape ``(nt,)``.
    frequencies:
        Frequencies in Hz.  They need not coincide with FFT bins.
    sign:
        Temporal Fourier sign.  The benchmark default is ``+1``, i.e.
        ``exp(+i omega t)``, so a real trace is converted to the phasor used
        with the physical convention ``exp(i k x - i omega t)``.  At native
        FFT bins this is ``conj(fft(trace))``.  ``-1`` is retained only for
        explicit convention comparisons.

    Returns
    -------
    ndarray
        Shape ``(n_frequencies,) + traces.shape[:-1]``.
    """
    traces = np.asarray(traces)
    time = np.asarray(time, dtype=float)
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if traces.shape[-1] != time.size:
        raise ValueError("final trace dimension must match time")
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or +1")

    sample_dt = _uniform_sample_dt(time)
    kernels = np.exp(sign * 2j * np.pi * frequencies[:, None] * time[None, :])
    flat = traces.reshape((-1, traces.shape[-1]))
    components = sample_dt * kernels @ flat.T
    return components.reshape((frequencies.size,) + traces.shape[:-1])


def fft_frequency_band_components(
    traces: np.ndarray,
    time: np.ndarray,
    frequency_bounds: tuple[float, float],
    *,
    sign: int = PHASOR_FOURIER_SIGN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return native FFT bins inside a positive-frequency interval.

    This is intended for broadband phase-slope/group-delay estimation, where
    using many native FFT bins is both cheaper and more appropriate than
    evaluating a large number of arbitrary-frequency DFT components.

    Returns
    -------
    frequencies:
        Selected positive frequencies, shape ``(n_band,)``.
    components:
        Complex spectrum with shape ``(n_band,) + traces.shape[:-1]``.
    """
    traces = np.asarray(traces)
    time = np.asarray(time, dtype=float)
    if traces.shape[-1] != time.size:
        raise ValueError("final trace dimension must match time")
    if np.iscomplexobj(traces):
        raise ValueError("FFT band extraction currently expects real time histories")
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or +1")
    f_lo, f_hi = map(float, frequency_bounds)
    if not (0.0 <= f_lo < f_hi):
        raise ValueError("frequency_bounds must satisfy 0 <= low < high")

    sample_dt = _uniform_sample_dt(time)
    frequencies = np.fft.rfftfreq(time.size, d=sample_dt)
    selected = (frequencies >= f_lo) & (frequencies <= f_hi)
    band_frequencies = frequencies[selected]
    if band_frequencies.size < 3:
        raise ValueError("frequency band contains fewer than three FFT bins")

    spectrum = sample_dt * np.fft.rfft(traces, axis=-1)
    band = np.moveaxis(spectrum[..., selected], -1, 0)

    # np.fft.rfft assumes the first sample is at t=0.  Restore the phase for a
    # history whose absolute first sample is at time[0].
    phase = np.exp(-2j * np.pi * band_frequencies * time[0])
    band *= phase.reshape((band_frequencies.size,) + (1,) * (band.ndim - 1))

    if sign == 1:
        band = np.conj(band)
    return band_frequencies, band


def best_complex_scale(source: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> complex:
    """Least-squares scalar a minimising ||a*source-target||_2."""
    source = np.asarray(source, dtype=np.complex128)
    target = np.asarray(target, dtype=np.complex128)
    if source.shape != target.shape:
        raise ValueError("source and target must have matching shapes")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != source.shape:
            raise ValueError("mask must match source shape")
        source = source[mask]
        target = target[mask]
    else:
        source = source.ravel()
        target = target.ravel()
    denom = np.vdot(source, source)
    if denom == 0.0:
        raise ValueError("cannot calibrate a zero source array")
    return complex(np.vdot(source, target) / denom)


def phase_delay_from_reference(
    total: np.ndarray,
    reference: np.ndarray,
    frequency: float,
    *,
    mask_diagonal: bool = True,
    min_reference_fraction: float = 0.0,
) -> np.ndarray:
    """Wrapped single-frequency relative phase delay.

    This implements ``angle(total/reference)/(2*pi*f)``.  It is useful as a
    diagnostic of the carrier phase perturbation, but it is *not* the group
    travel-time perturbation required by the ray tomography stage.
    """
    total = np.asarray(total, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)
    if total.shape != reference.shape:
        raise ValueError("total and reference must have matching shapes")
    if total.ndim != 2:
        raise ValueError("total and reference must be 2-D acquisition matrices")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency must be finite and positive")
    delay = np.full(total.shape, np.nan, dtype=float)
    good = np.isfinite(total) & np.isfinite(reference) & (np.abs(reference) > 0)
    if min_reference_fraction > 0:
        if min_reference_fraction >= 1:
            raise ValueError("min_reference_fraction must be in [0,1)")
        finite_amp = np.abs(reference[np.isfinite(reference)])
        if finite_amp.size:
            threshold = min_reference_fraction * np.max(finite_amp)
            good &= np.abs(reference) >= threshold
    delay[good] = np.angle(total[good] / reference[good]) / (2.0 * np.pi * frequency)
    if mask_diagonal and delay.shape[0] == delay.shape[1]:
        np.fill_diagonal(delay, np.nan)
    return delay


def group_delay_from_reference(
    total_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    frequencies: np.ndarray,
    *,
    mask_diagonal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate relative group delay from the phase slope of total/reference.

    The frequency axis must be first.  The benchmark uses the phasor convention
    ``exp(i k x - i 2*pi*f*t)`` and therefore extracts spectra with the temporal
    kernel ``exp(+i 2*pi*f*t)`` (equivalently ``conj(fft)`` for real traces).
    An additional positive travel time ``tau`` then gives
    ``dphi/df = +2*pi*tau``; hence

        tau = +(1/(2*pi)) dphi/df.

    A weighted straight-line fit is used for each source-receiver pair, with
    weights ``abs(total)*abs(reference)``.  The second return value is the
    weighted RMS phase residual in radians and is useful as a quality measure.

    Parameters
    ----------
    total_spectrum, reference_spectrum:
        Arrays of shape ``(n_frequencies, n_receivers, n_sources)``.
    frequencies:
        Frequency coordinates in Hz, shape ``(n_frequencies,)``.

    Returns
    -------
    delay:
        Relative group delay, shape ``(n_receivers, n_sources)``.
    phase_fit_rms:
        Weighted RMS residual of the linear phase fit, in radians.
    """
    total = np.asarray(total_spectrum, dtype=np.complex128)
    reference = np.asarray(reference_spectrum, dtype=np.complex128)
    frequencies = np.asarray(frequencies, dtype=float)
    if total.shape != reference.shape:
        raise ValueError("total_spectrum and reference_spectrum must match")
    if total.ndim != 3:
        raise ValueError("spectra must have shape (frequency, receiver, source)")
    if frequencies.shape != (total.shape[0],):
        raise ValueError("frequencies must match the first spectrum dimension")
    if frequencies.size < 3 or not np.all(np.diff(frequencies) > 0):
        raise ValueError("frequencies must contain at least three increasing values")

    cross = total * np.conj(reference)
    phase = np.unwrap(np.angle(cross), axis=0)
    weights = np.abs(total) * np.abs(reference)
    good = np.isfinite(phase) & np.isfinite(weights) & (weights > 0.0)
    weights = np.where(good, weights, 0.0)

    # Weighted linear regression phi = intercept + slope*f, vectorised over the
    # complete acquisition matrix.  Centre f independently for each ray to
    # avoid loss of precision from the ~50 kHz offset.
    f = frequencies[:, None, None]
    wsum = weights.sum(axis=0)
    valid = wsum > 0.0

    fbar = np.zeros_like(wsum, dtype=float)
    phibar = np.zeros_like(wsum, dtype=float)
    np.divide((weights * f).sum(axis=0), wsum, out=fbar, where=valid)
    np.divide((weights * phase).sum(axis=0), wsum, out=phibar, where=valid)

    df = f - fbar[None, :, :]
    dphi = phase - phibar[None, :, :]
    denom = (weights * df * df).sum(axis=0)
    numer = (weights * df * dphi).sum(axis=0)
    fit_valid = valid & (denom > 0.0)

    slope = np.full(wsum.shape, np.nan, dtype=float)
    np.divide(numer, denom, out=slope, where=fit_valid)
    delay = slope / (2.0 * np.pi)

    residual = dphi - slope[None, :, :] * df
    residual_sq = (weights * residual * residual).sum(axis=0)
    fit_rms = np.full(wsum.shape, np.nan, dtype=float)
    np.divide(residual_sq, wsum, out=fit_rms, where=fit_valid)
    fit_rms = np.sqrt(fit_rms)

    if mask_diagonal and delay.shape[0] == delay.shape[1]:
        np.fill_diagonal(delay, np.nan)
        np.fill_diagonal(fit_rms, np.nan)
    return delay, fit_rms
