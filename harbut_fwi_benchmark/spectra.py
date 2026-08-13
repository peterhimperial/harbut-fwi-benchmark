from __future__ import annotations

import numpy as np


def exact_frequency_components(
    traces: np.ndarray,
    time: np.ndarray,
    frequencies: np.ndarray | tuple[float, ...] | list[float],
    *,
    sign: int = -1,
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
        ``-1`` gives the standard FFT convention exp(-i omega t); ``+1`` gives
        the conjugate convention explicitly if required for a solver comparison.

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
    if time.size < 2:
        raise ValueError("at least two time samples are required")
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or +1")

    dt = np.diff(time)
    if not np.allclose(dt, dt[0], rtol=1e-7, atol=1e-15):
        raise ValueError("time samples must be uniformly spaced")
    sample_dt = float(dt[0])

    kernels = np.exp(sign * 2j * np.pi * frequencies[:, None] * time[None, :])
    flat = traces.reshape((-1, traces.shape[-1]))
    components = sample_dt * kernels @ flat.T
    return components.reshape((frequencies.size,) + traces.shape[:-1])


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
    """Wrapped relative phase delay used by the HARBUT/TFT workflow.

    This implements ``angle(total/reference)/(2*pi*f)``.  It is therefore a
    relative travel-time perturbation, not an absolute time of flight.  The
    acquisition convention is receiver first, source second.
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
