from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy import fft as scipy_fft

from harbut_fwi_benchmark.spectra import PHASOR_FOURIER_SIGN, exact_frequency_components, fft_frequency_band_components


@dataclass(frozen=True)
class ShotHistory:
    time: np.ndarray
    traces: np.ndarray  # (n_receivers, nt)


def _pogo_hist_import():
    from pogopy.files.pogo_hist import PogoHist
    return PogoHist


def load_shot_history(path: str | Path, measurement_set: str, *, expected_receivers: int | None = None) -> ShotHistory:
    """Load one Pogo history as receiver-by-time data."""
    PogoHist = _pogo_hist_import()
    history, _ = PogoHist.load_from_file(str(path))
    if measurement_set not in history.time_traces:
        raise KeyError(f"measurement set {measurement_set!r} not present in {path}")
    measurements = history.time_traces[measurement_set]
    traces = np.stack([np.asarray(measurement[3]) for measurement in measurements], axis=0)
    if expected_receivers is not None and traces.shape[0] != expected_receivers:
        raise ValueError(
            f"{path}: expected {expected_receivers} receivers, found {traces.shape[0]}"
        )
    time = history.start_time + np.arange(history.nt_meas, dtype=float) * history.dt
    return ShotHistory(time=time, traces=traces)


def _numeric_shot_key(path: Path) -> tuple[int, str]:
    m = re.search(r"-(\d+)\.pogo-hist$", path.name)
    return (int(m.group(1)) if m else 0, path.name)


def find_history_files(run_dir: str | Path, stem: str, n_local_shots: int) -> list[Path]:
    """Resolve Pogo history files for either one-shot or multi-shot naming."""
    run_dir = Path(run_dir)
    direct = run_dir / f"{stem}.pogo-hist"
    numbered = sorted(run_dir.glob(f"{stem}-*.pogo-hist"), key=_numeric_shot_key)
    if n_local_shots == 1 and direct.exists():
        return [direct]
    if len(numbered) == n_local_shots:
        return numbered
    # PogoPy solve_model may put results in a subdirectory with the same stem.
    nested = run_dir / stem
    if nested.is_dir():
        direct_nested = nested / f"{stem}.pogo-hist"
        numbered_nested = sorted(nested.glob(f"{stem}-*.pogo-hist"), key=_numeric_shot_key)
        if n_local_shots == 1 and direct_nested.exists():
            return [direct_nested]
        if len(numbered_nested) == n_local_shots:
            return numbered_nested
    raise FileNotFoundError(
        f"could not find {n_local_shots} history file(s) for stem {stem!r} under {run_dir}"
    )


def _load_acquisition(acquisition_file: str | Path):
    acq = np.load(acquisition_file, allow_pickle=False)
    source_indices = np.asarray(acq["source_indices"], dtype=np.int64)
    receiver_indices = np.asarray(acq["receiver_indices"], dtype=np.int64)
    array_xy = np.asarray(acq["array_xy"], dtype=float)
    measurement_set = str(acq["measurement_set"])
    return source_indices, receiver_indices, array_xy, measurement_set


def load_frequency_data(
    run_dir: str | Path,
    stem: str,
    acquisition_file: str | Path,
    frequencies: np.ndarray | tuple[float, ...] | list[float],
    *,
    fourier_sign: int = PHASOR_FOURIER_SIGN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream Pogo shots into compact exact-frequency matrices.

    By default the returned complex amplitudes use the benchmark phasor
    convention ``exp(i*k*x - i*omega*t)``, equivalent to ``conj(FFT)`` for
    real time histories.

    Returns
    -------
    frequency_data:
        Complex array ``(n_frequencies, n_receivers, n_selected_sources)``.
    source_indices:
        Global transducer index corresponding to each source column.
    array_xy:
        Exact global transducer positions.
    """
    source_indices, receiver_indices, array_xy, measurement_set = _load_acquisition(acquisition_file)
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    paths = find_history_files(run_dir, stem, len(source_indices))

    output = np.empty(
        (len(frequencies), len(receiver_indices), len(source_indices)),
        dtype=np.complex128,
    )
    reference_time = None
    for local_source, path in enumerate(paths):
        shot = load_shot_history(path, measurement_set, expected_receivers=len(receiver_indices))
        if reference_time is None:
            reference_time = shot.time
        elif not np.allclose(shot.time, reference_time, rtol=0.0, atol=1e-14):
            raise ValueError(f"inconsistent time axis in {path}")
        output[:, :, local_source] = exact_frequency_components(
            shot.traces, shot.time, frequencies, sign=fourier_sign,
        )
    return output, source_indices, array_xy


def load_frequency_band_data(
    run_dir: str | Path,
    stem: str,
    acquisition_file: str | Path,
    frequency_bounds: tuple[float, float],
    *,
    fourier_sign: int = PHASOR_FOURIER_SIGN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream Pogo shots into native-FFT spectra over a frequency band.

    By default the returned complex amplitudes use the benchmark phasor
    convention ``exp(i*k*x - i*omega*t)``, equivalent to ``conj(FFT)`` for
    real time histories.

    Returns
    -------
    frequencies:
        Native FFT frequencies inside ``frequency_bounds``.
    frequency_data:
        Complex array ``(n_frequencies, n_receivers, n_selected_sources)``.
    source_indices:
        Global transducer index corresponding to each source column.
    array_xy:
        Exact global transducer positions.
    """
    source_indices, receiver_indices, array_xy, measurement_set = _load_acquisition(acquisition_file)
    paths = find_history_files(run_dir, stem, len(source_indices))

    output = None
    band_frequencies = None
    reference_time = None
    for local_source, path in enumerate(paths):
        shot = load_shot_history(path, measurement_set, expected_receivers=len(receiver_indices))
        if reference_time is None:
            reference_time = shot.time
        elif not np.allclose(shot.time, reference_time, rtol=0.0, atol=1e-14):
            raise ValueError(f"inconsistent time axis in {path}")

        shot_frequencies, shot_band = fft_frequency_band_components(
            shot.traces,
            shot.time,
            frequency_bounds,
            sign=fourier_sign,
        )
        if band_frequencies is None:
            band_frequencies = shot_frequencies
            output = np.empty(
                (len(band_frequencies), len(receiver_indices), len(source_indices)),
                dtype=np.complex128,
            )
        elif not np.array_equal(shot_frequencies, band_frequencies):
            raise ValueError(f"inconsistent FFT frequency axis in {path}")
        output[:, :, local_source] = shot_band

    assert band_frequencies is not None and output is not None
    return band_frequencies, output, source_indices, array_xy


def load_measurement_data(
    run_dir: str | Path,
    stem: str,
    acquisition_file: str | Path,
    frequencies: np.ndarray | tuple[float, ...] | list[float],
    frequency_bounds: tuple[float, float],
    *,
    fourier_sign: int = PHASOR_FOURIER_SIGN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact components and an FFT band in one history-file pass."""
    source_indices, receiver_indices, array_xy, measurement_set = _load_acquisition(
        acquisition_file
    )
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    paths = find_history_files(run_dir, stem, len(source_indices))

    exact = np.empty(
        (frequencies.size, receiver_indices.size, source_indices.size),
        dtype=np.complex128,
    )
    band = None
    band_frequencies = None
    reference_time = None
    for local_source, path in enumerate(paths):
        shot = load_shot_history(
            path, measurement_set, expected_receivers=receiver_indices.size
        )
        if reference_time is None:
            reference_time = shot.time
        elif not np.allclose(shot.time, reference_time, rtol=0.0, atol=1e-14):
            raise ValueError(f"inconsistent time axis in {path}")

        exact[:, :, local_source] = exact_frequency_components(
            shot.traces, shot.time, frequencies, sign=fourier_sign
        )
        shot_frequencies, shot_band = _threaded_fft_frequency_band_components(
            shot.traces, shot.time, frequency_bounds, sign=fourier_sign
        )
        if band_frequencies is None:
            band_frequencies = shot_frequencies
            band = np.empty(
                (band_frequencies.size, receiver_indices.size, source_indices.size),
                dtype=np.complex128,
            )
        elif not np.array_equal(shot_frequencies, band_frequencies):
            raise ValueError(f"inconsistent FFT frequency axis in {path}")
        band[:, :, local_source] = shot_band
        print(f"Processed shot {local_source + 1}/{len(paths)}", flush=True)

    assert band_frequencies is not None and band is not None
    return exact, band_frequencies, band, source_indices, array_xy


def _threaded_fft_frequency_band_components(
    traces: np.ndarray,
    time: np.ndarray,
    frequency_bounds: tuple[float, float],
    *,
    sign: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Equivalent to the benchmark FFT-band extraction, using threaded SciPy FFT."""
    traces = np.asarray(traces)
    time = np.asarray(time, dtype=float)
    sample_dt = float(time[1] - time[0])
    frequencies = scipy_fft.rfftfreq(time.size, d=sample_dt)
    f_lo, f_hi = map(float, frequency_bounds)
    selected = (frequencies >= f_lo) & (frequencies <= f_hi)
    band_frequencies = frequencies[selected]

    # NumPy's historical path promoted float32 histories to complex128. Preserve
    # that precision while using SciPy's threaded implementation.
    spectrum = sample_dt * scipy_fft.rfft(
        traces.astype(np.float64, copy=False), axis=-1, workers=-1
    )
    band = np.moveaxis(spectrum[..., selected], -1, 0)
    phase = np.exp(-2j * np.pi * band_frequencies * time[0])
    band *= phase.reshape((band_frequencies.size,) + (1,) * (band.ndim - 1))
    if sign == 1:
        band = np.conj(band)
    return band_frequencies, band
