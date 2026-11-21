# Processed FE measurements

These NPZ files are the solver-neutral input boundary shared by HARBUT and FWI.
Raw Pogo histories are upstream simulation artefacts and are not needed by the
reconstruction pipeline.

Schema version 1 contains:

- `schema_version`: scalar integer, currently 1;
- `case_id`: scalar string;
- `frequencies_hz`: `(n_exact,)` exact Fourier frequencies in hertz;
- `field_exact`: complex `(n_exact, n_receivers, n_stored_sources)`;
- `band_frequencies_hz`: `(n_band,)`, covering the production 30–70 kHz band;
- `field_band`: complex `(n_band, n_receivers, n_stored_sources)`;
- `array_xy_m`: `(n_receivers, 2)` transducer x/y coordinates in metres;
- `source_indices`: global transducer indices for stored source columns;
- `receiver_indices`: ordered global receiver indices `0..n_receivers-1`;
- `axisymmetric`: scalar boolean;
- `fourier_sign`: scalar `+1`.

The Fourier convention is `exp(+i*omega*t)` extraction, corresponding to the
physical phasor `exp(i*k*x - i*omega*t)`. Acquisition matrices are receiver
first, source second.

Axisymmetric width/depth and homogeneous files store one source column. Offset
`d` is receiver `(source + d) mod n`; loading expands it to a full circulant
matrix after applying the existing reciprocity average. `three_blob.npz` stores
all 256 receiver and all 256 source columns without symmetrisation.

The homogeneous and Hann width (`width/wXXX_d4.npz`) and depth
(`depth/w080_dX.npz`) measurements are included. Upstream histories can be
converted with `tools/pogo/extract_measurements.py` on a PogoPy-enabled machine.

The full three-blob acquisition (about 71 MB compressed) and Echo acquisition
are absent from Git. Their reconstruction scripts expect them at
`data/measurements/three_blob.npz` and `data/measurements/echo.npz`,
respectively. Echo also requires
`data/pogo/echo/full/a0_50k_echo_full_truth.mat`. All seven manuscript figures
can be regenerated from the included paper snapshot without these extra
acquisitions or truth files.
