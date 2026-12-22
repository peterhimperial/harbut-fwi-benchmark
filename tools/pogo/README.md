# Pogo upstream tooling

These scripts are developer tools for generating Pogo models and extracting
solver-neutral benchmark measurements. They are not part of the installed
`harbut_fwi_benchmark` package and require the author's separate Pogo/PogoPy
environment.

Existing histories can be converted without rerunning Pogo:

```bash
python tools/pogo/extract_measurements.py RUN_DIR STEM OUTPUT \
  --case-id CASE_ID --axisymmetric
```

Omit `--axisymmetric` for the full 256-source Echo acquisition. The
extractor uses the benchmark package's exact-frequency and FFT-band routines
and writes the schema documented in `data/measurements/README.md`.

`prepare_echo.m` builds the Echo model from a 256-source template. Set
`RUN_MODE = "full"` in `generate_pogo.py` to generate it.
