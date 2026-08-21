# HARBUT-FWI benchmark

This repository is the application layer for a paper comparison of iterative
HARBUT and acoustic FWI using the same synthetic full-elastic guided-wave data.
The numerical algorithms remain in the independent `eikonal-solver`, `harbut`
and `acoustic-fwi` packages.

## Data boundary

Synthetic measurements were generated with full-elastic Pogo FE models. Raw
Pogo histories are upstream simulation artefacts: neither the installed package
nor the production reconstruction scripts require Pogo or PogoPy.

The public pipeline starts from solver-neutral frequency-domain NPZ files under
`data/measurements/`. These retain both exact complex inversion-frequency data
and the 30–70 kHz spectrum needed to reproduce dispersion correction, inverse
transformation, the 25% first-arrival pick, relative delay and TFT. HARBUT and
FWI therefore consume the same processed FE measurements.

The optional scripts under `tools/pogo/` generate models and extract these NPZ
files on the author's Pogo/PogoPy-enabled machines. See
`tools/pogo/README.md`; this tooling is not installed with the package.

## Installation

Install the benchmark package and its normal dependencies with:

```bash
python -m pip install -e .
```

The normal reconstruction environment uses three separately maintained sibling
repositories: `eikonal-solver`, `harbut` and `acoustic-fwi`. Install them in
editable mode from their local checkouts before running the relevant production
scripts. The benchmark's TFT and iterative/non-uniform-background HARBUT path
requires eikonal-solver; it is not added as a package-index dependency here.
PogoPy is not a benchmark package dependency.

For example, from this repository after installing those sibling packages:

```bash
python -m pip install -e '.[test,figures]'
```

## Current paper configuration

- excitation carrier: 50 kHz;
- TFT/arrival reference: 50 kHz;
- HARBUT diffraction reconstruction: 60 kHz;
- acoustic-FWI continuation: 35 kHz then 60 kHz.

The common final reconstruction frequency is 60 kHz. The six canonical
reconstruction entry points are:

```text
scripts/run_harbut_width_sweep.py
scripts/run_harbut_depth_case.py {2,6}
scripts/run_harbut_three_blob.py
scripts/run_fwi_width_sweep.py
scripts/run_fwi_depth_case.py {2,6}
scripts/run_fwi_three_blob.py
```

They share ordinary implementation modules under `harbut_fwi_benchmark/`; no
production runner imports or modifies another executable runner.

## Conventions

- Spatial fields use x first: `field[ix, iy]`, shape `(nx, ny)`.
- Complex acquisition data use `(n_receivers, n_sources)`.
- Multi-frequency data use `(n_frequencies, n_receivers, n_sources)`.
- SI units are used in APIs and stored data.
- Fourier extraction uses `exp(+i*omega*t)`, corresponding to the physical
  phasor `exp(i*k*x - i*omega*t)`.

Axisymmetric width/depth cases store one source profile rather than a duplicated
256 by 256 matrix. The loader applies the established reciprocity average and
circulant expansion. The non-axisymmetric three-defect case stores the complete
receiver-source acquisition. The exact schema and provenance boundary are
documented in `data/measurements/README.md`.

## Paper results

Detailed HARBUT and FWI outputs are intentionally separate from the compact
publication interface under `data/paper_results/`. Refresh that interface only
when canonical reconstruction outputs change:

```bash
python scripts/freeze_paper_results.py
```

`scripts/make_paper_figures.py` and `scripts/make_results_manifest.py` consume
only the stable paper-result files. Figure styling and tabulated presentation
can therefore be changed without Pogo, HARBUT, acoustic-FWI or detailed
reconstruction histories. The schema is documented in
`data/paper_results/README.md`.

For figure-only reproduction, install `.[figures]` and run:

```bash
python scripts/make_paper_figures.py
```

This path uses only the benchmark package and stable paper-result data. It does
not import HARBUT, acoustic-FWI, eikonal-solver, Pogo or PogoPy.

The optional upstream FE model/history adapters remain under `tools/pogo/` and
require the author's separately installed Pogo/PogoPy environment. They are not
part of normal reconstruction or figure reproduction.

Future timing/provenance captures should use
`python scripts/capture_results_provenance.py`, which records commits for the
benchmark, HARBUT, eikonal-solver and acoustic-fwi. Existing entries in
`RESULTS_PROVENANCE.txt` pre-date explicit eikonal commit capture and are kept
unchanged.

Public package releases and reproducibility revisions are recorded separately
in `SOFTWARE_VERSIONS.md`. `RESULTS_PROVENANCE.txt` remains the historical
record of the exact revisions used for the completed production calculations.
