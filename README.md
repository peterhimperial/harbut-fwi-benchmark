# HARBUT–FWI benchmark

Code and results for P. Huthwaite, *Full-waveform inversion for guided-wave
thickness tomography: does the additional computational cost improve
reconstruction accuracy?*

The benchmark compares iterative HARBUT and acoustic FWI on the same synthetic
full-elastic guided-wave measurements. The solvers are maintained separately in
[HARBUT](https://github.com/peterhimperial/harbut),
[acoustic-FWI](https://github.com/peterhimperial/acoustic-fwi) and
[eikonal-solver](https://github.com/peterhimperial/eikonal-solver).

This repository is archived on Zenodo:
[10.5281/zenodo.25527273](https://doi.org/10.5281/zenodo.25527273). This DOI covers
all versions and opens the latest one.

## Regenerate the paper figures and tables

From a checkout with Python 3.10 or later:

```bash
python -m pip install -e '.[figures]'
python -m scripts.make_paper_figures --out paper-output
```

The generator uses the checked-in snapshot at
[data/paper_results/figure_inputs.npz](data/paper_results/figure_inputs.npz).
It checks the manuscript values before exporting seven 16 cm PDFs, 300 dpi
PNG previews and seven CSVs. It runs without MATLAB, Pogo, reconstruction
solvers or GPU hardware. It uses the first installed font among Arial,
Liberation Sans, Nimbus Sans and Helvetica.

The approved exports are in [paper/figures](paper/figures/). For a different
snapshot, pass `--inputs /path/to/figure_inputs.npz`. A standalone paper bundle
can run `python -m make_paper_figures --out paper-output` from the directory
containing its copy of the generator and snapshot.

## Reproduce the calculations

### Setup

The reconstructions need the three solver packages in the same Python
environment as this repository. They are ordinary Python packages, imported by
name, so their location on disk does not matter. Each compiles C++ code during
installation, which requires:

- Python 3.10 or later, with its development headers;
- a C++17 compiler with OpenMP support;
- CMake 3.16 or later and Eigen 3.3 or later (for acoustic-FWI);
- Git, to install directly from GitHub.

On Ubuntu or Debian:

```bash
sudo apt install build-essential cmake libeigen3-dev python3-dev git
```

Then install the versions used for the paper, followed by this repository from
its root:

```bash
python -m pip install "git+https://github.com/peterhimperial/eikonal-solver.git@v0.1.0"
python -m pip install "git+https://github.com/peterhimperial/harbut.git@v0.1.0"
python -m pip install "git+https://github.com/peterhimperial/acoustic-fwi.git@v0.1.1"
python -m pip install -e '.[figures]'
```

pip does not install the solvers automatically with this repository, and their
versions are not checked at run time. The exact commits are listed in
[SOFTWARE_VERSIONS.md](SOFTWARE_VERSIONS.md). The
[measurement documentation](data/measurements/README.md) describes the input
data files.

### Run

The 50 kHz excitation and arrival reference are common to all cases.
Iterative HARBUT reconstructs at 60 kHz. Acoustic FWI uses 35 then 60 kHz.
Run these commands from the repository root:

```bash
# Per-path HARBUT Hann results for the manuscript
python -m scripts.run_harbut_retime --sweeps-only --output data/processed/harbut_per_path

# Hann FWI width and depth cases
python -m scripts.run_fwi_width_sweep
python -m scripts.run_fwi_depth_case 2
python -m scripts.run_fwi_depth_case 6
```

Use a new output directory for HARBUT retiming if an earlier run already
occupies that path. To assemble figures from the original local per-path
HARBUT results in `data/processed/harbut_per_path/` and the frozen FWI and Echo
records, run `python -m scripts.make_paper_figures --saved-runs --out paper-output`.
Fresh runtime measurements depend on the machine and load. The paper plots
preserve the recorded paired measurements for each case.

The Echo comparison runs both methods and prints the paper metrics:

```bash
python -m scripts.run_echo_comparison
```

It uses `data/measurements/echo.npz` and `data/measurements/echo_truth.mat`.
The FWI runners also read the saved calibration and reference data,
`a0_50k_axisymmetric_fwi_35k_2mm_check.npz` and
`a0_50k_axisymmetric_processed.npz`, in `data/processed/`.

Optional upstream FE model and history adapters are documented in
[tools/pogo](tools/pogo/README.md). They require a separate Pogo/PogoPy installation.

## Data and provenance

- [data/paper_results](data/paper_results/README.md) documents the current paper
  snapshot, historical timings and baseline data.
- [RESULTS.md](RESULTS.md) and `RESULTS.csv` record the earlier scalar-calibrated
  HARBUT baseline. `scripts/freeze_paper_results.py`
  produces the historical baseline NPZs from detailed run outputs.
- [RESULTS_PROVENANCE.txt](RESULTS_PROVENANCE.txt) records the revisions used in
  completed runs. `scripts/capture_results_provenance.py` captures the
  revisions of the benchmark and all three solver packages for future runs.
- [archive](archive/) contains the superseded figure generators for provenance.

Stored physical fields use `field[ix, iy]`, and complex acquisitions use
receiver-first, source-second order. APIs and source arrays use SI units
unless indicated otherwise. Fourier extraction uses `exp(+i*omega*t)`, with
the phasor convention `exp(i*k*x - i*omega*t)`.

## Tests

```bash
python -m pip install -e '.[test,figures]'
python -m pytest
```

## Licence

Released under the MIT licence. See [LICENSE](LICENSE).
