# HARBUT–FWI benchmark

This repository owns the *application layer* of the comparison.  The numerical
algorithms remain independent packages:

- `eikonal-solver`
- `harbut`
- `acoustic-fwi`

This repository owns the common physical case, Pogo model generation, FE data
processing, guided-wave/FWI continuation scripts, comparison metrics and paper
figures.

## Conventions

- Spatial fields: `field[ix, iy]`, shape `(nx, ny)`.
- Complex acquisition data: `(n_receivers, n_sources)`.
- Multi-frequency data: `(n_frequencies, n_receivers, n_sources)`.
- Transducers occupy exact points on the 400 mm-radius ring.  Pogo transmission
  and reception use the same four-node bilinear mid-plane-z DOF group.

## Why the axisymmetric test mode exists

The first benchmark defect and acquisition are physically axisymmetric.  A
single source therefore contains every source–receiver angular separation.  For
fast end-to-end testing we run one source and rotate its receiver profile into a
full circulant matrix.  Reciprocity is imposed on that test profile before
expansion.

This is deliberately labelled a **test surrogate**.  The Cartesian FE mesh and
square lateral SRM are not exactly rotationally invariant.

`axisymmetry_check` runs eight source angles.  At each frequency the code rotates
each source column into relative-angle coordinates and reports their relative
RMS spread.  This directly measures the numerical error introduced by treating
the FE model as rotationally symmetric.

`full` runs all 256 sources and makes no rotational-symmetry assumption.

## Initial workflow

Install this repository in editable mode, together with PogoPy:

```bash
python -m pip install -e .
```

The scripts deliberately use constants near the top rather than a command-line
configuration framework.

### 1. Generate one-shot test inputs

`scripts/generate_pogo.py` defaults to:

```python
RUN_MODE = "axisymmetric"
```

and writes both homogeneous and defect `.pogo-inp` files under
`data/pogo/axisymmetric/`.

Run Pogo for each input, leaving the resulting `.pogo-hist` files beside the
input files.

### 2. Process histories

```bash
python scripts/process_pogo.py
```

This streams one history file at a time, evaluates the Fourier integral at
35, 46, 50 and 60 kHz exactly (not at the nearest FFT bin), and writes a compact
`.npz`.  The 50 kHz total/reference ratio is also converted to the wrapped
relative phase-delay matrix `angle(total/reference)/(2*pi*f)` expected by the
HARBUT/TFT workflow.  In axisymmetric mode the one-shot angular profile is expanded to a
full 256 x 256 circulant matrix for pipeline testing.

Raw full acquisition histories are intentionally **not** concatenated into a
`(256,256,nt)` array: that would be roughly 15.7 GB in single precision.  The
Pogo histories remain the canonical raw data; derived frequency matrices are
small.

### 3. Check the rotational-symmetry approximation

Change `RUN_MODE` in `scripts/generate_pogo.py` to `"axisymmetry_check"`, run the
eight shots for each model, then run:

```bash
python scripts/check_axisymmetry.py
```

Only after the complete processing/reconstruction plumbing is working should we
switch to `RUN_MODE = "full"` for the production comparison.

## Next additions

The next layer should consume the processed matrices without changing their
convention:

1. HARBUT/TFT driver using the saved 50 kHz total field and phase-delay matrix;
2. homogeneous FE ↔ homogeneous acoustic complex calibration for FWI;
3. 35 → 46 → 60 kHz acoustic-FWI continuation driver;
4. common thickness/error/cost comparison and paper figures.
