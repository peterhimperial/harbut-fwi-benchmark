# Paper results and historical baseline

The current manuscript uses `figure_inputs.npz`. The legacy reconstruction
summaries are retained separately below. To rebuild those baseline summaries,
run:

```bash
python scripts/freeze_paper_results.py
```

The freezer reads canonical files under `data/processed/`, performs no inversion
or modelling, validates case identities and checks width/depth scalar metrics
against `RESULTS.csv`. These NPZ files retain the original scalar-calibrated
HARBUT baseline. The current paper generator also reads the saved per-path
HARBUT sweep stages and comparison table under `data/processed/harbut_per_path/`.

The three baseline NPZ files below use schema version 1 and SI units except
identifiers ending in `_mm`.

## `width_sweep.npz`

Contains `widths_mm`, `widths_over_lambda`, the common `depth_mm`, selected
true/HARBUT/FWI centreline profiles with explicit x grids, centre thicknesses,
recovered-depth fractions, whole-field RMSE values, and aggregate HARBUT, TFT
and FWI wall-clock times, FWI iteration counts and factorisation counts. Case is
the first dimension and follows increasing `widths_mm`.

## `depth_sweep.npz`

Contains `depths_mm`, the common `width_mm` and `width_over_lambda`, selected
true/HARBUT/FWI centreline profiles with explicit x grids, centre thicknesses,
recovered-depth fractions, whole-field RMSE values, aggregate timings, FWI
iteration counts and factorisation counts. Case is the first dimension and
follows increasing `depths_mm`.

## `three_blob.npz`

Contains separate x/y grids and final thickness fields for truth, HARBUT and
FWI; prescribed defect centres, widths and depths; bilinearly interpolated
centre thicknesses and recoveries; whole-field RMSE; aggregate HARBUT, TFT and
FWI wall-clock times; and FWI iteration/factorisation counts. Spatial fields use
x first: `field[ix, iy]`.

`RESULTS.csv` remains the human/tabular projection of the width/depth metrics.
The freezer validates it against these stable arrays so the two cannot silently
diverge. Three-defect tabulated statements in `RESULTS.md` use the same exact-
centre interpolation implemented by the freezer.

## Current manuscript inputs

`figure_inputs.npz` preserves the exact approved v19c plot arrays and tables.
Keys are grouped under `width/`, `depth/`, `echo/`, `before_after/` and `hann/`.
The sweep groups carry the x grids, true and reconstructed profiles and accuracy
metrics. The Echo group carries the cropped x-first maps, signed profile,
colour limit, accuracy metrics and recorded stage times. Each timing refers to
its original recorded run. This snapshot is the figure generator's default
and needs no local processed data or external solver.

`hann_historical_timings.csv` is the original paired timing record. It is used
with the local sweep outputs by `--saved-runs`. For the original publication
inputs, that path and the snapshot produce the same figure data. The plotted
timing labels use workstation A for Hann and workstation B for Echo.
