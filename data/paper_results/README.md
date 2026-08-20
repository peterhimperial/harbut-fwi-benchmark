# Stable paper results

This directory is the publication-facing numerical interface between detailed
reconstruction outputs and figures or tabulated results. Generate it explicitly
with:

```bash
python scripts/freeze_paper_results.py
```

The freezer reads canonical files under `data/processed/`, performs no inversion
or modelling, validates case identities and checks width/depth scalar metrics
against `RESULTS.csv`. Figure generation reads only this directory.

All files use schema version 1 and SI units except identifiers ending in `_mm`.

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
