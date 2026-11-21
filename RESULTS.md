# Frozen HARBUT–FWI benchmark results

Historical baseline for the earlier scalar-calibrated HARBUT and three-blob runs.
The current manuscript uses the [paper figure snapshot](data/paper_results/README.md).

Generated automatically from the frozen NPZ results, production logs and provenance record.

## Production-run provenance

See `SOFTWARE_VERSIONS.md` for the corresponding public reproducibility versions.

- Benchmark: `24f5541e2db80fc62d992fd7ab978ec702ef2255`
- acoustic-fwi: `ebd579a702ee4571d1c04b8ba01dda8e9dc5ff1e`
- harbut: `f304453322f9ce138d48306e7146814b9e64b521`
- eikonal-solver: `UNKNOWN`
- Timing machine: `workstation A`
- Full hardware record: `timing_workstation_a_system.txt`

Primary HARBUT timing is the eight-stage iterative reconstruction only. TFT initialisation is reported separately. FWI time is the complete 35→60 kHz inversion time stored by the production runs.

## Width sweep — D = 4 mm

| W (mm) | W/λ60 | H centre (mm) | FWI centre (mm) | H recovery (%) | FWI recovery (%) | H RMSE (mm) | FWI RMSE (mm) | H time (s) | TFT (s) | FWI (min) | FWI/H | FWI/(TFT+H) | FWI iters 35/60 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 30 | 0.897 | 9.081 | 9.089 | 23.0 | 22.8 | 0.067 | 0.062 | 5.16 | 2.89 | 86.1 | 1000× | 642× | 18/8 |
| 40 | 1.196 | 8.576 | 8.550 | 35.6 | 36.2 | 0.071 | 0.065 | 5.17 | 3.24 | 133.4 | 1547× | 952× | 23/17 |
| 50 | 1.496 | 7.911 | 7.954 | 52.2 | 51.1 | 0.064 | 0.058 | 5.19 | 4.16 | 128.3 | 1482× | 823× | 17/19 |
| 60 | 1.795 | 7.356 | 7.475 | 66.1 | 63.1 | 0.056 | 0.049 | 5.18 | 4.18 | 118.5 | 1372× | 759× | 19/16 |
| 70 | 2.094 | 7.015 | 7.173 | 74.6 | 70.7 | 0.050 | 0.043 | 5.18 | 4.17 | 146.6 | 1699× | 941× | 29/19 |
| 80 | 2.393 | 6.812 | 7.005 | 79.7 | 74.9 | 0.046 | 0.041 | 5.20 | 4.26 | 135.1 | 1559× | 857× | 21/17 |
| 100 | 2.991 | 6.577 | 6.669 | 85.6 | 83.3 | 0.041 | 0.033 | 5.18 | 4.38 | 136.8 | 1583× | 858× | 19/20 |
| 120 | 3.589 | 6.404 | 6.390 | 89.9 | 90.3 | 0.038 | 0.029 | 5.16 | 4.45 | 140.4 | 1633× | 876× | 19/19 |

## Depth sweep — W = 80 mm

| D (mm) | H centre (mm) | FWI centre (mm) | H recovery (%) | FWI recovery (%) | H RMSE (mm) | FWI RMSE (mm) | H time (s) | TFT (s) | FWI (min) | FWI/H | FWI/(TFT+H) | FWI iters 35/60 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2 | 8.381 | 8.510 | 80.9 | 74.5 | 0.032 | 0.022 | 5.20 | 4.03 | 97.1 | 1120× | 631× | 17/14 |
| 4 | 6.812 | 7.005 | 79.7 | 74.9 | 0.046 | 0.041 | 5.20 | 4.26 | 135.1 | 1559× | 857× | 21/17 |
| 6 | 5.429 | 5.395 | 76.2 | 76.7 | 0.063 | 0.052 | 5.18 | 4.46 | 155.9 | 1805× | 970× | 22/24 |

## Three-blob case

Centre values below use bilinear interpolation of both reconstructed fields at the exact prescribed blob centres; analytical centre truths are therefore 6, 7 and 5 mm.

| Blob | True (mm) | HARBUT (mm) | FWI (mm) | H recovery (%) | FWI recovery (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.000 | 6.924 | 7.143 | 76.9 | 71.4 |
| 2 | 7.000 | 8.130 | 8.325 | 62.3 | 55.8 |
| 3 | 5.000 | 5.923 | 5.951 | 81.5 | 81.0 |

- HARBUT final RMSE: **0.079 mm**
- FWI final RMSE: **0.077 mm**
- HARBUT reconstruction time: **5.17 s**
- FWI inversion time: **243.6 min**
- FWI/HARBUT inversion-time ratio: **2828×**
- FWI iterations 35/60 kHz: **30/29**
- FWI model factorisations: **247**

## Notes

- The Pogo transient is a 5-cycle Hann toneburst centred at 50 kHz. The headline HARBUT reconstruction uses its 60 kHz component.
- Acoustic FWI uses 35→60 kHz continuation; 60 kHz sets the final spatial bandwidth in the controlled comparison.
- Three-blob FWI stage 1 met the prescribed relative-change threshold on its final permitted iteration. The saved `stage_converged=False` is a known reporting edge case, not a failed reconstruction.
- Timing ratios use same-machine production runs on `workstation A`.
