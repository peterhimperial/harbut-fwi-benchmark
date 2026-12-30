# Public software versions

This file is the authoritative record of public external-package revisions for
reproducing the paper. It is distinct from `RESULTS_PROVENANCE.txt`, which
records the repository revisions actually used for completed production runs.

## acoustic-FWI

- Repository: <https://github.com/peterhimperial/acoustic-fwi>
- Recommended release/tag: `v0.1.1`
- Public reproducibility commit: `d63aadcb1c51d203fd56f940196d01c04022f536`
- Initial public release: `v0.1.0`, commit
  `af08d057ff8174eec339a96d3cd7f74721f45e54`
- Production-run commit: `ebd579a702ee4571d1c04b8ba01dda8e9dc5ff1e`
- Compatibility: `v0.1.1` is computationally unchanged from `v0.1.0`. It only
  integrates the existing CMake/Eigen native build into normal Python
  packaging, so `python -m pip install .` now produces a complete working
  installation. The production-run and initial-public-release revisions also
  differ only through non-computational release and packaging changes.

## HARBUT

- Repository: <https://github.com/peterhimperial/harbut>
- Release/tag: `v0.1.0`
- Public reproducibility commit: `2e4a0b3df9cb2065a8f03968fd7ceee76e7c00b8`
- Validated eikonal dependency: `eikonal-solver v0.1.0`, commit
  `dc45d626db25739272f2f4a415d5dd7fcbaafab5`
- Validation: the public release was validated in both Python and MATLAB,
  including ray tomography and background-corrected operation with the public
  eikonal-solver, direct C++ tests and frozen regression comparisons.
- Release compatibility: release preparation added input and API validation,
  documentation, tests, licensing and release hygiene. No intended valid-input
  HARBUT or ray tomography numerical behaviour changed.

Historical HARBUT commits recorded for completed production runs remain the
authoritative run provenance and are not replaced by this public release
revision.

## eikonal-solver

- Repository: <https://github.com/peterhimperial/eikonal-solver>
- Release/tag: `v0.1.0`
- Public reproducibility commit: `dc45d626db25739272f2f4a415d5dd7fcbaafab5`
- Validation: `v0.1.0` is the validated public reproducibility version. It has
  been checked against HARBUT in both Python and MATLAB, including ray tomography,
  background propagation and frozen regression comparisons.

The historical production provenance did not record the exact eikonal-solver
revision. `RESULTS_PROVENANCE.txt` therefore remains unchanged rather than
assigning a public release revision retrospectively to the production runs.
