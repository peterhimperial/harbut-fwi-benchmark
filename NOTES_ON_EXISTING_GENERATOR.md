# Relation to the previous `generate_model.py`

`harbut_fwi_benchmark/pogo_model.py` is a refactor of the current generator, not
a change of FE physics.  The important choices are retained:

- 10 mm steel, 1171 x 1171 x 11 nodes, 1 mm spacing;
- exact 256-position, 400 mm-radius array;
- one four-node bilinear mid-plane-z DOF group per transducer;
- the same group is used unchanged for transmission and reception;
- 5-cycle Hann excitation at 50 kHz;
- bottom-retained geometrical squeeze for the axisymmetric Hann wall loss;
- 60 mm lateral SRM and traction-free plate faces.

The refactor adds two things needed by the benchmark workflow:

1. homogeneous and defect variants use the same case definition;
2. selected *global* source indices can be simulated while all 256 receivers are
   retained.  This enables one-shot axisymmetric testing and an eight-shot
   numerical axisymmetry check before the full 256-shot production run.
