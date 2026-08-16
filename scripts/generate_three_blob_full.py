#!/usr/bin/env python3
from pathlib import Path
import time
import numpy as np
from pogopy.files.pogo_inp import PogoInput
from harbut_fwi_benchmark.case import DEFAULT_CASE
import harbut_fwi_benchmark.pogo_model as pogo_model

OUTPUT_DIR = Path("data/pogo/three_blob/full")
STEM = "a0_50k_three_blob_full"
BLOBS = (
    (-100e-3, -60e-3,  80e-3, 4e-3),
    (  70e-3,  70e-3,  60e-3, 3e-3),
    (  80e-3, -90e-3, 100e-3, 5e-3),
)

def three_blob_thickness_xy(x, y, case=DEFAULT_CASE, *, variant="defect"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have matching shapes")
    if variant == "homogeneous":
        return np.full(x.shape, case.thickness, dtype=float)
    if variant != "defect":
        raise ValueError(f"unknown variant {variant!r}")
    t = np.full(x.shape, case.thickness, dtype=float)
    for x0, y0, width, depth in BLOBS:
        r = np.hypot(x - x0, y - y0)
        inside = r < width / 2.0
        t[inside] -= 0.5 * depth * (
            1.0 + np.cos(2.0 * np.pi * r[inside] / width)
        )
    if np.any(t <= 0.0):
        raise RuntimeError("three-blob geometry produced non-positive thickness")
    return t

def main():
    case = DEFAULT_CASE
    source_indices = np.arange(case.n_transducers, dtype=np.int64)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_file = OUTPUT_DIR / f"{STEM}.pogo-inp"
    acquisition_file = OUTPUT_DIR / f"{STEM}_acquisition.npz"
    preview_file = OUTPUT_DIR / f"{STEM}_geometry.png"
    truth_file = OUTPUT_DIR / f"{STEM}_truth.npz"

    original = pogo_model.remaining_thickness_xy
    pogo_model.remaining_thickness_xy = three_blob_thickness_xy
    t0 = time.perf_counter()
    try:
        model, metadata, diagnostics = pogo_model.build_model(
            case, variant="defect", source_indices=source_indices
        )
    finally:
        pogo_model.remaining_thickness_xy = original

    model.run_name = STEM
    metadata = dict(metadata)
    metadata.update({
        "geometry": "three_nonoverlapping_axisymmetric_Hann_wall_loss_regions",
        "blob_centres_m": [[x0, y0] for x0, y0, _, _ in BLOBS],
        "blob_widths_m": [w for _, _, w, _ in BLOBS],
        "blob_depths_m": [d for _, _, _, d in BLOBS],
    })

    PogoInput.save_to_file(model, str(input_file), metadata, dtype=np.single)

    np.savez_compressed(
        acquisition_file,
        variant=np.asarray("three_blob"),
        source_indices=source_indices,
        receiver_indices=np.arange(case.n_transducers, dtype=np.int64),
        array_xy=diagnostics["array_xy"],
        weights=diagnostics["weights"],
        support_xy=diagnostics["support_xy"],
        support_nodes_midplane=diagnostics["support_nodes_midplane"],
        measurement_set=np.asarray(case.measurement_set),
        blob_centres_m=np.asarray([[x0, y0] for x0, y0, _, _ in BLOBS]),
        blob_widths_m=np.asarray([w for _, _, w, _ in BLOBS]),
        blob_depths_m=np.asarray([d for _, _, _, d in BLOBS]),
    )

    xx, yy = np.meshgrid(case.x, case.y, indexing="ij")
    truth = three_blob_thickness_xy(xx, yy, case)
    np.savez_compressed(
        truth_file, x=case.x, y=case.y, thickness_m=truth,
        blob_centres_m=np.asarray([[x0, y0] for x0, y0, _, _ in BLOBS]),
        blob_widths_m=np.asarray([w for _, _, w, _ in BLOBS]),
        blob_depths_m=np.asarray([d for _, _, _, d in BLOBS]),
    )

    pogo_model._save_preview(preview_file, case, diagnostics, "defect")

    print("Three-blob full model")
    for i, (x0, y0, width, depth) in enumerate(BLOBS, start=1):
        print(f"  blob {i}: centre=({x0*1e3:+.0f}, {y0*1e3:+.0f}) mm, "
              f"W={width*1e3:.0f} mm, D={depth*1e3:.0f} mm")
    print(f"  minimum thickness: {truth.min()*1e3:.3f} mm")
    print(f"  acquisition:       {case.n_transducers} shots x {case.n_transducers} receivers")
    print(f"  input:             {input_file}")
    print(f"  acquisition:       {acquisition_file}")
    print(f"  truth:             {truth_file}")
    print(f"  preview:           {preview_file}")
    print(f"Done in {time.perf_counter() - t0:.1f} s")

if __name__ == "__main__":
    main()
