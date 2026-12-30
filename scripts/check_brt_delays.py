#!/usr/bin/env python3
"""Compare extracted BRT delays with the known axisymmetric benchmark truth.

This is a diagnostic only.  It does not alter the benchmark data or run ray tomography.
The 'truth' curve is the straight-ray integral of the known local A0 group
slowness through the benchmark thickness field at 50 kHz.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from harbut import guided_wave as gw

from harbut_fwi_benchmark.case import DEFAULT_CASE, remaining_thickness_xy

INPUT_FILE = Path("data/processed/a0_50k_axisymmetric_processed.npz")
OUTPUT_FILE = Path("data/processed/plots/a0_50k_axisymmetric_brt_delay_check.png")
SOURCE_INDEX = 0
N_LINE_SAMPLES = 2001
N_DISPERSION_SAMPLES = 1001
THICKNESS_BOUNDS = (5.5e-3, 10.5e-3)


def _material_kwargs() -> dict[str, float]:
    return {
        "E": DEFAULT_CASE.youngs_modulus,
        "nu": DEFAULT_CASE.poisson_ratio,
        "rho": DEFAULT_CASE.density,
    }


def _straight_ray_truth(array_xy: np.ndarray) -> np.ndarray:
    """Known relative travel time for straight chords through the true model."""
    frequency = DEFAULT_CASE.ray_tomography_frequency
    material = _material_kwargs()

    thickness_curve = np.linspace(
        THICKNESS_BOUNDS[0], THICKNESS_BOUNDS[1], N_DISPERSION_SAMPLES
    )
    _, group_curve = gw.velocities(
        frequency, thickness_curve, "A0", **material
    )
    group_curve = np.asarray(group_curve, dtype=float)
    _, cg0 = gw.velocities(
        frequency, DEFAULT_CASE.thickness, "A0", **material
    )
    cg0 = float(np.asarray(cg0))

    source = array_xy[SOURCE_INDEX]
    delay = np.full(array_xy.shape[0], np.nan, dtype=float)
    u = np.linspace(0.0, 1.0, N_LINE_SAMPLES)

    for receiver_index, receiver in enumerate(array_xy):
        length = float(np.linalg.norm(receiver - source))
        if length == 0.0:
            continue

        xy = source[None, :] + u[:, None] * (receiver - source)[None, :]
        thickness = remaining_thickness_xy(
            xy[:, 0], xy[:, 1], DEFAULT_CASE, variant="defect"
        )
        cg = np.interp(thickness, thickness_curve, group_curve)
        integrand = 1.0 / cg - 1.0 / cg0
        distance = u * length
        delay[receiver_index] = np.trapezoid(integrand, distance)

    return delay


def _print_summary(name: str, values: np.ndarray, truth: np.ndarray, opposite: int) -> None:
    valid = np.isfinite(values) & np.isfinite(truth)
    if not np.any(valid):
        print(f"{name}: no finite paths")
        return

    error = values[valid] - truth[valid]
    print(
        f"{name}: range={np.nanmin(values)*1e6:.3f} to "
        f"{np.nanmax(values)*1e6:.3f} us; "
        f"RMSE versus straight-ray truth={np.sqrt(np.mean(error**2))*1e6:.3f} us"
    )

    print(
        f"  opposite path: extracted={values[opposite]*1e6:.3f} us, "
        f"truth={truth[opposite]*1e6:.3f} us"
    )


def main() -> None:
    data = np.load(INPUT_FILE, allow_pickle=False)
    array_xy = np.asarray(data["array_xy"], dtype=float)
    threshold = np.asarray(data["brt_delay_s"], dtype=float)[:, SOURCE_INDEX]
    cog = np.asarray(data["brt_cog_delay_s"], dtype=float)[:, SOURCE_INDEX]
    resynth = np.asarray(data["brt_resynth_delay_s"], dtype=float)[:, SOURCE_INDEX]
    phase_slope = np.asarray(
        data["harbut_group_delay_s"], dtype=float
    )[:, SOURCE_INDEX]
    truth = _straight_ray_truth(array_xy)

    print(
        "Straight-ray truth: "
        f"range={np.nanmin(truth)*1e6:.3f} to {np.nanmax(truth)*1e6:.3f} us"
    )
    opposite = (SOURCE_INDEX + array_xy.shape[0] // 2) % array_xy.shape[0]
    _print_summary("dispersion-corrected threshold", threshold, truth, opposite)
    _print_summary("dispersion-corrected CoG", cog, truth, opposite)
    _print_summary("ratio resynthesis", resynth, truth, opposite)
    _print_summary("phase slope", phase_slope, truth, opposite)

    offsets = (np.arange(array_xy.shape[0]) - SOURCE_INDEX) % array_xy.shape[0]
    order = np.argsort(offsets)
    offsets = offsets[order]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)

    axes[0].plot(offsets, truth[order] * 1e6, label="known straight-ray truth", linewidth=2)
    axes[0].plot(offsets, threshold[order] * 1e6, label="dispersion-corrected threshold")
    axes[0].plot(offsets, cog[order] * 1e6, label="dispersion-corrected CoG")
    axes[0].plot(offsets, resynth[order] * 1e6, label="ratio resynthesis")
    axes[0].plot(offsets, phase_slope[order] * 1e6, label="phase slope")
    axes[0].axvline(array_xy.shape[0] // 2, linewidth=0.8)
    axes[0].set_xlabel("receiver offset from source")
    axes[0].set_ylabel("relative travel time (us)")
    axes[0].set_title("BRT delay data: full receiver ring")
    axes[0].legend()

    centre = array_xy.shape[0] // 2
    half_width = 40
    use = (offsets >= centre - half_width) & (offsets <= centre + half_width)
    axes[1].plot(offsets[use], truth[order][use] * 1e6, label="known straight-ray truth", linewidth=2)
    axes[1].plot(offsets[use], threshold[order][use] * 1e6, label="dispersion-corrected threshold")
    axes[1].plot(offsets[use], cog[order][use] * 1e6, label="dispersion-corrected CoG")
    axes[1].plot(offsets[use], resynth[order][use] * 1e6, label="ratio resynthesis")
    axes[1].plot(offsets[use], phase_slope[order][use] * 1e6, label="phase slope")
    axes[1].axvline(centre, linewidth=0.8)
    axes[1].set_xlabel("receiver offset from source")
    axes[1].set_ylabel("relative travel time (us)")
    axes[1].set_title("Zoom around paths crossing the defect")

    fig.savefig(OUTPUT_FILE, dpi=180)
    plt.close(fig)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
