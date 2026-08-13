#!/usr/bin/env python3
"""Plot diagnostic quantities from a processed benchmark dataset.

For the present axisymmetric development case this creates:

* full receiver-by-source matrices of relative 50 kHz phase, magnitude relative
  to the homogeneous incident field, relative group arrival time, and the
  group-delay linear-phase fit residual;
* the corresponding source-0 profiles against source-receiver angular
  separation from 0 to 180 degrees.

The "arrival time" plotted here is deliberately the relative GROUP arrival-time
perturbation estimated from the broadband phase slope (defect minus homogeneous),
not an unrelated peak-picking measure.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from harbut_fwi_benchmark.diagnostics import (
    axisymmetric_half_profile,
    relative_magnitude_db,
    relative_phase,
)

RUN_MODE = "axisymmetric"
DATA_ROOT = Path("data/processed")
PLOT_ROOT = DATA_ROOT / "plots"


def _finite_abs_limit(values: np.ndarray, percentile: float = 99.0) -> float:
    finite = np.abs(np.asarray(values)[np.isfinite(values)])
    if finite.size == 0:
        return 1.0
    limit = float(np.percentile(finite, percentile))
    if not np.isfinite(limit) or limit <= 0.0:
        limit = float(np.max(finite)) if finite.size else 1.0
    return limit if limit > 0.0 else 1.0


def _matrix_panel(ax, matrix, title, cbar_label, *, cmap="viridis", symmetric=False):
    if symmetric:
        limit = _finite_abs_limit(matrix)
        image = ax.imshow(matrix, origin="lower", cmap=cmap, vmin=-limit, vmax=limit)
    else:
        image = ax.imshow(matrix, origin="lower", cmap=cmap)
    ax.set_xlabel("source index")
    ax.set_ylabel("receiver index")
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, label=cbar_label)


def main() -> None:
    input_path = DATA_ROOT / f"a0_50k_{RUN_MODE}_processed.npz"
    data = np.load(input_path, allow_pickle=False)

    incident = np.asarray(data["harbut_incident"], dtype=np.complex128)
    total = np.asarray(data["harbut_total"], dtype=np.complex128)
    group_delay_us = np.asarray(data["harbut_group_delay_s"], dtype=float) * 1e6
    fit_rms_mrad = np.asarray(data["harbut_group_delay_fit_rms_rad"], dtype=float) * 1e3

    phase_rad = relative_phase(total, incident)
    magnitude_db = relative_magnitude_db(total, incident)

    PLOT_ROOT.mkdir(parents=True, exist_ok=True)

    # Matrix overview.  Percentile-limited symmetric colour ranges prevent a
    # single weak-reference path from making the useful structure invisible.
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    _matrix_panel(
        axes[0, 0], phase_rad,
        "50 kHz phase relative to incident",
        "phase (rad)", cmap="RdBu_r", symmetric=True,
    )
    _matrix_panel(
        axes[0, 1], magnitude_db,
        "50 kHz magnitude relative to incident",
        "20 log10(|total|/|incident|) (dB)", cmap="RdBu_r", symmetric=True,
    )
    _matrix_panel(
        axes[1, 0], group_delay_us,
        "Relative group arrival time",
        "defect - homogeneous (us)", cmap="RdBu_r", symmetric=True,
    )
    _matrix_panel(
        axes[1, 1], fit_rms_mrad,
        "Group-delay linear-phase fit residual",
        "weighted RMS (mrad)", cmap="viridis", symmetric=False,
    )
    matrix_path = PLOT_ROOT / f"a0_50k_{RUN_MODE}_matrices.png"
    fig.savefig(matrix_path, dpi=180)
    plt.close(fig)

    # Axisymmetric profiles.  Source 0 and receiver indices 0..N/2 correspond
    # to separations 0..180 degrees for the uniformly ordered circular array.
    angle_deg, phase_profile = axisymmetric_half_profile(phase_rad)
    _, magnitude_profile = axisymmetric_half_profile(magnitude_db)
    _, delay_profile = axisymmetric_half_profile(group_delay_us)
    _, fit_profile = axisymmetric_half_profile(fit_rms_mrad)

    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True, constrained_layout=True)
    axes[0].plot(angle_deg, phase_profile)
    axes[0].axhline(0.0, color="0.5", lw=0.8)
    axes[0].set_ylabel("phase (rad)")
    axes[0].set_title("50 kHz phase relative to incident")

    axes[1].plot(angle_deg, magnitude_profile)
    axes[1].axhline(0.0, color="0.5", lw=0.8)
    axes[1].set_ylabel("magnitude (dB)")
    axes[1].set_title("Magnitude relative to incident")

    axes[2].plot(angle_deg, delay_profile)
    axes[2].axhline(0.0, color="0.5", lw=0.8)
    axes[2].set_ylabel("delay (us)")
    axes[2].set_title("Relative group arrival time")

    axes[3].plot(angle_deg, fit_profile)
    axes[3].set_ylabel("fit RMS (mrad)")
    axes[3].set_xlabel("source-receiver angular separation (degrees)")
    axes[3].set_title("Group-delay linear-phase fit residual")

    profile_path = PLOT_ROOT / f"a0_50k_{RUN_MODE}_profiles.png"
    fig.savefig(profile_path, dpi=180)
    plt.close(fig)

    print(f"Loaded {input_path}")
    print(f"Saved {matrix_path}")
    print(f"Saved {profile_path}")


if __name__ == "__main__":
    main()
