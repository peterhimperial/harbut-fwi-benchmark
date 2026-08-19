from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from harbut_fwi_benchmark.case import BenchmarkCase, DEFAULT_CASE, Variant, array_xy, remaining_thickness_xy


@dataclass(frozen=True)
class GeneratedPogoInput:
    input_file: Path
    acquisition_file: Path
    preview_file: Path | None
    source_indices: np.ndarray


def _imports():
    # Keep the package importable for data processing/tests on machines without PogoPy.
    from pogopy.dof_group import DofGroup
    from pogopy.elem_type import C3D8R
    from pogopy.files.pogo_inp import PogoInput
    from pogopy.gen_utils.abs_bounds import add_general_abs_bound
    from pogopy.material import Isotropic
    from pogopy.mesh import Grid3D
    from pogopy.model import Model
    from pogopy.signal import Shot, Source, SigType
    from pogopy.signal_data import HannSignal
    return DofGroup, C3D8R, PogoInput, add_general_abs_bound, Isotropic, Grid3D, Model, Shot, Source, SigType, HannSignal


def _node_number(ix, iy, iz, case: BenchmarkCase) -> np.ndarray:
    """Structured Grid3D node number: x fastest, then y, then z."""
    return (
        np.asarray(ix, dtype=np.int64)
        + case.nx * np.asarray(iy, dtype=np.int64)
        + case.nx * case.ny * np.asarray(iz, dtype=np.int64)
    )


def make_array_interpolation(case: BenchmarkCase = DEFAULT_CASE) -> dict[str, np.ndarray]:
    """Exact array coordinates and four-node bilinear mid-plane support."""
    xy = array_xy(case)
    xmin, xmax, ymin, ymax = case.bounds
    ux = (xy[:, 0] - xmin) / case.dx
    uy = (xy[:, 1] - ymin) / case.dy
    ix0 = np.floor(ux).astype(np.int64)
    iy0 = np.floor(uy).astype(np.int64)
    if np.any(ix0 < 0) or np.any(ix0 >= case.nx - 1):
        raise ValueError("array x-coordinate lies outside FE interpolation cells")
    if np.any(iy0 < 0) or np.any(iy0 >= case.ny - 1):
        raise ValueError("array y-coordinate lies outside FE interpolation cells")

    fx = np.clip(ux - ix0, 0.0, 1.0)
    fy = np.clip(uy - iy0, 0.0, 1.0)
    ix = np.column_stack((ix0, ix0 + 1, ix0 + 1, ix0))
    iy = np.column_stack((iy0, iy0, iy0 + 1, iy0 + 1))
    weights = np.column_stack((
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        fx * fy,
        (1.0 - fx) * fy,
    ))
    if not np.allclose(weights.sum(axis=1), 1.0, rtol=0.0, atol=5e-15):
        raise RuntimeError("bilinear interpolation weights do not sum to one")

    support_xy = np.empty((case.n_transducers, 4, 2), dtype=float)
    support_xy[:, :, 0] = xmin + ix * case.dx
    support_xy[:, :, 1] = ymin + iy * case.dy
    reproduced = np.sum(weights[:, :, None] * support_xy, axis=1)
    if not np.allclose(reproduced, xy, rtol=0.0, atol=5e-14):
        raise RuntimeError("FE bilinear support does not reproduce target coordinates")

    iz_mid = (case.nz - 1) // 2
    midplane_nodes = _node_number(ix, iy, iz_mid, case)
    return {
        "array_xy": xy,
        "weights": weights,
        "support_ix": ix,
        "support_iy": iy,
        "support_xy": support_xy,
        "support_nodes_midplane": midplane_nodes,
    }


def _squeeze_mesh_from_bottom(mesh, case: BenchmarkCase, variant: Variant, geometry) -> np.ndarray:
    nxy = case.nx * case.ny
    x = mesh.node_pos[:nxy, 0]
    y = mesh.node_pos[:nxy, 1]
    local_t = geometry(x, y, case, variant=variant)
    for iz in range(case.nz):
        frac = iz / (case.nz - 1)
        sl = slice(iz * nxy, (iz + 1) * nxy)
        mesh.node_pos[sl, 2] = frac * local_t
    if np.max(np.abs(mesh.node_pos[:nxy, 2])) >= 1e-14:
        raise RuntimeError("bottom surface moved during squeeze")
    return local_t


def _structured_srm_parameter(case: BenchmarkCase) -> np.ndarray:
    xmin, xmax, ymin, ymax = case.bounds
    xc = xmin + (np.arange(case.nx - 1, dtype=float) + 0.5) * case.dx
    yc = ymin + (np.arange(case.ny - 1, dtype=float) + 0.5) * case.dy
    x_inner_lo = xmin + case.srm_width
    x_inner_hi = xmax - case.srm_width
    y_inner_lo = ymin + case.srm_width
    y_inner_hi = ymax - case.srm_width
    dx_lo = np.clip((x_inner_lo - xc) / case.srm_width, 0.0, 1.0)
    dx_hi = np.clip((xc - x_inner_hi) / case.srm_width, 0.0, 1.0)
    dy_lo = np.clip((y_inner_lo - yc) / case.srm_width, 0.0, 1.0)
    dy_hi = np.clip((yc - y_inner_hi) / case.srm_width, 0.0, 1.0)
    x_ramp = np.maximum(dx_lo, dx_hi)
    y_ramp = np.maximum(dy_lo, dy_hi)
    # Shape (ny-1, nx-1) here is deliberate: C-order ravel then has x fastest.
    ramp_xy = np.maximum(y_ramp[:, None], x_ramp[None, :]).ravel().astype(np.float32)
    return np.tile(ramp_xy, case.nz - 1)


def build_model(
    case: BenchmarkCase = DEFAULT_CASE,
    *,
    variant: Variant = "defect",
    source_indices: np.ndarray | None = None,
    geometry=remaining_thickness_xy,
):
    """Build homogeneous or defect Pogo model with selected source shots.

    All transducers remain receivers.  ``source_indices`` only controls which
    global array positions are actually transmitted, so a one-shot axisymmetric
    test still records the complete 256-receiver angular profile.
    """
    case.validate()
    if source_indices is None:
        source_indices = np.arange(case.n_transducers, dtype=np.int64)
    source_indices = np.asarray(source_indices, dtype=np.int64)
    if source_indices.ndim != 1 or len(source_indices) == 0:
        raise ValueError("source_indices must be a non-empty 1-D array")
    if np.any(source_indices < 0) or np.any(source_indices >= case.n_transducers):
        raise ValueError("source index out of range")

    DofGroup, C3D8R, _, add_general_abs_bound, Isotropic, Grid3D, Model, Shot, Source, SigType, HannSignal = _imports()

    print(f"Creating {variant} Grid3D ...", flush=True)
    mesh = Grid3D(
        case.nx, case.ny, case.nz,
        case.dx, case.dy, case.dz,
        cx=0.0, cy=0.0, cz=case.thickness / 2.0,
    )
    mesh.elem_nodes = mesh.elem_nodes.astype(np.int32, copy=False)
    print(f"Applying {variant} thickness geometry ...", flush=True)
    local_t = _squeeze_mesh_from_bottom(mesh, case, variant, geometry)

    model = Model(mesh, case.nt, case.dt)
    model.elem_types = [C3D8R()]
    model.elem_types_refs = np.zeros(model.n_els, dtype=np.int32)
    model.material_types = [Isotropic(case.youngs_modulus, case.poisson_ratio, case.density)]
    model.material_types_refs = np.zeros(model.n_els, dtype=np.int32)
    model.orientations_refs = np.full(model.n_els, -1, dtype=np.int32)

    interp = make_array_interpolation(case)
    dof_groups = []
    for tr in range(case.n_transducers):
        node_dofs = np.column_stack((
            interp["support_nodes_midplane"][tr],
            np.full(4, 2, dtype=np.int64),
        ))
        dof_groups.append(DofGroup(node_dofs, interp["weights"][tr].copy()))
    model.dof_groups = dof_groups

    signal = HannSignal(
        model.nt, model.dt, model.n_dims,
        case.n_cycles, case.excitation_frequency,
    )
    shots = []
    for global_source in source_indices:
        source = Source(
            signal,
            SigType.FORCE,
            destinations=np.asarray([global_source], dtype=np.int64),
            sig_amps=np.asarray([1.0], dtype=float),
        )
        shots.append(Shot(model.dt, [source]))
    model.shots = shots

    model.meas_freq = case.meas_freq
    model.meas_start = case.meas_start
    model.measurements = {
        case.measurement_set: np.arange(case.n_transducers, dtype=np.int64),
    }
    model.field_store_increments = []

    damping_parameter = _structured_srm_parameter(case)
    add_general_abs_bound(
        model,
        damping_parameter,
        case.srm_width,
        n_abs_vals=case.srm_material_levels,
        f0=case.excitation_frequency,
        do_srm=True,
        do_viscous=False,
    )

    metadata = {
        "benchmark": "HARBUT_FWI_A0",
        "variant": variant,
        "plate_thickness_m": case.thickness,
        "youngs_modulus_Pa": case.youngs_modulus,
        "poisson_ratio": case.poisson_ratio,
        "density_kg_m3": case.density,
        "nx": case.nx,
        "ny": case.ny,
        "nz": case.nz,
        "dx_m": case.dx,
        "dy_m": case.dy,
        "dz_nominal_m": case.dz,
        "dt_s": case.dt,
        "nt": case.nt,
        "array_radius_m": case.array_radius,
        "n_transducers": case.n_transducers,
        "source_indices": source_indices.astype(np.int32).tolist(),
        "frequency_Hz": case.excitation_frequency,
        "hann_cycles": case.n_cycles,
        "defect_width_m": case.defect_width,
        "defect_depth_m": 0.0 if variant == "homogeneous" else case.defect_depth,
        "absorber": "SRM",
        "srm_width_m": case.srm_width,
        "transduction": "same 4-node bilinear mid-plane z DOF group for Tx and Rx",
    }
    diagnostics = {**interp, "local_t": local_t}
    return model, metadata, diagnostics


def _save_preview(path: Path, case: BenchmarkCase, diagnostics: dict, variant: Variant) -> None:
    import matplotlib.pyplot as plt

    # local_t is flattened with x fastest.  Convert explicitly to an x-first
    # map for package conventions, then transpose only for imshow display.
    t_xfirst = diagnostics["local_t"].reshape((case.ny, case.nx)).T
    xy = diagnostics["array_xy"]
    xmin, xmax, ymin, ymax = case.bounds
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(
        t_xfirst.T * 1e3,
        origin="lower",
        extent=[xmin * 1e3, xmax * 1e3, ymin * 1e3, ymax * 1e3],
    )
    ax.plot(xy[:, 0] * 1e3, xy[:, 1] * 1e3, ".", ms=1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"{variant}: thickness map and exact array")
    fig.colorbar(im, ax=ax, label="remaining thickness (mm)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_input(
    output_dir: str | Path,
    *,
    case: BenchmarkCase = DEFAULT_CASE,
    variant: Variant = "defect",
    source_indices: np.ndarray | None = None,
    stem: str | None = None,
    preview: bool = True,
) -> GeneratedPogoInput:
    """Build and save one Pogo input plus compact acquisition metadata."""
    _, _, PogoInput, *_ = _imports()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if source_indices is None:
        source_indices = np.arange(case.n_transducers, dtype=np.int64)
    source_indices = np.asarray(source_indices, dtype=np.int64)
    if stem is None:
        stem = f"a0_50k_{variant}_{len(source_indices)}shot"

    t0 = time.perf_counter()
    model, metadata, diagnostics = build_model(
        case, variant=variant, source_indices=source_indices,
    )
    model.run_name = stem
    input_file = output_dir / f"{stem}.pogo-inp"
    acquisition_file = output_dir / f"{stem}_acquisition.npz"
    preview_file = output_dir / f"{stem}_geometry.png" if preview else None

    print(f"Writing {input_file} ...", flush=True)
    PogoInput.save_to_file(model, str(input_file), metadata, dtype=np.single)
    np.savez_compressed(
        acquisition_file,
        variant=np.asarray(variant),
        source_indices=source_indices,
        receiver_indices=np.arange(case.n_transducers, dtype=np.int64),
        array_xy=diagnostics["array_xy"],
        weights=diagnostics["weights"],
        support_xy=diagnostics["support_xy"],
        support_nodes_midplane=diagnostics["support_nodes_midplane"],
        measurement_set=np.asarray(case.measurement_set),
    )
    if preview_file is not None:
        _save_preview(preview_file, case, diagnostics, variant)
    print(f"Saved in {time.perf_counter() - t0:.1f} s")
    return GeneratedPogoInput(input_file, acquisition_file, preview_file, source_indices)
