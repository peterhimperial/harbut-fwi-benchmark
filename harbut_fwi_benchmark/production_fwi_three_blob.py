"""Three-defect configuration for the shared FWI production implementation."""
from pathlib import Path
import numpy as np
from acoustic_fwi import FWIConfig, Grid2D
from harbut_fwi_benchmark.case import DEFAULT_CASE, THREE_BLOB_DEFINITIONS, three_blob_thickness_xy
from harbut_fwi_benchmark.measurements import load_measurements
from harbut_fwi_benchmark import fwi_support, production_fwi

MEASUREMENT_FILE=Path("data/measurements/three_blob.npz")
OUTPUT_ROOT=Path("data/processed/three_blob/fwi_lbfgs")
OUTPUT_FILE=OUTPUT_ROOT/"three_blob_fwi_lbfgs.npz"

def sample(field,gx,gy,centres):
    return np.asarray([field[np.argmin(abs(gx-x)),np.argmin(abs(gy-y))] for x,y in centres],float)

def calibration():
    with np.load(fwi_support.CHECKPOINT_FILE,allow_pickle=False) as c:
        qall=np.asarray(c["calibration_factor"],complex)
        vall=np.asarray(c["calibration_valid"],bool)
        fall=np.asarray(c["calibration_frequencies_hz"],float)
        idx=[fwi_support.frequency_index(fall,float(f)) for f in production_fwi.FREQUENCIES]
        return qall[idx],vall[idx]

def run_three_blob():
    OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    measurement=load_measurements(MEASUREMENT_FILE)
    defect=measurement.exact_at(production_fwi.FREQUENCIES)
    array_xy=measurement.array_xy_m
    blobs=np.asarray(THREE_BLOB_DEFINITIONS,float)
    centres=blobs[:,:2]; widths=blobs[:,2]; depths=blobs[:,3]
    truth_eval=three_blob_thickness_xy
    q,valid=calibration()

    grid=Grid2D.from_config(FWIConfig(nx=fwi_support.GRID_POINTS,ny=fwi_support.GRID_POINTS,spacing=fwi_support.GRID_SPACING,pml_cells=fwi_support.PML_CELLS))
    gx,gy=grid.x,grid.y
    xx,yy=np.meshgrid(gx,gy,indexing="ij")
    inv_r=DEFAULT_CASE.array_radius-fwi_support.INVERSION_EDGE_MARGIN_CELLS*fwi_support.GRID_SPACING
    inv=np.hypot(xx,yy)<=inv_r
    analysis=np.hypot(xx,yy)<=0.75*DEFAULT_CASE.array_radius

    print("Three-blob acoustic FWI: "+" -> ".join(f"{f/1e3:.0f} kHz" for f in production_fwi.FREQUENCIES))
    result=production_fwi._run_case(
        80,defect,array_xy,q,valid,gx,gy,inv,analysis,
        defect_depth=4e-3,
        truth_evaluator=lambda x, y, _case, variant: truth_eval(x, y),
        output_root=OUTPUT_ROOT,
    )

    final=np.asarray(result["final_thickness"]); true=truth_eval(xx,yy)
    tc=sample(true,gx,gy,centres); rc=sample(final,gx,gy,centres); recovery=(DEFAULT_CASE.thickness-rc)/depths

    with np.load(result["output_file"],allow_pickle=False) as d:
        save=dict(frequencies_hz=np.asarray(production_fwi.FREQUENCIES),gx=gx,gy=gy,inversion_mask=inv,analysis_mask=analysis,
            true_thickness=true,velocity=np.asarray(d["velocity"]),thickness=np.asarray(d["thickness"]),final_thickness=final,
            rmse_mm=np.asarray(d["rmse_mm"]),stage_converged=np.asarray(d["stage_converged"]),stage_wall_time_s=np.asarray(d["stage_wall_time_s"]),
            gradient_evaluations=np.asarray(d["gradient_evaluations"]),line_search_evaluations=np.asarray(d["line_search_evaluations"]),
            model_factorizations=np.asarray(d["model_factorizations"]),calibration_factor=q,calibration_valid=valid,
            blob_centres_m=centres,blob_widths_m=widths,blob_depths_m=depths,
            true_blob_centre_thickness_m=tc,reconstructed_blob_centre_thickness_m=rc,recovered_blob_depth_fraction=recovery)
        for key in d.files:
            if key.startswith("objective_") or key.startswith("alpha_") or key.startswith("relative_change_"):
                save[key]=np.asarray(d[key])
        np.savez_compressed(OUTPUT_FILE,**save)
    for i,(a,b,r) in enumerate(zip(tc,rc,recovery),1):
        print(f"blob {i}: true={a*1e3:.3f} mm, reconstructed={b*1e3:.3f} mm, depth recovery={100*r:.1f}%")
    print(f"Saved {OUTPUT_FILE}")
