#!/usr/bin/env python3
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from acoustic_fwi import FWIConfig, Grid2D
from harbut_fwi_benchmark.case import DEFAULT_CASE
import run_fwi_continuation as production
import run_fwi_width_sweep as sweep

PROCESSED_FILE=Path("data/processed/three_blob/a0_50k_three_blob_full_processed.npz")
OUTPUT_ROOT=Path("data/processed/three_blob/fwi_lbfgs")
OUTPUT_FILE=OUTPUT_ROOT/"three_blob_fwi_lbfgs.npz"

def truth_interpolator(p):
    x=np.asarray(p["truth_x"],float); y=np.asarray(p["truth_y"],float); t=np.asarray(p["true_thickness_m"],float)
    if x.ndim!=1 or y.ndim!=1 or t.shape!=(x.size,y.size):
        raise ValueError(f"Expected x-first truth ({x.size},{y.size}); got {t.shape}")
    interp=RegularGridInterpolator((x,y),t,bounds_error=False,fill_value=DEFAULT_CASE.thickness)
    def f(xx,yy,case=None,variant=None):
        pts=np.column_stack((np.asarray(xx).ravel(),np.asarray(yy).ravel()))
        return interp(pts).reshape(np.asarray(xx).shape)
    return f

def sample(field,gx,gy,centres):
    return np.asarray([field[np.argmin(abs(gx-x)),np.argmin(abs(gy-y))] for x,y in centres],float)

def calibration():
    with np.load(production.CHECKPOINT_FILE,allow_pickle=False) as c:
        qall=np.asarray(c["calibration_factor"],complex)
        vall=np.asarray(c["calibration_valid"],bool)
        fall=np.asarray(c["calibration_frequencies_hz"],float)
        idx=[production._frequency_index(fall,float(f)) for f in sweep.FREQUENCIES]
        return qall[idx],vall[idx]

def main():
    OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    with np.load(PROCESSED_FILE,allow_pickle=False) as p:
        df=np.asarray(p["frequencies_hz"],float)
        all_defect=np.asarray(p["defect"],complex)
        array_xy=np.asarray(p["array_xy"],float)
        centres=np.asarray(p["blob_centres_m"],float)
        widths=np.asarray(p["blob_widths_m"],float)
        depths=np.asarray(p["blob_depths_m"],float)
        truth_eval=truth_interpolator(p)
    defect=np.stack([all_defect[production._frequency_index(df,float(f))] for f in sweep.FREQUENCIES])
    q,valid=calibration()

    grid=Grid2D.from_config(FWIConfig(nx=production.GRID_POINTS,ny=production.GRID_POINTS,spacing=production.GRID_SPACING,pml_cells=production.PML_CELLS))
    gx,gy=grid.x,grid.y
    xx,yy=np.meshgrid(gx,gy,indexing="ij")
    inv_r=DEFAULT_CASE.array_radius-production.INVERSION_EDGE_MARGIN_CELLS*production.GRID_SPACING
    inv=np.hypot(xx,yy)<=inv_r
    analysis=np.hypot(xx,yy)<=0.75*DEFAULT_CASE.array_radius

    sweep.remaining_thickness_xy=truth_eval
    sweep.OUTPUT_ROOT=OUTPUT_ROOT
    print("Three-blob acoustic FWI: "+" -> ".join(f"{f/1e3:.0f} kHz" for f in sweep.FREQUENCIES))
    result=sweep._run_case(80,defect,array_xy,q,valid,gx,gy,inv,analysis)

    final=np.asarray(result["final_thickness"]); true=truth_eval(xx,yy)
    tc=sample(true,gx,gy,centres); rc=sample(final,gx,gy,centres); recovery=(DEFAULT_CASE.thickness-rc)/depths

    with np.load(result["output_file"],allow_pickle=False) as d:
        save=dict(frequencies_hz=np.asarray(sweep.FREQUENCIES),gx=gx,gy=gy,inversion_mask=inv,analysis_mask=analysis,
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

if __name__=="__main__":
    main()
