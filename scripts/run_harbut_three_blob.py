#!/usr/bin/env python3
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from harbut import guided_wave as gw
from harbut_fwi_benchmark.arrival_times import dispersion_corrected_threshold_arrival_times
from harbut_fwi_benchmark.case import DEFAULT_CASE
from harbut_fwi_benchmark.harbut_data import calibrate_fe_to_incident, complex_relative_rms, homogeneous_incident_field, near_pair_taper, pair_distances
import run_harbut_width_sweep as sweep

PROCESSED_FILE = Path("data/processed/three_blob/a0_50k_three_blob_full_processed.npz")
OUTPUT_ROOT = Path("data/processed/three_blob/harbut60")
OUTPUT_FILE = OUTPUT_ROOT / "three_blob_harbut60.npz"

def truth_interpolator(p):
    x=np.asarray(p["truth_x"],float); y=np.asarray(p["truth_y"],float); t=np.asarray(p["true_thickness_m"],float)
    if x.ndim!=1 or y.ndim!=1 or t.shape!=(x.size,y.size):
        raise ValueError(f"Expected x-first truth ({x.size},{y.size}); got {t.shape}")
    interp=RegularGridInterpolator((x,y),t,bounds_error=False,fill_value=DEFAULT_CASE.thickness)
    def f(xx,yy,case=None,variant=None):
        pts=np.column_stack((np.asarray(xx).ravel(),np.asarray(yy).ravel()))
        return interp(pts).reshape(np.asarray(xx).shape)
    return f

def expand_band(raw,sources):
    return np.stack([sweep._expand_axisymmetric(raw[i],sources) for i in range(raw.shape[0])])

def sample(field,gx,gy,centres):
    return np.asarray([field[np.argmin(abs(gx-x)),np.argmin(abs(gy-y))] for x,y in centres],float)

def main():
    OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    with np.load(PROCESSED_FILE,allow_pickle=False) as p:
        freqs=np.asarray(p["frequencies_hz"],float)
        defect=np.asarray(p["defect"],complex)
        band_f=np.asarray(p["band_frequencies_hz"],float)
        defect_band=np.asarray(p["defect_band"],complex)
        array_xy=np.asarray(p["array_xy"],float)
        centres=np.asarray(p["blob_centres_m"],float)
        widths=np.asarray(p["blob_widths_m"],float)
        depths=np.asarray(p["blob_depths_m"],float)
        truth_eval=truth_interpolator(p)
    i60=int(np.argmin(abs(freqs-sweep.HARBUT_FREQUENCY)))
    total_fe=defect[i60]

    hom_dir,hom_stem,hom_acq=sweep._homogeneous_paths()
    hom_raw,hom_sources,hom_xy=sweep._load_exact(hom_dir,hom_stem,hom_acq)
    homogeneous=sweep._expand_axisymmetric(hom_raw,hom_sources)
    hf,hb_raw,hbs,hb_xy=sweep._load_band(hom_dir,hom_stem,hom_acq)
    homogeneous_band=expand_band(hb_raw,hbs)
    if not np.allclose(array_xy,hom_xy,rtol=0,atol=0): raise ValueError("array coordinates differ")
    if band_f.shape != hf.shape:
        raise ValueError(
            f"FFT axes have different sizes: defect={band_f.shape}, homogeneous={hf.shape}"
        )
    max_df=float(np.max(np.abs(band_f-hf))) if band_f.size else 0.0
    if band_f.size > 1:
        df=min(float(np.median(np.diff(band_f))),float(np.median(np.diff(hf))))
        if max_df > 0.25*df:
            raise ValueError(
                f"FFT axes are genuinely misaligned: max difference={max_df:.6g} Hz, "
                f"bin spacing={df:.6g} Hz"
            )
    if max_df > 0.0:
        print(f"FFT-axis numerical mismatch: max {max_df:.6g} Hz (accepted)")

    phase_velocity_band=np.asarray([
        float(np.asarray(gw.velocities(
            f,DEFAULT_CASE.thickness,"A0",**sweep._material_kwargs()
        )[0]))
        for f in band_f
    ])
    cp_brt=float(np.asarray(gw.velocities(
        sweep.TFT_FREQUENCY,DEFAULT_CASE.thickness,"A0",**sweep._material_kwargs()
    )[0]))
    path_distance=pair_distances(array_xy,array_xy)
    start=perf_counter()
    brt_delay=dispersion_corrected_threshold_arrival_times(
        defect_band,
        homogeneous_band,
        band_f,
        path_distance,
        phase_velocity_band,
        reference_phase_velocity=cp_brt,
        sample_dt=DEFAULT_CASE.dt,
        n_time_samples=DEFAULT_CASE.nt,
        threshold=DEFAULT_CASE.brt_arrival_threshold,
    )
    brt_arrival_wall_time_s=perf_counter()-start
    np.fill_diagonal(brt_delay,np.nan)
    finite=brt_delay[np.isfinite(brt_delay)]
    print(
        f"{100*DEFAULT_CASE.brt_arrival_threshold:.0f}% dispersion-corrected "
        f"arrival delay: min={finite.min()*1e6:.2f}, "
        f"median={np.median(finite)*1e6:.2f}, max={finite.max()*1e6:.2f} us "
        f"({brt_arrival_wall_time_s:.3f} s)"
    )

    cp0=float(np.asarray(gw.velocities(sweep.HARBUT_FREQUENCY,DEFAULT_CASE.thickness,"A0",**sweep._material_kwargs())[0]))
    theoretical=homogeneous_incident_field(array_xy,array_xy,sweep.HARBUT_FREQUENCY,cp0)
    dist=pair_distances(array_xy,array_xy)
    cmask=(dist>=sweep.NEAR_OUTER_DISTANCE)&np.isfinite(theoretical)&np.isfinite(homogeneous)
    calibrated,_,alpha=calibrate_fe_to_incident(homogeneous,homogeneous,theoretical,cmask)
    calerr=complex_relative_rms(calibrated,theoretical,cmask)
    taper=near_pair_taper(array_xy,array_xy,inner_distance=sweep.NEAR_INNER_DISTANCE,outer_distance=sweep.NEAR_OUTER_DISTANCE)

    sweep.remaining_thickness_xy=truth_eval
    sweep.TFT_THICKNESS_BOUNDS=(3.5e-3,10.5e-3)
    sweep.MINIMUM_THICKNESS=3.5e-3
    sweep.OUTPUT_ROOT=OUTPUT_ROOT
    result=sweep._run_harbut_case(
        80,total_fe,brt_delay,array_xy,calibrated,theoretical,alpha,taper,calerr,
        brt_threshold_delay=brt_delay,
    )

    gx=np.asarray(result["gx"]); gy=np.asarray(result["gy"]); final=np.asarray(result["final_thickness"])
    xx,yy=np.meshgrid(gx,gy,indexing="ij"); true=truth_eval(xx,yy)
    tc=sample(true,gx,gy,centres); rc=sample(final,gx,gy,centres); recovery=(DEFAULT_CASE.thickness-rc)/depths
    with np.load(result["output_file"],allow_pickle=False) as d:
        np.savez_compressed(OUTPUT_FILE,frequency_hz=np.asarray(sweep.HARBUT_FREQUENCY),gx=gx,gy=gy,true_thickness=true,
            thickness_stages=np.asarray(d["thickness_stages"]),final_thickness=final,analysis_mask=np.asarray(d["analysis_mask"]),
            tft_gx=np.asarray(d["tft_gx"]),tft_gy=np.asarray(d["tft_gy"]),tft_thickness=np.asarray(d["tft_thickness"]),
            tft_delay_s=np.asarray(d["tft_delay_s"]),brt_threshold_delay_s=np.asarray(d["brt_threshold_delay_s"]),
            brt_arrival_wall_time_s=np.asarray(brt_arrival_wall_time_s),
            q_history=np.asarray(d["q_history"]),rmse_history=np.asarray(d["rmse_history"]),
            harbut_wall_time_history_s=np.asarray(d["harbut_wall_time_history_s"]),tft_wall_time_s=np.asarray(d["tft_wall_time_s"]),
            calibration_alpha=np.asarray(alpha),calibration_relative_rms=np.asarray(calerr),
            blob_centres_m=centres,blob_widths_m=widths,blob_depths_m=depths,
            true_blob_centre_thickness_m=tc,reconstructed_blob_centre_thickness_m=rc,recovered_blob_depth_fraction=recovery)
    for i,(a,b,r) in enumerate(zip(tc,rc,recovery),1):
        print(f"blob {i}: true={a*1e3:.3f} mm, reconstructed={b*1e3:.3f} mm, depth recovery={100*r:.1f}%")
    print(f"Saved {OUTPUT_FILE}")

if __name__=="__main__":
    main()
