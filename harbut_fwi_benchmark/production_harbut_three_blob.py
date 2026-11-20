"""Three-defect configuration for the shared HARBUT production implementation."""
from pathlib import Path
from time import perf_counter
import numpy as np
from harbut import guided_wave as gw
from harbut_fwi_benchmark.arrival_times import dispersion_corrected_threshold_arrival_times
from harbut_fwi_benchmark.case import DEFAULT_CASE, THREE_BLOB_DEFINITIONS, three_blob_thickness_xy
from harbut_fwi_benchmark.measurements import load_measurements
from harbut_fwi_benchmark.fwi_data import calibrate_homogeneous_paths
from harbut_fwi_benchmark.harbut_data import complex_relative_rms, homogeneous_incident_field, near_pair_taper, pair_distances
from harbut_fwi_benchmark import production_harbut

MEASUREMENT_FILE = Path("data/measurements/three_blob.npz")
OUTPUT_ROOT = Path("data/processed/three_blob/harbut60")
OUTPUT_FILE = OUTPUT_ROOT / "three_blob_harbut60.npz"

def sample(field,gx,gy,centres):
    return np.asarray([field[np.argmin(abs(gx-x)),np.argmin(abs(gy-y))] for x,y in centres],float)

def run_full_acquisition(measurement, truth_evaluator, output_root, *, width_mm, depth_m):
    """Run the full 256-source HARBUT configuration used for the three-blob case."""
    output_root.mkdir(parents=True, exist_ok=True)
    total_fe=measurement.exact_at([production_harbut.HARBUT_FREQUENCY])[0]
    band_f=measurement.band_frequencies_hz
    defect_band=measurement.expanded_band()
    array_xy=measurement.array_xy_m

    hom=load_measurements(Path("data/measurements/homogeneous.npz"))
    homogeneous=hom.exact_at([production_harbut.HARBUT_FREQUENCY])[0]
    hf=hom.band_frequencies_hz
    homogeneous_band=hom.expanded_band()
    hom_xy=hom.array_xy_m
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
            f,DEFAULT_CASE.thickness,"A0",**production_harbut._material_kwargs()
        )[0]))
        for f in band_f
    ])
    cp_brt=float(np.asarray(gw.velocities(
        production_harbut.TFT_FREQUENCY,DEFAULT_CASE.thickness,"A0",**production_harbut._material_kwargs()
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

    cp0=float(np.asarray(gw.velocities(production_harbut.HARBUT_FREQUENCY,DEFAULT_CASE.thickness,"A0",**production_harbut._material_kwargs())[0]))
    theoretical=homogeneous_incident_field(array_xy,array_xy,production_harbut.HARBUT_FREQUENCY,cp0)
    taper=near_pair_taper(array_xy,array_xy,inner_distance=production_harbut.NEAR_INNER_DISTANCE,outer_distance=production_harbut.NEAR_OUTER_DISTANCE)
    calibrated, calibrated_total, q, valid = calibrate_homogeneous_paths(
        homogeneous, total_fe, theoretical, taper > 0
    )
    calerr = complex_relative_rms(calibrated, theoretical, valid)

    result=production_harbut._run_harbut_case(
        width_mm,calibrated_total,brt_delay,array_xy,calibrated,theoretical,q,valid,taper,calerr,
        defect_depth=depth_m,
        truth_evaluator=truth_evaluator,
        output_root=output_root,
        minimum_thickness=3.5e-3,
        tft_thickness_bounds=(3.5e-3,10.5e-3),
        brt_threshold_delay=brt_delay,
    )

    return result, brt_arrival_wall_time_s


def run_three_blob():
    truth_eval = three_blob_thickness_xy
    result, brt_arrival_wall_time_s = run_full_acquisition(
        load_measurements(MEASUREMENT_FILE),
        lambda x, y, _case, variant: truth_eval(x, y),
        OUTPUT_ROOT,
        width_mm=80,
        depth_m=4e-3,
    )
    blobs = np.asarray(THREE_BLOB_DEFINITIONS, float)
    centres, widths, depths = blobs[:, :2], blobs[:, 2], blobs[:, 3]

    gx=np.asarray(result["gx"]); gy=np.asarray(result["gy"]); final=np.asarray(result["final_thickness"])
    xx,yy=np.meshgrid(gx,gy,indexing="ij"); true=truth_eval(xx,yy)
    tc=sample(true,gx,gy,centres); rc=sample(final,gx,gy,centres); recovery=(DEFAULT_CASE.thickness-rc)/depths
    with np.load(result["output_file"],allow_pickle=False) as d:
        np.savez_compressed(OUTPUT_FILE,frequency_hz=np.asarray(production_harbut.HARBUT_FREQUENCY),gx=gx,gy=gy,true_thickness=true,
            thickness_stages=np.asarray(d["thickness_stages"]),final_thickness=final,analysis_mask=np.asarray(d["analysis_mask"]),
            tft_gx=np.asarray(d["tft_gx"]),tft_gy=np.asarray(d["tft_gy"]),tft_thickness=np.asarray(d["tft_thickness"]),
            tft_delay_s=np.asarray(d["tft_delay_s"]),brt_threshold_delay_s=np.asarray(d["brt_threshold_delay_s"]),
            brt_arrival_wall_time_s=np.asarray(brt_arrival_wall_time_s),
            q_history=np.asarray(d["q_history"]),rmse_history=np.asarray(d["rmse_history"]),
            harbut_wall_time_history_s=np.asarray(d["harbut_wall_time_history_s"]),tft_wall_time_s=np.asarray(d["tft_wall_time_s"]),
            calibration_factor=d["calibration_factor"],calibration_valid=d["calibration_valid"],
            calibration_relative_rms=d["calibration_relative_rms"],
            blob_centres_m=centres,blob_widths_m=widths,blob_depths_m=depths,
            true_blob_centre_thickness_m=tc,reconstructed_blob_centre_thickness_m=rc,recovered_blob_depth_fraction=recovery)
    for i,(a,b,r) in enumerate(zip(tc,rc,recovery),1):
        print(f"blob {i}: true={a*1e3:.3f} mm, reconstructed={b*1e3:.3f} mm, depth recovery={100*r:.1f}%")
    print(f"Saved {OUTPUT_FILE}")
