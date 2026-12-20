"""Run one 3D coastal experiment, then compare hopping on its saved channels.

Example: python scripts/study_network.py --frequency-mhz 450 --case moving_waves
No radio result is fabricated or replaced when the wave checks fail.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from maritime import link, hopping
from maritime.channel_power import exported_band_power, POWER_METRIC
from maritime.network import CoastalNetwork,SOLVER
from maritime.waves import DirectionalSea,WaveParameters
from maritime.artifacts import write_json,write_heights,grid_record,body_geometry

CASES={"stationary":("flat",False,False),"travelling":("flat",True,False),
       "moving_flat":("flat",True,True),"moving_waves":("waves",True,True)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--frequency-mhz",type=float,default=450.)
    parser.add_argument("--polarization",choices=["V","H"],default="V")
    parser.add_argument("--case",choices=list(CASES),default="moving_waves")
    parser.add_argument("--height",type=float,default=1.)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--duration",type=float,default=60.)
    parser.add_argument("--spacing",type=float,default=4.)
    parser.add_argument("--samples",type=int,default=1000000)
    parser.add_argument("--output-root",type=Path,default=ROOT/"results/network")
    parser.add_argument("--probe-record",type=Path,default=ROOT/"results/network_probe/record.json")
    args=parser.parse_args()
    link.require_cuda()
    probe=json.loads(args.probe_record.read_text())
    if "coastal_probe" not in probe:raise ValueError("The bounded coastal GPU probe must finish first")
    sea_kind,travel,motion=CASES[args.case]
    name=f"{args.frequency_mhz:g}MHz_{args.polarization}_{args.case}_H{args.height:g}_seed{args.seed}"
    out=args.output_root/name;out.mkdir(parents=True,exist_ok=True)
    sea=DirectionalSea(WaveParameters(significant_height_m=args.height,seed=args.seed))
    frequencies=args.frequency_mhz*1e6+np.array([-200e3,0.,200e3])
    network=CoastalNetwork(out/"meshes",sea,frequencies[1],args.polarization,args.spacing,sea_kind)
    times=np.arange(int(round(args.duration/.1)))*.1
    if len(times)<3:raise ValueError("At least one three-slot hopping period is required")
    parameters={"frequency_hz":frequencies.tolist(),"polarization":args.polarization,"case":args.case,
                "sea_kind":sea_kind,"travel":travel,"wave_motion":motion,"wave":sea.record(),
                "duration_s":args.duration,"slot_s":.1,"bandwidth_hz":180e3,"channel_spacing_hz":200e3,
                "power_metric":POWER_METRIC,"receiver_temperature_k":290.,"receiver_noise_figure_db":7.,"mesh_spacing_m":args.spacing,
                "nodes":network.nodes,"solver":{**SOLVER,"samples_per_src":args.samples,"seed":42},
                "land_material":{"relative_permittivity":4.,"conductivity":.005,"thickness":10.,"source":"Synthetic study assumption"}}
    valid_wave=bool(probe["physical_wave_results_validated"])
    limitations=["Synthetic coast and linear nonbreaking waves; no surf, wakes, ground wave, earth curvature, or atmospheric ducts",
        "Vessel motion is quasi-static surface fitting, not a hydrodynamic response model",
        "Doppler includes antenna motion only; deforming sea and rotating-body Doppler are not claimed",
        "Radio maps sum path powers; exact UE links include phase cancellation",
        "Experimental channels; no claim of standards-compliant operation at these frequencies",
        "All cells transmit independent full-power downlink signals every slot; no traffic, backhaul, or throughput model"]
    if sea_kind=="waves" and not valid_wave:limitations.insert(0,"WAVE RADIO CHECKS FAILED: Sionna diagnostic only; not validated maritime coverage or interference")
    manifest={"schema":"maritime-network-v1","name":name,"status":"running","parameters":parameters,
              "grid":grid_record(network),"cell_ids":network.solver.cell_ids,"ue_ids":network.solver.ue_ids,
              "limitations":limitations,"physical_wave_results_validated":valid_wave,
              "frames":[],"maps":[],"hopping":None}
    write_json(out/"viz.json",manifest)
    gain=np.zeros((len(times),3,4,8)); complex_channel=np.zeros(gain.shape,dtype=np.complex128);center_gain=np.zeros_like(gain)
    counts=np.zeros(gain.shape,dtype=np.int32)
    start=time.perf_counter();elapsed=[];export_error=0.
    for index,t in enumerate(times):
        tick=time.perf_counter();poses=network.snapshot(float(t),travel,motion)
        exported=[]
        for f,frequency in enumerate(frequencies):
            network.set_frequency(float(frequency))
            r=network.solver.solve(**SOLVER,samples_per_src=args.samples,max_num_paths_per_src=args.samples,seed=42)
            center_gain[index,f]=np.abs(r.h)**2;complex_channel[index,f]=r.h;counts[index,f]=r.valid.sum(axis=-1)
            paths=r.viewer_paths();exported.append(paths)
            for c,row in enumerate(paths):
                for u,pp in enumerate(row):
                    total=sum(complex(p["coefficient_real"],p["coefficient_imag"]) for p in pp)
                    amplitude=sum(abs(complex(p["coefficient_real"],p["coefficient_imag"])) for p in pp)
                    if amplitude:export_error=max(export_error,float(abs(total-r.h[c,u])/amplitude))
        gain[index]=exported_band_power(exported)
        # Geometry is shared across carrier-frequency experiments with identical waves.
        asset=f"assets/{sea_kind}_H{args.height:g}_seed{args.seed}_dx{args.spacing:g}_{index:04d}.f32.gz"
        if sea_kind=="flat":asset="assets/flat.f32.gz"
        asset_path=args.output_root/asset
        if not asset_path.exists():write_heights(asset_path,network.vertices[:,2])
        frame={"time_s":float(t),"height_file":"../"+asset,"poses":poses,
               "bodies":body_geometry(network),"paths":exported,"path_gain":center_gain[index].tolist(),
               "path_counts":counts[index].tolist()}
        filename=f"frames/{index:04d}.json";write_json(out/filename,frame)
        manifest["frames"].append({"time_s":float(t),"file":filename})
        write_json(out/"viz.json",manifest)
        elapsed.append(time.perf_counter()-tick)
        if index%10==0:print(f"{name}: {index+1}/{len(times)} snapshots, {time.perf_counter()-start:.1f}s, last {elapsed[-1]:.2f}s",flush=True)
    network.set_frequency(float(frequencies[1]))
    # Maps at first and last measured scene, both UE heights. Fixed samples and seed recorded.
    for t in [float(times[0]),float(times[-1])]:
        network.snapshot(t,travel,motion)
        for height in [2.,15.]:
            values=network.radio_map(height,samples=args.samples)
            entry={"time_s":t,"height_m":height,"metric":"power_sum_path_gain","gain":values.tolist(),
                   "center_m":[2500,0,height],"size_m":[5000,1800],"cell_size_m":100,
                   "samples_per_tx":args.samples,"seed":42,"receiver":"ideal isotropic total polarization power"}
            filename=f"maps/{t:.1f}_{height:g}.json";write_json(out/filename,entry)
            manifest["maps"].append({"file":filename,"time_s":t,"height_m":height})
    np.savez_compressed(out/"channels.npz",time_s=times,frequency_hz=frequencies,path_gain=gain,
                        complex_channel=complex_channel,path_counts=counts,center_path_gain=center_gain,power_metric=POWER_METRIC,
                        cell_ids=network.solver.cell_ids,ue_ids=network.solver.ue_ids)
    result=hopping.evaluate(gain,[43,30,30,30]);write_json(out/"hopping.json",result)
    # Mean linear SINR first, converted to dB only for presentation.
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for name_algorithm in ["shared_fixed","optimized_fixed","adaptive","adaptive_delayed","random_00"]:
        values=np.asarray([[(-np.inf if value is None else value) for value in row]
                           for row in result["algorithms"][name_algorithm]["sinr_db"]],dtype=float)
        axes[0].plot(times,np.min(values,axis=1),label=name_algorithm)
        axes[1].plot(times,np.mean(values<0,axis=1))
    axes[0].set_ylabel("weakest UE SINR [dB]");axes[0].legend(fontsize=8)
    axes[1].set_ylabel("UE fraction below 0 dB");axes[1].set_xlabel("time [s]")
    fig.suptitle(name+(" — Sionna wave diagnostic" if sea_kind=="waves" and not valid_wave else ""))
    fig.tight_layout();fig.savefig(out/"sinr.png",dpi=150);plt.close(fig)
    record={"parameters":parameters,"limitations":limitations,"physical_wave_results_validated":valid_wave,
            "passed":bool(export_error<1e-5 and (sea_kind!="waves" or valid_wave)),
            "instrumentation_passed":bool(export_error<1e-5),"exported_path_amplitude_relative_error":export_error,
            "elapsed_s":time.perf_counter()-start,"snapshot_seconds_median":float(np.median(elapsed)),
            "peak_host_memory_gb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
            "channel_shape":list(gain.shape),"channel_axes":["time","frequency","cell","UE"],
            "metrics":{name:{k:v for k,v in value.items() if k not in ("sinr_db","channels")} for name,value in result["algorithms"].items()}}
    write_json(out/"record.json",record)
    manifest.update(status="done",hopping="hopping.json",record="record.json")
    write_json(out/"viz.json",manifest)
    print(f"Finished {out.name}: {record['elapsed_s']:.1f}s, peak {record['peak_host_memory_gb']:.2f} GB",flush=True)


if __name__=="__main__":main()
