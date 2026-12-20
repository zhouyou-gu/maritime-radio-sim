"""Reevaluate frequency hopping from saved Sionna channels without ray tracing."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from maritime.hopping import evaluate
from maritime.artifacts import write_json
from maritime.channel_power import exported_band_power, POWER_METRIC


def evaluate_run(run):
    data=dict(np.load(run/"channels.npz",allow_pickle=False))
    manifest=json.loads((run/"viz.json").read_text())
    if str(data.get("power_metric", "")) != POWER_METRIC:
        data["center_path_gain"]=data["path_gain"].copy()
        for i,entry in enumerate(manifest["frames"]):
            frame=json.loads((run/entry["file"]).read_text())
            data["path_gain"][i]=exported_band_power(frame["paths"])
        data["power_metric"]=POWER_METRIC
        np.savez_compressed(run/"channels.npz",**data)
    result=evaluate(data["path_gain"],[43,30,30,30])
    result["power_metric"]=POWER_METRIC
    write_json(run/"hopping.json",result)
    record=json.loads((run/"record.json").read_text())
    record["parameters"]["power_metric"]=POWER_METRIC
    mask=(data["path_gain"]>0)&(data["center_path_gain"]>0)
    record["band_vs_center_max_difference_db"]=float(np.max(np.abs(
        10*np.log10(data["path_gain"][mask]/data["center_path_gain"][mask])))) if mask.any() else 0.
    record["metrics"]={name:{k:v for k,v in value.items() if k not in ("sinr_db","channels")}
                       for name,value in result["algorithms"].items()}
    write_json(run/"record.json",record)
    manifest["parameters"]["power_metric"]=POWER_METRIC
    write_json(run/"viz.json",manifest)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for name in ["shared_fixed","optimized_fixed","adaptive","adaptive_delayed","random_00"]:
        values=np.array([[(-np.inf if v is None else v) for v in row]
                         for row in result["algorithms"][name]["sinr_db"]])
        axes[0].plot(data["time_s"],values.min(axis=1),label=name)
        axes[1].plot(data["time_s"],np.mean(values<0,axis=1))
    axes[0].set_ylabel("weakest UE SINR [dB]");axes[0].legend(fontsize=8)
    axes[1].set_ylabel("UE fraction below 0 dB");axes[1].set_xlabel("time [s]")
    diagnostic=manifest["parameters"]["sea_kind"]=="waves" and not manifest["physical_wave_results_validated"]
    fig.suptitle(run.name+(" — Sionna wave diagnostic" if diagnostic else ""))
    fig.tight_layout();fig.savefig(run/"sinr.png",dpi=150);plt.close(fig)
    print(f"Updated {run.name}: band/center max difference {record['band_vs_center_max_difference_db']:.3f} dB",flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("run",type=Path,nargs="+");args=parser.parse_args()
    for run in args.run:evaluate_run(run)


if __name__=="__main__":main()
