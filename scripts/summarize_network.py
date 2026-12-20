"""Aggregate completed experiments without mixing diagnostic waves and controls."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from maritime.artifacts import write_json


def worst(values):
    return None if any(v is None for v in values) else min(values)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--folder",type=Path,default=ROOT/"results/network");args=parser.parse_args()
    catalog=json.loads((args.folder/"catalog.json").read_text());rows=[]
    for name in catalog["runs"]:
        path=args.folder/name/"record.json"
        if not path.exists():continue
        record=json.loads(path.read_text());p=record["parameters"];metrics=record["metrics"]
        row={"run":name,"case":p["case"],"frequency_mhz":p["frequency_hz"][1]/1e6,
             "duration_s":p["duration_s"],"physical_wave_results_validated":record["physical_wave_results_validated"],
             "instrumentation_passed":record["instrumentation_passed"],"algorithms":{}}
        for method,m in metrics.items():
            row["algorithms"][method]={"worst_ue_fifth_percentile_db":worst(m["fifth_percentile_sinr_db"]),
                                       "mean_fraction_below_0_db":float(np.mean(m["fraction_below_0_db"]))}
        rows.append(row)
    write_json(args.folder/"summary.json",{"status":catalog["status"],"completed_runs":len(rows),"runs":rows,
        "interpretation":"Wave results failed physical validation and quantify Sionna behavior only. Improvement is not assumed."})
    fig,axes=plt.subplots(2,1,figsize=(14,10),sharex=True)
    methods=["shared_fixed","optimized_fixed","adaptive","adaptive_delayed"]
    for j,method in enumerate(methods):
        x=np.arange(len(rows))+(j-1.5)*.2
        values=[r["algorithms"][method]["worst_ue_fifth_percentile_db"] for r in rows]
        axes[0].bar(x,[np.nan if v is None else v for v in values],width=.19,label=method)
        axes[1].bar(x,[r["algorithms"][method]["mean_fraction_below_0_db"] for r in rows],width=.19)
    axes[0].set_ylabel("Worst UE fifth-percentile SINR [dB]");axes[0].legend(ncol=2)
    axes[1].set_ylabel("Mean UE fraction below 0 dB");axes[1].set_xticks(np.arange(len(rows)),[r["run"] for r in rows],rotation=65,ha="right",fontsize=7)
    fig.suptitle("Maritime downlink comparisons · wave runs are unvalidated Sionna diagnostics")
    fig.tight_layout();fig.savefig(args.folder/"comparison.png",dpi=150)
    print(f"Summarized {len(rows)} experiments; suite status {catalog['status']}")


if __name__=="__main__":main()
