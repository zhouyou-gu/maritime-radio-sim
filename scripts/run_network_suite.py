"""Bounded-memory experiment suite; every experiment is a fresh process.

The small GPU probe is required, including its measured peak memory. A failed
physical wave check is explicitly retained and does not prevent diagnostic runs.
Completed runs with the exact declared settings are reused unless --rerun is set.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from maritime.artifacts import write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--duration",type=float,default=60.)
    parser.add_argument("--samples",type=int,default=1000000)
    parser.add_argument("--spacing",type=float,default=4.)
    parser.add_argument("--rerun",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--smoke",action="store_true",help="One 0.3-second run for instrumentation, not the 60-second study")
    args=parser.parse_args()
    probe=json.loads((ROOT/"results/network_probe/record.json").read_text())
    measured=probe["coastal_probe"]["peak_host_memory_gb"]
    with open('/proc/meminfo') as f:mem=dict((l.split(':')[0],int(l.split()[1])) for l in f)
    capacity=int((mem['MemAvailable']/1024**2-4)/max(3.,3*measured))
    if capacity < 1:raise RuntimeError("Insufficient free host memory for measured probe with safety margin")
    workers=max(1,min(args.workers,capacity))
    # Main matrix; contrast H in the low-frequency study, V for the network.
    jobs=[(f,c,1.,0) for f in [450,160,900] for c in ["moving_waves","moving_flat","stationary","travelling"]]
    jobs += [(450,c,h,s) for h,s in [(.5,0),(2.,0),(1.,1),(1.,2)] for c in ["moving_waves","moving_flat"]]
    if args.smoke:jobs=jobs[:1];args.duration=.3
    folder=ROOT/"results/network";folder.mkdir(parents=True,exist_ok=True)
    catalog={"default":"450MHz_V_moving_waves_H1_seed0","runs":[],"status":"running","failures":[]}
    env={**os.environ,"OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4"}
    pending=[]
    for frequency,case,height,seed in jobs:
        name=f"{frequency:g}MHz_V_{case}_H{height:g}_seed{seed}"
        record_path=folder/name/"record.json"
        complete=False
        if record_path.exists() and not args.rerun:
            record=json.loads(record_path.read_text());p=record["parameters"]
            complete=(record.get("instrumentation_passed",False) and p["duration_s"]==args.duration
                      and p["solver"]["samples_per_src"]==args.samples and p["mesh_spacing_m"]==args.spacing)
        catalog["runs"].append(name);write_json(folder/"catalog.json",catalog)
        if complete:print(f"Reusing completed {name}",flush=True);continue
        command=[sys.executable,str(ROOT/"scripts/study_network.py"),"--frequency-mhz",str(frequency),"--case",case,
                 "--height",str(height),"--seed",str(seed),"--duration",str(args.duration),
                 "--samples",str(args.samples),"--spacing",str(args.spacing)]
        pending.append((name,command))
    print(f"Using {workers} workers, {max(3.,3*measured):.1f} GB budget each plus 4 GB free margin",flush=True)
    active=[]
    try:
        while pending or active:
            while pending and len(active)<workers:
                name,command=pending.pop(0);log=(folder/(name+".log")).open("w")
                process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                active.append((name,process,log));print("Running "+name,flush=True)
            for name,process,log in active[:]:
                code=process.poll()
                if code is None:continue
                log.close();active.remove((name,process,log))
                if code:
                    catalog["status"]="failed";catalog["failures"].append({"run":name,"exit_code":code})
                    write_json(folder/"catalog.json",catalog)
                    raise RuntimeError(f"Experiment failed: {name}; see its log")
                print((folder/(name+".log")).read_text().splitlines()[-1],flush=True)
            if active:time.sleep(2)
    finally:
        for _,process,log in active:
            process.terminate();process.wait();log.close()
    # Reevaluate legacy centre-frequency caches using the saved path coefficients.
    from evaluate_hopping import evaluate_run
    from maritime.channel_power import POWER_METRIC
    for name in catalog["runs"]:
        record=json.loads((folder/name/"record.json").read_text())
        if record["parameters"].get("power_metric")!=POWER_METRIC:
            evaluate_run(folder/name)
    catalog["status"]="done";write_json(folder/"catalog.json",catalog)


if __name__=="__main__":main()
