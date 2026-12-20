"""Frequency checks and physical-size diagnostics; leaves the original step 2 intact."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from maritime import link, scene, water, two_ray
from maritime.common import C, link_layout, path_gain_db


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"results/lower_frequencies")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    link.require_cuda()
    buoy, distances, ships = link_layout(50, 5000, 200, 2, 15)
    sea_path = args.output/"meshes/sea.ply"
    scene.write_ply(sea_path, *scene.flat_sea_mesh(-5000, 5000, -1000, 1000))
    record = {"parameters": {"frequencies_hz": [160e6,450e6,900e6], "polarizations": ["V","H"],
              "distance_m": distances.tolist(), "antenna_heights_m": [2,15], "pass_mark_db": 1.,
              "sea_temperature_c":20.,"sea_salinity_g_per_kg":35., "samples_per_src":1000000},
              "checks": [], "hulls": [], "passed": True}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for j, frequency in enumerate(record["parameters"]["frequencies_hz"]):
        material, eta = water.sea_material(frequency,20,35,10)
        for pol in ["V","H"]:
            r = link.channel([("sea",sea_path,material)], buoy, ships, frequency, pol, **link.SINGLE_BOUNCE)
            reference,direct,reflected = two_ray.channel(buoy,ships,C/frequency,eta,pol)
            gain,ref = path_gain_db(r.h),path_gain_db(reference)
            error = gain-ref; counts=r.valid.sum(axis=-1)
            delays=np.sort(np.where(r.valid,r.tau,np.nan),axis=-1)
            length_error=(C*(delays[:,1]-delays[:,0])-(reflected-direct))*1000
            passed=bool(np.all(counts==2) and np.max(np.abs(error))<=1)
            record["passed"] &= passed
            entry=dict(frequency_hz=frequency,polarization=pol,sea_material=material,
                       sionna_path_gain_db=gain.tolist(),reference_path_gain_db=ref.tolist(),
                       difference_db=error.tolist(),paths_found=counts.tolist(),
                       path_length_difference_error_mm=length_error.tolist(),
                       precision_floor_db=float(np.max(np.abs(error))),passed=passed)
            record["checks"].append(entry)
            axes[0,j].semilogx(distances,gain,label=f"Sionna {pol}")
            axes[0,j].semilogx(distances,ref,":",alpha=.6)
            axes[1,j].semilogx(distances,error,label=pol)
            print(f'{frequency/1e6:g} MHz {pol}: {entry["precision_floor_db"]:.4f} dB, pass={passed}',flush=True)
            for distance in [100.,300.,1000.,3000.]:
                tx=np.array([0.,0.,2.]);rx=np.array([[distance,0.,15.]])
                base=link.channel([("sea",sea_path,material)],tx,rx,frequency,pol,**link.SINGLE_BOUNCE)
                float_path=args.output/"meshes/float.ply"; hull_path=args.output/"meshes/hull.ply"
                scene.write_ply(float_path,*scene.cylinder_mesh([0,0,0],[0,0,1],1,-1,.5))
                scene.write_ply(hull_path,*scene.box_mesh([distance,0,1],[40,10,8]))
                metal={"relative_permittivity":1.,"conductivity":1e7,"thickness":.01}
                r2=link.channel([("sea",sea_path,material),("float",float_path,metal),("hull",hull_path,metal)],
                                tx,rx,frequency,pol,**{**link.SINGLE_BOUNCE,"max_depth":3})
                record["hulls"].append(dict(frequency_hz=frequency,polarization=pol,distance_m=distance,
                    gain_change_db=float(path_gain_db(r2.h)[0]-path_gain_db(base.h)[0]),
                    paths_found=int(r2.valid.sum()),buoy_diameter_wavelengths=2*frequency/C,
                    hull_length_wavelengths=40*frequency/C,
                    interpretation="Numerical sensitivity only; no full-wave validation of small-object scattering"))
        axes[0,j].set_title(f"{frequency/1e6:g} MHz");axes[0,j].legend()
        axes[1,j].axhspan(-1,1,color="green",alpha=.1);axes[1,j].set_xlabel("distance [m]")
    axes[0,0].set_ylabel("path gain [dB]");axes[1,0].set_ylabel("Sionna - reference [dB]")
    fig.tight_layout();fig.savefig(args.output/"frequency_checks.png",dpi=150)
    (args.output/"record.json").write_text(json.dumps(record,indent=2,allow_nan=False))
    return 0 if record["passed"] else 1


if __name__=="__main__": sys.exit(main())
