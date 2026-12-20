"""Step 4: material effect on a flat sea (hypothesis H3).

Same link as step 2: buoy antenna 2 m, ship antenna 15 m, 50 m to 5 km, 900 MHz,
V and H. The sea surface is given, in turn:
  - sea water at 20 degC, 35 g/kg (the baseline, as in step 2);
  - a perfect conductor (permittivity 1, conductivity 1e7 S/m);
  - fresh water at 20 degC (ITU-R P.527-6 with salinity 0);
  - sea water at every temperature in {0, 10, 20, 30} degC and salinity in
    {10, 20, 30, 35, 40} g/kg (ITU-R P.527-6).
Each Sionna run is also compared with the two-ray reference for the same
material. Each material's path gain minus the baseline's is reported per
distance band next to the step 2 precision floor for that band.

H3 holds if the perfect conductor differs from sea water by more than 1 dB
somewhere in the range, and every salinity/temperature case stays within
1 dB of the baseline everywhere.

Writes results/step4_material/record.json and material.png.
"""

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maritime import link, two_ray, water
from maritime import scene as sea_scene
from maritime.common import C, PrecisionFloor, free_space_path_gain_db, link_layout, path_gain_db

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_height_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "distance_min_m": 50.0,
    "distance_max_m": 5000.0,
    "number_of_distances": 200,
    "slab_thickness_m": 10.0,
    "baseline_sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0},
    "fresh_water_temperature_c": 20.0,
    "sweep_temperatures_c": [0.0, 10.0, 20.0, 30.0],
    "sweep_salinities_g_per_kg": [10.0, 20.0, 30.0, 35.0, 40.0],
    "perfect_conductor": {"relative_permittivity": 1.0, "conductivity": 1e7},
    "distance_bands_m": [[50, 500], [500, 2000], [2000, 5001]],
    "polarizations": ["V", "H"],
    "effect_threshold_db": 1.0,
}
OUT = ROOT / "results" / "step4_material"
STEP2_RECORD = ROOT / "results" / "step2_flat_sea" / "record.json"

link.require_cuda()
p = PARAMETERS
f = p["frequency_hz"]
wavelength = C / f
buoy, distances, ships = link_layout(p["distance_min_m"], p["distance_max_m"], p["number_of_distances"],
                                     p["buoy_antenna_height_m"], p["ship_antenna_height_m"])
ply = OUT / "meshes" / "sea.ply"
sea_scene.write_ply(ply, *sea_scene.flat_sea_mesh(-p["distance_max_m"], p["distance_max_m"], -1000.0, 1000.0))
bands = [(distances >= lo) & (distances < hi) for lo, hi in p["distance_bands_m"]]

precision_floor = PrecisionFloor(STEP2_RECORD)
floor = {pol: [precision_floor.over(pol, lo, hi) for lo, hi in p["distance_bands_m"]] for pol in p["polarizations"]}


def water_material(temperature_c, salinity):
    return water.sea_material(f, temperature_c, salinity, p["slab_thickness_m"])


materials = {}
base = p["baseline_sea"]
materials["sea water 20 degC 35 g/kg (baseline)"] = water_material(base["temperature_c"], base["salinity_g_per_kg"])
materials["perfect conductor"] = ({**p["perfect_conductor"], "thickness": p["slab_thickness_m"]}, np.inf)
materials[f"fresh water {p['fresh_water_temperature_c']:g} degC"] = water_material(p["fresh_water_temperature_c"], 0.0)
for t, s in itertools.product(p["sweep_temperatures_c"], p["sweep_salinities_g_per_kg"]):
    materials[f"sea water {t:g} degC {s:g} g/kg"] = water_material(t, s)
baseline_name = next(iter(materials))

record = {"parameters": p, "distance_m": distances.tolist(),
          "precision_floor_db_by_band": floor, "materials": {}}
path_gain = {}
for name, (material, eta) in materials.items():
    record["materials"][name] = {"relative_permittivity": material["relative_permittivity"],
                                 "conductivity_s_per_m": material["conductivity"]}
    for pol in p["polarizations"]:
        result = link.channel([("sea", ply, material)], buoy, ships, f, pol, **link.SINGLE_BOUNCE)
        h_reference, _, _ = two_ray.channel(buoy, ships, wavelength, eta, pol)
        path_gain[name, pol] = path_gain_db(result.h)
        record["materials"][name][pol] = {
            "sionna_path_gain_db": path_gain[name, pol].tolist(),
            "largest_difference_from_two_ray_reference_db":
                float(np.max(np.abs(path_gain[name, pol] - path_gain_db(h_reference)))),
            "paths_found": sorted(set(result.valid.sum(axis=-1).tolist())),
        }

print("Largest |path gain - baseline| [dB] per distance band "
      + ", ".join(f"{lo}-{hi} m" for lo, hi in p["distance_bands_m"]) + "; precision floor in brackets")
for name in materials:
    for pol in p["polarizations"]:
        change = path_gain[name, pol] - path_gain[baseline_name, pol]
        by_band = [float(np.max(np.abs(change[b]))) for b in bands]
        record["materials"][name][pol]["largest_change_from_baseline_db_by_band"] = by_band
        record["materials"][name][pol]["change_from_baseline_db"] = change.tolist()
        if name == baseline_name:
            continue
        cells = "  ".join(f"{v:6.2f} [{fl:.2f}]" for v, fl in zip(by_band, floor[pol]))
        check = record["materials"][name][pol]["largest_difference_from_two_ray_reference_db"]
        print(f"  {name:36s} {pol}: {cells}   (Sionna vs two-ray for this material: {check:.2f} dB)")

threshold = p["effect_threshold_db"]
pec_changes = [c for pol in p["polarizations"]
               for c, fl in zip(record["materials"]["perfect conductor"][pol]["largest_change_from_baseline_db_by_band"], floor[pol])
               if c > max(threshold, fl)]
sweep_names = [n for n in materials if n.startswith("sea water") and n != baseline_name]
sweep_largest = max(max(record["materials"][n][pol]["largest_change_from_baseline_db_by_band"])
                    for n in sweep_names for pol in p["polarizations"])
record["h3"] = {
    "perfect_conductor_differs_by_more_than_threshold_somewhere": bool(pec_changes),
    "largest_salinity_temperature_change_db": sweep_largest,
    "salinity_temperature_within_threshold_everywhere": bool(sweep_largest <= threshold),
}
record["h3"]["holds"] = bool(record["h3"]["perfect_conductor_differs_by_more_than_threshold_somewhere"]
                             and record["h3"]["salinity_temperature_within_threshold_everywhere"])
print(f"H3: perfect conductor differs by > {threshold} dB somewhere: {record['h3']['perfect_conductor_differs_by_more_than_threshold_somewhere']}; "
      f"largest salinity/temperature change {sweep_largest:.2f} dB -> H3 {'holds' if record['h3']['holds'] else 'rejected'}")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "record.json").write_text(json.dumps(record, indent=1))

fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, height_ratios=[3, 2])
fresh_name = f"fresh water {p['fresh_water_temperature_c']:g} degC"
for col, pol in enumerate(p["polarizations"]):
    top, bottom = axes[0, col], axes[1, col]
    for name, style in [(baseline_name, dict(color="tab:blue", lw=2)),
                        ("perfect conductor", dict(color="black", lw=1, ls="--")),
                        (fresh_name, dict(color="tab:green", lw=1, ls="-."))]:
        top.plot(distances, path_gain[name, pol], label=name, **style)
    top.plot(distances, free_space_path_gain_db(distances, wavelength), color="gray", lw=1, ls=":", label="direct path only")
    top.set_title(f"{pol} polarization: buoy 2 m, ship 15 m, 900 MHz")
    top.set_ylabel("path gain [dB]")
    changes = np.array([path_gain[n, pol] - path_gain[baseline_name, pol] for n in sweep_names])
    bottom.fill_between(distances, changes.min(axis=0), changes.max(axis=0), color="tab:blue", alpha=0.3,
                        label="sea water 0-30 degC, 10-40 g/kg")
    bottom.plot(distances, path_gain[fresh_name, pol] - path_gain[baseline_name, pol], color="tab:green", ls="-.", label=fresh_name)
    bottom.axhspan(-threshold, threshold, color="green", alpha=0.08)
    bottom.set_ylim(-6, 6)
    bottom.set_ylabel("change from baseline [dB]")
    bottom.set_xlabel("distance [m]")
    for ax in (top, bottom):
        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "material.png", dpi=150)
