"""Step 2: flat sea check.

A buoy base-station antenna 2 m above a flat sea of sea water and a ship UE
antenna 15 m above it, 50 m to 5 km apart, at 900 MHz. Sionna's path gain
(direct path plus one sea reflection) is compared with the two-ray reference
for vertical and horizontal polarization. Pass: every distance within 1 dB.

Writes results/step2_flat_sea/record.json and path_gain.png.
"""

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
from maritime.common import C, free_space_path_gain_db, link_layout, path_gain_db

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_height_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "distance_min_m": 50.0,
    "distance_max_m": 5000.0,
    "number_of_distances": 200,
    "sea_temperature_c": 20.0,
    "sea_salinity_g_per_kg": 35.0,
    "sea_slab_thickness_m": 10.0,
    "polarizations": ["V", "H"],
    "pass_mark_db": 1.0,
}
OUT = ROOT / "results" / "step2_flat_sea"

link.require_cuda()

p = PARAMETERS
wavelength = C / p["frequency_hz"]
sea, eta = water.sea_material(p["frequency_hz"], p["sea_temperature_c"], p["sea_salinity_g_per_kg"], p["sea_slab_thickness_m"])
buoy, distances, ships = link_layout(p["distance_min_m"], p["distance_max_m"], p["number_of_distances"],
                                     p["buoy_antenna_height_m"], p["ship_antenna_height_m"])

ply = OUT / "meshes" / "sea.ply"
sea_scene.write_ply(ply, *sea_scene.flat_sea_mesh(-p["distance_max_m"], p["distance_max_m"], -1000.0, 1000.0))
meshes = [("sea", ply, sea)]

record = {"parameters": p,
          "sea_radio_material": {"relative_permittivity": sea["relative_permittivity"], "conductivity_s_per_m": sea["conductivity"],
                                 "source": "ITU-R P.527-6 eqs (14)-(27), conductivity from eq (3a)"},
          "distance_m": distances.tolist(), "polarizations": {}}
passed = True
for pol in p["polarizations"]:
    result = link.channel(meshes, buoy, ships, p["frequency_hz"], pol, **link.SINGLE_BOUNCE)
    h_sionna, tau, valid = result.h, result.tau, result.valid
    h_reference, d1, d2 = two_ray.channel(buoy, ships, wavelength, eta, pol)
    # Reflected-minus-direct path length: Sionna's (from float32 delays) against exact.
    tau_sorted = np.sort(np.where(valid, tau, np.nan), axis=-1)
    length_difference_sionna = C * (tau_sorted[:, 1] - tau_sorted[:, 0])
    length_difference_error_mm = 1e3 * (length_difference_sionna - (d2 - d1))

    sionna_db = path_gain_db(h_sionna)
    reference_db = path_gain_db(h_reference)
    difference_db = sionna_db - reference_db
    paths_found = valid.sum(axis=-1)
    worst = float(np.max(np.abs(difference_db)))
    pol_passed = bool(worst <= p["pass_mark_db"] and np.all(paths_found == 2))
    passed &= pol_passed
    record["polarizations"][pol] = {
        "sionna_path_gain_db": sionna_db.tolist(),
        "reference_path_gain_db": reference_db.tolist(),
        "difference_db": difference_db.tolist(),
        "paths_found": paths_found.tolist(),
        "exact_path_length_difference_m": (d2 - d1).tolist(),
        "path_length_difference_error_mm": length_difference_error_mm.tolist(),
        "largest_difference_db": worst,
        "distance_of_largest_difference_m": float(distances[np.argmax(np.abs(difference_db))]),
        "passed": pol_passed,
    }
    print(f"{pol}: paths found per distance {sorted(set(paths_found.tolist()))}, "
          f"largest |Sionna - reference| = {worst:.3f} dB at "
          f"{distances[np.argmax(np.abs(difference_db))]:.0f} m -> {'PASS' if pol_passed else 'FAIL'}")
    for lo, hi in [(50, 500), (500, 2000), (2000, 5001)]:
        band = (distances >= lo) & (distances < hi)
        print(f"   {lo}-{hi} m: path-length-difference error rms {np.sqrt(np.mean(length_difference_error_mm[band] ** 2)):.2f} mm, "
              f"exact difference {np.min((d2 - d1)[band]) * 1e3:.0f}-{np.max((d2 - d1)[band]) * 1e3:.0f} mm, "
              f"max |path gain difference| {np.max(np.abs(difference_db[band])):.3f} dB")

record["passed"] = passed
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "record.json").write_text(json.dumps(record, indent=1))

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=[3, 1])
for pol, color in zip(p["polarizations"], ["tab:blue", "tab:orange"]):
    r = record["polarizations"][pol]
    top.plot(distances, r["reference_path_gain_db"], color=color, lw=2.5, alpha=0.4, label=f"{pol}: two-ray reference")
    top.plot(distances, r["sionna_path_gain_db"], color=color, lw=1, ls="--", label=f"{pol}: Sionna")
    bottom.plot(distances, r["difference_db"], color=color, label=pol)
top.plot(distances, free_space_path_gain_db(distances, wavelength), color="gray", lw=1, ls=":", label="direct path only")
top.set_ylabel("path gain [dB]")
top.set_title("Flat sea check: buoy 2 m, ship 15 m, 900 MHz, sea water 20 °C, 35 g/kg")
top.legend(fontsize=8)
bottom.axhspan(-p["pass_mark_db"], p["pass_mark_db"], color="green", alpha=0.1)
bottom.set_ylabel("Sionna − reference [dB]")
bottom.set_xlabel("distance [m]")
bottom.set_xscale("log")
for ax in (top, bottom):
    ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "path_gain.png", dpi=150)
print("PASS" if passed else "FAIL")
sys.exit(0 if passed else 1)
