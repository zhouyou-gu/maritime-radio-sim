"""Step 6: buoy motion over a flat sea, Sionna only.

Link as in step 2 (buoy antenna 2 m along the mast above the waterline, ship
antenna 15 m, 50 m to 5 km, 900 MHz, V and H, sea water 20 degC 35 g/kg). The
sea in the scene is flat; the buoy rises, falls, and tilts as it would on a
regular swell running along the link (the step 5 swell model), with
PARAMETERS["snapshots_per_period"] snapshots per period. Caveat: the waves that
move the buoy are not in the scene. Swell heights stop at 2 m, so the antenna
(2 m above the waterline) stays at least 1 m above the flat sea.

Checks, up to 2 km (beyond it the precision floor dominates, and it grows as
the buoy antenna drops into a trough, so differences there are reported, not judged):
- every snapshot matches the two-ray reference for the moved and tilted
  antenna within 1 dB;
- vanishing swell (H 1 mm): Sionna's change of mean power from the flat sea
  matches the two-ray change for the same motion within the step 2 precision
  floor (near the deep nulls a millimetre of motion really does move path gain).
Measured: fading (highest minus lowest snapshot path gain) and change of the
mean power from the flat sea per distance; largest Doppler shift; how much the
tilt alone changes path gain (two-ray, tilted against untilted antenna).

Writes results/step6_buoy_motion/record.json and viz.json (rewritten after
every scenario, for the live viewer).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from maritime import link, two_ray, viz, water
from maritime import scene as sea_scene
from maritime.common import C, PrecisionFloor, link_layout, make_log, mean_power_db, path_gain_db, rounded
from maritime.swell import Swell

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_above_water_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "distance_min_m": 50.0,
    "distance_max_m": 5000.0,
    "number_of_distances": 80,
    "sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0, "slab_thickness_m": 10.0},
    "swell_heights_m": [0.5, 1.0, 2.0],
    "swell_lengths_m": [25.0, 50.0, 100.0],
    "vanishing_swell": {"height_m": 0.001, "length_m": 50.0},
    "snapshots_per_period": 64,
    "nbiot_bandwidth_hz": 180e3,
    "tap_lags": [-2, 4],
    "sea_margin_m": 200.0,
    "sea_half_width_m": 500.0,
    "checked_up_to_m": 2000.0,
    "viewer_3d_ship_distances_m": [100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0],
    "distance_bands_m": [[50, 500], [500, 2000], [2000, 5001]],
    "polarizations": ["V", "H"],
    "pass_mark_db": 1.0,
}
OUT = ROOT / "results" / "step6_buoy_motion"
STEP2_RECORD = ROOT / "results" / "step2_flat_sea" / "record.json"

link.require_cuda()
p = PARAMETERS
f = p["frequency_hz"]
wavelength = C / f
mast = p["buoy_antenna_above_water_m"]
sea_material, eta = water.sea_material(f, p["sea"]["temperature_c"], p["sea"]["salinity_g_per_kg"], p["sea"]["slab_thickness_m"])
still_buoy, distances, ships = link_layout(p["distance_min_m"], p["distance_max_m"], p["number_of_distances"],
                                           mast, p["ship_antenna_height_m"])
buoy_x = still_buoy[0]
sea_x = (buoy_x - p["sea_margin_m"], buoy_x + p["distance_max_m"] + p["sea_margin_m"])
OUT.mkdir(parents=True, exist_ok=True)
sea_ply = OUT / "meshes" / "sea_flat.ply"
sea_scene.write_ply(sea_ply, *sea_scene.flat_sea_mesh(*sea_x, -p["sea_half_width_m"], p["sea_half_width_m"]))
MESHES = [("sea", sea_ply, sea_material)]
log = make_log()
bands = [(distances >= lo) & (distances < hi) for lo, hi in p["distance_bands_m"]]
near = distances <= p["checked_up_to_m"]
viewer_ships = viz.viewer_ship_indices(distances, p["viewer_3d_ship_distances_m"])
precision_floor = PrecisionFloor(STEP2_RECORD)
floor_near = {pol: precision_floor.over(pol, 0.0, p["checked_up_to_m"]) for pol in p["polarizations"]}


def by_band(values):
    values = np.asarray(values)
    return [{"median": round(float(np.median(values[b])), 3), "largest": round(float(np.max(values[b])), 3)} for b in bands]


def snapshot(swell, t, pol):
    """One Sionna solve with its two-ray references; swell None is the buoy at rest on the flat sea."""
    if swell is None:
        antenna, beta, velocity = still_buoy, 0.0, np.zeros(3)
    else:
        _, _, antenna, beta = swell.buoy_pose(t, buoy_x, mast)
        velocity = swell.buoy_velocity(t, buoy_x, mast)
    r = link.channel(MESHES, antenna, ships, f, pol, buoy_orientation=(0.0, beta, 0.0), buoy_velocity=velocity,
                     taps_bandwidth_hz=p["nbiot_bandwidth_hz"], tap_lags=p["tap_lags"], **link.SINGLE_BOUNCE)
    reference = path_gain_db(two_ray.channel(antenna, ships, wavelength, eta, pol, two_ray.rotation_about_y(beta))[0])
    untilted = path_gain_db(two_ray.channel(antenna, ships, wavelength, eta, pol)[0])
    return {"gain": path_gain_db(r.h), "reference": reference, "untilted": untilted,
            "doppler": float(np.max(np.where(r.valid, np.abs(r.doppler_hz), 0))),
            "antenna": antenna, "beta": beta, "paths_found": r.valid.sum(-1),
            "paths": viz.paths(r, viewer_ships), "taps": viz.taps(r, viewer_ships)}


record = {"parameters": p, "distance_m": distances.tolist(),
          "step2_precision_floor_up_to_checked_distance_db": floor_near,
          "flat": {}, "scenarios": {}}
scenarios = [(p["vanishing_swell"]["height_m"], p["vanishing_swell"]["length_m"])] + \
            [(h, l) for l in p["swell_lengths_m"] for h in p["swell_heights_m"]]
live = viz.VizWriter(OUT / "viz.json", title="Step 6: buoy motion over a flat sea", frequency_hz=f,
                     scenarios_total=len(scenarios) * len(p["polarizations"]),
                     tap_bandwidth_hz=p["nbiot_bandwidth_hz"], tap_lags=p["tap_lags"],
                     buoy_x_m=buoy_x, buoy_antenna_above_water_m=mast, ship_antenna_height_m=p["ship_antenna_height_m"],
                     sea=viz.sea(*sea_x, p["sea_half_width_m"]), distance_m=rounded(distances, 1),
                     flat_path_gain_db={}, viewer_ship_indices=viewer_ships)

# The buoy at rest on the flat sea.
passed = True
flat_reference = {}
for pol in p["polarizations"]:
    s = snapshot(None, 0.0, pol)
    flat_reference[pol] = s["reference"]
    record["flat"][pol] = {"sionna_path_gain_db": s["gain"].tolist(),
                           "largest_difference_from_two_ray_db": float(np.max(np.abs(s["gain"] - s["reference"])))}
    live["flat_path_gain_db"][pol] = viz.db_values(s["gain"], 1)
    log(f"flat, buoy still, {pol}: paths {sorted(set(s['paths_found'].tolist()))}, "
        f"largest |Sionna - two-ray| {record['flat'][pol]['largest_difference_from_two_ray_db']:.3f} dB")
live.write()

# The buoy riding each swell.
for height, length in scenarios:
    swell = Swell(height, length)
    times = np.arange(p["snapshots_per_period"]) * swell.period / p["snapshots_per_period"]
    for pol in p["polarizations"]:
        key = f"H {height:g} m, L {length:g} m, {pol}"
        snaps = [snapshot(swell, t, pol) for t in times]
        worst = {"near": {"difference_db": 0.0}, "far": {"difference_db": 0.0}}
        for t, s in zip(times, snaps):
            difference = s["gain"] - s["reference"]
            for part, mask in (("near", near), ("far", ~near)):
                i = int(np.argmax(np.where(mask, np.abs(difference), -1)))
                if abs(difference[i]) > abs(worst[part]["difference_db"]):
                    worst[part] = {"difference_db": float(difference[i]), "distance_m": float(distances[i]),
                                   "time_s": float(t), "antenna_height_m": float(s["antenna"][2])}
        gains = np.array([s["gain"] for s in snaps], dtype=np.float64)
        tilt_effect = max(float(np.max(np.abs(s["reference"] - s["untilted"]))) for s in snaps)
        largest_doppler = max(s["doppler"] for s in snaps)
        fading = gains.max(0) - gains.min(0)
        change = mean_power_db(gains) - np.array(record["flat"][pol]["sionna_path_gain_db"])
        reference_change = mean_power_db([s["reference"] for s in snaps]) - flat_reference[pol]
        ok = abs(worst["near"]["difference_db"]) <= p["pass_mark_db"]
        passed &= ok
        record["scenarios"][key] = {
            "period_s": swell.period,
            "fading_db": fading.tolist(),
            "fading_db_by_band": by_band(fading),
            "mean_power_change_from_flat_db": change.tolist(),
            "mean_power_change_from_flat_db_by_band": by_band(np.abs(change)),
            "two_ray_mean_power_change_from_flat_db": reference_change.tolist(),
            "largest_doppler_hz": largest_doppler,
            "largest_sionna_minus_two_ray_up_to_checked_distance": worst["near"],
            "largest_sionna_minus_two_ray_beyond_checked_distance_floor_limited": worst["far"],
            "matches_two_ray": bool(ok),
            "largest_path_gain_change_from_tilt_alone_db": tilt_effect,
        }
        live.add_scenario({"name": key, "polarization": pol, "swell_height_m": height, "swell_length_m": length,
                           "period_s": swell.period, "sea_kind": "flat", "buoy_diameter_m": 0.0, "sea_segments": 1,
                           "ship_poses": [viz.ship_poses(ships, 0.0, viewer_ships)] * len(snaps),
                           "snapshots": [viz.pose(t, s["antenna"], s["beta"]) for t, s in zip(times, snaps)],
                           "path_gain_db": viz.db_values(gains, 1), "doppler_hz": rounded([s["doppler"] for s in snaps], 2),
                           "paths_3d": [s["paths"] for s in snaps], "taps_db": [s["taps"] for s in snaps]})
        bands_text = ", ".join(f"{b['median']:.2f}/{b['largest']:.2f}" for b in record["scenarios"][key]["fading_db_by_band"])
        log(f"{key}: fading median/largest by band {bands_text} dB; Doppler up to {largest_doppler:.2f} Hz; "
            f"tilt alone {tilt_effect:.3f} dB; vs two-ray up to 2 km {worst['near']['difference_db']:+.3f} dB "
            f"({'yes' if ok else 'NO'}); beyond {worst['far']['difference_db']:+.2f} dB at {worst['far']['distance_m']:.0f} m, "
            f"antenna {worst['far']['antenna_height_m']:.2f} m")

# The vanishing swell must change mean power as the two-ray reference does.
vanishing_key = f"H {p['vanishing_swell']['height_m']:g} m, L {p['vanishing_swell']['length_m']:g} m"
vanishing_ok = True
for pol in p["polarizations"]:
    v = record["scenarios"][f"{vanishing_key}, {pol}"]
    gap = np.abs(np.array(v["mean_power_change_from_flat_db"]) - np.array(v["two_ray_mean_power_change_from_flat_db"]))[near]
    within = bool(np.all(gap <= floor_near[pol]))
    vanishing_ok &= within
    record[f"vanishing_swell_{pol}"] = {"largest_sionna_minus_two_ray_change_db": float(gap.max()), "within_floor": within}
    log(f"vanishing swell {pol}: Sionna change minus two-ray change up to 2 km at most {gap.max():.3f} dB "
        f"(floor {floor_near[pol]:.3f} dB) -> {'within' if within else 'OUTSIDE'}")
record["passed"] = bool(passed and vanishing_ok)
(OUT / "record.json").write_text(json.dumps(record, indent=1))
live.done()
log("PASS" if record["passed"] else "FAIL")
