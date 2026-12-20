"""Step 7: swell with the buoy and the ship both moving, Sionna only.

Link as in steps 5 and 6: buoy antenna 2 m along its mast above the waterline,
ship antenna 15 m along its mast above the waterline, 50 m to 5 km, 900 MHz,
V and H, sea water 20 degC 35 g/kg. A regular swell runs along the link.
The buoy is a float of diameter D riding the plane fitted to the water under it
(maritime/swell.py float_pose: a wide float moves less on short waves). Each
ship heaves and pitches on the swell as a 40 m hull (ship_pose: heave with the
mean surface height under the hull, pitch with the bow-stern height difference),
with its mast perpendicular to the hull; each ship distance is its own ship with
its own motion. All motion is quasi-static. Sionna gets every antenna's
position, tilt, and velocity per snapshot.

Grid: swell height H, swell length L, float diameter D (PARAMETERS), V and H,
and two seas with the same buoy and ship motion:
- flat (the control): a flat sea, as in step 6. Check: up to 2 km every
  snapshot matches the two-ray reference for the moved and tilted buoy and
  ship antennas within 1 dB; beyond 2 km differences are reported (precision
  floor, L2).
- waves: the wave mesh in Sionna's scene, as in step 5 (one facet per L/32,
  moving at the wave speed, up to 3 bounces, 1e6 rays, the count step 5's
  ray-count check chose), so reflections land on the wave faces. Its path gain
  carries limitation L5 (every facet an infinite mirror), so it is measured,
  not checked.
A third run per case, flat sea with the ships held still, measures what the
ship's motion alone adds (it is not shown in the viewer).

Measured per case: fading (highest minus lowest snapshot path gain) and mean
power change from the still flat sea, by distance band; the ship's motion alone
(flat control minus flat with ships still); for the wave sea, the share of
snapshots in which Sionna finds a sea reflection, snapshots with no direct path,
mean power against the flat control, and the largest Doppler shift.

The cases run in parallel: this script, the coordinator, starts copies of
itself (each on its own contiguous block of cases, with its own wave-mesh file),
merges their scenarios into viz.json every 2 s for the live viewer, and writes
one record when all have finished. The GPU is mostly idle during one solve, so
several processes share it well. Each new swell a process meets costs it about
0.3 GB of host memory that is never returned (measured), so blocks are
contiguous (few swells per worker) and the worker count is capped at
available memory / WORKER_MEMORY_GB.

Writes results/step7_sea_buoy_ship/record.json and viz.json with viz_scenarios/.
"""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from maritime import link, two_ray, viz, water
from maritime import scene as sea_scene
from maritime.common import C, link_layout, make_log, mean_power_db, path_gain_db, rounded
from maritime.swell import Swell

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_above_water_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "ship_hull_length_m": 40.0,
    "distance_min_m": 50.0,
    "distance_max_m": 5000.0,
    "number_of_distances": 80,
    "sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0, "slab_thickness_m": 10.0},
    "swell_heights_m": [0.25, 0.5, 1.0, 1.5, 2.0],
    "swell_lengths_m": [25.0, 50.0, 75.0, 100.0, 150.0],
    "buoy_float_diameters_m": [1.0, 2.0, 4.0, 8.0],
    "snapshots_per_period": 64,
    "facets_per_swell_length": 32,
    "wave_sea_max_depth": 3,
    "wave_sea_samples_per_source": 10**6,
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
OUT = ROOT / "results" / "step7_sea_buoy_ship"
SHARDS = OUT / "shards"
WORKER_MEMORY_GB = 3.0
parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, default=6, help="worker processes sharing the GPU")
parser.add_argument("--shard", type=int, help="(worker) run block number --shard of --of equal blocks of cases")
parser.add_argument("--of", type=int, help="(worker) number of workers")
args = parser.parse_args()

link.require_cuda()
p = PARAMETERS
f = p["frequency_hz"]
wavelength = C / f
mast, ship_mast, hull = p["buoy_antenna_above_water_m"], p["ship_antenna_height_m"], p["ship_hull_length_m"]
sea_material, eta = water.sea_material(f, p["sea"]["temperature_c"], p["sea"]["salinity_g_per_kg"], p["sea"]["slab_thickness_m"])
still_buoy, distances, still_ships = link_layout(p["distance_min_m"], p["distance_max_m"], p["number_of_distances"],
                                                 mast, ship_mast)
buoy_x, ship_x = still_buoy[0], still_ships[:, 0]
sea_x = (buoy_x - p["sea_margin_m"], buoy_x + p["distance_max_m"] + p["sea_margin_m"])
OUT.mkdir(parents=True, exist_ok=True)
flat_ply = OUT / "meshes" / "sea_flat.ply"
wave_ply = OUT / "meshes" / f"sea_swell_{args.shard}.ply"          # one per worker
if args.shard is None:
    sea_scene.write_ply(flat_ply, *sea_scene.flat_sea_mesh(*sea_x, -p["sea_half_width_m"], p["sea_half_width_m"]))
log = make_log()
bands = [(distances >= lo) & (distances < hi) for lo, hi in p["distance_bands_m"]]
near = distances <= p["checked_up_to_m"]
viewer_ships = viz.viewer_ship_indices(distances, p["viewer_3d_ship_distances_m"])
WAVE_SOLVER = dict(max_depth=p["wave_sea_max_depth"], los=True, specular_reflection=True, diffuse_reflection=False,
                   refraction=False, diffraction=False, samples_per_src=p["wave_sea_samples_per_source"],
                   max_num_paths_per_src=p["wave_sea_samples_per_source"])


def by_band(values):
    values = np.asarray(values)
    return [{"median": round(float(np.median(values[b])), 3), "largest": round(float(np.max(values[b])), 3)} for b in bands]


def medians(by_band_values, digits):
    return "/".join(f"{b['median']:.{digits}f}" for b in by_band_values)


def finite_or_none(values):
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(values), values, None).tolist()


def facet_dx(swell):
    return (2 * np.pi / swell.k) / p["facets_per_swell_length"]


def snapshot(swell, t, pol, sea, diameter, ships_move=True):
    """One Sionna solve at time t: the buoy float of the given diameter on the swell, the ships
    moving (or held still), over sea "waves" or "flat"."""
    _, _, antenna, beta = swell.float_pose(t, buoy_x, mast, diameter)
    if ships_move:
        _, _, ships, ship_betas = swell.ship_pose(t, ship_x, ship_mast, hull)
        ship_velocities = swell.ship_velocity(t, ship_x, ship_mast, hull)
    else:
        ships, ship_betas, ship_velocities = still_ships, np.zeros(len(ship_x)), np.zeros_like(still_ships)
    zeros = np.zeros_like(ship_betas)
    if sea == "waves":
        sea_scene.write_ply(wave_ply, *sea_scene.swell_mesh(*sea_x, p["sea_half_width_m"],
                                                            lambda x: swell.elevation(x, t), facet_dx(swell)))
        meshes, solver, mesh_velocities = [("sea", wave_ply, sea_material)], WAVE_SOLVER, {"sea": (swell.speed, 0.0, 0.0)}
    else:
        meshes, solver, mesh_velocities = [("sea", flat_ply, sea_material)], link.SINGLE_BOUNCE, None
    r = link.channel(meshes, antenna, ships, f, pol, buoy_orientation=(0.0, beta, 0.0),
                     buoy_velocity=swell.float_velocity(t, buoy_x, mast, diameter), mesh_velocities=mesh_velocities,
                     ship_orientations=np.stack([zeros, ship_betas, zeros], axis=-1), ship_velocities=ship_velocities,
                     taps_bandwidth_hz=p["nbiot_bandwidth_hz"], tap_lags=p["tap_lags"], **solver)
    reference = path_gain_db(two_ray.channel(antenna, ships, wavelength, eta, pol, two_ray.rotation_about_y(beta),
                                             two_ray.rotation_about_y(ship_betas))[0])
    return {"gain": path_gain_db(r.h), "reference": reference,
            "direct": np.any(r.valid & (r.bounces == 0), axis=-1), "reflected": np.any(r.valid & (r.bounces > 0), axis=-1),
            "doppler": float(np.max(np.where(r.valid, np.abs(r.doppler_hz), 0))),
            "pose": viz.pose(t, antenna, beta), "ship_poses": viz.ship_poses(ships, ship_betas, viewer_ships),
            "paths": viz.paths(r, viewer_ships), "taps": viz.taps(r, viewer_ships)}


def fading_and_change(gains, pol):
    finite = np.where(np.isfinite(gains), gains, np.nan)
    return np.nanmax(finite, axis=0) - np.nanmin(finite, axis=0), mean_power_db(gains) - still[pol]


swells = [(h, l) for l in p["swell_lengths_m"] for h in p["swell_heights_m"]]
diameters = p["buoy_float_diameters_m"]
seas = [("flat", "flat sea (control)"), ("waves", "waves")]
# One case: one swell, float diameter, and polarization; it gives a flat-control and a wave scenario.
cases = [(h, l, d, pol) for h, l in swells for d in diameters for pol in p["polarizations"]]
case_name = lambda h, l, d, pol: f"D {d:g} m, H {h:g} m, L {l:g} m, {pol}"


def still_flat():
    """Path gain with the buoy and ships still over the flat sea: what every scenario is compared with."""
    return {pol: path_gain_db(link.channel([("sea", flat_ply, sea_material)], still_buoy, still_ships, f, pol, **link.SINGLE_BOUNCE).h)
            for pol in p["polarizations"]}


def run_case(number, height, length, diameter, pol):
    """Both scenarios of one case. Writes their viewer files; returns (record entries by key,
    viewer index entries, whether the flat control matched two-ray, a log line)."""
    swell = Swell(height, length)
    times = np.arange(p["snapshots_per_period"]) * swell.period / p["snapshots_per_period"]
    half = hull / 2
    ship_motion = {"ship_heave_amplitude_m": float(abs(swell.a * np.sinc(swell.k * half / np.pi))),
                   "ship_pitch_amplitude_deg": float(np.degrees(np.arctan(2 * swell.a * abs(np.sin(swell.k * half)) / hull)))}
    case = case_name(height, length, diameter, pol)
    ships_still = np.array([snapshot(swell, t, pol, "flat", diameter, ships_move=False)["gain"] for t in times])
    fading_still, change_still = fading_and_change(ships_still, pol)
    entries, index, ok, control_mean, texts = {}, [], True, None, []
    for sea, sea_name in seas:
        key = f"{case}, {sea_name}"
        snaps = [snapshot(swell, t, pol, sea, diameter) for t in times]
        gains = np.array([s["gain"] for s in snaps], dtype=np.float64)
        fading, change = fading_and_change(gains, pol)
        entry = {"period_s": swell.period, **ship_motion,
                 "buoy_heave_amplitude_m": float(np.ptp([s["pose"]["z"] for s in snaps]) / 2),
                 "buoy_tilt_amplitude_deg": float(np.degrees(np.max(np.abs([s["pose"]["tilt"] for s in snaps])))),
                 "fading_db": finite_or_none(fading), "fading_db_by_band": by_band(np.nan_to_num(fading)),
                 "mean_power_change_from_still_flat_db": finite_or_none(change),
                 "largest_doppler_hz": max(s["doppler"] for s in snaps)}
        if sea == "flat":
            control_mean = mean_power_db(gains)
            worst = {"near": {"difference_db": 0.0}, "far": {"difference_db": 0.0}}
            for t, s in zip(times, snaps):
                difference = s["gain"] - s["reference"]
                for part, mask in (("near", near), ("far", ~near)):
                    i = int(np.argmax(np.where(mask, np.abs(difference), -1)))
                    if abs(difference[i]) > abs(worst[part]["difference_db"]):
                        worst[part] = {"difference_db": float(difference[i]), "distance_m": float(distances[i]), "time_s": float(t)}
            ok = abs(worst["near"]["difference_db"]) <= p["pass_mark_db"]
            entry.update({
                "mean_power_change_from_still_flat_db_by_band": by_band(np.abs(change)),
                "largest_sionna_minus_two_ray_up_to_checked_distance": worst["near"],
                "largest_sionna_minus_two_ray_beyond_checked_distance_floor_limited": worst["far"],
                "matches_two_ray": bool(ok),
                "ship_motion_alone": {"fading_change_db_by_band": by_band(np.abs(fading - fading_still)),
                                      "mean_power_change_db_by_band": by_band(np.abs(change - change_still))},
            })
            texts.append(f"flat: fading {medians(entry['fading_db_by_band'], 1)} dB, "
                         f"vs two-ray to 2 km {worst['near']['difference_db']:+.2f} dB ({'ok' if ok else 'MISS'}), "
                         f"ship motion adds {medians(entry['ship_motion_alone']['fading_change_db_by_band'], 2)} dB")
        else:
            reflected = np.array([s["reflected"] for s in snaps])
            direct = np.array([s["direct"] for s in snaps])
            share = reflected.mean(axis=0)
            against_control = mean_power_db(gains) - control_mean
            entry.update({
                "sea_reflection_share_of_snapshots": share.tolist(),
                "sea_reflection_share_by_band": [round(float(share[b].mean()), 3) for b in bands],
                "snapshots_without_direct_path": (~direct).sum(axis=0).tolist(),
                "snapshots_without_any_path": (~(direct | reflected)).sum(axis=0).tolist(),
                "mean_power_minus_flat_control_db": finite_or_none(against_control),
                "mean_power_minus_flat_control_db_by_band": by_band(np.abs(np.nan_to_num(against_control, posinf=0, neginf=0))),
            })
            shares = "/".join(f"{100 * v:.0f}%" for v in entry["sea_reflection_share_by_band"])
            texts.append(f"waves: reflection in {shares}, "
                         f"vs control {medians(entry['mean_power_minus_flat_control_db_by_band'], 1)} dB, "
                         f"no direct path at {int((~direct).any(axis=0).sum())} distances")
        entries[key] = entry
        index.append(viz.write_scenario(OUT, f"{number:04d}_{sea}", {
            "name": key, "polarization": pol, "swell_height_m": height, "swell_length_m": length,
            "buoy_diameter_m": diameter, "period_s": swell.period, "sea_kind": "swell" if sea == "waves" else "flat",
            "sea_segments": len(sea_scene.swell_corners(*sea_x, facet_dx(swell))) - 1 if sea == "waves" else 1,
            "snapshots": [s["pose"] for s in snaps], "ship_poses": [s["ship_poses"] for s in snaps],
            "path_gain_db": viz.db_values(gains, 1), "doppler_hz": rounded([s["doppler"] for s in snaps], 2),
            "paths_3d": [s["paths"] for s in snaps], "taps_db": [s["taps"] for s in snaps]}))
    return entries, index, ok, f"{case}: " + "; ".join(texts)


def write_json(path, data):
    """Write whole or not at all, so a reader never sees half a file."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data))
    part.replace(path)


def worker(shard, shards):
    """Run this worker's contiguous block of cases, recording progress in SHARDS/<shard>.json after each."""
    progress = {"entries": {}, "index": [], "passed": True, "done": False}
    for number in range(shard * len(cases) // shards, (shard + 1) * len(cases) // shards):
        entries, index, ok, text = run_case(number, *cases[number])
        progress["entries"].update(entries)
        progress["index"] += index
        progress["passed"] &= bool(ok)
        write_json(SHARDS / f"{shard}.json", progress)
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20        # Linux reports KiB
        log(f"[worker {shard}, peak memory {peak_gb:.1f} GB] {text}")
    progress["done"] = True
    write_json(SHARDS / f"{shard}.json", progress)


def available_memory_gb():
    with open("/proc/meminfo") as meminfo:
        return next(int(line.split()[1]) for line in meminfo if line.startswith("MemAvailable")) / 2**20


def coordinator(requested):
    shards = max(1, min(requested, int(available_memory_gb() // WORKER_MEMORY_GB)))
    live = viz.VizWriter(OUT / "viz.json", title="Step 7: swell with the buoy and the ship moving",
                         scenarios_total=len(cases) * len(seas),
                         warning="In the wave scenarios the wave surface is in Sionna's scene, so reflections land on the wave faces "
                                 "as Sionna computed them; their path gains are unreliable, because Sionna treats each flat facet as an "
                                 "infinite mirror (limitation L5). The flat-sea scenarios are the control: the same buoy and ship "
                                 "motion over a flat sea, checked against two-ray.",
                         frequency_hz=f, tap_bandwidth_hz=p["nbiot_bandwidth_hz"], tap_lags=p["tap_lags"],
                         buoy_x_m=buoy_x, buoy_antenna_above_water_m=mast, ship_antenna_height_m=ship_mast,
                         sea=viz.sea(*sea_x, p["sea_half_width_m"]), distance_m=rounded(distances, 1),
                         flat_path_gain_db={pol: viz.db_values(g, 1) for pol, g in still.items()}, viewer_ship_indices=viewer_ships)
    live.write()
    SHARDS.mkdir(exist_ok=True)
    for old in SHARDS.glob("*.json"):
        old.unlink()
    log(f"{len(cases)} cases ({len(cases) * len(seas)} scenarios) on {shards} worker processes "
        f"({requested} requested, {available_memory_gb():.0f} GB memory available, {WORKER_MEMORY_GB:g} GB allowed each)")
    workers = [subprocess.Popen([sys.executable, __file__, "--shard", str(i), "--of", str(shards)]) for i in range(shards)]
    while True:
        running = any(w.poll() is None for w in workers)
        progress = [json.loads(path.read_text()) for path in sorted(SHARDS.glob("*.json"))]
        index = sorted((e for part in progress for e in part["index"]), key=lambda e: e["file"])
        if len(index) != len(live["scenarios"]):
            live.set_index(index)
        if not running:
            break
        time.sleep(2)
    failed = [i for i, w in enumerate(workers) if w.returncode != 0]
    if failed or not all(part["done"] for part in progress) or len(progress) != shards:
        sys.exit(f"FAIL: worker(s) {failed} did not finish; see their output above")
    merged = {key: entry for part in progress for key, entry in part["entries"].items()}
    record = {"parameters": p, "distance_m": distances.tolist(),
              "still_flat_sea_path_gain_db": {pol: g.tolist() for pol, g in still.items()},
              "scenarios": {f"{case_name(*c)}, {name}": merged[f"{case_name(*c)}, {name}"] for c in cases for _, name in seas},
              "passed": all(part["passed"] for part in progress)}
    (OUT / "record.json").write_text(json.dumps(record, indent=1))
    live.done()
    log("PASS" if record["passed"] else "FAIL")


still = still_flat()
if args.shard is None:
    coordinator(args.workers)
else:
    worker(args.shard, args.of)
