"""Step 5: regular swell with a moving buoy (hypothesis H1), Sionna only.

Link as in step 2: buoy antenna 2 m above the water along the buoy's mast,
ship antenna 15 m above mean sea level, 50 m to 5 km, 900 MHz, V and H, sea
water 20 degC 35 g/kg. The swell runs along the link (crests across the path):
    elevation(x, t) = (H/2) cos(k x - w t),  k = 2 pi / L,  w = sqrt(g k)  (deep water).
The sea mesh is this shape at each snapshot, one flat facet per L/32, and it
moves at the wave speed w/k so Sionna gives the Doppler shift of sea
reflections. The buoy is moored: it rises and falls with the water at its
position and tilts with the local slope (mast along the surface normal); it
does not drift. The ship is fixed. PARAMETERS["snapshots_per_period"] snapshots
per wave period.

Sionna 2.0.1 cannot diffract over wave crests (step 3): where a crest blocks a
path, that path carries nothing. Snapshots whose direct path is blocked are
flagged, and ship distances with any such snapshot are left out of the H1 test.

Part 0: ray-count check on one swell (H 2 m, L 50 m).
Part 1: flat sea (H 0) through the same pipeline, against the two-ray reference.
Part 1b: vanishing-swell check. As H shrinks toward 0 (L 50 m, V, t = 0),
        path gain must return to the flat sea. If a 1 mm swell moves path gain
        by more than 1 dB anywhere, Sionna's facet reflections do not represent
        the wavy sea, and H1 is recorded as untestable rather than judged.
Part 2: swell grid, H in {0.5, 1, 2, 4, 6} m, L in {25, 50, 100} m, dropping
        H/L > 1/7 (such waves break).
Part 3: one swell (H 2 m, L 50 m) with metal hulls (buoy float, ship hull),
        ships at 100, 300, 1000, 3000 m one at a time, against the same without hulls.

H1: path gain (mean power over the snapshots) moves from the flat-sea value by
more than max(1 dB, precision floor) exactly where H exceeds the roughness
limit lambda / (8 sin(grazing angle)).

Writes results/step5_swell/record.json, plots, and viz.json (rewritten after every
swell case) for the live viewer, with the wave surface as the scene surface.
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

from maritime import link, two_ray, viz, water
from maritime import scene as sea_scene
from maritime.common import C, PrecisionFloor, make_log, mean_power_db, path_gain_db, rounded, ships_at
from maritime.swell import Swell

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_above_water_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "distance_min_m": 50.0,
    "distance_max_m": 5000.0,
    "number_of_distances": 80,
    "sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0, "slab_thickness_m": 10.0},
    "swell_heights_m": [0.5, 1.0, 2.0, 4.0, 6.0],
    "swell_lengths_m": [25.0, 50.0, 100.0],
    "largest_steepness_height_over_length": 1 / 7,
    "snapshots_per_period": 64,
    "nbiot_bandwidth_hz": 180e3,
    "tap_lags": [-2, 4],
    "facets_per_swell_length": 32,
    "sea_margin_m": 200.0,
    "sea_half_width_m": 500.0,
    "max_depth": 3,
    "ray_count_check_samples": [10**6, 10**7, 10**8],
    "ray_count_tolerance_db": 0.1,
    "vanishing_swell_heights_m": [0.001, 0.01, 0.1, 0.5],
    "vanishing_swell_length_m": 50.0,
    "hull_case": {"height_m": 2.0, "length_m": 50.0, "distances_m": [100.0, 300.0, 1000.0, 3000.0],
                  "buoy_float_radius_m": 1.0, "buoy_float_below_water_m": 1.0, "buoy_float_above_water_m": 0.5,
                  "ship_hull_size_m": [40.0, 10.0, 8.0], "ship_hull_center_z_m": 1.0},
    "metal": {"relative_permittivity": 1.0, "conductivity": 1e7, "thickness": 0.01},
    "polarizations": ["V", "H"],
    "effect_threshold_db": 1.0,
    "viewer_3d_ship_distances_m": [100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0],
}
OUT = ROOT / "results" / "step5_swell"
STEP2_RECORD = ROOT / "results" / "step2_flat_sea" / "record.json"

link.require_cuda()
p = PARAMETERS
f = p["frequency_hz"]
wavelength = C / f
SEA, eta = water.sea_material(f, p["sea"]["temperature_c"], p["sea"]["salinity_g_per_kg"], p["sea"]["slab_thickness_m"])
buoy_x = -p["distance_max_m"] / 2
distances = np.geomspace(p["distance_min_m"], p["distance_max_m"], p["number_of_distances"])
OUT.mkdir(parents=True, exist_ok=True)
MESHES = OUT / "meshes"
log = make_log()


def sea_extent(ships):
    """x range of the sea mesh: from just behind the buoy to just past the farthest ship."""
    return buoy_x - p["sea_margin_m"], buoy_x + np.max(ships[:, 0] - buoy_x) + p["sea_margin_m"]


def facet_dx(swell):
    """Facet length of the wave mesh: a fixed fraction of the swell length."""
    return (2 * np.pi / swell.k) / p["facets_per_swell_length"]


def solve(swell, t, ships, pol, samples, hulls=False):
    """One snapshot: (link.Link for all ships, buoy antenna position, buoy tilt beta)."""
    x_min, x_max = sea_extent(ships)
    if swell is None:
        sea_ply = MESHES / "sea_flat.ply"
        sea_scene.write_ply(sea_ply, *sea_scene.flat_sea_mesh(x_min, x_max, -p["sea_half_width_m"], p["sea_half_width_m"]))
        antenna, beta, velocity, mesh_velocities = np.array([buoy_x, 0.0, p["buoy_antenna_above_water_m"]]), 0.0, np.zeros(3), {}
    else:
        sea_ply = MESHES / "sea_swell.ply"
        sea_scene.write_ply(sea_ply, *sea_scene.swell_mesh(x_min, x_max, p["sea_half_width_m"],
                                                           lambda x: swell.elevation(x, t), facet_dx(swell)))
        base, mast, antenna, beta = swell.buoy_pose(t, buoy_x, p["buoy_antenna_above_water_m"])
        velocity = swell.buoy_velocity(t, buoy_x, p["buoy_antenna_above_water_m"])
        mesh_velocities = {"sea": (swell.speed, 0.0, 0.0)}
    meshes = [("sea", sea_ply, SEA)]
    if hulls:
        hc = p["hull_case"]
        float_ply = MESHES / "buoy_float.ply"
        sea_scene.write_ply(float_ply, *sea_scene.cylinder_mesh(base, mast, hc["buoy_float_radius_m"],
                                                                -hc["buoy_float_below_water_m"], hc["buoy_float_above_water_m"]))
        hull_ply = MESHES / "ship_hull.ply"
        sea_scene.write_ply(hull_ply, *sea_scene.box_mesh([ships[0, 0], 0.0, hc["ship_hull_center_z_m"]], hc["ship_hull_size_m"]))
        meshes += [("buoy_float", float_ply, p["metal"]), ("ship_hull", hull_ply, p["metal"])]
        mesh_velocities = {**mesh_velocities, "buoy_float": velocity}
    r = link.channel(meshes, antenna, ships, f, pol, buoy_orientation=(0.0, beta, 0.0), buoy_velocity=velocity,
                     taps_bandwidth_hz=p["nbiot_bandwidth_hz"], tap_lags=p["tap_lags"],
                     mesh_velocities=mesh_velocities, max_depth=p["max_depth"], los=True,
                     specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=False,
                     samples_per_src=samples, max_num_paths_per_src=samples)
    return r, antenna, beta


def snapshots(swell, ships, pol, samples, hulls=False, detail=None):
    """Path gain [dB], direct-path flag, path count, largest |Doppler| per snapshot and ship.
    detail: a list that receives each snapshot's buoy pose and Sionna's paths to the viewer ships."""
    times = [0.0] if swell is None else np.arange(p["snapshots_per_period"]) * swell.period / p["snapshots_per_period"]
    gain, direct, count, doppler = [], [], [], []
    for t in times:
        r, antenna, beta = solve(swell, t, ships, pol, samples, hulls)
        if detail is not None:
            detail.append({"pose": viz.pose(t, antenna, beta),
                           "paths": viz.paths(r, viewer_ships), "taps": viz.taps(r, viewer_ships)})
        gain.append(path_gain_db(r.h))
        direct.append(np.any(r.valid & (r.bounces == 0), axis=-1))
        count.append(r.valid.sum(axis=-1))
        doppler.append(np.max(np.where(r.valid, np.abs(r.doppler_hz), 0), axis=-1))
    return np.array(gain), np.array(direct), np.array(count), np.array(doppler)


record = {"parameters": p, "distance_m": distances.tolist()}
ships = ships_at(buoy_x, distances, p["ship_antenna_height_m"])
viewer_ships = viz.viewer_ship_indices(distances, p["viewer_3d_ship_distances_m"])
fixed_ship_poses = viz.ship_poses(ships, 0.0, viewer_ships)
sea_x = sea_extent(ships)
cases = [(hh, ll) for ll in p["swell_lengths_m"] for hh in p["swell_heights_m"]
         if hh / ll <= p["largest_steepness_height_over_length"]]
live = viz.VizWriter(OUT / "viz.json", title="Step 5: regular swell in Sionna's scene (reflections on the wave surface)",
                     scenarios_total=len(cases) * len(p["polarizations"]), tap_bandwidth_hz=p["nbiot_bandwidth_hz"], tap_lags=p["tap_lags"],
                     warning="The wave surface is in Sionna's scene, so reflections land on the wave faces as Sionna computed them. "
                             "Path gains here are unreliable: Sionna treats each flat facet as an infinite mirror (limitation L5); "
                             "a 1 mm swell already moves path gain by tens of dB.",
                     frequency_hz=f, buoy_x_m=buoy_x, buoy_antenna_above_water_m=p["buoy_antenna_above_water_m"],
                     ship_antenna_height_m=p["ship_antenna_height_m"],
                     sea=viz.sea(*sea_x, p["sea_half_width_m"]),
                     distance_m=rounded(distances, 1), flat_path_gain_db={}, viewer_ship_indices=viewer_ships)

# Part 0: ray count.
check = Swell(2.0, 50.0)
gains = {}
for samples in p["ray_count_check_samples"]:
    gains[samples] = path_gain_db(solve(check, 0.0, ships, "V", samples)[0].h)
largest = p["ray_count_check_samples"][-1]
differences = {s: float(np.max(np.abs(gains[s] - gains[largest]))) for s in p["ray_count_check_samples"][:-1]}
samples = next((s for s in p["ray_count_check_samples"][:-1] if differences[s] <= p["ray_count_tolerance_db"]), largest)
record["ray_count_check"] = {"largest_difference_from_largest_count_db": {str(k): v for k, v in differences.items()},
                             "samples_per_source_used": samples}
log(f"ray count check (H 2 m, L 50 m, V, t=0): largest |difference| from {largest:.0e} rays: "
    + ", ".join(f"{s:.0e}: {d:.3f} dB" for s, d in differences.items()) + f" -> using {samples:.0e}")

# Part 1: flat sea through the same pipeline.
precision_floor = PrecisionFloor(STEP2_RECORD)
floor, flat = {}, {}
record["flat"] = {}
for pol in p["polarizations"]:
    gain, direct, count, _ = snapshots(None, ships, pol, samples)
    flat[pol] = gain[0]
    reference = path_gain_db(two_ray.channel([buoy_x, 0, p["buoy_antenna_above_water_m"]], ships, wavelength, eta, pol)[0])
    floor[pol] = np.array([precision_floor.over(pol, d / 1.25, d * 1.25) for d in distances])
    live["flat_path_gain_db"][pol] = viz.db_values(gain[0], 1)
    record["flat"][pol] = {"sionna_path_gain_db": gain[0].tolist(),
                           "largest_difference_from_two_ray_reference_db": float(np.max(np.abs(gain[0] - reference))),
                           "paths_found": sorted(set(count[0].tolist())),
                           "precision_floor_db": floor[pol].tolist()}
    log(f"flat sea {pol}: paths per ship {sorted(set(count[0].tolist()))}, largest |Sionna - two-ray| "
        f"{record['flat'][pol]['largest_difference_from_two_ray_reference_db']:.3f} dB")

# Part 1b: vanishing swell.
record["vanishing_swell"] = {}
for height in p["vanishing_swell_heights_m"]:
    r, _, _ = solve(Swell(height, p["vanishing_swell_length_m"]), 0.0, ships, "V", samples)
    change = path_gain_db(r.h) - flat["V"]
    paths = r.valid.sum(axis=-1)
    record["vanishing_swell"][f"H {height:g} m"] = {"change_from_flat_db": change.tolist(), "paths_found": paths.tolist(),
                                                    "largest_change_db": float(np.max(np.abs(change)))}
    log(f"vanishing swell H {height:g} m, L {p['vanishing_swell_length_m']:g} m, V: largest |change from flat| "
        f"{np.max(np.abs(change)):.2f} dB, paths per ship {paths.min()}-{paths.max()}")
smallest = record["vanishing_swell"][f"H {p['vanishing_swell_heights_m'][0]:g} m"]["largest_change_db"]
record["facet_reflections_represent_wavy_sea"] = bool(smallest <= p["effect_threshold_db"])

# Part 2: swell grid.
sin_grazing = (p["buoy_antenna_above_water_m"] + p["ship_antenna_height_m"]) / np.hypot(
    distances, p["buoy_antenna_above_water_m"] + p["ship_antenna_height_m"])
roughness_limit = wavelength / (8 * sin_grazing)
record["roughness_limit_m"] = roughness_limit.tolist()
record["swell"] = {}
tally = {pol: {"effect_and_above_limit": 0, "no_effect_and_below_limit": 0,
               "effect_but_below_limit": 0, "no_effect_but_above_limit": 0, "left_out_blocked": 0}
         for pol in p["polarizations"]}
live.write()
for n_case, (height, length) in enumerate(cases, 1):
    swell = Swell(height, length)
    key = f"H {height:g} m, L {length:g} m"
    record["swell"][key] = {"period_s": swell.period, "wave_speed_m_per_s": swell.speed}
    for pol in p["polarizations"]:
        detail = []
        gain, direct, count, doppler = snapshots(swell, ships, pol, samples, detail=detail)
        # The facet count of the mesh solve() built, so the viewer redraws the exact faceted surface.
        live.add_scenario({"name": f"{key}, {pol}", "polarization": pol, "swell_height_m": height, "swell_length_m": length,
                           "period_s": swell.period, "sea_kind": "swell", "buoy_diameter_m": 0.0,
                           "sea_segments": len(sea_scene.swell_corners(*sea_x, facet_dx(swell))) - 1,
                           "ship_poses": [fixed_ship_poses] * len(detail),
                           "snapshots": [s["pose"] for s in detail],
                           "path_gain_db": viz.db_values(gain, 1),
                           "doppler_hz": rounded(doppler.max(axis=1), 2),
                           "paths_3d": [s["paths"] for s in detail], "taps_db": [s["taps"] for s in detail]})
        mean_db = mean_power_db(gain)
        change = mean_db - flat[pol]
        blocked = ~direct.all(axis=0)
        effect = np.abs(change) > np.maximum(p["effect_threshold_db"], floor[pol])
        above = height > roughness_limit
        t = tally[pol]
        t["left_out_blocked"] += int(blocked.sum())
        keep = ~blocked
        t["effect_and_above_limit"] += int(np.sum(keep & effect & above))
        t["no_effect_and_below_limit"] += int(np.sum(keep & ~effect & ~above))
        t["effect_but_below_limit"] += int(np.sum(keep & effect & ~above))
        t["no_effect_but_above_limit"] += int(np.sum(keep & ~effect & above))
        finite = np.where(np.isfinite(gain), gain, np.nan)
        record["swell"][key][pol] = {
            "mean_power_path_gain_db": np.where(np.isfinite(mean_db), mean_db, None).tolist(),
            "change_from_flat_db": np.where(np.isfinite(change), change, None).tolist(),
            "lowest_snapshot_path_gain_db": np.nanmin(finite, axis=0).tolist(),
            "highest_snapshot_path_gain_db": np.nanmax(finite, axis=0).tolist(),
            "snapshots_with_direct_path_blocked": (~direct).sum(axis=0).tolist(),
            "snapshots_with_no_path": (count == 0).sum(axis=0).tolist(),
            "largest_paths_per_snapshot": count.max(axis=0).tolist(),
            "largest_doppler_hz": float(doppler.max()),
            "effect": effect.tolist(),
            "above_roughness_limit": above.tolist(),
        }
        log(f"swell {n_case}/{len(cases)} {key} {pol}: direct path blocked at {int(blocked.sum())}/{len(distances)} distances, "
            f"|change| median {np.nanmedian(np.abs(np.where(np.isfinite(change), change, np.nan))):.2f} dB, "
            f"largest Doppler {doppler.max():.2f} Hz")
record["h1_tally"] = tally
for pol in p["polarizations"]:
    t = tally[pol]
    log(f"H1 {pol}: effect & above limit {t['effect_and_above_limit']}, no effect & below {t['no_effect_and_below_limit']}, "
        f"effect but below {t['effect_but_below_limit']}, no effect but above {t['no_effect_but_above_limit']}, "
        f"left out (direct path blocked) {t['left_out_blocked']}")
if record["facet_reflections_represent_wavy_sea"]:
    record["h1"] = "holds" if all(tally[pol]["effect_but_below_limit"] == 0 and tally[pol]["no_effect_but_above_limit"] == 0
                                  for pol in p["polarizations"]) else "rejected"
else:
    record["h1"] = "untestable: a 1 mm swell already changes path gain by more than 1 dB (part 1b)"

# Part 3: hulls.
hc = p["hull_case"]
swell = Swell(hc["height_m"], hc["length_m"])
record["hulls"] = {}
for d in hc["distances_m"]:
    one_ship = ships_at(buoy_x, d, p["ship_antenna_height_m"])
    record["hulls"][f"{d:g} m"] = {}
    for pol in p["polarizations"]:
        without, _, _, _ = snapshots(swell, one_ship, pol, samples, hulls=False)
        with_hulls, direct, count, _ = snapshots(swell, one_ship, pol, samples, hulls=True)
        change = float(mean_power_db(with_hulls)[0] - mean_power_db(without)[0])
        record["hulls"][f"{d:g} m"][pol] = {"mean_power_path_gain_without_hulls_db": float(mean_power_db(without)[0]),
                                           "mean_power_path_gain_with_hulls_db": float(mean_power_db(with_hulls)[0]),
                                           "change_db": change,
                                           "largest_paths_per_snapshot_with_hulls": int(count.max())}
        log(f"hulls, ship at {d:g} m {pol}: mean path gain change {change:+.2f} dB")

(OUT / "record.json").write_text(json.dumps(record, indent=1))
live.done()

fig, axes = plt.subplots(len(p["swell_lengths_m"]), 2, figsize=(13, 11), sharex=True, sharey=True)
for row, length in enumerate(p["swell_lengths_m"]):
    for col, pol in enumerate(p["polarizations"]):
        ax = axes[row, col]
        ax.plot(distances, flat[pol], color="black", lw=2, label="flat sea")
        for height in p["swell_heights_m"]:
            key = f"H {height:g} m, L {length:g} m"
            if key not in record["swell"]:
                continue
            r = record["swell"][key][pol]
            ax.plot(distances, [np.nan if v is None else v for v in r["mean_power_path_gain_db"]], lw=1, label=f"H {height:g} m")
        ax.set_title(f"swell length {length:g} m, {pol}: mean power over {p['snapshots_per_period']} snapshots")
        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.3)
        if col == 0:
            ax.set_ylabel("path gain [dB]")
        if row == len(p["swell_lengths_m"]) - 1:
            ax.set_xlabel("distance [m]")
        ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "swell_path_gain.png", dpi=150)
log("done: H1 " + record["h1"])
