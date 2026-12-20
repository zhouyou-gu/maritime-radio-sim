"""Wave-reflection check: the sea reflections Sionna returns on a wave mesh, Sionna only.

Every number in the record comes from Sionna's path solver: the paths it returns, their bounce
points, and their powers. No part of this script predicts or imitates the solver.

Regular swell (parts 1 to 4): the link of step 5. Buoy antenna 2 m above the water, ship antenna
15 m above mean sea level, 50 m to 5 km, 900 MHz, V, sea water 20 degC 35 g/kg, swell along the
link, one flat facet per L/32 unless stated.
Part 1: flat sea. Each ship must receive two paths: the direct path and one sea reflection.
Part 2: swell 50 m long, height shrinking from 0.5 m to 1 mm, snapshot t = 0.
Part 3: swell 1 mm high, length shrinking from 50 m to 0.5 m, snapshot t = 0.
Part 4: swell 1 m high and 50 m long over one wave period, at four facet lengths.
Part 6: the flat sea and two swells at t = 0, each solved with three ray counts and twice with
identical settings.

Directional wave surface (part 5): the links of the network probe. Antenna at 2 m, receivers at
15 m and 100, 300, 500 m, 450 MHz, V, significant wave height 0 (flat), 1 mm, and 0.5 m, mesh
spacing 4, 2, and 1 m.

For the listed ships and for each probe link the record lists Sionna's paths: the number with each
bounce count, the bounce point of every single-bounce path, the number of separate places those
points form, and the power of each path against the single reflection of the flat sea.

Checks:
- path gain on a wave surface 1 mm high equals the flat sea within 1 dB;
- on a wave surface 1 mm high each ship receives exactly one sea reflection;
- the share of snapshots with a sea reflection stays within 0.05 between the two finest facet lengths;
- path gain on a swell changes by at most 1 dB with the ray count and between two identical runs.

Writes results/wave_reflection_check/record.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from maritime import link, water
from maritime import scene as sea_scene
from maritime.common import make_log, path_gain_db, ships_at
from maritime.swell import Swell
from maritime.waves import DirectionalSea, WaveParameters, grid_mesh

PARAMETERS = {
    "swell_link": {
        "frequency_hz": 900e6,
        "buoy_antenna_above_water_m": 2.0,
        "ship_antenna_height_m": 15.0,
        "distance_min_m": 50.0,
        "distance_max_m": 5000.0,
        "number_of_distances": 80,
        "sea_margin_m": 200.0,
        "sea_half_width_m": 500.0,
        "facets_per_swell_length": 32,
        "listed_ship_distances_m": [100.0, 500.0, 2000.0],
    },
    "shrinking_height": {"swell_length_m": 50.0, "swell_heights_m": [0.5, 0.1, 0.01, 0.001]},
    "shrinking_length": {"swell_height_m": 0.001, "swell_lengths_m": [50.0, 5.0, 0.5]},
    "one_period": {"swell_height_m": 1.0, "swell_length_m": 50.0, "snapshots_per_period": 64,
                   "facets_per_swell_length": [32, 64, 128, 256],
                   "distance_bands_m": [[50, 500], [500, 2000], [2000, 5001]],
                   "share_tolerance": 0.05},
    "settling": {"swells_height_length_m": [[0.001, 50.0], [1.0, 50.0]], "ray_counts": [10**5, 10**6, 10**7]},
    "directional_surface": {"frequency_hz": 450e6, "antenna_m": [0.0, 0.0, 2.0],
                            "receivers_m": [[100.0, 0.0, 15.0], [300.0, 0.0, 15.0], [500.0, 0.0, 15.0]],
                            "sea_extent_m": [-50.0, 550.0, -100.0, 100.0],
                            "significant_wave_heights_m": [0.001, 0.5], "mesh_spacings_m": [4.0, 2.0, 1.0],
                            "seed": 42},
    "sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0, "slab_thickness_m": 10.0},
    "polarization": "V",
    "max_depth": 3,
    "samples_per_source": 10**6,
    "separate_place_gap_m": 0.25,
    "effect_threshold_db": 1.0,
}
OUT = ROOT / "results" / "wave_reflection_check"

link.require_cuda()
P = PARAMETERS
SOLVER = dict(max_depth=P["max_depth"], los=True, specular_reflection=True, diffuse_reflection=False,
              refraction=False, diffraction=False,
              samples_per_src=P["samples_per_source"], max_num_paths_per_src=P["samples_per_source"])
OUT.mkdir(parents=True, exist_ok=True)
MESHES = OUT / "meshes"
log = make_log()


def separate_places(points):
    """Number of groups of bounce points, two points sharing a group if a chain of points closer than
    the gap joins them."""
    n = len(points)
    if n == 0:
        return 0
    near = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1) <= P["separate_place_gap_m"]
    label = np.arange(n)
    while True:
        new = np.where(near, label[None, :], n).min(axis=1)
        if np.array_equal(new, label):
            return int(len(np.unique(label)))
        label = new


def path_list(r, receiver, origin_x, flat_reflection_power_db=None):
    """Sionna's paths to one receiver: bounce counts, bounce points of single-bounce paths, path powers."""
    valid = r.valid[receiver]
    bounces = r.bounces[receiver][valid]
    power = r.power_db[receiver][valid].astype(np.float64)
    single = bounces == 1
    points = r.vertices[receiver][valid][single][:, 0, :2].astype(np.float64) - [origin_x, 0.0]
    order = np.argsort(points[:, 0])
    entry = {
        "paths_found": int(valid.sum()),
        "paths_by_number_of_bounces": {str(int(b)): int(np.sum(bounces == b)) for b in np.unique(bounces)},
        "single_bounce_paths": int(single.sum()),
        "single_bounce_separate_places": separate_places(points),
        "single_bounce_points_span_m": float(np.linalg.norm(np.ptp(points, axis=0))) if len(points) else None,
        "single_bounce_points_xy_m": np.round(points[order], 3).tolist(),
        "single_bounce_path_power_db": np.round(power[single][order], 1).tolist(),
    }
    if flat_reflection_power_db is not None and single.any():
        relative = power[single] - flat_reflection_power_db
        entry["single_bounce_power_against_flat_sea_reflection_db"] = [float(relative.min()), float(relative.max())]
    return entry


# ---- Regular swell: the link of step 5 ----
L5 = P["swell_link"]
f = L5["frequency_hz"]
SEA, _ = water.sea_material(f, P["sea"]["temperature_c"], P["sea"]["salinity_g_per_kg"], P["sea"]["slab_thickness_m"])
buoy_x = -L5["distance_max_m"] / 2
distances = np.geomspace(L5["distance_min_m"], L5["distance_max_m"], L5["number_of_distances"])
ships = ships_at(buoy_x, distances, L5["ship_antenna_height_m"])
x_min, x_max = buoy_x - L5["sea_margin_m"], buoy_x + distances.max() + L5["sea_margin_m"]
listed = [int(np.abs(distances - d).argmin()) for d in L5["listed_ship_distances_m"]]


def solve_swell(swell, t=0.0, facets_per_length=None, samples=None):
    """One snapshot for all ships; swell None is the flat sea."""
    if swell is None:
        sea_ply = MESHES / "sea_flat.ply"
        sea_scene.write_ply(sea_ply, *sea_scene.flat_sea_mesh(x_min, x_max, -L5["sea_half_width_m"], L5["sea_half_width_m"]))
        antenna, beta, velocity, mesh_velocities = np.array([buoy_x, 0.0, L5["buoy_antenna_above_water_m"]]), 0.0, np.zeros(3), {}
    else:
        sea_ply = MESHES / "sea_swell.ply"
        facet = (2 * np.pi / swell.k) / (facets_per_length or L5["facets_per_swell_length"])
        sea_scene.write_ply(sea_ply, *sea_scene.swell_mesh(x_min, x_max, L5["sea_half_width_m"],
                                                           lambda x: swell.elevation(x, t), facet))
        _, _, antenna, beta = swell.buoy_pose(t, buoy_x, L5["buoy_antenna_above_water_m"])
        velocity = swell.buoy_velocity(t, buoy_x, L5["buoy_antenna_above_water_m"])
        mesh_velocities = {"sea": (swell.speed, 0.0, 0.0)}
    flags = SOLVER if samples is None else {**SOLVER, "samples_per_src": samples, "max_num_paths_per_src": samples}
    return link.channel([("sea", sea_ply, SEA)], antenna, ships, f, P["polarization"],
                        buoy_orientation=(0.0, beta, 0.0), buoy_velocity=velocity, mesh_velocities=mesh_velocities, **flags)


def listed_ships(r, flat_power=None):
    return {f"ship at {distances[i]:.0f} m": path_list(r, i, buoy_x, None if flat_power is None else flat_power[n])
            for n, i in enumerate(listed)}


def swell_entry(r, flat_gain, flat_power):
    change = path_gain_db(r.h) - flat_gain
    paths = r.valid.sum(axis=-1)
    reflections = (r.valid & (r.bounces == 1)).sum(axis=-1)
    return {"change_from_flat_db": change.tolist(), "largest_change_db": float(np.max(np.abs(change))),
            "paths_found": paths.tolist(), "single_bounce_paths": reflections.tolist(),
            "ships_with_exactly_one_sea_reflection": int(np.sum(reflections == 1)),
            "ships_within_threshold_of_flat_sea": int(np.sum(np.abs(change) <= P["effect_threshold_db"])),
            "listed_ships": listed_ships(r, flat_power)}


record = {"parameters": P, "regular_swell": {"distance_m": distances.tolist()}}
RS = record["regular_swell"]

# Part 1: flat sea.
flat = solve_swell(None)
flat_gain = path_gain_db(flat.h)
flat_power = [float(flat.power_db[i][flat.valid[i] & (flat.bounces[i] == 1)][0]) for i in listed]
RS["flat"] = {"path_gain_db": flat_gain.tolist(), "paths_found": flat.valid.sum(axis=-1).tolist(),
              "listed_ships": listed_ships(flat)}
log(f"flat sea: paths per ship {sorted(set(flat.valid.sum(axis=-1).tolist()))}")


def report(name, e):
    parts = [f"{k}: {v['single_bounce_paths']} reflections in {v['single_bounce_separate_places']} places"
             for k, v in e["listed_ships"].items()]
    log(f"{name}: largest |change from flat| {e['largest_change_db']:.2f} dB, "
        f"{e['ships_with_exactly_one_sea_reflection']} of {len(distances)} ships with one sea reflection; " + "; ".join(parts))


# Part 2: shrinking height.
RS["shrinking_height"] = {}
for height in P["shrinking_height"]["swell_heights_m"]:
    e = swell_entry(solve_swell(Swell(height, P["shrinking_height"]["swell_length_m"])), flat_gain, flat_power)
    RS["shrinking_height"][f"H {height:g} m"] = e
    report(f"H {height:g} m, L {P['shrinking_height']['swell_length_m']:g} m", e)

# Part 3: shrinking length.
RS["shrinking_length"] = {}
for length in P["shrinking_length"]["swell_lengths_m"]:
    e = swell_entry(solve_swell(Swell(P["shrinking_length"]["swell_height_m"], length)), flat_gain, flat_power)
    e["facet_length_m"] = length / L5["facets_per_swell_length"]
    RS["shrinking_length"][f"L {length:g} m"] = e
    report(f"H {P['shrinking_length']['swell_height_m']:g} m, L {length:g} m", e)

# Part 4: one wave period at several facet lengths.
OP = P["one_period"]
swell = Swell(OP["swell_height_m"], OP["swell_length_m"])
bands = [(distances >= lo) & (distances < hi) for lo, hi in OP["distance_bands_m"]]
RS["one_period"] = {}
band_shares = []
for facets in OP["facets_per_swell_length"]:
    count, direct = [], []
    for n in range(OP["snapshots_per_period"]):
        r = solve_swell(swell, n * swell.period / OP["snapshots_per_period"], facets)
        count.append((r.valid & (r.bounces == 1)).sum(axis=-1))
        direct.append(np.any(r.valid & (r.bounces == 0), axis=-1))
    count, direct = np.array(count), np.array(direct)
    share_any, share_one, share_more = (count >= 1).mean(axis=0), (count == 1).mean(axis=0), (count > 1).mean(axis=0)
    band_shares.append([float(share_any[b].mean()) for b in bands])
    RS["one_period"][f"{facets} facets per swell length"] = {
        "facet_length_m": OP["swell_length_m"] / facets,
        "share_of_snapshots_with_a_sea_reflection": share_any.tolist(),
        "share_of_snapshots_with_exactly_one_sea_reflection": share_one.tolist(),
        "share_of_snapshots_with_several_sea_reflections": share_more.tolist(),
        "share_of_snapshots_with_the_direct_path": direct.mean(axis=0).tolist(),
        "largest_number_of_sea_reflections": int(count.max()),
        "share_with_a_sea_reflection_by_distance_band": band_shares[-1],
        "share_with_exactly_one_by_distance_band": [float(share_one[b].mean()) for b in bands],
        "share_with_several_by_distance_band": [float(share_more[b].mean()) for b in bands],
    }
    log(f"H {OP['swell_height_m']:g} m, L {OP['swell_length_m']:g} m, {facets} facets per length: share of snapshots with a sea "
        f"reflection by band {np.round(band_shares[-1], 2).tolist()}, exactly one "
        f"{np.round([share_one[b].mean() for b in bands], 2).tolist()}, most reflections {count.max()}")
share_change = float(np.max(np.abs(np.array(band_shares[-1]) - np.array(band_shares[-2]))))
RS["one_period"]["largest_share_change_between_two_finest_facet_lengths"] = share_change

# Part 6: ray count and identical runs.
RS["settling"] = {}
largest_count = P["settling"]["ray_counts"][-1]
settling_swell = 0.0
for case in [None] + P["settling"]["swells_height_length_m"]:
    surface = None if case is None else Swell(*case)
    name = "flat sea" if case is None else f"H {case[0]:g} m, L {case[1]:g} m"
    gains = {n: path_gain_db(solve_swell(surface, samples=n).h) for n in P["settling"]["ray_counts"]}
    first, second = solve_swell(surface), solve_swell(surface)
    with np.errstate(invalid="ignore"):
        by_count = {str(n): float(np.nanmax(np.abs(gains[n] - gains[largest_count]))) for n in P["settling"]["ray_counts"][:-1]}
        repeat = float(np.nanmax(np.abs(path_gain_db(first.h) - path_gain_db(second.h))))
    paths_differ = int(np.sum(first.valid.sum(axis=-1) != second.valid.sum(axis=-1)))
    RS["settling"][name] = {"largest_path_gain_change_from_largest_ray_count_db": by_count,
                            "largest_path_gain_change_between_identical_runs_db": repeat,
                            "ships_with_a_different_path_count_between_identical_runs": paths_differ}
    if case is not None:
        settling_swell = max([settling_swell, repeat] + list(by_count.values()))
    log(f"settling, {name}: change from {largest_count:.0e} rays {by_count} dB, identical runs {repeat:.3f} dB, "
        f"{paths_differ} of {len(distances)} ships with a different path count")

# ---- Part 5: directional wave surface, the links of the network probe ----
D = P["directional_surface"]
fd = D["frequency_hz"]
SEA_D, _ = water.sea_material(fd, P["sea"]["temperature_c"], P["sea"]["salinity_g_per_kg"], P["sea"]["slab_thickness_m"])
receivers = np.array(D["receivers_m"])
names = [f"link of {x:.0f} m" for x in receivers[:, 0]]
sea_ply = MESHES / "sea_directional.ply"


def solve_directional(height, spacing):
    x, y, vertices, faces = grid_mesh(*D["sea_extent_m"], spacing)
    if height > 0:
        sea = DirectionalSea(WaveParameters(significant_height_m=height))
        sea.prepare_grid(x, y)
        vertices[:, 2] = sea.grid_height(0).ravel()
    sea_scene.write_ply(sea_ply, vertices, faces)
    return link.channel([("sea", sea_ply, SEA_D)], D["antenna_m"], receivers, fd, P["polarization"], seed=D["seed"], **SOLVER)


record["directional_surface"] = {}
DS = record["directional_surface"]
flat_d = solve_directional(0.0, D["mesh_spacings_m"][-1])
flat_gain_d = path_gain_db(flat_d.h)
flat_power_d = [float(flat_d.power_db[i][flat_d.valid[i] & (flat_d.bounces[i] == 1)][0]) for i in range(len(receivers))]
DS["flat"] = {"path_gain_db": flat_gain_d.tolist(),
              "links": {names[i]: path_list(flat_d, i, D["antenna_m"][0]) for i in range(len(receivers))}}
log(f"directional surface, flat: paths per link {flat_d.valid.sum(axis=-1).tolist()}")
directional_change, directional_one = 0.0, True
for height in D["significant_wave_heights_m"]:
    for spacing in D["mesh_spacings_m"]:
        r = solve_directional(height, spacing)
        change = path_gain_db(r.h) - flat_gain_d
        links = {names[i]: path_list(r, i, D["antenna_m"][0], flat_power_d[i]) for i in range(len(receivers))}
        DS[f"Hs {height:g} m, spacing {spacing:g} m"] = {"change_from_flat_db": change.tolist(), "links": links}
        if height == min(D["significant_wave_heights_m"]):
            directional_change = max(directional_change, float(np.max(np.abs(change))))
            directional_one &= all(v["single_bounce_paths"] == 1 for v in links.values())
        log(f"directional surface Hs {height:g} m, spacing {spacing:g} m: change from flat {np.round(change, 1).tolist()} dB; "
            + "; ".join(f"{k}: {v['single_bounce_paths']} reflections in {v['single_bounce_separate_places']} places"
                        for k, v in links.items()))

# ---- Checks ----
small = [RS["shrinking_height"][f"H {min(P['shrinking_height']['swell_heights_m']):g} m"]] + list(RS["shrinking_length"].values())
largest_small = max([e["largest_change_db"] for e in small] + [directional_change])
record["checks"] = {
    "path_gain_at_1_mm_equals_flat_sea": {"largest_change_db": largest_small,
                                          "passed": bool(largest_small <= P["effect_threshold_db"])},
    "one_sea_reflection_at_1_mm": {
        "fewest_ships_with_exactly_one_of_80": min(e["ships_with_exactly_one_sea_reflection"] for e in small),
        "passed": bool(all(e["ships_with_exactly_one_sea_reflection"] == len(distances) for e in small) and directional_one)},
    "reflection_share_settles_with_facet_length": {"largest_share_change": share_change,
                                                   "passed": bool(share_change <= OP["share_tolerance"])},
    "path_gain_on_a_swell_settles_with_ray_count_and_repeats": {"largest_change_db": settling_swell,
                                                                "passed": bool(settling_swell <= P["effect_threshold_db"])},
}
record["passed"] = all(c["passed"] for c in record["checks"].values())
(OUT / "record.json").write_text(json.dumps(record, indent=1))
for name, c in record["checks"].items():
    log(f"{name}: {'passed' if c['passed'] else 'FAILED'} {({k: v for k, v in c.items() if k != 'passed'})}")
log(("passed" if record["passed"] else "FAILED") + f" -> {OUT / 'record.json'}")
