"""Baseline benchmark: existing radio ray approaches to the sea reflection on a wave surface, run in Sionna.

Each approach is taken from published work and run with Sionna RT 2.0.1, so its accuracy and run
time are measured on one common link. No approach here is a new method.

Approaches:
1. Mirror path per facet. The image method on the wave mesh: Sionna's standard path solver
   (Hoydis et al. 2023; Ait Aoudia et al. 2025), the method of Liu et al. 2024 for a triangle sea.
2. Flat sea with a roughness factor. Sionna's flat-sea reflection is multiplied by the factor of
   Ament 1953 or of Miller, Brown, and Vegh 1984, computed from the wave height and the grazing
   angle of Sionna's own reflection path.
3. Flat sea with a scattering coefficient. Sionna's diffuse scattering (effective roughness,
   Degli-Esposti et al. 2007): the mirror reflection is reduced and scattered power is added, with
   the scattering coefficient set from the Ament factor of each ship.
4. Ray launching with power counting. Sionna's radio-map solver: rays bounce off the facets and
   their powers are added in cells of the receiver plane (Seidel and Rappaport 1994).

Link: the link of step 5. Buoy antenna 2 m above the water, ship antenna 15 m above mean sea level,
80 ships from 50 m to 5 km, 900 MHz, V, sea water 20 degC 35 g/kg, swell along the link, one flat
facet per 1/32 of the swell length.

Seas and references:
- flat sea, against the two-ray reference;
- swell 1 mm high and 50 m long, and swell 1 mm high and 0.5 m long, against the same reference,
  since a wave 1 mm high is far below the roughness limit at 900 MHz;
- swell 1 m high and 50 m long at 16 times of one wave period. No reference exists yet for this
  sea; the record gives the share of ship snapshots without a sea reflection, the largest change of
  path gain between neighbouring snapshots, and the spread of path gain over the period.

Approach 4 returns power per cell without phase, so it is compared with the sum of the path powers
of Sionna's flat-sea paths at the cell centres and, separately, with the two-ray reference.

Checks, per approach: path gain within 1 dB of the two-ray reference at every ship on the flat sea
and on both swells 1 mm high.

Writes results/baseline_benchmark/record.json.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import sionna.rt as rt
from scipy.special import i0e

from maritime import link, two_ray, water
from maritime import scene as sea_scene
from maritime.common import C, make_log, path_gain_db, ships_at
from maritime.swell import Swell

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_above_water_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "distance_min_m": 50.0,
    "distance_max_m": 5000.0,
    "number_of_distances": 80,
    "sea_margin_m": 200.0,
    "sea_half_width_m": 500.0,
    "facets_per_swell_length": 32,
    "sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0, "slab_thickness_m": 10.0},
    "polarization": "V",
    "max_depth": 3,
    "samples_per_source": 10**6,
    "low_swells_height_length_m": [[0.001, 50.0], [0.001, 0.5]],
    "high_swell_height_length_m": [1.0, 50.0],
    "high_swell_snapshots": 16,
    "scattering_ship_distances_m": [100.0, 500.0, 2000.0],
    "power_map": {"distance_range_m": [60.0, 1060.0], "cell_m": 20.0, "ray_counts": [10**7, 4 * 10**7]},
    "tolerance_db": 1.0,
}
OUT = ROOT / "results" / "baseline_benchmark"

link.require_cuda()
P = PARAMETERS
f = P["frequency_hz"]
wavelength = C / f
k = 2 * np.pi / wavelength
SEA, ETA = water.sea_material(f, P["sea"]["temperature_c"], P["sea"]["salinity_g_per_kg"], P["sea"]["slab_thickness_m"])
FLAGS = dict(max_depth=P["max_depth"], los=True, specular_reflection=True, diffuse_reflection=False,
             refraction=False, diffraction=False)
SOLVER = dict(FLAGS, samples_per_src=P["samples_per_source"], max_num_paths_per_src=P["samples_per_source"])
OUT.mkdir(parents=True, exist_ok=True)
MESHES = OUT / "meshes"
MESHES.mkdir(exist_ok=True)
log = make_log()

buoy_x = -P["distance_max_m"] / 2
h1, h2 = P["buoy_antenna_above_water_m"], P["ship_antenna_height_m"]
distances = np.geomspace(P["distance_min_m"], P["distance_max_m"], P["number_of_distances"])
ships = ships_at(buoy_x, distances, h2)
x_min, x_max = buoy_x - P["sea_margin_m"], buoy_x + distances.max() + P["sea_margin_m"]
flat_buoy = np.array([buoy_x, 0.0, h1])
reference_h, _, _ = two_ray.channel(flat_buoy, ships, wavelength, ETA, P["polarization"])
reference_gain = path_gain_db(reference_h)


def sea_mesh(swell, t=0.0):
    """(mesh file, buoy antenna position, buoy tilt) for a swell at time t; swell None is the flat sea."""
    if swell is None:
        ply = MESHES / "sea_flat.ply"
        sea_scene.write_ply(ply, *sea_scene.flat_sea_mesh(x_min, x_max, -P["sea_half_width_m"], P["sea_half_width_m"]))
        return ply, flat_buoy, 0.0
    ply = MESHES / "sea_swell.ply"
    facet = (2 * np.pi / swell.k) / P["facets_per_swell_length"]
    sea_scene.write_ply(ply, *sea_scene.swell_mesh(x_min, x_max, P["sea_half_width_m"], lambda x: swell.elevation(x, t), facet))
    _, _, antenna, beta = swell.buoy_pose(t, buoy_x, h1)
    return ply, antenna, beta


def timed(function, *args, **kwargs):
    start = time.perf_counter()
    out = function(*args, **kwargs)
    return out, time.perf_counter() - start


# ---- Approach 1: mirror path per facet ----
def mirror_paths(swell, t=0.0):
    ply, antenna, beta = sea_mesh(swell, t)
    return link.channel([("sea", ply, SEA)], antenna, ships, f, P["polarization"], buoy_orientation=(0.0, beta, 0.0), **SOLVER)


# ---- Approach 2: flat sea with a roughness factor ----
def flat_paths(r):
    """(direct, reflection, sine of the grazing angle) per ship from Sionna's flat-sea paths."""
    direct, reflection, sine = np.zeros(len(ships), complex), np.zeros(len(ships), complex), np.zeros(len(ships))
    for i in range(len(ships)):
        d = np.flatnonzero(r.valid[i] & (r.bounces[i] == 0))
        s = np.flatnonzero(r.valid[i] & (r.bounces[i] == 1))
        if len(d) != 1 or len(s) != 1:
            sys.exit(f"FAIL: ship at {distances[i]:.0f} m has {len(d)} direct and {len(s)} reflected paths on the flat sea")
        direct[i] = r.a[i, d[0]] * np.exp(-2j * np.pi * f * r.tau[i, d[0]])
        reflection[i] = r.a[i, s[0]] * np.exp(-2j * np.pi * f * r.tau[i, s[0]])
        sine[i] = (h1 + h2) / (C * r.tau[i, s[0]])
    return direct, reflection, sine


def roughness_factor(rms_height, sine, kind):
    half_g = 2 * (k * rms_height * sine) ** 2
    return np.exp(-half_g) if kind == "Ament" else i0e(half_g)      # i0e(x) = exp(-x) I0(x)


# ---- Approach 3: flat sea with a scattering coefficient ----
def scattering(ship, coefficient):
    """(coherent channel, scattered power, paths, run time) for one ship over the flat sea."""
    ply, antenna, _ = sea_mesh(None)
    scene = rt.load_scene_from_string(sea_scene.scene_xml([("sea", ply, SEA)]), merge_shapes=False)
    scene.frequency = f
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=P["polarization"])
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=P["polarization"])
    scene.add(rt.Transmitter("buoy", position=antenna.tolist()))
    scene.add(rt.Receiver("ship", position=np.asarray(ship, dtype=float).tolist()))
    scene.objects["sea"].radio_material.scattering_coefficient = float(coefficient)
    start = time.perf_counter()
    paths = rt.PathSolver()(scene, max_depth=1, los=True, specular_reflection=True, diffuse_reflection=True, refraction=False,
                            diffraction=False, samples_per_src=P["samples_per_source"],
                            max_num_paths_per_src=P["samples_per_source"])
    a_real, a_imag = (np.array(part).reshape(-1).astype(np.float64) for part in paths.a)
    a = a_real + 1j * a_imag
    tau = np.array(paths.tau).reshape(-1).astype(np.float64)
    valid = np.array(paths.valid).reshape(-1)
    kind = np.array(paths.interactions).reshape(-1)
    diffuse = valid & (kind == rt.InteractionType.DIFFUSE)
    coherent = np.sum((a * np.exp(-2j * np.pi * f * tau))[valid & ~diffuse])
    return coherent, float(np.sum(np.abs(a[diffuse]) ** 2)), int(valid.sum()), time.perf_counter() - start


# ---- Approach 4: ray launching with power counting ----
M = P["power_map"]
map_x = buoy_x + np.arange(M["distance_range_m"][0] + M["cell_m"] / 2, M["distance_range_m"][1], M["cell_m"])
map_distance = map_x - buoy_x


def power_map(swell, rays):
    """(path gain per cell, run time): cells of the receiver plane at the ship antenna height, along the link."""
    ply, antenna, beta = sea_mesh(swell)
    scene = rt.load_scene_from_string(sea_scene.scene_xml([("sea", ply, SEA)]), merge_shapes=False)
    scene.frequency = f
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=P["polarization"])
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=P["polarization"])
    scene.add(rt.Transmitter("buoy", position=np.asarray(antenna, dtype=float).tolist(), orientation=[0.0, float(beta), 0.0]))
    length = M["distance_range_m"][1] - M["distance_range_m"][0]
    start = time.perf_counter()
    rm = rt.RadioMapSolver()(scene, center=[buoy_x + M["distance_range_m"][0] + length / 2, 0.0, h2], size=[length, M["cell_m"]],
                             orientation=[0.0, 0.0, 0.0], cell_size=[M["cell_m"], M["cell_m"]], samples_per_tx=rays, **FLAGS)
    gain = np.asarray(rm.path_gain)[0, 0].astype(np.float64)
    return gain, time.perf_counter() - start


def against_reference(h):
    """Path gain against the two-ray reference per ship; None for a ship no path reached."""
    gain = path_gain_db(h)
    difference = gain - reference_gain
    finite = np.isfinite(difference)
    return {"path_gain_against_reference_db": [float(d) if ok else None for d, ok in zip(difference, finite)],
            "ships_without_any_path": int(np.sum(~finite)),
            "largest_difference_db": float(np.max(np.abs(difference[finite]))),
            "ships_within_tolerance": int(np.sum(np.abs(difference[finite]) <= P["tolerance_db"])),
            "ships": len(ships)}


def show(name, e):
    log(f"  {name}: largest difference {e['largest_difference_db']:.2f} dB, {e['ships_within_tolerance']} of {e['ships']} ships "
        f"within {P['tolerance_db']:g} dB" + (f", run time {e['run_time_s']:.2f} s" if "run_time_s" in e else ""))


record = {"parameters": P, "ship_distance_m": distances.tolist(), "seas": {}}
flat, flat_time = timed(mirror_paths, None)
flat, flat_time = timed(mirror_paths, None)                     # second call: the first includes start-up of the solver
direct, reflection, sine = flat_paths(flat)
low_seas = [("flat sea", None)] + [(f"swell {h * 1e3:g} mm high, {l:g} m long", Swell(h, l)) for h, l in P["low_swells_height_length_m"]]
passes = {}

for name, swell in low_seas:
    log(name)
    S = record["seas"][name] = {}
    r, seconds = timed(mirror_paths, swell)
    reflections = (r.valid & (r.bounces == 1)).sum(axis=-1)
    S["mirror path per facet"] = dict(against_reference(r.h), run_time_s=seconds, sea_reflections_per_ship=reflections.tolist(),
                                      ships_with_exactly_one_sea_reflection=int(np.sum(reflections == 1)))
    show("mirror path per facet", S["mirror path per facet"])
    rms = 0.0 if swell is None else swell.a / np.sqrt(2)
    for kind in ("Ament", "Miller-Brown"):
        key = f"flat sea with the {kind} roughness factor"
        S[key] = dict(against_reference(direct + roughness_factor(rms, sine, kind) * reflection), run_time_s=flat_time)
        show(key, S[key])
    for key, e in S.items():
        passes.setdefault(key, True)
        passes[key] &= bool(e["ships_within_tolerance"] == e["ships"] and e["ships_without_any_path"] == 0)

# ---- Swell 1 m high over one wave period ----
height, length = P["high_swell_height_length_m"]
swell = Swell(height, length)
name = f"swell {height:g} m high, {length:g} m long, one wave period"
log(name)
snapshots = P["high_swell_snapshots"]
gains = {"mirror path per facet": []}
counts = {key: [] for key in gains}
times = []
for n in range(snapshots):
    r, seconds = timed(mirror_paths, swell, n * swell.period / snapshots)
    times.append(seconds)
    gains["mirror path per facet"].append(path_gain_db(r.h))
    counts["mirror path per facet"].append((r.valid & (r.bounces == 1)).sum(axis=-1))
H = record["seas"][name] = {"note": "no reference exists yet for this sea"}
for key in gains:
    g, c = np.array(gains[key]), np.array(counts[key])
    step = np.abs(np.diff(np.concatenate([g, g[:1]]), axis=0))
    H[key] = {"share_of_ship_snapshots_without_a_sea_reflection": float(np.mean(c == 0)),
              "share_of_ship_snapshots_with_several_sea_reflections": float(np.mean(c > 1)),
              "largest_change_between_neighbouring_snapshots_db": float(np.max(step)),
              "median_over_ships_of_the_largest_change_between_neighbouring_snapshots_db": float(np.median(np.max(step, axis=0))),
              "spread_of_path_gain_over_the_period_db": np.ptp(g, axis=0).tolist(),
              "mean_path_gain_against_flat_sea_reference_db": (10 * np.log10(np.mean(10 ** (g / 10), axis=0)) - reference_gain).tolist(),
              "run_time_per_snapshot_s": float(np.mean(times))}
    log(f"  {key}: no sea reflection in {H[key]['share_of_ship_snapshots_without_a_sea_reflection']:.0%} of ship snapshots, "
        f"largest change between neighbouring snapshots {H[key]['largest_change_between_neighbouring_snapshots_db']:.1f} dB "
        f"(median over ships {H[key]['median_over_ships_of_the_largest_change_between_neighbouring_snapshots_db']:.1f} dB)")
for kind in ("Ament", "Miller-Brown"):
    key = f"flat sea with the {kind} roughness factor"
    factor = roughness_factor(swell.a / np.sqrt(2), sine, kind)
    H[key] = {"roughness_factor_per_ship": factor.tolist(),
              "path_gain_against_flat_sea_reference_db": (path_gain_db(direct + factor * reflection) - reference_gain).tolist(),
              "largest_change_between_neighbouring_snapshots_db": 0.0, "spread_of_path_gain_over_the_period_db": 0.0,
              "run_time_per_snapshot_s": flat_time}
    log(f"  {key}: one value for all snapshots; factor {factor.min():.3f} to {factor.max():.3f} over the ships")

# ---- Approach 3 on the swell 1 m high: scattering coefficient from the Ament factor ----
log("flat sea with a scattering coefficient, for the swell 1 m high")
record["scattering_coefficient"] = {"sea": f"swell {height:g} m high, {length:g} m long", "ships": []}
for d in P["scattering_ship_distances_m"]:
    i = int(np.abs(distances - d).argmin())
    factor = float(roughness_factor(swell.a / np.sqrt(2), sine[i], "Ament"))
    coefficient = float(np.sqrt(1 - factor ** 2))
    coherent, scattered, count, seconds = scattering(ships[i], coefficient)
    gain = 10 * np.log10(np.abs(coherent) ** 2 + scattered)
    ament = float(path_gain_db(direct[i] + factor * reflection[i]))
    e = {"distance_m": float(distances[i]), "ament_factor": factor, "scattering_coefficient": coefficient, "paths": count,
         "path_gain_db": float(gain), "coherent_part_db": float(path_gain_db(coherent)),
         "scattered_power_against_coherent_part_db": float(10 * np.log10(scattered) - path_gain_db(coherent)) if scattered > 0 else None,
         "path_gain_against_ament_factor_alone_db": float(gain - ament), "run_time_s": seconds}
    record["scattering_coefficient"]["ships"].append(e)
    log(f"  ship at {e['distance_m']:.0f} m: scattering coefficient {coefficient:.3f}, {count} paths, "
        f"path gain {e['path_gain_against_ament_factor_alone_db']:+.2f} dB against the Ament factor alone, "
        f"scattered power {e['scattered_power_against_coherent_part_db']} dB against the coherent part, {seconds:.2f} s")

# ---- Approach 4: ray launching with power counting ----
log("ray launching with power counting")
cells = np.stack([map_x, np.zeros_like(map_x), np.full_like(map_x, h2)], axis=-1)
cell_reference = link.channel([("sea", sea_mesh(None)[0], SEA)], flat_buoy, cells, f, P["polarization"], **SOLVER)
power_sum_db = 10 * np.log10(np.sum(np.where(cell_reference.valid, np.abs(cell_reference.a) ** 2, 0), axis=-1))
two_ray_cells = path_gain_db(two_ray.channel(flat_buoy, cells, wavelength, ETA, P["polarization"])[0])
record["power_map"] = {"cell_distance_m": map_distance.tolist(), "seas": {}}
for name, sw in low_seas + [(f"swell {height:g} m high, {length:g} m long, t = 0", swell)]:
    by_rays = {}
    for rays in M["ray_counts"]:
        gain, seconds = power_map(sw, rays)
        with np.errstate(divide="ignore"):
            by_rays[rays] = (10 * np.log10(gain), seconds)
    fine, seconds = by_rays[M["ray_counts"][-1]]
    coarse = by_rays[M["ray_counts"][0]][0]
    ok = np.isfinite(fine)
    e = {"cells": len(map_x), "cells_without_power": int(np.sum(~ok)), "run_time_s": seconds,
         "largest_difference_from_power_sum_of_flat_sea_paths_db": float(np.max(np.abs(fine[ok] - power_sum_db[ok]))),
         "largest_difference_from_two_ray_reference_db": float(np.max(np.abs(fine[ok] - two_ray_cells[ok]))),
         "median_difference_from_two_ray_reference_db": float(np.median(np.abs(fine[ok] - two_ray_cells[ok]))),
         "largest_change_between_ray_counts_db": float(np.max(np.abs(fine[ok & np.isfinite(coarse)] - coarse[ok & np.isfinite(coarse)]))),
         "path_gain_db": [float(v) if g else None for v, g in zip(fine, ok)]}
    record["power_map"]["seas"][name] = e
    log(f"  {name}: {e['largest_difference_from_power_sum_of_flat_sea_paths_db']:.2f} dB from the power sum of flat-sea paths, "
        f"{e['largest_difference_from_two_ray_reference_db']:.2f} dB from the two-ray reference (median "
        f"{e['median_difference_from_two_ray_reference_db']:.2f} dB), {e['largest_change_between_ray_counts_db']:.2f} dB between ray counts, "
        f"{e['cells_without_power']} cells without power, {seconds:.2f} s")

record["checks"] = {"within_1_db_of_the_two_ray_reference_on_the_flat_sea_and_on_swells_1_mm_high": passes}
record["passed"] = all(passes.values())
(OUT / "record.json").write_text(json.dumps(record, indent=1))
log(f"within 1 dB on the flat sea and both swells 1 mm high: {passes}")
log(("passed" if record["passed"] else "FAILED") + f" -> {OUT / 'record.json'}")
