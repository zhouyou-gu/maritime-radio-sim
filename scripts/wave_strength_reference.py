"""Ground truth for the strength and phase of the sea reflection on a wave: field calculations without rays and without facets.

Both calculations give, in two dimensions, the field that the smooth wave adds at the ship antenna
(maritime/surface_field.py), for the cases of scripts/realistic_wave_check.py: the same 16 regular
waves, 8 moments, buoy position, antenna heights, and ship distances, at 900 MHz with vertical
polarization. The sea is uniform across the link, so a calculation in the vertical plane of the link
describes it.

- Full-wave calculation, the ground truth: the integral equation of the surface field solved by the
  method of moments, with sea water as an impedance surface. No ray assumption enters. One matrix
  covers the sea from 40 m behind the buoy to 40 m beyond the farthest ship of the run (1 km by
  default), so it gives the ships up to that distance.
- Kirchhoff surface integral: each lit point of the sea carries the field of a flat sea tilted like
  the surface there. It is an approximation, covers every ship distance, and is compared with the
  full-wave calculation at the ships both cover. Two variants are recorded: with shadowing, points
  hidden from buoy or ship by the sea are left out; without shadowing, every point that faces the
  buoy counts.

Each result is reported as the reflection against the flat sea: the field the wavy sea adds at the
ship divided by the field a flat sea at mean sea level adds, for the same antenna positions and
computed by the same method. It is 1 for a flat sea. Along a sea uniform across the link this ratio
of the two-dimensional calculation equals that of a point source, since the spreading across the
link changes every contribution by the same amount. The reference reflection of the link is this
ratio times the flat-sea reflection of the two-ray formula, and the reference path gain adds the
direct path.

The incident field is tapered to zero over the last 20 m at both ends of the sea, in the wavy and
in the flat calculation alike. Surface points are spaced a tenth of the wavelength.

Usage:
  wave_strength_reference.py --check          both methods on a flat sea against the image of the source
  wave_strength_reference.py --full-wave      full-wave calculation (heavy: about 8 GB of memory at 1 km)
  wave_strength_reference.py --full-wave --farthest 500   the same for ships up to 500 m only
  wave_strength_reference.py --kirchhoff      Kirchhoff surface integral
  wave_strength_reference.py --collect        merge, and set the Sionna records of
                                              results/realistic_wave_check/ beside the ground truth

Needs numpy and scipy. Writes results/wave_strength_reference/{full_wave_<farthest>,kirchhoff,record}.json.
--collect uses the full-wave run with the farthest ship, and records the run before it as a check
of the length of the sea.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import realistic_wave_check as cases
from maritime import surface_field as field
from maritime import two_ray, water
from maritime.swell import Swell

S = cases.P
PARAMETERS = {
    "points_per_wavelength": 10,
    "sea_margin_m": 40.0,
    "taper_length_m": 20.0,
    "full_wave_farthest_ship_m": 1000.0,
    "threads": 20,
    "sionna_records": ["stock", "neighbour_normals", "neighbour_normals_curved_mirror_factor"],
    "check_ships_m": [50.0, 100.0, 200.0, 500.0],
}
P = PARAMETERS
OUT = ROOT / "results" / "wave_strength_reference"
C = 299792458.0
f = S["frequency_hz"]
wavelength = C / f
k = 2 * np.pi / wavelength
h1, h2 = S["buoy_antenna_above_water_m"], S["ship_antenna_height_m"]
distances = cases.distances
buoy_x = cases.buoy_x
pairs = cases.pairs
moments = cases.moments
_, ETA = water.sea_material(f, S["sea"]["temperature_c"], S["sea"]["salinity_g_per_kg"], S["sea"]["slab_thickness_m"])
beta = field.impedance_factor(ETA, S["polarization"])
dx = wavelength / P["points_per_wavelength"]


def sea_points(farthest):
    return np.arange(buoy_x - P["sea_margin_m"] + dx / 2, buoy_x + farthest + P["sea_margin_m"], dx)


def antenna(swell, n):
    t = n * swell.period / S["moments_per_period"]
    _, _, position, _ = swell.buoy_pose(t, buoy_x, h1)
    return t, (float(position[0]), float(position[2]))


def pair_of(value):
    return [float(np.real(value)), float(np.imag(value))]


def log(start, message):
    print(f"[{time.time() - start:6.0f} s] {message}", flush=True)


def check():
    """Both methods on a flat sea, against the image of the source times the flat-sea reflection factor."""
    ships = P["check_ships_m"]
    x = sea_points(max(ships))
    zero = np.zeros_like(x)
    source = (buoy_x, h1)
    receivers = [(buoy_x + d, h2) for d in ships]
    incident = field.line_source(k, x, zero, source) * field.end_taper(x, P["taper_length_m"])
    matrix = field.assemble(k, beta, x, zero, zero, zero, dx, P["threads"])
    surface, sweeps, residual = field.solve(matrix, incident)
    exact = field.flat_sea_added_field(k, beta, source, receivers)
    full = field.radiate(k, beta, x, zero, zero, dx, surface, receivers) / exact
    integral = field.radiate(k, beta, x, zero, zero, dx, field.tangent_plane_field(k, beta, x, zero, zero, source, incident),
                             receivers, seen_only=True) / exact
    print(f"flat sea, {len(x)} surface points, {sweeps} sweeps, residual {residual:.1e}")
    for name, value in (("full-wave", full), ("Kirchhoff surface integral", integral)):
        print(f"  {name}: strength against the image [dB] {np.round(20 * np.log10(np.abs(value)), 2).tolist()}, "
              f"phase [deg] {np.round(np.degrees(np.angle(value)), 1).tolist()} at ships {ships} m")


def full_wave(farthest):
    start = time.time()
    ships = distances[distances <= farthest]
    receivers = [(buoy_x + d, h2) for d in ships]
    x = sea_points(ships.max())
    taper = field.end_taper(x, P["taper_length_m"])
    zero = np.zeros_like(x)
    log(start, f"{len(x)} surface points, matrix {len(x) ** 2 * 8 / 1e9:.1f} GB")
    # The flat sea first: one matrix, one solve for all antenna positions
    matrix = field.assemble(k, beta, x, zero, zero, zero, dx, P["threads"])
    every = [(height, length, n) for height, length in pairs for n in moments]
    incident = np.stack([field.line_source(k, x, zero, antenna(Swell(height, length), n)[1]) * taper for height, length, n in every], axis=1)
    surfaces, sweeps, residual = field.solve(matrix, incident)
    del matrix, incident
    flat = {case: field.radiate(k, beta, x, zero, zero, dx, surfaces[:, i], receivers) for i, case in enumerate(every)}
    del surfaces
    log(start, f"flat sea done: {sweeps} sweeps, residual {residual:.1e}")
    out = {"parameters": P, "farthest_ship_m": farthest, "ship_distances_m": ships.tolist(), "surface_points": len(x), "cases": {}}
    file = OUT / f"full_wave_{farthest:g}.json"
    for height, length in pairs:
        swell = Swell(height, length)
        entry = []
        for n in moments:
            t, source = antenna(swell, n)
            z, dz = swell.elevation(x, t), swell.slope(x, t)
            matrix = field.assemble(k, beta, x, z, dz, -swell.k**2 * z, dx, P["threads"])
            surface, sweeps, residual = field.solve(matrix, field.line_source(k, x, z, source) * taper)
            del matrix
            added = field.radiate(k, beta, x, z, dz, dx, surface, receivers)
            direct = field.line_source(k, np.array([r[0] for r in receivers]), np.array([r[1] for r in receivers]), source)
            entry.append({"sweeps": sweeps, "residual": residual,
                          "reflection_against_flat_sea": [pair_of(v) for v in added / flat[(height, length, n)]],
                          "added_field_over_direct_field": [pair_of(v) for v in added / direct]})
            log(start, f"wave {height:g} m x {length:g} m, moment {n}: {sweeps} sweeps, residual {residual:.1e}, reflection against "
                       f"the flat sea {np.round(20 * np.log10(np.abs(added / flat[(height, length, n)])), 1).tolist()} dB")
        out["cases"][cases.key(height, length)] = entry
        OUT.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(out))
    log(start, f"-> {file}")


def kirchhoff():
    start = time.time()
    receivers = [(buoy_x + d, h2) for d in distances]
    x = sea_points(distances.max())
    taper = field.end_taper(x, P["taper_length_m"])
    zero = np.zeros_like(x)
    out = {"parameters": P, "ship_distances_m": distances.tolist(), "surface_points": len(x), "cases": {}}
    for height, length in pairs:
        swell = Swell(height, length)
        entry = []
        for n in moments:
            t, source = antenna(swell, n)
            z, dz = swell.elevation(x, t), swell.slope(x, t)
            incident = field.line_source(k, x, z, source) * taper
            added = field.radiate(k, beta, x, z, dz, dx, field.tangent_plane_field(k, beta, x, z, dz, source, incident),
                                  receivers, seen_only=True)
            open_sea = field.radiate(k, beta, x, z, dz, dx,
                                     field.tangent_plane_field(k, beta, x, z, dz, source, incident, shadowing=False), receivers)
            flat = field.radiate(k, beta, x, zero, zero, dx,
                                 field.tangent_plane_field(k, beta, x, zero, zero, source, field.line_source(k, x, zero, source) * taper),
                                 receivers, seen_only=True)
            # Direct path blocked by the sea: the straight line from antenna to ship passes under the surface
            blocked = [bool(np.any((x > source[0]) & (x < r[0]) & (z > source[1] + (r[1] - source[1]) * (x - source[0]) / (r[0] - source[0]))))
                       for r in receivers]
            entry.append({"reflection_against_flat_sea": [pair_of(v) for v in added / flat],
                          "reflection_against_flat_sea_without_shadowing": [pair_of(v) for v in open_sea / flat],
                          "direct_path_blocked": blocked})
        out["cases"][cases.key(height, length)] = entry
        log(start, f"wave {height:g} m x {length:g} m done")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kirchhoff.json").write_text(json.dumps(out))
    log(start, f"-> {OUT / 'kirchhoff.json'}")


def collect():
    """One row per wave, ship, and moment: the reflection against the flat sea of each calculation, the reference path gain, and each Sionna record."""
    runs = sorted(OUT.glob("full_wave_*.json"), key=lambda file: float(file.stem.split("_")[-1]))       # the farthest run last
    if not runs:
        sys.exit(f"FAIL: no full-wave run in {OUT}; run --full-wave first")
    full = json.loads(runs[-1].read_text())
    shorter = json.loads(runs[-2].read_text()) if len(runs) > 1 else None
    integral = json.loads((OUT / "kirchhoff.json").read_text())
    sionna = {label: json.loads((cases.OUT / f"{label}.json").read_text())["waves"] for label in P["sionna_records"]}
    ships = np.stack([buoy_x + distances, np.zeros_like(distances), np.full_like(distances, h2)], axis=-1)
    rows = []
    for height, length in pairs:
        swell = Swell(height, length)
        name = cases.key(height, length)
        for n in moments:
            t = n * swell.period / S["moments_per_period"]
            _, _, position, tilt = swell.buoy_pose(t, buoy_x, h1)
            flat_link, d1, _ = two_ray.channel(np.asarray(position, dtype=float), ships, wavelength, ETA, S["polarization"],
                                               tx_rotation=two_ray.rotation_about_y(tilt))
            direct = wavelength / (4 * np.pi * d1) * np.exp(-2j * np.pi * d1 / wavelength)
            flat_reflection = flat_link - direct
            for g, d in enumerate(distances):
                row = {"wave_height_m": height, "wave_length_m": length, "moment": n, "ship_distance_m": float(d),
                       "wave_height_times_sine_of_grazing_angle_over_an_eighth_of_the_wavelength":
                           float(height * (h1 + h2) / np.hypot(d, h1 + h2) / (wavelength / 8)),
                       "direct_path_blocked": integral["cases"][name][n]["direct_path_blocked"][g]}
                ratios = {"kirchhoff": complex(*integral["cases"][name][n]["reflection_against_flat_sea"][g]),
                          "kirchhoff_without_shadowing": complex(*integral["cases"][name][n]["reflection_against_flat_sea_without_shadowing"][g])}
                if d in full["ship_distances_m"]:
                    ratios["full_wave"] = complex(*full["cases"][name][n]["reflection_against_flat_sea"][full["ship_distances_m"].index(d)])
                if shorter is not None and d in shorter["ship_distances_m"]:                    # the same ship from a shorter sea, as a check
                    ratios["full_wave_shorter_sea"] = complex(
                        *shorter["cases"][name][n]["reflection_against_flat_sea"][shorter["ship_distances_m"].index(d)])
                for method, w in ratios.items():
                    row[f"{method}_reflection_against_flat_sea_db"] = float(20 * np.log10(max(abs(w), 1e-12)))
                    row[f"{method}_reflection_against_flat_sea_phase_deg"] = float(np.degrees(np.angle(w)))
                    row[f"{method}_path_gain_db"] = float(20 * np.log10(abs(direct[g] + w * flat_reflection[g])))
                row["flat_sea_path_gain_db"] = float(20 * np.log10(abs(flat_link[g])))
                for label, record in sionna.items():
                    cell = record[name]["moments"][n][g]
                    row[f"{label}_path_gain_db"] = cell["path_gain_db"]
                    row[f"{label}_reflection_strength_against_flat_db"] = cell["reflection_strength_against_flat_db"]
                    row[f"{label}_reflection_phase_against_flat_deg"] = cell["reflection_phase_against_flat_deg"]
                    row[f"{label}_sea_reflections"] = cell["returned"]
                    row["true_mirror_points"] = cell["true"]
                rows.append(row)
    (OUT / "record.json").write_text(json.dumps({"parameters": P, "case_parameters": S, "sionna_records": list(sionna), "rows": rows}, indent=1))
    print(f"{len(rows)} rows -> {OUT / 'record.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for mode in ("check", "full-wave", "kirchhoff", "collect"):
        parser.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--farthest", type=float, default=P["full_wave_farthest_ship_m"])
    args = parser.parse_args()
    if args.check:
        check()
    elif args.full_wave:
        full_wave(args.farthest)
    elif args.kirchhoff:
        kirchhoff()
    elif args.collect:
        collect()
    else:
        parser.error("one of --check, --full-wave, --kirchhoff, --collect is required")
