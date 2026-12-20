"""Realistic-wave check: the sea reflections Sionna returns on realistic regular waves, against the true mirror points.

The project has one Sionna, its fork of Sionna RT 2.0.1 (requirements.txt). Three variants of it
are run, each in its own record:
- "stock": no sea mesh registered, so Sionna runs its original mirror test and field calculation;
- "neighbour_normals": the sea mesh registered for the mirror test that takes its threshold from
  the normals of the neighbouring facets (--neighbour);
- "neighbour_normals_curved_mirror_factor": the same with the curved-mirror factor in the field
  calculation (--neighbour --factor).
Every number of a record comes from a Sionna solve. The script fails if the installed Sionna is not
the fork.

Cases: 16 regular waves with the height and length of real seas, a wind sea 5 to 100 m long with a
height of 1/40 and 1/20 of the length, and a swell 100 to 300 m long with a height of 1/200 to 1/50
of the length; 8 moments of one wave period; eight ships from 50 m to 5 km.

Settings: buoy antenna 2 m above the water, riding the wave; ship antenna 15 m above mean sea
level; 900 MHz, V; strip mesh with facets of at most 5 cm; 3x10^7 rays; one bounce.

True mirror points: the points of the smooth wave that mirror the buoy antenna to the ship antenna,
from geometry alone (maritime/mirror_points.py), not blocked by the sea.

Measured per wave, moment, and ship:
- the number of true mirror points and of returned sea reflections, and the number of places of the
  returned reflections (reflections closer than 1 m form one place);
- "found", the true mirror points with a returned reflection within 1 m, and "exact", the returned
  reflections within 1 m of a true mirror point;
- the same two counts within a quarter of the wave length; inside that distance a reflection
  lies on the same face of the wave as a true mirror point;
- for the returned reflections within 1 m of a true mirror point, the difference between their path
  length and the path length through that mirror point;
- the path gain of the direct path plus every returned sea reflection, the path gain of the two-ray
  formula for a flat sea at mean sea level under the buoy antenna of that moment, and the strength
  and phase of the summed sea reflections against the reflection of that formula;
- the strongest sea reflection against a perfect flat mirror of the same path length.

Counted per ship moment by --collect: "duplicated", more reflections than places; "shifted", a
returned reflection on the same face as a true mirror point and more than 1 m from it; "extra", a
returned reflection on the same face as no true mirror point; "missing", a true mirror point with
no returned reflection on its face.

Flat-sea control (--flat): the same ships over a flat sea of one facet, the buoy antenna upright
2 m above it. --collect compares the two changed variants with the original one there.

Usage:
  realistic_wave_check.py --reference                 true mirror points (numpy and scipy only)
  realistic_wave_check.py --run                       original mirror test and field calculation
  realistic_wave_check.py --run --neighbour           with the mirror test from the neighbouring facets' normals
  realistic_wave_check.py --run --neighbour --factor  with that mirror test and the curved-mirror factor
  realistic_wave_check.py --run --neighbour --rays 1e8   a variant with another number of rays
  realistic_wave_check.py --run --neighbour --factor --blocking-tolerance 1e9   a variant with another blocking
                                                      tolerance [m]; a very large value switches the blocking test off
  realistic_wave_check.py --flat [--neighbour [--factor]]  the flat-sea control of a variant
  realistic_wave_check.py --collect                   merge into record.json

Writes results/realistic_wave_check/{reference,<label>,flat_<label>,record}.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from maritime import mirror_points as geometry
from maritime.swell import Swell

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_above_water_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "ship_distances_m": [50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 3500.0, 5000.0],
    "sea_margin_m": 200.0,
    "sea_half_width_m": 500.0,
    "facets_per_wave_length": 32,
    "largest_facet_m": 0.05,
    "sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0, "slab_thickness_m": 10.0},
    "polarization": "V",
    "samples_per_source": 3 * 10**7,
    "largest_number_of_paths_per_solve": 6 * 10**6,
    "moments_per_period": 8,
    "waves_height_length_m": [[0.125, 5.0], [0.25, 5.0], [0.25, 10.0], [0.5, 10.0], [0.5, 20.0], [1.0, 20.0],      # wind sea
                              [1.25, 50.0], [2.5, 50.0], [2.5, 100.0],
                              [0.5, 100.0], [1.0, 100.0], [2.0, 100.0], [1.0, 200.0], [2.0, 200.0],                # swell
                              [1.5, 300.0], [3.0, 300.0]],
    "place_gap_m": 1.0,
    "tolerance_m": 1.0,
    "same_face_share_of_wave_length": 0.25,
    "search_step_m": 0.01,
}
P = PARAMETERS
OUT = ROOT / "results" / "realistic_wave_check"
C = 299792458.0
wavelength = C / P["frequency_hz"]
h1, h2 = P["buoy_antenna_above_water_m"], P["ship_antenna_height_m"]
distances = np.array(P["ship_distances_m"])
buoy_x = -distances.max() / 2
x_min, x_max = buoy_x - P["sea_margin_m"], buoy_x + distances.max() + P["sea_margin_m"]
pairs = [tuple(pair) for pair in P["waves_height_length_m"]]
moments = range(P["moments_per_period"])


def key(height, length):
    return f"{height:g} x {length:g}"


def reference():
    """True mirror points, as distance from the buoy and as path length, for every wave, moment, and ship."""
    out, lengths = {}, {}
    for height, length in pairs:
        swell = Swell(height, length)
        entry, entry_lengths = [], []
        for n in moments:
            t = n * swell.period / P["moments_per_period"]
            _, _, antenna, _ = swell.buoy_pose(t, buoy_x, h1)
            A = np.array([antenna[0], antenna[2]])
            found = [geometry.mirror_points(swell, t, A, [buoy_x + d, h2], P["search_step_m"]) for d in distances]
            entry.append([[p["x"] - buoy_x for p in ship] for ship in found])
            entry_lengths.append([[p["length"] for p in ship] for ship in found])
        out[key(height, length)], lengths[key(height, length)] = entry, entry_lengths
        print(f"wave {height:g} m high, {length:g} m long: true mirror points per ship at the first moment "
              f"{[len(v) for v in entry[0]]}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reference.json").write_text(json.dumps({"parameters": P, "mirror_point_from_buoy_m": out,
                                                    "mirror_point_path_length_m": lengths}))


def compare(true, returned, true_length, returned_length, wave_length):
    """Counts for one ship and moment, and the path-length difference of the reflections at a true mirror point."""
    order = np.argsort(np.asarray(returned, float))
    true, returned = np.asarray(true, float), np.asarray(returned, float)[order]
    true_length, returned_length = np.asarray(true_length, float), np.asarray(returned_length, float)[order]
    row = {"true": len(true), "returned": len(returned),
           "places": 0 if len(returned) == 0 else 1 + int(np.sum(np.diff(returned) > P["place_gap_m"])),
           "found": 0, "exact": 0, "found_same_face": 0, "exact_same_face": 0,
           "path_length_difference_median_m": None, "path_length_difference_largest_m": None}
    if len(true) and len(returned):
        d = np.abs(true[:, None] - returned[None, :])
        near = P["same_face_share_of_wave_length"] * wave_length
        row["found"], row["exact"] = int(np.sum(d.min(axis=1) <= P["tolerance_m"])), int(np.sum(d.min(axis=0) <= P["tolerance_m"]))
        row["found_same_face"], row["exact_same_face"] = int(np.sum(d.min(axis=1) <= near)), int(np.sum(d.min(axis=0) <= near))
        at_mirror_point = d.min(axis=0) <= P["tolerance_m"]
        if at_mirror_point.any():
            difference = np.abs(returned_length - true_length[d.argmin(axis=0)])[at_mirror_point]
            row["path_length_difference_median_m"] = float(np.median(difference))
            row["path_length_difference_largest_m"] = float(difference.max())
    return row


def run(neighbour, factor, rays, flat, blocking_tolerance=None):
    import sionna.rt as rt
    import sionna.rt.path_solvers.image_method as image_method

    from maritime import link, two_ray, water
    from maritime import scene as sea_scene
    from maritime.common import make_log, ships_at

    link.require_cuda()
    if not hasattr(image_method, "NeighbourNormals"):
        sys.exit("FAIL: this project runs on its fork of Sionna RT, installed from requirements.txt")
    if factor and not neighbour:
        sys.exit("FAIL: --factor needs --neighbour")
    label = ("neighbour_normals_curved_mirror_factor" if factor else "neighbour_normals") if neighbour else "stock"
    if rays is not None:                                    # a ray count other than the standard one, named in the label
        label += f"_rays_{rays:g}"
    if blocking_tolerance is not None:                      # a blocking tolerance other than the standard one, named in the label
        if not neighbour:
            sys.exit("FAIL: --blocking-tolerance needs --neighbour")
        label += f"_blocking_tolerance_{blocking_tolerance:g}"
    meshes = OUT / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    log = make_log()
    f = P["frequency_hz"]
    SEA, ETA = water.sea_material(f, P["sea"]["temperature_c"], P["sea"]["salinity_g_per_kg"], P["sea"]["slab_thickness_m"])
    ships = ships_at(buoy_x, distances, h2)
    solver = rt.PathSolver()
    flags = dict(max_depth=1, los=True, specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=False,
                 samples_per_src=int(rays) if rays is not None else P["samples_per_source"],
                 max_num_paths_per_src=P["largest_number_of_paths_per_solve"])

    def solve(ply, corner_x, corner_z, antenna, tilt):
        """One scene: per ship, the fields of the direct path and of the sea reflections, their positions and delays."""
        scene = rt.load_scene_from_string(sea_scene.scene_xml([("sea", ply, SEA)]), merge_shapes=False)
        scene.frequency = f
        scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=P["polarization"])
        scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=P["polarization"])
        scene.add(rt.Transmitter("buoy", position=np.asarray(antenna, dtype=float).tolist(), orientation=[0.0, float(tilt), 0.0]))
        for g, ship in enumerate(ships):
            scene.add(rt.Receiver(f"ship{g}", position=ship.tolist()))
        if neighbour:
            image_method.set_neighbour_normals(scene.objects["sea"].mi_mesh, corner_x[0], corner_x[1] - corner_x[0], corner_z,
                                               curved_mirror_factor=factor,
                                               **({} if blocking_tolerance is None else {"blocking_tolerance": blocking_tolerance}))
        start = time.perf_counter()
        paths = solver(scene, **flags)
        a_real, a_imag = (np.array(v) for v in paths.a)
        a = (a_real + 1j * a_imag).reshape(len(ships), -1).astype(np.complex128)
        tau = np.array(paths.tau).reshape(len(ships), -1).astype(np.float64)
        valid = np.array(paths.valid).reshape(len(ships), -1)
        bounce = np.array(paths.interactions).reshape(len(ships), -1) != rt.InteractionType.NONE
        x = np.array(paths.vertices).reshape(len(ships), -1, 3)[:, :, 0].astype(np.float64)
        seconds = time.perf_counter() - start
        if neighbour:
            image_method.clear_neighbour_normals()
        flat_link, _, _ = two_ray.channel(np.asarray(antenna, dtype=float), ships, wavelength, ETA, P["polarization"],
                                          tx_rotation=two_ray.rotation_about_y(tilt))
        return a * np.exp(-2j * np.pi * f * tau), np.abs(a), tau, valid & bounce, valid & ~bounce, x, flat_link, seconds

    def link_outcome(field, reflected, straight, flat_link):
        direct, reflection = field[straight].sum(), field[reflected].sum()
        total = direct + reflection
        cell = {"direct_path_present": bool(straight.any()),
                "path_gain_db": float(20 * np.log10(abs(total))) if abs(total) > 0 else None,
                "flat_sea_path_gain_db": float(20 * np.log10(abs(flat_link))),
                "reflection_strength_against_flat_db": None, "reflection_phase_against_flat_deg": None}
        if reflected.any() and straight.any():
            flat_reflection = flat_link - direct
            cell["reflection_strength_against_flat_db"] = float(20 * np.log10(abs(reflection / flat_reflection)))
            cell["reflection_phase_against_flat_deg"] = float(np.degrees(np.angle(reflection / flat_reflection)))
        return cell

    if flat:
        ply = meshes / f"flat_{label}.ply"
        sea_scene.write_ply(ply, *sea_scene.flat_sea_mesh(x_min, x_max, -P["sea_half_width_m"], P["sea_half_width_m"]))
        field, _, _, reflected, straight, _, flat_link, seconds = solve(ply, np.array([x_min, x_max]), np.zeros(2),
                                                                         [buoy_x, 0.0, h1], 0.0)
        rows = [dict(link_outcome(field[g], reflected[g], straight[g], flat_link[g]), sea_reflections=int(reflected[g].sum()))
                for g in range(len(ships))]
        (OUT / f"flat_{label}.json").write_text(json.dumps({"sionna": label, "parameters": P, "ships": rows}))
        log(f"{label} flat sea: sea reflections per ship {[r['sea_reflections'] for r in rows]}; {seconds:.1f} s "
            f"-> {OUT / ('flat_' + label + '.json')}")
        return

    file = OUT / "reference.json"
    if not file.exists():
        sys.exit(f"FAIL: {file} is missing; run --reference first")
    true_points, true_lengths = (json.loads(file.read_text())[k] for k in ("mirror_point_from_buoy_m", "mirror_point_path_length_m"))
    part = {"sionna": label, "parameters": P, "waves": {}}
    for height, length in pairs:
        swell = Swell(height, length)
        facet = min(length / P["facets_per_wave_length"], P["largest_facet_m"])
        rows, total_seconds = [], 0.0
        for n in moments:
            t = n * swell.period / P["moments_per_period"]
            ply = meshes / f"{label}.ply"
            corner_x = sea_scene.swell_corners(x_min, x_max, facet)
            sea_scene.write_ply(ply, *sea_scene.swell_mesh(x_min, x_max, P["sea_half_width_m"], lambda x: swell.elevation(x, t), facet))
            _, _, antenna, tilt = swell.buoy_pose(t, buoy_x, h1)
            field, strength, tau, reflected, straight, x, flat_link, seconds = solve(ply, corner_x, swell.elevation(corner_x, t), antenna, tilt)
            total_seconds += seconds
            cells = []
            for g in range(len(ships)):
                cell = compare(true_points[key(height, length)][n][g], x[g][reflected[g]] - buoy_x,
                               true_lengths[key(height, length)][n][g], C * tau[g][reflected[g]], length)
                cell.update(link_outcome(field[g], reflected[g], straight[g], flat_link[g]))
                # Strongest sea reflection against a perfect flat mirror of the same path length; above 1 the wave is focused
                cell["strongest_reflection_over_perfect_flat_mirror"] = (
                    float(np.max(strength[g][reflected[g]] * 4 * np.pi * C * tau[g][reflected[g]] / wavelength)) if reflected[g].any() else None)
                cells.append(cell)
            rows.append(cells)
        part["waves"][key(height, length)] = {"moments": rows, "run_time_of_solves_s": total_seconds}
        total = lambda k: sum(r[k] for m in rows for r in m)
        log(f"{label} wave {height:g} m x {length:g} m: true {total('true')}, returned {total('returned')}, "
            f"found {total('found')}, exact {total('exact')} (1 m); {total_seconds:.1f} s")
    (OUT / f"{label}.json").write_text(json.dumps(part))
    log(f"-> {OUT / (label + '.json')}")


def collect():
    rows = []
    for file in sorted(OUT.glob("*.json")):
        if file.name in ("reference.json", "record.json") or file.name.startswith("flat_"):
            continue
        part = json.loads(file.read_text())
        for name, case in part["waves"].items():
            height, length = (float(v) for v in name.split(" x "))
            for g, d in enumerate(distances):
                cells = [m[g] for m in case["moments"]]
                s = lambda k: int(sum(c[k] for c in cells))
                have = lambda k: [c[k] for c in cells if c[k] is not None]
                duplicated = [c["returned"] > c["places"] for c in cells]
                shifted = [c["exact"] < c["exact_same_face"] for c in cells]
                extra = [c["exact_same_face"] < c["returned"] for c in cells]
                missing = [c["found_same_face"] < c["true"] for c in cells]
                rows.append({
                    "sionna": part["sionna"], "wave_height_m": height, "wave_length_m": length, "ship_distance_m": float(d),
                    "wave_height_times_sine_of_grazing_angle_over_an_eighth_of_the_wavelength":
                        float(height * (h1 + h2) / np.hypot(d, h1 + h2) / (wavelength / 8)),
                    "moments": len(cells), "true_mirror_points": s("true"), "returned_reflections": s("returned"), "places": s("places"),
                    "true_mirror_points_found_within_1_m": s("found"), "returned_reflections_within_1_m_of_a_true_mirror_point": s("exact"),
                    "moments_without_a_reflection": int(sum(c["returned"] == 0 for c in cells)),
                    "moments_with_a_duplicated_reflection": int(sum(duplicated)),
                    "moments_with_a_shifted_reflection": int(sum(shifted)),
                    "moments_with_an_extra_reflection": int(sum(extra)),
                    "moments_with_a_missing_reflection": int(sum(missing)),
                    "moments_with_none_of_the_four": int(sum(not (a or b or c or e) for a, b, c, e in zip(duplicated, shifted, extra, missing))),
                    "median_path_length_difference_m": float(np.median(have("path_length_difference_median_m"))) if have("path_length_difference_median_m") else None,
                    "largest_path_length_difference_m": max(have("path_length_difference_largest_m"), default=None),
                    "strongest_reflection_over_perfect_flat_mirror": max(have("strongest_reflection_over_perfect_flat_mirror"), default=None)})
    # Flat-sea control: the two changed variants against the original one
    control = {}
    flat = {file.stem[len("flat_"):]: json.loads(file.read_text())["ships"] for file in sorted(OUT.glob("flat_*.json"))}
    if "stock" not in flat:
        sys.exit("FAIL: the flat-sea control of the original variant is missing; run --flat first")
    for label, ships in flat.items():
        if label == "stock":
            continue
        control[label] = {"sea_reflections_per_ship": sorted({r["sea_reflections"] for r in ships}),
                          "largest_path_gain_difference_from_stock_db":
                              float(max(abs(r["path_gain_db"] - q["path_gain_db"]) for r, q in zip(ships, flat["stock"])))}
    control["stock"] = {"sea_reflections_per_ship": sorted({r["sea_reflections"] for r in flat["stock"]}),
                        "largest_path_gain_difference_from_the_two_ray_formula_db":
                            float(max(abs(r["path_gain_db"] - r["flat_sea_path_gain_db"]) for r in flat["stock"]))}
    (OUT / "record.json").write_text(json.dumps({"parameters": P, "flat_sea_control": control, "rows": rows}, indent=1))
    print(f"flat-sea control: {control}")
    print(f"{len(rows)} rows -> {OUT / 'record.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--neighbour", action="store_true")
    parser.add_argument("--factor", action="store_true")
    parser.add_argument("--rays", type=float)
    parser.add_argument("--blocking-tolerance", type=float)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.reference:
        reference()
    elif args.collect:
        collect()
    elif args.run or args.flat:
        run(args.neighbour, args.factor, args.rays, args.flat, args.blocking_tolerance)
    else:
        parser.error("one of --reference, --run, --flat, --collect is required")
