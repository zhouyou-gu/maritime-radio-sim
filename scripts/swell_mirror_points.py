"""Mirror points of a smooth regular swell, from geometry alone: the reference for the reflections a ray tracer returns.

No ray tracer and no mesh. The sea is the smooth curve z = (H/2) cos(k x - w t), uniform across the
link. A mirror point is a point of that curve with a stationary length of the path buoy antenna -> point ->
ship antenna (Fermat's principle): there the surface tilt reflects the ray to the ship.
The script finds every such point between buoy and ship, and keeps it if the surface faces both
antennas there and neither leg of the path cuts through the water.

For each mirror point the record gives its distance from the buoy, the path length against the
shortest mirror path of that ship and moment, its kind (path length smallest or largest there), and
a textbook estimate of its strength against a flat mirror from the bend of the path length at the
point (stationary phase); the estimate grows without limit where two mirror points merge.

Geometry of scripts/realistic_wave_check.py: buoy antenna 2 m above the water on a mast that rides
the swell, ship antenna 15 m above mean sea level, ships listed below, 8 moments of one wave period.

Needs numpy and scipy. Writes results/swell_mirror_points/record.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from maritime import mirror_points as geometry
from maritime.swell import Swell

PARAMETERS = {
    "buoy_antenna_above_water_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "distance_min_m": 50.0, "distance_max_m": 5000.0, "number_of_distances": 80,
    "listed_ship_distances_m": [100.0, 500.0, 2000.0],
    "swells_height_length_m": [[0.01, 50.0], [1.0, 50.0], [3.0, 200.0]],
    "moments_per_period": 8,
    "search_step_m": 0.01,
    "frequency_hz": 900e6,
}
P = PARAMETERS
OUT = ROOT / "results" / "swell_mirror_points"
h1, h2 = P["buoy_antenna_above_water_m"], P["ship_antenna_height_m"]
buoy_x = -P["distance_max_m"] / 2
all_distances = np.geomspace(P["distance_min_m"], P["distance_max_m"], P["number_of_distances"])
distances = [float(all_distances[np.abs(all_distances - v).argmin()]) for v in P["listed_ship_distances_m"]]
wavelength = 299792458.0 / P["frequency_hz"]


def mirror_points(swell, t, d):
    """Mirror points of the smooth swell for the ship at distance d, at time t, with a strength estimate."""
    _, _, antenna, _ = swell.buoy_pose(t, buoy_x, h1)
    A, R = np.array([antenna[0], antenna[2]]), np.array([buoy_x + d, h2])
    found = geometry.mirror_points(swell, t, A, R, P["search_step_m"])
    for p in found:
        z = swell.elevation(p["x"], t)
        r1, r2 = np.hypot(p["x"] - A[0], z - A[1]), np.hypot(R[0] - p["x"], R[1] - z)
        with np.errstate(divide="ignore"):
            p["amplitude"] = p["sine_of_grazing_angle"] / (r1 * r2 * np.sqrt(abs(p["bend"]) * (1 / r1 + 1 / r2)))
    return found


def flat_amplitude(d):
    x = d * h1 / (h1 + h2)
    r1, r2 = np.hypot(x, h1), np.hypot(d - x, h2)
    sine = (h1 + h2) / np.hypot(d, h1 + h2)
    return sine / (r1 * r2 * np.sqrt(sine**2 * (1 / r1 + 1 / r2) * (1 / r1 + 1 / r2)))


record = {"parameters": P, "ship_distance_m": distances, "swells": []}
for height, length in P["swells_height_length_m"]:
    swell = Swell(height, length)
    entry = {"swell_height_m": height, "swell_length_m": length, "ships": {}}
    for d in distances:
        moments = []
        for n in range(P["moments_per_period"]):
            points = mirror_points(swell, n * swell.period / P["moments_per_period"], d)
            shortest = min((p["length"] for p in points), default=None)
            moments.append({"mirror_points": len(points),
                            "distance_from_buoy_m": [p["x"] - buoy_x for p in points],
                            "path_length_minus_shortest_m": [p["length"] - shortest for p in points],
                            "path_length_is_smallest_there": [bool(p["bend"] > 0) for p in points],
                            "strength_against_flat_mirror_db": [float(20 * np.log10(p["amplitude"] / flat_amplitude(d))) for p in points]})
        entry["ships"][f"{d:.0f} m"] = moments
        counts = [m["mirror_points"] for m in moments]
        print(f"swell {height:g} m high, {length:g} m long, ship {d:.0f} m: mirror points per moment {counts}")
    record["swells"].append(entry)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "record.json").write_text(json.dumps(record, indent=1))
print(f"-> {OUT / 'record.json'}")
