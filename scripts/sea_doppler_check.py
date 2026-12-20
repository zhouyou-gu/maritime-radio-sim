"""Sea Doppler check: the Doppler shift Sionna gives a sea reflection off a moving sea, Sionna only.

Buoy antenna 2 m and ship antennas 15 m above mean sea level, both at rest, ships at 100, 300, and
500 m, 900 MHz, V, sea water 20 degC 35 g/kg. The sea is one flat reflecting plane that moves, so
Sionna returns exactly one sea reflection per ship and the motion is the only source of Doppler.

Reference from Sionna itself: the same plane is solved at two times 0.2 s apart, and the change of
the delay of the sea reflection gives its Doppler shift, -f d(tau)/dt. The interval is long enough
for the 32-bit delays of Sionna to resolve the change and short against the motion period.
Sionna's own value is the Doppler shift it reports for that path at the middle time.

Part 1, heaving plane: the whole plane rises and falls. One velocity describes it exactly.
Part 2, tilting plane: the plane tilts about a line through the buoy, so each point of the sea has a
different vertical velocity, as on a wave surface. Sionna accepts one velocity for the whole object.
Part 3: an attempt to give the sea object one velocity per mesh corner.

Checks:
- with one velocity for the object, Sionna's Doppler matches the delay change on the heaving plane;
- with one velocity for the object, Sionna's Doppler matches the delay change on the tilting plane
  at every ship.

Writes results/sea_doppler_check/record.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import sionna.rt as rt

from maritime import link, water
from maritime import scene as sea_scene
from maritime.common import make_log, ships_at

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_antenna_height_m": 2.0,
    "ship_antenna_height_m": 15.0,
    "ship_distances_m": [100.0, 300.0, 500.0],
    "sea": {"temperature_c": 20.0, "salinity_g_per_kg": 35.0, "slab_thickness_m": 10.0},
    "sea_x_range_m": [-100.0, 700.0],
    "sea_half_width_m": 500.0,
    "motion_period_s": 5.66,
    "heave_amplitude_m": 0.5,
    "tilt_amplitude_rad": 0.01,
    "time_s": 0.7,
    "time_step_s": 0.2,
    "polarization": "V",
    "max_depth": 1,
    "samples_per_source": 10**6,
    "tolerance_hz": 0.01,
}
OUT = ROOT / "results" / "sea_doppler_check"

link.require_cuda()
p = PARAMETERS
f = p["frequency_hz"]
SEA, _ = water.sea_material(f, p["sea"]["temperature_c"], p["sea"]["salinity_g_per_kg"], p["sea"]["slab_thickness_m"])
buoy = np.array([0.0, 0.0, p["buoy_antenna_height_m"]])
distances = np.array(p["ship_distances_m"])
ships = ships_at(0.0, distances, p["ship_antenna_height_m"])
w = 2 * np.pi / p["motion_period_s"]
OUT.mkdir(parents=True, exist_ok=True)
PLY = OUT / "meshes" / "sea.ply"
SOLVER = dict(max_depth=p["max_depth"], los=True, specular_reflection=True, diffuse_reflection=False, refraction=False,
              diffraction=False, samples_per_src=p["samples_per_source"], max_num_paths_per_src=p["samples_per_source"])
log = make_log()


def heave(t):
    """Height and vertical speed of the heaving plane."""
    return p["heave_amplitude_m"] * np.sin(w * t), p["heave_amplitude_m"] * w * np.cos(w * t)


def tilt(t):
    """Slope and rate of slope of the tilting plane, z = slope * x."""
    return p["tilt_amplitude_rad"] * np.sin(w * t), p["tilt_amplitude_rad"] * w * np.cos(w * t)


def write_plane(height, slope):
    """The sea as one flat plane z = height + slope * x."""
    vertices, faces = sea_scene.flat_sea_mesh(*p["sea_x_range_m"], -p["sea_half_width_m"], p["sea_half_width_m"])
    vertices = np.array(vertices, dtype=float)
    vertices[:, 2] = height + slope * vertices[:, 0]
    sea_scene.write_ply(PLY, vertices, faces)


def reflection(r):
    """(delay [s], Sionna Doppler [Hz], bounce point x [m]) of the sea reflection of each ship; exactly one is required."""
    tau, doppler, x = [], [], []
    for i in range(len(distances)):
        index = np.flatnonzero(r.valid[i] & (r.bounces[i] == 1))
        if len(index) != 1:
            sys.exit(f"FAIL: ship at {distances[i]:g} m has {len(index)} sea reflections on a flat plane, not one")
        tau.append(float(r.tau[i, index[0]])); doppler.append(float(r.doppler_hz[i, index[0]]))
        x.append(float(r.vertices[i, index[0], 0, 0]))
    return np.array(tau), np.array(doppler), np.array(x)


def solve(height, slope, velocity=None):
    write_plane(height, slope)
    return reflection(link.channel([("sea", PLY, SEA)], buoy, ships, f, p["polarization"],
                                   mesh_velocities=None if velocity is None else {"sea": velocity}, **SOLVER))


def doppler_from_delay_change(motion):
    """Doppler of the sea reflection from Sionna's delays at two times one time step apart."""
    t, dt = p["time_s"], p["time_step_s"]
    before, _, _ = solve(*motion(t - dt / 2))
    after, _, _ = solve(*motion(t + dt / 2))
    return -f * (after - before) / dt


def compare(name, sionna, reference):
    difference = sionna - reference
    return {"case": name, "sionna_doppler_hz": sionna.tolist(), "doppler_from_delay_change_hz": reference.tolist(),
            "difference_hz": difference.tolist(), "largest_difference_hz": float(np.max(np.abs(difference))),
            "matches": bool(np.max(np.abs(difference)) <= p["tolerance_hz"])}


record = {"parameters": p, "ship_distance_m": distances.tolist()}
t = p["time_s"]

# Part 1: heaving plane.
height, speed = heave(t)
reference = doppler_from_delay_change(lambda time: (heave(time)[0], 0.0))
_, unset, _ = solve(height, 0.0)
_, with_velocity, _ = solve(height, 0.0, (0.0, 0.0, speed))
record["heaving_plane"] = {"vertical_speed_m_per_s": float(speed),
                           "no_object_velocity": compare("no object velocity", unset, reference),
                           "one_object_velocity": compare("object velocity equal to the vertical speed", with_velocity, reference)}
for c in ("no_object_velocity", "one_object_velocity"):
    e = record["heaving_plane"][c]
    log(f"heaving plane, {e['case']}: Sionna {np.round(e['sionna_doppler_hz'], 3).tolist()} Hz, "
        f"from delay change {np.round(e['doppler_from_delay_change_hz'], 3).tolist()} Hz")

# Part 2: tilting plane.
slope, slope_rate = tilt(t)
reference = doppler_from_delay_change(lambda time: (0.0, tilt(time)[0]))
_, unset, bounce_x = solve(0.0, slope)
record["tilting_plane"] = {"bounce_point_x_m": bounce_x.tolist(),
                           "vertical_speed_at_bounce_points_m_per_s": (slope_rate * bounce_x).tolist(),
                           "no_object_velocity": compare("no object velocity", unset, reference)}
for n, d in enumerate(distances):
    _, fitted, _ = solve(0.0, slope, (0.0, 0.0, slope_rate * bounce_x[n]))
    record["tilting_plane"][f"object_velocity_fitted_to_ship_at_{d:g}_m"] = compare(
        f"object velocity equal to the vertical speed at the bounce point of the ship at {d:g} m", fitted, reference)
for key, e in record["tilting_plane"].items():
    if isinstance(e, dict):
        log(f"tilting plane, {e['case']}: Sionna {np.round(e['sionna_doppler_hz'], 3).tolist()} Hz, "
            f"from delay change {np.round(e['doppler_from_delay_change_hz'], 3).tolist()} Hz")

# Part 3: one velocity per mesh corner.
write_plane(0.0, slope)
scene = rt.load_scene_from_string(sea_scene.scene_xml([("sea", PLY, SEA)]), merge_shapes=False)
per_corner = [[0.0, 0.0, 0.1 * n] for n in range(4)]
try:
    scene.objects["sea"].velocity = per_corner
    stored = np.array(scene.objects["sea"].velocity).tolist()
    record["velocity_per_mesh_corner"] = {"accepted": True, "velocity_stored_by_sionna": stored}
    log(f"velocity per mesh corner: accepted, stored as {stored}")
except Exception as error:                                  # the refusal itself is the measured outcome
    record["velocity_per_mesh_corner"] = {"accepted": False, "error": f"{type(error).__name__}: {error}"[:400]}
    log(f"velocity per mesh corner: refused ({type(error).__name__})")

fitted = [e for k, e in record["tilting_plane"].items() if k.startswith("object_velocity_fitted")]
record["checks"] = {
    "one_velocity_matches_on_the_heaving_plane": {"largest_difference_hz": record["heaving_plane"]["one_object_velocity"]["largest_difference_hz"],
                                                  "passed": record["heaving_plane"]["one_object_velocity"]["matches"]},
    "one_velocity_matches_on_the_tilting_plane_at_every_ship": {
        "smallest_largest_difference_hz": min(e["largest_difference_hz"] for e in fitted),
        "passed": bool(any(e["matches"] for e in fitted))},
}
record["passed"] = all(c["passed"] for c in record["checks"].values())
(OUT / "record.json").write_text(json.dumps(record, indent=1))
for name, c in record["checks"].items():
    log(f"{name}: {'passed' if c['passed'] else 'FAILED'} {({k: v for k, v in c.items() if k != 'passed'})}")
log(("passed" if record["passed"] else "FAILED") + f" -> {OUT / 'record.json'}")
