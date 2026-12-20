"""Step 3: single crest check, in free space (no sea), at 900 MHz.

The buoy antenna is 3 m above the obstacle top, 500 m before it; the ship is
500 m after it, at a swept height.

Part A, sharp edge: a solid metal knife whose two faces meet at 5 degrees.
The ship height is swept so the knife-edge parameter nu runs from about -3 to
+4. Reference: ITU-R P.526-16 knife-edge loss J(nu), eq. (30).

Part B, smooth crest: a metal ridge whose top is a semicircle of radius 50 m,
split into 8, 32, 128 and 512 flat facets; the ship is in the ridge's shadow
(nu > 0). Reference: ITU-R P.526-16 rounded obstacle A = J(nu) + T(m, n),
eq. (32), an empirical fit.

Part C, wedge angle: knives with interior angles from 5 to 170 degrees, ship
in the shadow; counts the ships for which Sionna finds the diffraction path.

Only the direct path and diffraction are enabled. Sionna supports one
diffraction per path. Pass for A and B: every point within 1 dB of its
reference, for V and H. Writes results/step3_crest/record.json and plots.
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

from maritime import diffraction as ref
from maritime import link
from maritime import scene as sea_scene
from maritime.common import C, free_space_path_gain_db, path_gain_db

PARAMETERS = {
    "frequency_hz": 900e6,
    "buoy_to_obstacle_m": 500.0,
    "obstacle_to_ship_m": 500.0,
    "buoy_antenna_z_m": 3.0,
    "obstacle_top_z_m": 0.0,
    "knife_interior_angle_deg": 5.0,
    "knife_ship_z_range_m": [45.0, -60.0],
    "wedge_sweep_interior_angles_deg": [5, 30, 60, 85, 90, 95, 120, 150, 170],
    "ridge_ship_z_range_m": [-5.0, -60.0],     # all below the buoy's grazing line: nu > 0, where P.526 applies
    "number_of_ship_heights": 106,
    "ridge_radius_m": 50.0,
    "ridge_facet_counts": [8, 32, 128, 512],
    "obstacle_half_width_m": 5000.0,
    "obstacle_bottom_z_m": -5000.0,
    "obstacle_material": {"relative_permittivity": 1.0, "conductivity": 1e7, "thickness": 0.01},
    "polarizations": ["V", "H"],
    "pass_mark_db": 1.0,
}
OUT = ROOT / "results" / "step3_crest"

link.require_cuda()

p = PARAMETERS
wavelength = C / p["frequency_hz"]
buoy = np.array([-p["buoy_to_obstacle_m"], 0.0, p["buoy_antenna_z_m"]])


def ships_at(z_range):
    z = np.linspace(*z_range, p["number_of_ship_heights"])
    return np.stack([np.full_like(z, p["obstacle_to_ship_m"]), np.zeros_like(z), z], axis=-1)


def sionna_path_gain(ply, ships, pol, edge_diffraction):
    """Path gain [dB] per ship from the direct path and one diffraction; -inf where no path."""
    result = link.channel([("obstacle", ply, p["obstacle_material"])], buoy, ships, p["frequency_hz"], pol,
                          max_depth=1, los=True, specular_reflection=False, diffuse_reflection=False,
                          refraction=False, diffraction=True, edge_diffraction=edge_diffraction)
    return path_gain_db(result.h), result.valid.sum(axis=-1)


def compare(sionna_db, reference_db, paths_found):
    difference = sionna_db - reference_db
    finite = np.isfinite(difference)
    worst = float(np.max(np.abs(difference[finite]))) if finite.any() else float("inf")
    no_path = int(np.sum(paths_found == 0))
    return {
        "sionna_path_gain_db": np.where(np.isfinite(sionna_db), sionna_db, None).tolist(),
        "reference_path_gain_db": reference_db.tolist(),
        "difference_db": np.where(finite, difference, None).tolist(),
        "paths_found": paths_found.tolist(),
        "points_with_no_path": no_path,
        "largest_difference_db_where_a_path_exists": worst,
        "passed": bool(no_path == 0 and worst <= p["pass_mark_db"]),
    }


edge = np.array([0.0, 0.0, p["obstacle_top_z_m"]])


def knife_reference(ships):
    """(nu, free-space path gain [dB], P.526 knife-edge path gain [dB]) for ships behind the knife's top edge."""
    line_z_at_edge = buoy[2] + (ships[:, 2] - buoy[2]) * (edge[0] - buoy[0]) / (ships[:, 0] - buoy[0])
    nu = ref.knife_edge_nu(edge[2] - line_z_at_edge, np.linalg.norm(edge - buoy),
                           np.linalg.norm(ships - edge, axis=-1), wavelength)
    free_space = free_space_path_gain_db(np.linalg.norm(ships - buoy, axis=-1), wavelength)
    return nu, free_space, free_space - ref.knife_edge_loss_db(nu)


record = {"parameters": p, "knife_edge": {}, "ridge": {}}
passed = True

# Part A: sharp edge.
ships = ships_at(p["knife_ship_z_range_m"])
nu_knife, knife_free_db, knife_reference_db = knife_reference(ships)
ply = OUT / "meshes" / "knife.ply"
sea_scene.write_ply(ply, *sea_scene.knife_mesh(p["obstacle_top_z_m"], p["knife_interior_angle_deg"],
                                               p["obstacle_half_width_m"], p["obstacle_bottom_z_m"]))
record["knife_edge"]["nu"] = nu_knife.tolist()
record["knife_edge"]["free_space_path_gain_db"] = knife_free_db.tolist()
for pol in p["polarizations"]:
    sionna_db, found = sionna_path_gain(ply, ships, pol, edge_diffraction=False)
    result = compare(sionna_db, knife_reference_db, found)
    record["knife_edge"][pol] = result
    passed &= result["passed"]
    print(f"knife edge {pol}: no-path points {result['points_with_no_path']}, largest |Sionna - reference| "
          f"{result['largest_difference_db_where_a_path_exists']:.3f} dB -> {'PASS' if result['passed'] else 'FAIL'}")

# Part A2: the failure band at the shadow boundary (ship exactly on the buoy-edge line).
grazing_z = p["obstacle_top_z_m"] - (p["buoy_antenna_z_m"] - p["obstacle_top_z_m"]) * p["obstacle_to_ship_m"] / p["buoy_to_obstacle_m"]
offsets = np.array([-0.1, -0.01, -3e-3, -1e-3, -3e-4, -1e-4, 0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.1])
boundary_ships = np.stack([np.full_like(offsets, p["obstacle_to_ship_m"]), np.zeros_like(offsets), grazing_z + offsets], -1)
_, _, boundary_reference_db = knife_reference(boundary_ships)
boundary_db, _ = sionna_path_gain(ply, boundary_ships, "V", edge_diffraction=False)
record["knife_edge"]["shadow_boundary_V"] = {
    "ship_offset_above_grazing_line_m": offsets.tolist(),
    "difference_db": (boundary_db - boundary_reference_db).tolist(),
}
print("knife edge shadow boundary V, Sionna - reference [dB] by ship offset [m]: " + ", ".join(
    f"{o:+g}: {d:+.2f}" for o, d in zip(offsets, boundary_db - boundary_reference_db)))

# Part B: smooth crest.
ships = ships_at(p["ridge_ship_z_range_m"])
free_space_db = free_space_path_gain_db(np.linalg.norm(ships - buoy, axis=-1), wavelength)
radius = p["ridge_radius_m"]
center = np.array([0.0, p["obstacle_top_z_m"] - radius])
_, h, d1, d2 = (np.array(v) for v in zip(*(ref.tangent_vertex(buoy[[0, 2]], ship[[0, 2]], center, radius) for ship in ships)))
nu_ridge = ref.knife_edge_nu(h, d1, d2, wavelength)
ridge_reference_db = free_space_db - ref.rounded_obstacle_loss_db(nu_ridge, h, d1, d2, radius, wavelength)
record["ridge"]["nu"] = nu_ridge.tolist()
record["ridge"]["free_space_path_gain_db"] = free_space_db.tolist()
record["ridge"]["reference_path_gain_db"] = ridge_reference_db.tolist()
for n_facets in p["ridge_facet_counts"]:
    ply = OUT / "meshes" / f"ridge_{n_facets}.ply"
    sea_scene.write_ply(ply, *sea_scene.ridge_mesh(radius, n_facets, p["obstacle_half_width_m"], p["obstacle_bottom_z_m"]))
    record["ridge"][str(n_facets)] = {}
    for pol in p["polarizations"]:
        # Facet edges border two faces, so ordinary wedge diffraction covers them.
        sionna_db, found = sionna_path_gain(ply, ships, pol, edge_diffraction=False)
        result = compare(sionna_db, ridge_reference_db, found)
        record["ridge"][str(n_facets)][pol] = result
        passed &= result["passed"]
        print(f"ridge {n_facets:3d} facets {pol}: no-path points {result['points_with_no_path']}/{len(ships)}, "
              f"largest |Sionna - reference| {result['largest_difference_db_where_a_path_exists']:.3f} dB "
              f"-> {'PASS' if result['passed'] else 'FAIL'}")

# Part C: wedge-angle sweep, shadow only, V polarization.
ships = ships_at(p["ridge_ship_z_range_m"])
record["wedge_sweep"] = {}
for angle in p["wedge_sweep_interior_angles_deg"]:
    ply = OUT / "meshes" / f"knife_{angle}.ply"
    # A short knife (100 m tall) keeps wide wedges clear of the buoy and ship.
    sea_scene.write_ply(ply, *sea_scene.knife_mesh(p["obstacle_top_z_m"], float(angle), p["obstacle_half_width_m"], -100.0))
    sionna_db, found = sionna_path_gain(ply, ships, "V", edge_diffraction=False)
    # A ship can see the top edge only while its ray from the edge falls less steeply than the far face.
    ship_ray_drop_deg = np.degrees(np.arctan2(p["obstacle_top_z_m"] - ships[:, 2], p["obstacle_to_ship_m"]))
    can_see_edge = ship_ray_drop_deg < 90 - angle / 2
    record["wedge_sweep"][str(angle)] = {
        "ships_that_can_see_the_edge": int(can_see_edge.sum()),
        "of_those_with_a_path_found": int(np.sum(can_see_edge & (found > 0))),
    }
    print(f"wedge {angle:3d} deg: path found for {record['wedge_sweep'][str(angle)]['of_those_with_a_path_found']}"
          f"/{int(can_see_edge.sum())} ships that can see the edge")

record["passed"] = bool(passed)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "record.json").write_text(json.dumps(record, indent=1))


def loss(stored_path_gain_db, free_db):
    """Diffraction loss from a stored path gain (None where no path was found, drawn as a gap)."""
    return free_db - np.array([np.nan if v is None else v for v in stored_path_gain_db], dtype=float)


fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(nu_knife, ref.knife_edge_loss_db(nu_knife), color="black", lw=3, alpha=0.3, label="P.526 knife-edge J(ν)")
for pol, color in zip(p["polarizations"], ["tab:blue", "tab:orange"]):
    ax.plot(nu_knife, loss(record["knife_edge"][pol]["sionna_path_gain_db"], knife_free_db), color=color, ls="--", label=f"Sionna {pol}")
ax.invert_yaxis()
ax.set_xlabel("knife-edge parameter ν")
ax.set_ylabel("diffraction loss [dB]")
ax.set_title("Sharp edge check: 5° metal knife, 500 m + 500 m, 900 MHz")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "knife_edge.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, pol in zip(axes, p["polarizations"]):
    ax.plot(nu_ridge, free_space_db - ridge_reference_db, color="black", lw=3, alpha=0.3, label="P.526 rounded obstacle")
    ax.plot(nu_ridge, ref.knife_edge_loss_db(nu_ridge), color="gray", lw=1, ls=":", label="P.526 knife-edge only")
    for n_facets in p["ridge_facet_counts"]:
        ax.plot(nu_ridge, loss(record["ridge"][str(n_facets)][pol]["sionna_path_gain_db"], free_space_db),
                ls="--", marker=".", ms=3, label=f"Sionna, {n_facets} facets")
    ax.set_title(f"Smooth crest check, {pol}: radius 50 m (gaps: no path found)")
    ax.set_xlabel("knife-edge parameter ν")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("diffraction loss [dB]")
axes[0].invert_yaxis()
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "smooth_crest.png", dpi=150)
print("PASS" if passed else "FAIL")
sys.exit(0 if passed else 1)
