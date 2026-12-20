"""Run Sionna RT for one buoy and many ships and return the narrowband channel."""

import sys
from dataclasses import dataclass

import mitsuba as mi
import numpy as np
import sionna.rt as rt

from maritime import scene as sea_scene

# Direct path plus mirror reflections of at most one bounce, nothing else.
SINGLE_BOUNCE = dict(max_depth=1, los=True, specular_reflection=True, diffuse_reflection=False,
                     refraction=False, diffraction=False)


def require_cuda():
    """Exit unless Mitsuba runs on the GPU; Sionna silently selects the CPU variant otherwise."""
    variant = mi.variant()
    if not variant.startswith("cuda"):
        sys.exit(f"FAIL: mitsuba variant is {variant}, not a CUDA variant")


@dataclass
class Link:
    h: np.ndarray            # [ship] narrowband channel, sum_i a_i exp(-j 2 pi f tau_i)
    a: np.ndarray            # [ship, path] complex path coefficients (without carrier phase)
    tau: np.ndarray          # [ship, path] delay [s]
    valid: np.ndarray        # [ship, path]
    bounces: np.ndarray      # [ship, path] number of interactions; 0 is the direct path
    doppler_hz: np.ndarray   # [ship, path]
    vertices: np.ndarray     # [ship, path, depth, 3] interaction points; unused depths are zero
    power_db: np.ndarray     # [ship, path] 10 log10 |a_i|^2 of each path
    taps: np.ndarray | None  # [ship, lag] Sionna's discrete taps (sinc band-limited), when requested
    frequency_hz: float


def channel(meshes, buoy, ships, frequency_hz, polarization,
            buoy_orientation=(0.0, 0.0, 0.0), buoy_velocity=(0.0, 0.0, 0.0), mesh_velocities=None,
            ship_orientations=None, ship_velocities=None, taps_bandwidth_hz=None, tap_lags=(-2, 4), **solver_flags):
    """Solve the paths from the buoy antenna to every ship antenna.

    meshes: [(name, ply_path, material)] as for scene.scene_xml.
    buoy_orientation: (alpha, beta, gamma) [rad], rotations about z, y, x (3GPP TR 38.901).
    mesh_velocities: {mesh name: velocity [m/s]} for moving objects (Doppler of their reflections).
    ship_orientations, ship_velocities: one (alpha, beta, gamma) and one velocity per ship, for moving ships.
    taps_bandwidth_hz: if given, also return Sionna's taps (Paths.taps) for lags tap_lags[0]..tap_lags[1],
    with the first path of each ship at delay 0.
    solver_flags: passed to sionna.rt.PathSolver (max_depth, los, specular_reflection, ...).
    """
    # Unmerged, so each mesh keeps its own name (and can be given a velocity).
    scene = rt.load_scene_from_string(sea_scene.scene_xml(meshes), merge_shapes=False)
    scene.frequency = frequency_hz
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=polarization)
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=polarization)
    scene.add(rt.Transmitter("buoy", position=np.asarray(buoy, dtype=float).tolist(),
                             orientation=list(map(float, buoy_orientation)),
                             velocity=list(map(float, buoy_velocity))))
    for i, ship in enumerate(ships):
        motion = {}
        if ship_orientations is not None:
            motion["orientation"] = list(map(float, ship_orientations[i]))
        if ship_velocities is not None:
            motion["velocity"] = list(map(float, ship_velocities[i]))
        scene.add(rt.Receiver(f"ship{i}", position=np.asarray(ship, dtype=float).tolist(), **motion))
    for name, velocity in (mesh_velocities or {}).items():
        scene.objects[name].velocity = list(map(float, velocity))
    paths = rt.PathSolver()(scene, **solver_flags)
    n = len(ships)
    a_real, a_imag = (np.array(part) for part in paths.a)
    a = (a_real + 1j * a_imag).reshape(n, -1)
    tau = np.array(paths.tau).reshape(n, -1)
    valid = np.array(paths.valid).reshape(n, -1)
    interactions = np.array(paths.interactions)                  # [depth, ship, (tx,) path]
    bounces = (interactions.reshape(interactions.shape[0], n, -1) != rt.InteractionType.NONE).sum(axis=0)
    vertices = np.array(paths.vertices)                          # [depth, ship, (tx,) path, 3]
    vertices = vertices.reshape(vertices.shape[0], n, -1, 3).transpose(1, 2, 0, 3)
    # Sionna's paths.a excludes the carrier phase; add it per path before summing.
    h = np.sum(np.where(valid, a * np.exp(-2j * np.pi * frequency_hz * tau), 0), axis=-1)
    with np.errstate(divide="ignore"):
        power_db = 10 * np.log10(np.abs(a) ** 2)
    taps = None
    if taps_bandwidth_hz is not None:
        taps = np.asarray(paths.taps(taps_bandwidth_hz, tap_lags[0], tap_lags[1], out_type="numpy")).reshape(n, -1)
    return Link(h=h, a=a, tau=tau, valid=valid, bounces=bounces, doppler_hz=np.array(paths.doppler).reshape(n, -1),
                vertices=vertices, power_db=power_db, taps=taps, frequency_hz=frequency_hz)
