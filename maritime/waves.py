"""Repeatable directional TMA/JONSWAP surface and quasi-static vessel poses.

Directions here are travel directions counterclockwise from world +x.
Wavespectra supplies frequency and directional energy densities, not meshes.
The same finite component sum supplies all mesh resolutions and vessel poses.
"""
from dataclasses import dataclass, asdict

import numpy as np
from scipy.spatial.transform import Rotation
from wavespectra.construct.frequency import jonswap, tma
from wavespectra.construct.direction import cartwright

G = 9.81


@dataclass
class WaveParameters:
    significant_height_m: float = 1.
    peak_period_s: float = 8.
    depth_m: float = 20.
    direction_deg: float = 45.
    spread_deg: float = 20.
    gamma: float = 3.3
    seed: int = 0
    model: str = "tma"
    frequency_min_hz: float = .04
    frequency_max_hz: float = .30
    frequency_bins: int = 32
    direction_bins: int = 24


class DirectionalSea:
    def __init__(self, parameters=None):
        self.parameters = parameters or WaveParameters()
        p = self.parameters
        if p.model not in ("tma", "jonswap") or p.significant_height_m < 0 or p.depth_m <= 0:
            raise ValueError("Invalid wave model, height, or water depth")
        edges = np.geomspace(p.frequency_min_hz, p.frequency_max_hz, p.frequency_bins + 1)
        frequency = np.sqrt(edges[:-1] * edges[1:])
        direction = np.arange(p.direction_bins) * 360. / p.direction_bins
        kwargs = dict(freq=frequency, fp=1 / p.peak_period_s, hs=1., gamma=p.gamma)
        spectrum = (tma(dep=p.depth_m, **kwargs) if p.model == "tma" else jonswap(**kwargs))
        spread = cartwright(dir=direction, dm=p.direction_deg, dspr=p.spread_deg)
        energy = np.asarray(spectrum).reshape(-1, 1) * np.asarray(spread).reshape(1, -1)
        energy *= np.diff(edges)[:, None] * (360. / p.direction_bins)
        # Explicit finite-band normalization; omitted waves are documented in the record.
        energy *= (p.significant_height_m / 4) ** 2 / energy.sum()
        omega = 2 * np.pi * frequency
        k = np.maximum(omega ** 2 / G, omega / np.sqrt(G * p.depth_m))
        for _ in range(12):
            kh = k * p.depth_m
            th = np.tanh(kh)
            k -= (G * k * th - omega ** 2) / (G * (th + kh * (1 - th ** 2)))
        angle = np.radians(direction)
        self.kx = (k[:, None] * np.cos(angle)).ravel()
        self.ky = (k[:, None] * np.sin(angle)).ravel()
        self.omega = np.broadcast_to(omega[:, None], energy.shape).ravel()
        self.amplitude = np.sqrt(2 * energy).ravel()
        self.phase = np.random.default_rng(p.seed).uniform(0, 2 * np.pi, energy.size)
        self.energy = energy
        self.dispersion_error = float(np.max(np.abs(G * k * np.tanh(k * p.depth_m) - omega ** 2)))

    def elevation(self, x, y, time_s):
        x, y = np.broadcast_arrays(x, y)
        phase = (x[..., None] * self.kx + y[..., None] * self.ky
                 - time_s * self.omega + self.phase)
        return np.cos(phase) @ self.amplitude

    def prepare_grid(self, x, y):
        """Separable evaluation avoids a [y,x,component] temporary allocation."""
        self._ex = np.exp(1j * np.asarray(x)[:, None] * self.kx)
        self._ey = np.exp(1j * np.asarray(y)[:, None] * self.ky)

    def grid_height(self, time_s):
        coefficient = self.amplitude * np.exp(1j * (self.phase - time_s * self.omega))
        return np.asarray(((self._ey * coefficient) @ self._ex.T).real, dtype=np.float32)

    def record(self):
        return {"parameters": asdict(self.parameters),
                "integrated_variance_m2": float(self.energy.sum()),
                "significant_height_from_spectrum_m": float(4 * np.sqrt(self.energy.sum())),
                "dispersion_equation_max_error": self.dispersion_error,
                "direction_convention": "Travel direction counterclockwise from world +x",
                "surface_model": "Linear nonbreaking waves, finite band normalized to declared significant height",
                "short_wave_omission": "No components outside declared frequency range; no capillary waves or foam"}


def grid_mesh(xmin, xmax, ymin, ymax, spacing):
    x = np.linspace(xmin, xmax, int(np.ceil((xmax - xmin) / spacing)) + 1)
    y = np.linspace(ymin, ymax, int(np.ceil((ymax - ymin) / spacing)) + 1)
    xx, yy = np.meshgrid(x, y)
    vertices = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size))).astype(np.float32)
    a = (np.arange(len(y)-1)[:, None] * len(x) + np.arange(len(x)-1)).ravel()
    faces = np.concatenate((np.column_stack((a, a+1, a+len(x)+1)),
                            np.column_stack((a, a+len(x)+1, a+len(x))))).astype(np.int32)
    return x, y, vertices, faces


def footprint(kind):
    if kind == "buoy":
        radius = np.sqrt((np.arange(8) + .5) / 8)
        angle = np.arange(24) * 2 * np.pi / 24
        return np.column_stack(((radius[:, None] * np.cos(angle)).ravel(),
                                (radius[:, None] * np.sin(angle)).ravel()))
    xx, yy = np.meshgrid(np.linspace(-20, 20, 21), np.linspace(-5, 5, 7))
    return np.column_stack((xx.ravel(), yy.ravel()))


def vessel_pose(sea, node, time_s, travel=True, motion=True):
    """Fit a plane under the actual moving footprint; mast follows its normal."""
    center = np.array(node["position_m"], float)
    velocity = np.array(node["travel_velocity_m_s"], float) if travel else np.zeros(3)
    center += time_s * velocity
    heading = node.get("heading_rad", 0.)
    flat_rotation = Rotation.from_euler("Z", heading).as_matrix()
    xy = footprint(node["kind"])
    world = xy @ flat_rotation[:2, :2].T + center[:2]
    heights = sea.elevation(world[:, 0], world[:, 1], time_s) if motion else np.zeros(len(xy))
    slope_x, slope_y, heave = np.linalg.lstsq(np.column_stack((xy, np.ones(len(xy)))), heights, rcond=None)[0]
    normal_local = np.array([-slope_x, -slope_y, 1.])
    normal = flat_rotation @ (normal_local / np.linalg.norm(normal_local))
    forward = flat_rotation[:, 0]
    forward -= normal * np.dot(forward, normal)
    forward /= np.linalg.norm(forward)
    side = np.cross(normal, forward)
    rotation = np.column_stack((forward, side, normal))
    base = np.array([*center[:2], heave])
    antenna = base + node["mast_m"] * normal
    orientation = Rotation.from_matrix(rotation).as_euler("ZYX")
    return {"base": base, "antenna": antenna, "rotation": rotation, "orientation": orientation}


def moving_pose(sea, node, time_s, travel=True, motion=True):
    pose = vessel_pose(sea, node, time_s, travel, motion)
    dt = .001
    before = vessel_pose(sea, node, time_s-dt, travel, motion)
    after = vessel_pose(sea, node, time_s+dt, travel, motion)
    pose["velocity"] = (after["antenna"] - before["antenna"]) / (2 * dt)
    pose["body_velocity"] = (after["base"] - before["base"]) / (2 * dt)
    return pose
