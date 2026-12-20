"""The compact viz.json the live viewer (viewer/index.html) animates.

One format for every step: viz.json holds a header, a sea description, and an
index of the scenarios added so far; each scenario's data is its own file in
viz_scenarios/, which the viewer loads when that scenario is chosen. viz.json is
rewritten after each change so a viewer polling it follows the run live.
"""

import json
import time

import numpy as np

from maritime.common import rounded


class VizWriter:
    # What the index keeps of each scenario: enough for the viewer's controls to find it.
    INDEX = ("name", "polarization", "swell_height_m", "swell_length_m", "buoy_diameter_m", "sea_kind", "period_s")

    def __init__(self, path, **header):
        self.path = path
        self.scenario_dir = path.parent / "viz_scenarios"
        self.scenario_dir.mkdir(parents=True, exist_ok=True)
        for old in self.scenario_dir.glob("*.json"):          # written by an earlier run
            old.unlink()
        self.data = {"status": "running", "run": time.strftime("%Y%m%d-%H%M%S"), **header, "scenarios": []}

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def write(self):
        self.data["updated"] = time.strftime("%H:%M:%S")
        self.path.write_text(json.dumps(self.data, separators=(",", ":")))

    def add_scenario(self, scenario):
        self.data["scenarios"].append(write_scenario(self.path.parent, f"{len(self.data['scenarios']):04d}", scenario))
        self.write()

    def set_index(self, entries):
        """Replace the scenario index (scenario files written by worker processes with write_scenario)."""
        self.data["scenarios"] = list(entries)
        self.write()

    def done(self):
        self.data["status"] = "done"
        self.write()


def write_scenario(folder, name, scenario):
    """Write one scenario to folder/viz_scenarios/<name>.json; returns its index entry for viz.json."""
    file = f"viz_scenarios/{name}.json"
    (folder / file).write_text(json.dumps(scenario, separators=(",", ":")))
    return {**{key: scenario[key] for key in VizWriter.INDEX}, "file": file}


def sea(x_min_m, x_max_m, half_width_m):
    """Extent of the sea mesh in the scene. Each scenario gives its sea_kind, "flat" (z = 0) or "swell"
    (the wave mesh, with sea_segments facets along x)."""
    return {"x_min_m": x_min_m, "x_max_m": x_max_m, "half_width_m": half_width_m}


def viewer_ship_indices(distances_m, targets_m):
    """Indices of the distances nearest each target, for the few ships whose paths are exported."""
    return sorted({int(np.argmin(np.abs(np.asarray(distances_m) - d))) for d in targets_m})


def pose(t, antenna, beta):
    """Buoy antenna pose at time t for the viewer."""
    return {"t": round(float(t), 3), "x": round(float(antenna[0]), 3), "z": round(float(antenna[2]), 3),
            "tilt": round(float(beta), 4)}


def ship_poses(antennas, betas, ship_indices):
    """Ship antenna poses [x, z, tilt] for the given ships (antennas [ship, 3], betas [ship])."""
    antennas, betas = np.asarray(antennas, dtype=float), np.broadcast_to(np.asarray(betas, dtype=float), len(antennas))
    return [[round(float(antennas[s, 0]), 3), round(float(antennas[s, 2]), 3), round(float(betas[s]), 4)] for s in ship_indices]


def paths(r, ship_indices):
    """Sionna's own paths to the given ships:
    [power dB, [interaction points], delay after the first path in ns, phase in degrees] per valid path.
    The phase is that of Sionna's baseband coefficient a_i exp(-j 2 pi f_c tau_i), with tau_i taken
    after the first path as Paths.cfr does, so sum_i |a_i| exp(j(phase_i - 2 pi f tau_i)) is Paths.cfr(f)."""
    out = []
    for s in ship_indices:
        ship_paths = []
        valid = np.flatnonzero(r.valid[s])
        first = r.tau[s, valid].min() if valid.size else 0.0
        for i in valid:
            delay = float(r.tau[s, i] - first)
            phase = np.degrees(np.angle(r.a[s, i] * np.exp(-2j * np.pi * r.frequency_hz * delay)))
            ship_paths.append([round(float(r.power_db[s, i]), 2), rounded(r.vertices[s, i, :r.bounces[s, i]], 2),
                               round(delay * 1e9, 4), round(float(phase), 2)])
        out.append(ship_paths)
    return out


def db_values(values_db, digits):
    """dB values for the viewer, rounded; -inf (no power, e.g. no path reached the ship) becomes null,
    never a stand-in number."""
    values = np.round(np.asarray(values_db, dtype=np.float64), digits)
    if np.any(np.isnan(values) | (values == np.inf)):
        raise ValueError("dB values contain NaN or +inf")
    return np.where(np.isfinite(values), values, None).tolist()


def taps(r, ship_indices):
    """Sionna's taps to the given ships: power per lag in dB (0.1 dB), null where a tap is exactly zero."""
    with np.errstate(divide="ignore"):
        return db_values(10 * np.log10(np.abs(r.taps[ship_indices]) ** 2), 1)
