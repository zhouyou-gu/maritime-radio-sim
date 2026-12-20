"""Constants and small helpers shared by the step scripts (numpy only)."""

import json
import time
from pathlib import Path

import numpy as np

C = 299792458.0          # speed of light [m/s]


def path_gain_db(h):
    """10 log10 |h|^2; -inf where no path reached the ship."""
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.abs(h) ** 2)


def free_space_path_gain_db(distance_m, wavelength_m):
    """Path gain of the direct path alone between isotropic antennas."""
    return 20 * np.log10(wavelength_m / (4 * np.pi * np.asarray(distance_m)))


def mean_power_db(gains_db, axis=0):
    """Mean of the linear power over `axis`, in dB (float64)."""
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.mean(10 ** (np.asarray(gains_db, dtype=np.float64) / 10), axis=axis))


def rounded(values, digits):
    """Values rounded for JSON; float64 so they serialise with few digits."""
    return np.round(np.asarray(values, dtype=np.float64), digits).tolist()


def make_log():
    """A print function that prefixes the seconds since it was made."""
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:6.0f} s] {message}", flush=True)
    return log


def ships_at(buoy_x_m, distances_m, ship_z_m):
    """Ship antennas along +x from the buoy, at the given distances and height."""
    distances_m = np.atleast_1d(np.asarray(distances_m, dtype=float))
    return np.stack([buoy_x_m + distances_m, np.zeros_like(distances_m), np.full_like(distances_m, ship_z_m)], axis=-1)


def link_layout(distance_min_m, distance_max_m, number, buoy_z_m, ship_z_m):
    """Buoy antenna and ship antennas for a distance sweep.

    The buoy sits at x = -distance_max / 2 so coordinates stay centred on the
    origin, which keeps float32 positions as precise as possible.
    Returns (buoy [3], distances [n], ships [n, 3]).
    """
    distances = np.geomspace(distance_min_m, distance_max_m, number)
    buoy = np.array([-distance_max_m / 2, 0.0, buoy_z_m])
    return buoy, distances, ships_at(buoy[0], distances, ship_z_m)


class PrecisionFloor:
    """The step 2 precision floor: the largest |Sionna - two-ray| of the flat-sea check
    over a distance range, per polarization."""

    def __init__(self, step2_record_path):
        record = json.loads(Path(step2_record_path).read_text())
        self.distance_m = np.array(record["distance_m"])
        self.error_db = {pol: np.abs(np.array(r["difference_db"])) for pol, r in record["polarizations"].items()}

    def over(self, polarization, lo_m, hi_m):
        """Largest error at step 2 distances in [lo_m, hi_m]."""
        inside = (self.distance_m >= lo_m) & (self.distance_m <= hi_m)
        return float(np.max(self.error_db[polarization][inside]))
