"""Regular swell, an irregular sea along one direction, and a moored buoy riding either.

elevation(x, t) = (H/2) cos(k x - w t),  k = 2 pi / L,  w = sqrt(g k)  (deep water).
The buoy is moored at buoy_x: it rises and falls with the water there and
tilts with the local slope (mast along the surface normal); it does not drift.
A buoy float of diameter D rides the plane fitted to the water under it
(least squares over the disk): it heaves with the mean height and tilts with the
fitted slope, so a wide float moves less on short waves (quasi-static, no float
dynamics); D = 0 is the point buoy above. A ship is too long to follow the surface at one point: it heaves with the mean
surface height under its hull and pitches with the surface height difference
between bow and stern (quasi-static, no hull dynamics); it does not drift.
"""

import numpy as np
from scipy.special import jv

G = 9.81


class Swell:
    def __init__(self, height, length):
        self.a = height / 2
        self.k = 2 * np.pi / length
        self.w = np.sqrt(G * self.k)
        self.period = 2 * np.pi / self.w
        self.speed = self.w / self.k

    def elevation(self, x, t):
        return self.a * np.cos(self.k * x - self.w * t)

    def slope(self, x, t):
        return -self.a * self.k * np.sin(self.k * x - self.w * t)

    def second_derivative(self, x, t):
        return -self.k**2 * self.elevation(x, t)

    def buoy_pose(self, t, buoy_x, mast_length):
        """(waterline point, mast direction, antenna position, beta) at time t.

        beta = -atan(slope) is Sionna's rotation about y that turns the
        antenna's z axis onto the mast.
        """
        base = np.array([buoy_x, 0.0, self.elevation(buoy_x, t)])
        mast = np.array([-self.slope(buoy_x, t), 0.0, 1.0])
        mast /= np.linalg.norm(mast)
        return base, mast, base + mast_length * mast, -np.arctan(self.slope(buoy_x, t))

    def buoy_velocity(self, t, buoy_x, mast_length):
        """Antenna velocity [m/s], central difference over 1/1000 of a period."""
        dt = 1e-3 * self.period
        ahead = self.buoy_pose(t + dt, buoy_x, mast_length)[2]
        behind = self.buoy_pose(t - dt, buoy_x, mast_length)[2]
        return (ahead - behind) / (2 * dt)

    def float_pose(self, t, buoy_x, mast_length, diameter):
        """buoy_pose for a float of the given diameter [m]: the mast is normal to the plane
        fitted to the water over the disk. Over a disk of radius R, with z = kR, the mean
        elevation is (H/2) 2 J1(z)/z cos(k x - w t) and the fitted slope is the local slope
        times 8 J2(z)/z^2; both factors are 1 as R -> 0, where this equals buoy_pose.
        """
        if diameter == 0:
            return self.buoy_pose(t, buoy_x, mast_length)
        z = self.k * diameter / 2
        heave = self.a * 2 * jv(1, z) / z * np.cos(self.k * buoy_x - self.w * t)
        slope = self.slope(buoy_x, t) * 8 * jv(2, z) / z**2
        base = np.array([buoy_x, 0.0, heave])
        mast = np.array([-slope, 0.0, 1.0])
        mast /= np.linalg.norm(mast)
        return base, mast, base + mast_length * mast, -np.arctan(slope)

    def float_velocity(self, t, buoy_x, mast_length, diameter):
        """Antenna velocity [m/s] of a float of the given diameter, central difference over 1/1000 of a period."""
        dt = 1e-3 * self.period
        ahead = self.float_pose(t + dt, buoy_x, mast_length, diameter)[2]
        behind = self.float_pose(t - dt, buoy_x, mast_length, diameter)[2]
        return (ahead - behind) / (2 * dt)

    def ship_pose(self, t, ship_x, mast_length, hull_length):
        """(waterline point, mast direction, antenna position, beta) at time t for ships at ship_x
        (scalar or array; the last axis of the vectors is x, y, z).

        Heave: the mean elevation over the hull, (H/2) sinc(k l / 2) cos(k x - w t).
        Pitch: the slope of the line from stern to bow on the surface; the mast is
        perpendicular to it. beta is Sionna's rotation about y, as for the buoy.
        As hull_length -> 0 this becomes buoy_pose.
        """
        ship_x = np.asarray(ship_x, dtype=float)
        half = hull_length / 2
        heave = self.a * np.sinc(self.k * half / np.pi) * np.cos(self.k * ship_x - self.w * t)
        slope = (self.elevation(ship_x + half, t) - self.elevation(ship_x - half, t)) / hull_length
        base = np.stack([ship_x, np.zeros_like(ship_x), heave], axis=-1)
        mast = np.stack([-slope, np.zeros_like(slope), np.ones_like(slope)], axis=-1)
        mast /= np.linalg.norm(mast, axis=-1, keepdims=True)
        return base, mast, base + mast_length * mast, -np.arctan(slope)

    def ship_velocity(self, t, ship_x, mast_length, hull_length):
        """Antenna velocity [m/s] of ships at ship_x, central difference over 1/1000 of a period."""
        dt = 1e-3 * self.period
        ahead = self.ship_pose(t + dt, ship_x, mast_length, hull_length)[2]
        behind = self.ship_pose(t - dt, ship_x, mast_length, hull_length)[2]
        return (ahead - behind) / (2 * dt)


class LongCrestedSea:
    """Irregular sea along x, uniform across it: a sum of regular deep-water waves with the energy of a
    JONSWAP spectrum and random phases.

    elevation(x, t) = sum of a_i cos(k_i x - w_i t + phase_i), w_i = sqrt(g k_i).
    The components lie between `lowest` and `highest` times the peak frequency, evenly spaced on a
    logarithmic scale; waves outside that band are left out, and the amplitudes are scaled so that
    the kept band has the given significant wave height (four times the standard deviation of the
    elevation). The seed fixes the phases, so one seed is one repeatable sea.
    The buoy rides the surface as on the regular swell: it follows the water at its position and
    tilts with the local slope.
    """

    def __init__(self, significant_height, peak_period, seed=0, components=64, lowest=0.5, highest=3.0, peak_enhancement=3.3):
        fp = 1.0 / peak_period
        edges = np.geomspace(lowest * fp, highest * fp, components + 1)
        f = np.sqrt(edges[:-1] * edges[1:])
        width = np.where(f <= fp, 0.07, 0.09)
        density = f**-5.0 * np.exp(-1.25 * (fp / f) ** 4) * peak_enhancement ** np.exp(-((f - fp) ** 2) / (2 * width**2 * fp**2))
        energy = density * np.diff(edges)
        energy *= (significant_height / 4) ** 2 / energy.sum()
        self.a = np.sqrt(2 * energy)
        self.w = 2 * np.pi * f
        self.k = self.w**2 / G
        self.phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, components)
        self.period = peak_period
        self.peak_length = G * peak_period**2 / (2 * np.pi)
        self.shortest_length = float(2 * np.pi / self.k.max())

    def _angle(self, x, t):
        return np.multiply.outer(np.asarray(x, dtype=float), self.k) - self.w * t + self.phase

    def elevation(self, x, t):
        return (np.cos(self._angle(x, t)) * self.a).sum(axis=-1)

    def slope(self, x, t):
        return -(np.sin(self._angle(x, t)) * (self.a * self.k)).sum(axis=-1)

    def second_derivative(self, x, t):
        return -(np.cos(self._angle(x, t)) * (self.a * self.k**2)).sum(axis=-1)

    def buoy_pose(self, t, buoy_x, mast_length):
        """(waterline point, mast direction, antenna position, beta), as Swell.buoy_pose."""
        slope = float(self.slope(buoy_x, t))
        base = np.array([buoy_x, 0.0, float(self.elevation(buoy_x, t))])
        mast = np.array([-slope, 0.0, 1.0])
        mast /= np.linalg.norm(mast)
        return base, mast, base + mast_length * mast, -np.arctan(slope)
