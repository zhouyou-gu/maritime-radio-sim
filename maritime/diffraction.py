"""Diffraction references from Recommendation ITU-R P.526-16 (11/2025), Section 4.

Losses are in dB relative to free space over the direct transmitter-receiver
distance. nu is the knife-edge parameter of equation (26).
"""

import numpy as np
from scipy.special import fresnel


def knife_edge_nu(h, d1, d2, wavelength):
    """Equation (26): h is the edge height above the straight tx-rx line."""
    return h * np.sqrt(2 / wavelength * (1 / d1 + 1 / d2))


def knife_edge_loss_db(nu):
    """J(nu), equation (30), from the Fresnel integrals C and S."""
    s, c = fresnel(nu)
    return -20 * np.log10(np.sqrt((1 - c - s) ** 2 + (c - s) ** 2) / 2)


def rounded_obstacle_loss_db(nu, h, d1, d2, radius, wavelength):
    """A = J(nu) + T(m, n), equations (32) and (34) to (36).

    h, d1, d2 are measured to the vertex where the two tangent rays meet above
    the obstacle; P.526 gives this for obstructed paths (nu > 0).
    """
    m = radius * (d1 + d2) / (d1 * d2) / (np.pi * radius / wavelength) ** (1 / 3)   # (35)
    n = h * (np.pi * radius / wavelength) ** (2 / 3) / radius                        # (36)
    mn = m * n
    common = 7.2 * m**0.5 + 3.6 * m**1.5 - 0.8 * m**2
    t = np.where(mn <= 4,
                 common - (2 - 12.5 * n) * m,                                        # (34a)
                 -6 - 20 * np.log10(np.maximum(mn, 1e-12)) + common - (2 - 17 * n) * m)  # (34b)
    return knife_edge_loss_db(nu) + t


def tangent_vertex(tx, rx, center, radius):
    """Vertex where the upper tangent lines from tx and rx to a circle meet (x-z plane).

    tx, rx: (x, z) points on opposite sides; center: (x, z) of the circle.
    Returns (vertex, h, d1, d2): h is the vertex height above the tx-rx line.
    """
    def upper_tangent_slope(p, side):
        dx, dz = center[0] - p[0], center[1] - p[1]
        dist = np.hypot(dx, dz)
        # Angle of the line p->center, plus or minus the tangent half-angle;
        # the upper tangent is the one rotated away from the obstacle, upward.
        base = np.arctan2(dz, dx)
        half = np.arcsin(radius / dist)
        return np.tan(base + side * half)

    k1 = upper_tangent_slope(tx, +1)            # tx on the left: rotate counter-clockwise
    k2 = upper_tangent_slope(rx, -1)            # rx on the right: rotate clockwise
    x = (rx[1] - tx[1] + k1 * tx[0] - k2 * rx[0]) / (k1 - k2)
    z = tx[1] + k1 * (x - tx[0])
    vertex = np.array([x, z])
    line_z = tx[1] + (rx[1] - tx[1]) * (x - tx[0]) / (rx[0] - tx[0])
    h = z - line_z
    d1 = np.hypot(*(vertex - tx))
    d2 = np.hypot(*(vertex - rx))
    return vertex, h, d1, d2
