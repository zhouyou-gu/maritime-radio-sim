"""Mirror points of a smooth regular swell, from geometry alone (numpy and scipy, no ray tracer).

The sea is the smooth curve z = swell.elevation(x, t), uniform across the link. A mirror point is a
point of the curve with a stationary length of the path antenna A -> point -> antenna R
(Fermat's principle). A point is kept if the surface faces both antennas there and neither leg of the
path cuts through the water; on request the points behind a crest are kept as well.
"""

import numpy as np
from scipy.optimize import brentq


def mirror_points(swell, t, A, R, step=0.01, keep_blocked=False):
    """Mirror points between antennas A and R, each (x, z), at time t.

    Returns a list of dicts: x [m], length [m] of the path, bend [1/m] (second derivative of the path
    length along x; positive if the length is smallest there), the sine of the local grazing angle,
    and "clear", set if neither leg of the path cuts through the water. With keep_blocked, the points
    with a leg through the water are returned as well, with "clear" unset.
    """
    A, R = np.asarray(A, float), np.asarray(R, float)
    height = lambda x: swell.elevation(x, t)
    slope = lambda x: swell.slope(x, t)

    def length(x):
        z = height(x)
        return np.hypot(x - A[0], z - A[1]) + np.hypot(R[0] - x, R[1] - z)

    def change(x):                                              # d(length)/dx along the curve
        z, s = height(x), slope(x)
        r1, r2 = np.hypot(x - A[0], z - A[1]), np.hypot(R[0] - x, R[1] - z)
        return ((x - A[0]) + (z - A[1]) * s) / r1 + ((x - R[0]) + (z - R[1]) * s) / r2

    def clear(x):                                               # both legs stay above the water
        z = height(x)
        u = np.linspace(0.0, 1.0, 2001)[1:-1]
        for end in (A, R):
            px, pz = x + u * (end[0] - x), z + u * (end[1] - z)
            if np.any(pz < height(px) - 1e-6):
                return False
        return True

    grid = np.arange(A[0] + 0.05, R[0] - 0.05, step)
    g = change(grid)
    found = []
    for i in np.flatnonzero(np.sign(g[:-1]) != np.sign(g[1:])):
        x = brentq(change, grid[i], grid[i + 1])
        z, s = height(x), slope(x)
        normal = np.array([-s, 1.0]) / np.hypot(s, 1.0)
        to_a, to_r = A - [x, z], R - [x, z]
        r1, r2 = np.linalg.norm(to_a), np.linalg.norm(to_r)
        visible = clear(x)
        if normal @ to_a <= 0 or normal @ to_r <= 0 or not (visible or keep_blocked):
            continue
        e = 1e-3
        bend = (length(x + e) - 2 * length(x) + length(x - e)) / e**2
        found.append({"x": float(x), "length": float(length(x)), "bend": float(bend),
                      "sine_of_grazing_angle": float(0.5 * (normal @ to_a / r1 + normal @ to_r / r2)), "clear": bool(visible)})
    return found
