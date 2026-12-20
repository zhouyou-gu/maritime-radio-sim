"""Radio field over a smooth sea profile in two dimensions, without rays and without facets (numpy and scipy).

The sea is the smooth curve z = f(x), uniform across the link, and the field is the scalar u(x, z)
of a line source: the magnetic field across the link for vertical polarization, the electric field
across the link for horizontal polarization. Time convention exp(+j w t), Green's function
G = H0^(2)(k rho) / (4j).

Sea water enters as an impedance surface: du/dn = j k beta u on the sea, with n the unit normal
into the air and beta = sqrt(eps - 1) / eps for vertical polarization, sqrt(eps - 1) for horizontal.
On a flat sea this gives the reflection factor (sin(psi) - beta) / (sin(psi) + beta) at grazing angle
psi, equal to the Fresnel factor at grazing incidence and within about 1/|eps| of it at every angle.
The condition holds for a surface that curves over lengths far above the skin depth of sea water
(about 1 cm at 900 MHz).

For a field point in the air,
    u(r) = u_inc(r) + integral over the sea of u(r') [dG(r, r')/dn' - j k beta G(r, r')] ds',
and on the sea the same integral gives the equation of the surface field,
    u(r) / 2 - integral of u(r') [dG/dn' - j k beta G] ds' = u_inc(r).

Two surface fields are provided:
- solve():               the full-wave field, from the integral equation by the method of moments
                         (pulse functions, point matching), solved by forward and backward sweeps
                         with a check of the residual; an error is raised if the sweeps do not converge;
- tangent_plane_field(): the Kirchhoff (physical optics) field, each lit point carrying the field
                         of a flat sea tilted like the surface there, shadowed points carrying none;
                         shadowing by the sea itself can be left out.
radiate() then gives the field the sea adds at a receiver, for either surface field.

assemble_gpu() and solve_gpu() are assemble() and solve() on the GPU (CuPy), with the same kernel, sweeps,
residual check, and error.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.blas import ctrmm, ctrmv
from scipy.special import j0, j1, y0, y1

EULER = 1.7810724179901979          # exp(Euler's constant)


def impedance_factor(permittivity, polarization):
    """beta of the impedance condition for the complex relative permittivity eps' - j eps''."""
    root = np.sqrt(permittivity - 1 + 0j)
    return root / permittivity if polarization == "V" else root


def flat_reflection_factor(sine, beta):
    return (sine - beta) / (sine + beta)


def line_source(k, x, z, source):
    """Field of the unit line source at `source` (x, z), at the points (x, z)."""
    kr = k * np.hypot(x - source[0], z - source[1])
    return (j0(kr) - 1j * y0(kr)) / 4j


def kernel(k, beta, xo, zo, x, z, dz, dx):
    """[dG/dn' - j k beta G] ds' for observation points (xo, zo), rows, and surface points (x, z), columns.
    A surface point that coincides with an observation point gives zero; the caller sets that term."""
    ex, ez = xo[:, None] - x[None, :], zo[:, None] - z[None, :]
    rho = np.hypot(ex, ez)
    same = rho == 0
    rho[same] = 1.0
    kr = k * rho
    h0, h1 = j0(kr) - 1j * y0(kr), j1(kr) - 1j * y1(kr)
    out = ((k / 4j) * h1 * (ez - dz[None, :] * ex) / rho - (k * beta / 4) * h0 * np.sqrt(1 + dz[None, :] ** 2)) * dx
    out[same] = 0
    return out


def assemble(k, beta, x, z, dz, d2z, dx, threads=12, block=64):
    """Matrix of the integral equation, single precision, column-major so that LAPACK and BLAS use it in place."""
    n = len(x)
    matrix = np.empty((n, n), dtype=np.complex64, order="F")

    def fill(start):
        stop = min(start + block, n)
        matrix[:, start:stop] = -kernel(k, beta, x, z, x[start:stop], z[start:stop], dz[start:stop], dx)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fill, range(0, n, block)))
    ds = np.sqrt(1 + dz**2) * dx
    self_g = ds / 4j * (1 - 2j / np.pi * (np.log(EULER * k * ds / 4) - 1))          # integral of G over the own segment
    self_normal = d2z * dx / (4 * np.pi * (1 + dz**2))                              # integral of dG/dn', from the curvature
    matrix[np.arange(n), np.arange(n)] = 0.5 - (self_normal - 1j * k * beta * self_g)
    return matrix


def solve(matrix, incident, tolerance=1e-4, most_sweeps=80, first_check=3):
    """Surface field from matrix @ u = incident, for one incident field or for several as columns.
    Returns (u, sweeps used, relative residual). The residual is first checked after `first_check` sweeps.
    Raises an error if the sweeps do not reach the tolerance; no other solver takes over."""
    b = np.asfortranarray(incident.astype(np.complex64))
    d = matrix.diagonal().copy() if b.ndim == 1 else matrix.diagonal()[:, None].copy()
    triangle = (lambda v, lower: ctrmv(matrix, v, lower=lower)) if b.ndim == 1 else (lambda v, lower: ctrmm(1.0, matrix, v, lower=lower))
    norm = np.linalg.norm(b)
    u = np.zeros_like(b)
    residual = np.inf
    for sweep in range(1, most_sweeps + 1):
        forward = solve_triangular(matrix, b - (triangle(u, 0) - d * u), lower=True, check_finite=False)
        u = solve_triangular(matrix, b - (triangle(forward, 1) - d * forward), lower=False, check_finite=False)
        if sweep < first_check:
            continue
        residual = float(np.linalg.norm(b - (triangle(u, 0) + triangle(u, 1) - d * u)) / norm)
        if residual < tolerance:
            return u, sweep, residual
    raise RuntimeError(f"the sweeps did not reach a residual of {tolerance:g} in {most_sweeps} sweeps (last residual {residual:.2e})")


def assemble_gpu(k, beta, x, z, dz, d2z, dx, block=1024):
    """assemble() on the GPU with CuPy: the same kernel in double precision, stored in single precision, column-major.
    Returns a CuPy array."""
    import cupy as cp
    from cupyx.scipy.special import j0 as gpu_j0, j1 as gpu_j1, y0 as gpu_y0, y1 as gpu_y1

    n = len(x)
    xo, zo, slope = cp.asarray(x), cp.asarray(z), cp.asarray(dz)
    matrix = cp.empty((n, n), dtype=cp.complex64, order="F")
    for start in range(0, n, block):
        columns = slice(start, min(start + block, n))
        ex, ez = xo[:, None] - xo[None, columns], zo[:, None] - zo[None, columns]
        rho = cp.hypot(ex, ez)
        same = rho == 0
        rho[same] = 1.0
        kr = k * rho
        h0, h1 = gpu_j0(kr) - 1j * gpu_y0(kr), gpu_j1(kr) - 1j * gpu_y1(kr)
        out = ((k / 4j) * h1 * (ez - slope[None, columns] * ex) / rho - (k * beta / 4) * h0 * cp.sqrt(1 + slope[None, columns] ** 2)) * dx
        out[same] = 0
        matrix[:, columns] = -out
    ds = np.sqrt(1 + dz**2) * dx
    self_g = ds / 4j * (1 - 2j / np.pi * (np.log(EULER * k * ds / 4) - 1))          # integral of G over the own segment
    self_normal = d2z * dx / (4 * np.pi * (1 + dz**2))                              # integral of dG/dn', from the curvature
    matrix[cp.arange(n), cp.arange(n)] = cp.asarray(0.5 - (self_normal - 1j * k * beta * self_g), dtype=cp.complex64)
    return matrix


def solve_gpu(matrix, incident, tolerance=1e-4, most_sweeps=80, first_check=3):
    """solve() on the GPU with CuPy, for the matrix of assemble_gpu(): the same forward and backward sweeps, the same
    residual check, and the same error if the sweeps do not converge. With L, D, U the lower, diagonal, and upper parts
    of the matrix A, the forward sweep (L + D) f = b - U u is computed as f = u + (L + D)^-1 (b - A u), and the
    backward sweep likewise. Returns (u as a numpy array, sweeps used, relative residual)."""
    import cupy as cp
    from cupyx.scipy.linalg import solve_triangular as gpu_solve_triangular

    b = cp.asarray(incident, dtype=cp.complex64, order="F")
    norm = cp.linalg.norm(b)
    u = cp.zeros_like(b)
    left = b                                                     # b - A u
    residual = np.inf
    for sweep in range(1, most_sweeps + 1):
        forward = u + gpu_solve_triangular(matrix, left, lower=True)
        u = forward + gpu_solve_triangular(matrix, b - matrix @ forward, lower=False)
        left = b - matrix @ u
        if sweep < first_check:
            continue
        residual = float(cp.linalg.norm(left) / norm)
        if residual < tolerance:
            return cp.asnumpy(u), sweep, residual
    raise RuntimeError(f"the sweeps did not reach a residual of {tolerance:g} in {most_sweeps} sweeps (last residual {residual:.2e})")


def visible(x, z, point):
    """Flags of the surface points with an unobstructed straight line to `point` (x, z) above the surface."""
    out = np.zeros(len(x), dtype=bool)
    right = x > point[0]
    slope = (z[right] - point[1]) / (x[right] - point[0])
    out[right] = slope >= np.maximum.accumulate(slope) - 1e-12
    slope = ((z[~right] - point[1]) / (point[0] - x[~right]))[::-1]
    out[~right] = (slope >= np.maximum.accumulate(slope) - 1e-12)[::-1]
    return out


def tangent_plane_field(k, beta, x, z, dz, source, incident, shadowing=True):
    """Kirchhoff surface field: (1 + local flat-sea reflection factor) times the incident field at the points
    that face the source and see it, zero elsewhere. Without shadowing, every point that faces the source counts as lit."""
    ex, ez = x - source[0], z - source[1]
    sine = (dz * ex - ez) / (np.hypot(ex, ez) * np.sqrt(1 + dz**2))                 # sine of the local grazing angle
    lit = (sine > 0) & visible(x, z, source) if shadowing else sine > 0
    return np.where(lit, (1 + flat_reflection_factor(np.where(lit, sine, 1.0), beta)) * incident, 0)


def radiate(k, beta, x, z, dz, dx, field, receivers, seen_only=False):
    """Field the sea adds at each receiver (x, z). With seen_only, surface points hidden from the receiver are left out."""
    out = []
    for receiver in receivers:
        row = kernel(k, beta, np.array([receiver[0]]), np.array([receiver[1]]), x, z, dz, dx)[0]
        if seen_only:
            row = row * visible(x, z, receiver)
        out.append(row @ field)
    return np.array(out)


def flat_sea_added_field(k, beta, source, receivers):
    """Field a flat sea at z = 0 adds at each receiver: the image of the line source times the flat-sea reflection factor."""
    receivers = np.asarray(receivers, dtype=float)
    distance = np.hypot(receivers[:, 0] - source[0], receivers[:, 1] + source[1])
    sine = (receivers[:, 1] + source[1]) / distance
    return flat_reflection_factor(sine, beta) * (j0(k * distance) - 1j * y0(k * distance)) / 4j


def end_taper(x, length):
    """Weights from 0 at both ends of x to 1 inside, over a cosine ramp of the given length."""
    edge = np.minimum(x - x[0], x[-1] - x) / length
    return np.where(edge < 1, 0.5 - 0.5 * np.cos(np.pi * np.clip(edge, 0, 1)), 1.0)
