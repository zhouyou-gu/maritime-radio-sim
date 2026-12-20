"""Two-ray reference: path gain of the direct path plus one reflection off a flat sea.

The sea is the plane z = 0, a half-space of complex relative permittivity eta.
Antennas are isotropic with unit gain; "V" radiates along theta-hat and "H"
along phi-hat of the departure direction, as in Sionna's "iso" pattern.

The reflected field is split into the component perpendicular to the plane of
incidence (s = k x n, normalised) and the component in it (p = s x k), with
    r_s = (cos_i - root) / (cos_i + root)
    r_p = (eta cos_i - root) / (eta cos_i + root),   root = sqrt(eta - sin_i^2).
With this basis a perfect conductor (eta -> infinity) gives r_s = -1 and
r_p = +1, which cancels the field along the surface at the reflection point.
"""

import numpy as np


def _theta_hat(u):
    theta = np.arccos(np.clip(u[..., 2], -1.0, 1.0))
    phi = np.arctan2(u[..., 1], u[..., 0])
    return np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)], axis=-1)


def _phi_hat(u):
    phi = np.arctan2(u[..., 1], u[..., 0])
    return np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)


def polarization_vector(u, polarization):
    """Unit field direction of an isotropic antenna for direction u."""
    return {"V": _theta_hat, "H": _phi_hat}[polarization](u)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def fresnel(cos_i, eta):
    """(r_s, r_p) for incidence at cos_i from the normal onto permittivity eta.

    eta = np.inf is a perfect conductor, the limit r_s = -1, r_p = +1.
    """
    if np.isinf(eta):
        return -np.ones_like(cos_i), np.ones_like(cos_i)
    root = np.sqrt(eta - (1 - cos_i**2) + 0j)
    r_s = (cos_i - root) / (cos_i + root)
    r_p = (eta * cos_i - root) / (eta * cos_i + root)
    return r_s, r_p


def reflected_field(e_inc, k_inc, k_ref, eta):
    """Field after reflection off the plane z = 0 for incident field e_inc."""
    n = np.array([0.0, 0.0, 1.0])
    s = _unit(np.cross(k_inc, n))
    p_inc = np.cross(s, k_inc)
    p_ref = np.cross(s, k_ref)
    cos_i = np.abs(k_inc @ n)
    r_s, r_p = fresnel(cos_i, eta)
    e_s = np.sum(e_inc * s, axis=-1)
    e_p = np.sum(e_inc * p_inc, axis=-1)
    return (r_s * e_s)[..., None] * s + (r_p * e_p)[..., None] * p_ref


def rotation_about_y(beta):
    """Sionna's orientation (0, beta, 0) as a matrix: turns the z axis to (sin beta, 0, cos beta).
    beta may be an array; the matrices then stack on the leading axes."""
    c, s, zero, one = np.cos(beta), np.sin(beta), np.zeros_like(beta), np.ones_like(beta)
    return np.stack([np.stack([c, zero, s], -1), np.stack([zero, one, zero], -1), np.stack([-s, zero, c], -1)], -2)


def channel(tx, rx, wavelength, eta, polarization, tx_rotation=None, rx_rotation=None):
    """Narrowband channel h = a_direct e^{-jk d1} + a_reflected e^{-jk d2}.

    tx: shape (3,) or (N, 3); rx: shape (N, 3); metres, both above z = 0.
    eta: complex relative permittivity of the sea, or np.inf for a perfect
    conductor. tx_rotation: 3x3 matrix turning the transmit antenna (a tilted
    buoy mast); its field direction is taken in the antenna's own frame.
    rx_rotation: the same for the receive antennas, 3x3 or one per antenna
    (N, 3, 3) (pitching ship masts).
    Returns (h, d1, d2).
    """
    rx = np.asarray(rx, dtype=float)
    tx = np.broadcast_to(np.asarray(tx, dtype=float), rx.shape)
    k = 2 * np.pi / wavelength
    rot = np.eye(3) if tx_rotation is None else np.asarray(tx_rotation, dtype=float)

    def tx_field(u):
        return polarization_vector(u @ rot, polarization) @ rot.T     # rot @ pol(rot^T u), row-wise

    if rx_rotation is None:
        def rx_field(u):
            return polarization_vector(u, polarization)
    else:
        rx_rot = np.broadcast_to(np.asarray(rx_rotation, dtype=float), rx.shape[:-1] + (3, 3))

        def rx_field(u):                                            # rx_rot[n] @ pol(rx_rot[n]^T u[n])
            return np.einsum("nij,nj->ni", rx_rot, polarization_vector(np.einsum("ni,nij->nj", u, rx_rot), polarization))

    # The direct path keeps the transmitted field direction.
    d1 = np.linalg.norm(rx - tx, axis=-1)
    u1 = (rx - tx) / d1[..., None]
    a1 = wavelength / (4 * np.pi * d1) * np.sum(rx_field(u1) * tx_field(u1), axis=-1)

    # The reflection travels the straight line from the image of tx below the sea.
    image = tx * np.array([1.0, 1.0, -1.0])
    unfolded = rx - image
    d2 = np.linalg.norm(unfolded, axis=-1)
    k_ref = unfolded / d2[..., None]
    k_inc = k_ref * np.array([1.0, 1.0, -1.0])
    e_ref = reflected_field(tx_field(k_inc), k_inc, k_ref, eta)
    a2 = wavelength / (4 * np.pi * d2) * np.sum(rx_field(k_ref) * e_ref, axis=-1)

    h = a1 * np.exp(-1j * k * d1) + a2 * np.exp(-1j * k * d2)
    return h, d1, d2
