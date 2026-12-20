"""Radio-material values of sea water and fresh water from ITU-R P.527-6.

Implements Section 5.1 of Recommendation ITU-R P.527-6 (09/2021), valid for
-4 degC <= T <= 40 degC and 0 <= S <= 40 g/kg. Fresh water is the pure-water
case S = 0 (Section 5.1.1), which equations (14) to (16) reduce to.

Sionna takes a radio material as a real relative permittivity and a
conductivity. The whole imaginary part of the P.527 complex permittivity,
dipole loss included, becomes Sionna's conductivity through equation (3a):
sigma = 2 pi eps0 f eps''.
"""

import math

EPS0 = 8.854187817e-12  # F/m, vacuum permittivity as given in P.527-6


def complex_permittivity(frequency_hz, temperature_c, salinity_g_per_kg):
    """Complex relative permittivity eps' - j eps'' of water, P.527-6 eqs (5) to (27)."""
    f = frequency_hz / 1e9
    t = temperature_c
    s = salinity_g_per_kg

    theta = 300.0 / (t + 273.15) - 1.0                                   # (11)
    eps_s = 77.66 + 103.3 * theta                                        # (8)
    eps_1 = 0.0671 * eps_s                                               # (9)
    eps_inf = 3.52 - 7.52 * theta                                        # (10)
    f1 = 20.20 - 146.4 * theta + 316.0 * theta**2                        # (12) GHz
    f2 = 39.8 * f1                                                       # (13) GHz

    eps_ss = eps_s * math.exp(-3.33330e-3 * s + 4.74868e-6 * s**2)       # (17)
    f1s = f1 * (1 + s * (2.3232e-3 - 7.9208e-5 * t + 3.6764e-6 * t**2
                         + 3.5594e-7 * t**3 + 8.9795e-9 * t**4))         # (18)
    eps_1s = eps_1 * math.exp(-6.28908e-3 * s + 1.76032e-4 * s**2
                              - 9.22144e-5 * t * s)                      # (19)
    f2s = f2 * (1 + s * (-1.99723e-2 + 1.81176e-4 * t))                  # (20)
    eps_inf_s = eps_inf * (1 + s * (-2.04265e-3 + 1.57883e-4 * t))       # (21)

    eps_real = ((eps_ss - eps_1s) / (1 + (f / f1s) ** 2)
                + (eps_1s - eps_inf_s) / (1 + (f / f2s) ** 2)
                + eps_inf_s)                                             # (15)
    eps_imag = ((f / f1s) * (eps_ss - eps_1s) / (1 + (f / f1s) ** 2)
                + (f / f2s) * (eps_1s - eps_inf_s) / (1 + (f / f2s) ** 2)
                + 18.0 * ionic_conductivity(t, s) / f)                   # (16)
    return complex(eps_real, -eps_imag)


def ionic_conductivity(temperature_c, salinity_g_per_kg):
    """Conductivity sigma_sw [S/m] from dissolved salt, P.527-6 eqs (22) to (27)."""
    t = temperature_c
    s = salinity_g_per_kg
    if s == 0:
        return 0.0
    sigma_35 = (2.903602 + 8.607e-2 * t + 4.738817e-4 * t**2
                - 2.991e-6 * t**3 + 4.3047e-9 * t**4)                    # (23)
    r_15 = s * (37.5109 + 5.45216 * s + 1.4409e-2 * s**2) / (1004.75 + 182.283 * s + s**2)  # (24)
    alpha_0 = (6.9431 + 3.2841 * s - 9.9486e-2 * s**2) / (84.850 + 69.024 * s + s**2)     # (26)
    alpha_1 = 49.843 - 0.2276 * s + 0.198e-2 * s**2                      # (27)
    r_t15 = 1 + alpha_0 * (t - 15) / (alpha_1 + t)                       # (25)
    return sigma_35 * r_15 * r_t15                                       # (22)


def sea_material(frequency_hz, temperature_c, salinity_g_per_kg, thickness_m):
    """(Sionna radio-material dict, complex relative permittivity) of water with these properties."""
    eps_r, conductivity = sionna_values(frequency_hz, temperature_c, salinity_g_per_kg)
    return ({"relative_permittivity": eps_r, "conductivity": conductivity, "thickness": thickness_m},
            complex_permittivity(frequency_hz, temperature_c, salinity_g_per_kg))


def sionna_values(frequency_hz, temperature_c, salinity_g_per_kg):
    """(relative_permittivity, conductivity [S/m]) for a Sionna radio material."""
    eps = complex_permittivity(frequency_hz, temperature_c, salinity_g_per_kg)
    conductivity = 2 * math.pi * EPS0 * frequency_hz * (-eps.imag)       # (3a)
    return eps.real, conductivity
