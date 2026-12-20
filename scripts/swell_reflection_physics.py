"""Numerical check of the physics of sea reflection from a regular swell, without a ray tracer.

The reflected field is computed by a Kirchhoff (tangent-plane) surface integral along the link, with
the cross-link direction handled by stationary phase, for a perfectly reflecting surface. The integral
is scaled so that a flat sea returns exactly the mirror-image field. Reported for each case:

- the first Fresnel zone of the flat-sea reflection (length along the link and width);
- the number of bounce points on the smooth swell (stationary points of the path length);
- the reflected field relative to the flat sea, averaged over the phase of the swell: the steady part
  and the spread around it;
- the textbook steady part for a sinusoidal surface, J0(2 k a sin(grazing angle)).

Needs numpy and scipy. Writes results/swell_reflection_physics/record.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import j0

ROOT = Path(__file__).resolve().parents[1]
C = 299792458.0
PARAMETERS = {"buoy_antenna_m": 2.0, "ship_antenna_m": 15.0, "swell_length_m": 50.0,
              "swell_heights_m": [0.001, 0.1, 0.25, 0.5, 1.0, 2.0], "distances_m": [100.0, 500.0, 2000.0],
              "frequencies_hz": [450e6, 900e6], "swell_phases": 16, "margin_m": 300.0, "taper_m": 100.0,
              "samples_per_wavelength": 16}
p = PARAMETERS
hb, hs = p["buoy_antenna_m"], p["ship_antenna_m"]


def field(x, z, dz, d, k):
    """Kirchhoff integral over the surface z(x), up to one constant factor."""
    r1 = np.hypot(x, hb - z); r2 = np.hypot(d - x, hs - z)
    norm = np.sqrt(1 + dz**2)
    to_t = np.stack([-x, hb - z]) / r1; to_r = np.stack([d - x, hs - z]) / r2
    obliquity = (-dz * (to_t[0] + to_r[0]) + (to_t[1] + to_r[1])) / norm        # normal . (to_t + to_r)
    amplitude = obliquity / (r1 * r2) * np.sqrt(r1 * r2 / (r1 + r2)) * norm
    lo, hi = x[0], x[-1]
    taper = np.clip((x - lo) / p["taper_m"], 0, 1) * np.clip((hi - x) / p["taper_m"], 0, 1)
    taper = np.sin(np.pi / 2 * taper) ** 2
    return np.sum(amplitude * taper * np.exp(-1j * k * (r1 + r2))) * (x[1] - x[0])


def bounce_points(x, z, d):
    length = np.hypot(x, hb - z) + np.hypot(d - x, hs - z)
    slope = np.diff(length)
    return int(np.sum(np.sign(slope[1:]) != np.sign(slope[:-1])))


rows = []
for f in p["frequencies_hz"]:
    lam = C / f; k = 2 * np.pi / lam
    for d in p["distances_m"]:
        x = np.arange(-p["margin_m"], d + p["margin_m"], lam / p["samples_per_wavelength"])
        flat = field(x, np.zeros_like(x), np.zeros_like(x), d, k)
        sin_grazing = (hb + hs) / np.hypot(d, hb + hs)
        x0 = d * hb / (hb + hs)
        # first Fresnel zone on the flat sea: extra path length below half a wavelength
        xs = np.linspace(-p["margin_m"], d + p["margin_m"], 400001)
        extra = np.hypot(xs, hb) + np.hypot(d - xs, hs) - np.hypot(d, hb + hs)
        inside = xs[extra < lam / 2]
        ys = np.linspace(0, 200, 200001)
        extra_y = np.sqrt(x0**2 + ys**2 + hb**2) + np.sqrt((d - x0)**2 + ys**2 + hs**2) - np.hypot(d, hb + hs)
        zone = [float(inside.max() - inside.min()), float(2 * ys[extra_y < lam / 2].max())]
        for height in p["swell_heights_m"]:
            a = height / 2; kw = 2 * np.pi / p["swell_length_m"]
            ratios, points = [], []
            for n in range(p["swell_phases"]):
                phase = 2 * np.pi * n / p["swell_phases"]
                z = a * np.cos(kw * x - phase); dz = -a * kw * np.sin(kw * x - phase)
                ratios.append(field(x, z, dz, d, k) / flat)
                points.append(bounce_points(x, z, d))
            ratios = np.array(ratios)
            rows.append({"frequency_mhz": f / 1e6, "distance_m": d, "swell_height_m": height,
                         "fresnel_zone_length_m": round(zone[0], 1), "fresnel_zone_width_m": round(zone[1], 1),
                         "roughness_limit_m": round(lam / (8 * sin_grazing), 2),
                         "bounce_points_min_max": [int(min(points)), int(max(points))],
                         "steady_part_db": round(float(20 * np.log10(abs(ratios.mean()))), 2),
                         "textbook_steady_part_db": round(float(20 * np.log10(abs(j0(2 * k * a * sin_grazing)))), 2),
                         "strength_range_db": [round(float(20 * np.log10(abs(ratios).min())), 2),
                                               round(float(20 * np.log10(abs(ratios).max())), 2)]})
            r = rows[-1]
            print(f"{r['frequency_mhz']:.0f} MHz {d:6.0f} m H {height:5.3f} m | zone {r['fresnel_zone_length_m']:7.1f} x {r['fresnel_zone_width_m']:4.1f} m"
                  f" | limit {r['roughness_limit_m']:5.2f} m | bounce points {r['bounce_points_min_max']} | steady {r['steady_part_db']:6.2f} dB"
                  f" (textbook {r['textbook_steady_part_db']:6.2f}) | strength over the swell {r['strength_range_db']} dB")
out = ROOT / "results" / "swell_reflection_physics"
out.mkdir(parents=True, exist_ok=True)
(out / "record.json").write_text(json.dumps({"parameters": p, "cases": rows}, indent=1))
