"""Step 1 check: Sionna RT runs on this machine's GPU.

Fails when Mitsuba selected a variant other than CUDA (Sionna silently selects
the CPU variant when CUDA cannot load), or when the path solver does not
return exactly the direct path and one reflection over Sionna's bundled
metallic reflector at 900 MHz.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt

from maritime import link
from maritime.common import path_gain_db

FREQUENCY_HZ = 900e6
# Sionna's bundled reflector mesh (1 m square at z = 0), with a user-defined metal: the
# bundled scene uses the ITU "metal", which is defined from 1 GHz only.
REFLECTOR = ("reflector", Path(rt.scene.simple_reflector).parent / "meshes" / "reflector.ply",
             {"relative_permittivity": 1.0, "conductivity": 1e7, "thickness": 0.01})

print(f"sionna-rt {rt.__version__}, mitsuba {mi.__version__}, drjit {dr.__version__}")
print(f"mitsuba variant: {mi.variant()}")
link.require_cuda()

# Antennas 10 m above the reflector centre, 0.5 m apart: one direct path and one reflection.
r = link.channel([REFLECTOR], [-0.25, 0.0, 10.0], [[0.25, 0.0, 10.0]], FREQUENCY_HZ, "V", **link.SINGLE_BOUNCE)
num_paths = int(r.valid.sum())
print(f"valid paths: {num_paths} (expected 2: direct path and one reflection)")
print(f"path delays [ns]: {np.round(r.tau[r.valid] * 1e9, 3).tolist()}")
print(f"path gain: {path_gain_db(r.h)[0]:.2f} dB")
if num_paths != 2:
    sys.exit(f"FAIL: expected 2 valid paths, found {num_paths}")
print("PASS")
