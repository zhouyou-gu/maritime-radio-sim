"""Atomic records and exact float32 geometry shared with the network viewer."""
import gzip
import json
import os
from pathlib import Path

import numpy as np


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    temporary.replace(path)


def write_heights(path, heights):
    """Gzip the exact float32 values passed to Sionna, no display approximation."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with gzip.open(temporary, "wb", compresslevel=1) as stream:
        stream.write(np.asarray(heights, dtype="<f4").tobytes())
    temporary.replace(path)


def body_geometry(network):
    return [{"id": name, "vertices": v.tolist(), "faces": f.tolist()}
            for name, (v, f) in network.body_meshes.items()]


def grid_record(network):
    return {"x": network.x.tolist(), "y": network.y.tolist(),
            "vertex_order": "y-major, x-minor", "height_type": "little-endian float32 gzip",
            "triangles": "a,a+1,a+nx+1; a,a+nx+1,a+nx, all first triangles then all second triangles"}
