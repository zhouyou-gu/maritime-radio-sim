"""Transfer wave components instead of gigabytes of meshes, with exact hash checks.

On the simulation host: python scripts/prepare_viewer_sea.py export RUN_DIRECTORY
Copy sea_recipe.json and sea_recipe.npz with the run's other viewer files.
On the viewer host: python scripts/prepare_viewer_sea.py rebuild RUN_DIRECTORY
Every rebuilt float32 mesh must match its original traced mesh SHA-256.
"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from maritime.artifacts import write_json, write_heights


def export(run):
    from maritime.waves import DirectionalSea, WaveParameters
    manifest = json.loads((run / "viz.json").read_text())
    sea = DirectionalSea(WaveParameters(**manifest["parameters"]["wave"]["parameters"]))
    np.savez_compressed(run / "sea_recipe.npz", x=manifest["grid"]["x"], y=manifest["grid"]["y"],
                        **{key: getattr(sea, key) for key in ("kx", "ky", "omega", "amplitude", "phase")})
    frames = []
    seen = set()
    for entry in manifest["frames"]:
        frame = json.loads((run / entry["file"]).read_text())
        path = frame["height_file"]
        if path in seen:
            continue
        seen.add(path)
        raw = gzip.decompress((run / path).read_bytes())
        frames.append({"time_s": frame["time_s"], "file": path,
                       "sha256": hashlib.sha256(raw).hexdigest()})
    write_json(run / "sea_recipe.json", {"sea_kind": manifest["parameters"]["sea_kind"], "frames": frames})
    print(f"Recorded hashes of {len(frames)} traced meshes", flush=True)


def rebuild(run):
    recipe = json.loads((run / "sea_recipe.json").read_text())
    s = np.load(run / "sea_recipe.npz", allow_pickle=False)
    ex = np.exp(1j * s["x"][:, None] * s["kx"])
    ey = np.exp(1j * s["y"][:, None] * s["ky"])
    for i, entry in enumerate(recipe["frames"]):
        destination = (run / entry["file"]).resolve()
        if not destination.is_relative_to(run.parent.resolve()):
            raise ValueError("Sea asset must stay inside the network results directory")
        existing = gzip.decompress(destination.read_bytes()) if destination.exists() else None
        if existing is not None and hashlib.sha256(existing).hexdigest() == entry["sha256"]:
            continue
        if recipe["sea_kind"] == "flat":
            z = np.zeros((len(s["y"]), len(s["x"])), dtype="<f4")
        else:
            c = s["amplitude"] * np.exp(1j * (s["phase"] - entry["time_s"] * s["omega"]))
            # Some Accelerate/NumPy versions report stale floating flags from BLAS.
            # Independently check finiteness and every output byte below.
            with np.errstate(all="ignore"):
                z = np.asarray(((ey * c) @ ex.T).real, dtype="<f4")
        if not np.isfinite(z).all() or hashlib.sha256(z.tobytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Geometry hash mismatch: {destination}; copy the original traced asset")
        if existing != z.tobytes():
            write_heights(destination, z)
        if i % 100 == 0:
            print(f"Verified {i+1}/{len(recipe['frames'])} exact meshes", flush=True)
    write_json(run / "local_geometry_check.json", {"passed": True, "meshes": len(recipe["frames"]),
                                                  "criterion": "SHA-256 of exact traced float32 heights"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "rebuild"])
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    (export if args.action == "export" else rebuild)(args.run)
