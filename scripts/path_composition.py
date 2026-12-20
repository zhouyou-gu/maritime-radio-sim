"""Path composition of the network links: the direct path and the sea reflection against all other paths.

Usage:  python scripts/path_composition.py results/network/<run> [more runs ...]
Reads   <run>/frames/*.json (the exported Sionna paths of every snapshot, middle frequency channel).
Writes  <run>/path_composition.json.

For each cell-to-UE link and snapshot the script forms two coherent sums of the exported path coefficients:
all paths, and the two-ray subset (the direct path and the single sea reflection). Their ratio in dB is the
change that the other paths make to the link. Every other path is labelled by the object its interaction
points touch: a ship hull, a buoy float, the shore, or the border of the sea mesh.
"""
import glob
import json
import sys

import numpy as np

CHANNEL = 1                      # middle frequency channel
HULL_HALF_M = (25.0, 8.0)        # half extent of the hull footprint around the ship base, with margin
FLOAT_M = 2.5
SEA_X_MAX, SEA_Y_MAX = 5400.0, 1000.0


def label(vertex, poses):
    x, y, z = vertex
    for p in poses:
        bx, by = p["base"][:2]
        if p["kind"] == "ship" and abs(x - bx) < HULL_HALF_M[0] and abs(y - by) < HULL_HALF_M[1]:
            return "hull"
        if p["kind"] == "buoy" and abs(x - bx) < FLOAT_M and abs(y - by) < FLOAT_M:
            return "float"
    if x <= 0.5:
        return "shore"
    if abs(abs(y) - SEA_Y_MAX) < 0.5 or abs(x - SEA_X_MAX) < 0.5:
        return "sea border"
    return "sea"


def analyse(run):
    frames = sorted(glob.glob(f"{run}/frames/*.json"))
    change, kinds, cell_kind, counts = [], [], None, []
    for f in frames:
        d = json.load(open(f))
        poses = d["poses"]
        cells = [p for p in poses if p["role"] == "cell"]
        cell_kind = [c["kind"] for c in cells]
        links = d["paths"][CHANNEL]
        row, row_kind, row_count = [], [], []
        for per_cell in links:
            for paths in per_cell:
                total = two_ray = 0j
                extra = {}
                for p in paths:
                    c = complex(p["coefficient_real"], p["coefficient_imag"])
                    total += c
                    labels = [label(v, poses) for v in p["vertices"]]
                    if labels in ([], ["sea"]):
                        two_ray += c
                    else:
                        key = next(k for k in ("hull", "float", "shore", "sea border", "sea") if k in labels)
                        extra[key] = extra.get(key, 0.0) + abs(c) ** 2
                if abs(two_ray) == 0 or abs(total) == 0:
                    row.append(None)
                else:
                    row.append(20 * np.log10(abs(total) / abs(two_ray)))
                row_kind.append(max(extra, key=extra.get) if extra else "none")
                row_count.append(len(paths))
        change.append(row)
        kinds.append(row_kind)
        counts.append(row_count)
    n_cells = len(cell_kind)
    n_ues = len(change[0]) // n_cells
    change = np.array([[np.nan if v is None else v for v in r] for r in change]).reshape(len(frames), n_cells, n_ues)
    kinds = np.array(kinds).reshape(len(frames), n_cells, n_ues)
    counts = np.array(counts).reshape(len(frames), n_cells, n_ues)
    groups = {}
    for name in sorted(set(cell_kind)):
        sel = np.array([k == name for k in cell_kind])
        x, k = change[:, sel, :], kinds[:, sel, :]
        valid = np.isfinite(x)
        big = valid & (np.abs(x) > 3.0)
        groups[name] = {
            "link_snapshots": int(valid.sum()),
            "link_snapshots_without_two_ray_paths": int((~valid).sum()),
            "paths_per_link_min": int(counts[:, sel, :].min()),
            "paths_per_link_max": int(counts[:, sel, :].max()),
            "share_changed_by_more_than_1_db": float((np.abs(x[valid]) > 1.0).mean()),
            "share_changed_by_more_than_3_db": float(big.sum() / valid.sum()),
            "largest_increase_db": float(np.nanmax(x)),
            "largest_decrease_db": float(-np.nanmin(x)),
            "strongest_other_path_in_changes_above_3_db": {t: int((k[big] == t).sum()) for t in sorted(set(k[big].tolist()))},
        }
    record = {
        "parameters": {"run": run, "frequency_channel_index": CHANNEL, "snapshots": len(frames),
                       "two_ray_subset": "paths without interaction, and paths with one interaction on the sea surface",
                       "change": "20 log10 |sum of all path coefficients| / |sum of the two-ray subset|"},
        "by_cell_kind": groups,
    }
    json.dump(record, open(f"{run}/path_composition.json", "w"), indent=1)
    print(run, json.dumps(groups))


if __name__ == "__main__":
    for run_dir in sys.argv[1:]:
        analyse(run_dir.rstrip("/"))
