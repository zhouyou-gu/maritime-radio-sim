"""Generate plots and numeric tables from the link studies and full network suite.

Run python scripts/make_assets.py after summarize_network.py and path_composition.py.
Files are written to results/analysis/figures and results/analysis/tables.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
FIG = RES / "analysis" / "figures"
TAB = RES / "analysis" / "tables"
for folder in (FIG, TAB):
    folder.mkdir(parents=True, exist_ok=True)
CONTROL = RES / "network" / "450MHz_V_moving_flat_H1_seed0"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "grid.linewidth": 0.4, "grid.color": "0.85",
    "axes.grid": True, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
ONE, TWO = 3.45, 7.1                     # IEEE column and page widths, inches
BLUE, ORANGE, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#555555"
BANDS = ["50--500 m", "0.5--2 km", "2--5 km"]
METHODS = [("shared_fixed", "Channel sharing"), ("adaptive", "Adaptive hopping"), ("optimized_fixed", "Optimized fixed allocation")]
UE_NAMES = ["Buoy 1", "Buoy 2", "Buoy 3", "Buoy 4", "Buoy 5", "Buoy 6", "Ship UE 1", "Ship UE 2"]
CELL_NAMES = ["Shore macro cell", "Ship small cell 1", "Ship small cell 2", "Ship small cell 3"]


def load(path):
    return json.loads(Path(path).read_text())


def db(x, digits=2):
    """A dB value for a table cell, with a typeset minus sign."""
    text = f"{abs(x):.{digits}f}"
    return f"$-${text}" if x < 0 and float(text) != 0 else text


def span(values, digits=1):
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return low if low == high else f"{low}--{high}"


def write_rows(name, rows):
    (TAB / name).write_text("\n".join(" & ".join(r) + r" \\" for r in rows) + "\n")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------------------------------------------------------- flat sea against the two-ray reference
bench = load(RES / "lower_frequencies" / "record.json")
dist = np.array(bench["parameters"]["distance_m"])
rows = []
fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.5), sharey=True)
for check in bench["checks"]:
    f_mhz, pol = check["frequency_hz"] / 1e6, check["polarization"]
    diff = np.abs(check["difference_db"])
    assert set(check["paths_found"]) == {2} and check["passed"]
    rows.append([f"{f_mhz:.0f} MHz", pol, f"{diff[dist <= 2000].max():.2f}", f"{diff.max():.2f}",
                 f"{dist[diff.argmax()] / 1000:.1f} km"])
    ax = axes["VH".index(pol)]
    color = {160: BLUE, 450: ORANGE, 900: GREEN}[int(f_mhz)]
    ax.plot(dist, check["reference_path_gain_db"], color=color, label=f"{f_mhz:.0f} MHz, two-ray reference")
    ax.plot(dist[::4], np.array(check["sionna_path_gain_db"])[::4], ls="", marker="o", ms=2.2, mfc="none", mew=0.6,
            color=color, label=f"{f_mhz:.0f} MHz, Sionna RT")
for ax, pol in zip(axes, ["Vertical polarization", "Horizontal polarization"]):
    ax.set_xscale("log")
    ax.set_xlabel("Distance (m)")
    ax.set_title(pol, fontsize=8)
axes[0].set_ylabel("Path gain (dB)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.26))
save(fig, "flat_sea.pdf")
write_rows("flat_sea.tex", rows)

# ---------------------------------------------------------------- crest diffraction
crest = load(RES / "step3_crest" / "record.json")
probe = load(RES / "network_probe" / "record.json")
knife = crest["knife_edge"]
nu, free = np.array(knife["nu"]), np.array(knife["free_space_path_gain_db"])
fig, ax = plt.subplots(figsize=(ONE, 2.3))
ax.plot(nu, np.array(knife["V"]["reference_path_gain_db"]) - free, color=GREY, label="Knife-edge reference")
for pol, color, marker in [("V", BLUE, "o"), ("H", ORANGE, "x")]:
    ax.plot(nu, np.array(knife[pol]["sionna_path_gain_db"]) - free, ls="", marker=marker, ms=2.5, mfc="none", mew=0.6,
            color=color, label=f"Sionna RT, {'vertical' if pol == 'V' else 'horizontal'}")
ax.set_xlabel(r"Knife-edge parameter $\nu$")
ax.set_ylabel("Path gain relative to\nfree-space path gain (dB)")
ax.legend(loc="upper right")
save(fig, "knife_edge.pdf")

cases = {(c["frequency_hz"], c["polarization"]): c["largest_error_db"] for c in probe["checks"]["knife_edge_frequencies"]["cases"]}
boundary = knife["shadow_boundary_V"]
offsets, errors = np.array(boundary["ship_offset_above_grazing_line_m"]), np.abs(boundary["difference_db"])
sweep = crest["wedge_sweep"]
found = [int(a) for a, v in sweep.items() if v["of_those_with_a_path_found"] == v["ships_that_can_see_the_edge"]]
missing = [int(a) for a, v in sweep.items() if v["of_those_with_a_path_found"] == 0]
assert len(found) + len(missing) == len(sweep)
ridge = crest["ridge"]
facets = sorted(int(k) for k in ridge if k.isdigit())
assert all(ridge[str(n)][p]["points_with_no_path"] == len(ridge["nu"]) for n in facets for p in "VH")

# ---------------------------------------------------------------- radio materials
mat = load(RES / "step4_material" / "record.json")
mdist = np.array(mat["distance_m"])
materials = mat["materials"]
sweep_names = [n for n in materials if n.startswith("sea water") and "baseline" not in n]
ocean_names = [n for n in sweep_names if any(f" {s} g/kg" in n for s in (30, 35, 40))]


def band_max(names, pol):
    return np.max([materials[n][pol]["largest_change_from_baseline_db_by_band"] for n in names], axis=0)


rows = []
for label, names in [("Perfect conductor", ["perfect conductor"]), ("Fresh water", ["fresh water 20 degC"]),
                     ("Sea water, 10--40 g/kg", sweep_names),
                     ("Sea water, 30--40 g/kg", ocean_names)]:
    for pol in "VH":
        rows.append([label if pol == "V" else "", pol] + [f"{v:.2f}" for v in band_max(names, pol)])
for pol in "VH":
    rows.append(["Precision floor" if pol == "V" else "", pol] + [f"{v:.2f}" for v in mat["precision_floor_db_by_band"][pol]])
write_rows("material.tex", rows)

fig, ax = plt.subplots(figsize=(ONE, 2.3))
for name, label, color in [("perfect conductor", "Perfect conductor", BLUE), ("fresh water 20 degC", "Fresh water", ORANGE)]:
    for pol, ls in [("V", "-"), ("H", "--")]:
        ax.plot(mdist, materials[name][pol]["change_from_baseline_db"], color=color, ls=ls,
                label=f"{label}, {'vertical' if pol == 'V' else 'horizontal'}")
ax.set_xscale("log")
ax.set_xlabel("Distance (m)")
ax.set_ylabel("Path gain change from\nbaseline sea water (dB)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, "material.pdf")

# ---------------------------------------------------------------- buoy motion over a flat sea
s6 = load(RES / "step6_buoy_motion" / "record.json")
d6 = np.array(s6["distance_m"])
heights, lengths = s6["parameters"]["swell_heights_m"], s6["parameters"]["swell_lengths_m"]
rows = []
for h in heights:
    row = [f"{h:g} m"]
    for pol in "VH":
        medians = np.array([[b["median"] for b in s6["scenarios"][f"H {h:g} m, L {l:g} m, {pol}"]["fading_db_by_band"]] for l in lengths])
        row += [span(medians[:, i]) for i in range(3)]
    rows.append(row)
write_rows("buoy_motion.tex", rows)

fig, axes = plt.subplots(2, 1, figsize=(ONE, 3.3), sharex=True)
for ax, pol in zip(axes, "VH"):
    for h, color in zip(heights, [BLUE, ORANGE, GREEN]):
        ax.plot(d6, s6["scenarios"][f"H {h:g} m, L 50 m, {pol}"]["fading_db"], color=color, label=f"Swell height {h:g} m")
    ax.set_xscale("log")
    ax.set_ylabel("Fading range (dB)")
    ax.text(0.98, 0.93, "Vertical polarization" if pol == "V" else "Horizontal polarization", transform=ax.transAxes, ha="right", va="top")
axes[1].set_xlabel("Distance (m)")
axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0)
save(fig, "buoy_motion.pdf")

moving = {k: v for k, v in s6["scenarios"].items() if not k.startswith("H 0.001")}
s7 = load(RES / "step7_sea_buoy_ship" / "record.json")
controls = {k: v for k, v in s7["scenarios"].items() if k.endswith("flat sea (control)")}
assert s6["passed"] and s7["passed"] and all(v["matches_two_ray"] for v in controls.values())


def largest(group, key):
    return max(abs(v[key]["difference_db"]) for v in group.values())


def ship_alone(pol):
    return max(abs(b["median"]) for k, v in controls.items() if f", {pol}, " in k for b in v["ship_motion_alone"]["fading_change_db_by_band"])


near, far = "largest_sionna_minus_two_ray_up_to_checked_distance", "largest_sionna_minus_two_ray_beyond_checked_distance_floor_limited"
rows = []
for d in s7["parameters"]["buoy_float_diameters_m"]:
    row = [f"{d:g} m"]
    for length in (25, 150):
        c = controls[f"D {d:g} m, H 2 m, L {length} m, V, flat sea (control)"]
        row += [f"{c['buoy_heave_amplitude_m']:.2f} m", f"{c['fading_db_by_band'][1]['median']:.1f} dB"]
    rows.append(row)
write_rows("float_diameter.tex", rows)

# ---------------------------------------------------------------- wave-surface checks
s5 = load(RES / "step5_swell" / "record.json")
d5 = np.array(s5["distance_m"])
fig, ax = plt.subplots(figsize=(ONE, 2.3))
for (name, case), color in zip(s5["vanishing_swell"].items(), [BLUE, ORANGE, GREEN, PURPLE]):
    height = float(name.split()[1])
    ax.plot(d5, case["change_from_flat_db"], color=color, label=f"Swell height {height * 1000:g} mm")
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xscale("log")
ax.set_xlabel("Distance (m)")
ax.set_ylabel("Path gain change from\nflat sea (dB)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, "vanishing_swell.pdf")

checks = probe["checks"]
assert not probe["physical_wave_results_validated"]
mark = lambda passed: "Pass" if passed else "Fail"
assert checks["multi_cell_vs_single_cell"]["passed"] and checks["multi_cell_vs_single_cell"]["largest_difference_db"] == 0

# ---------------------------------------------------------------- coastal network: layout, maps, SINR, capacity
record = load(CONTROL / "record.json")
hopping = load(CONTROL / "hopping.json")
nodes = record["parameters"]["nodes"]
serving = hopping["serving_cell_index"]
duration = record["parameters"]["duration_s"]
cells = [n for n in nodes if n["role"] == "cell"]
ues = [n for n in nodes if n["role"] == "ue"]

fig, ax = plt.subplots(figsize=(TWO, 2.9))
ax.axvspan(-400, 0, color="#D9C9A3", lw=0)
ax.text(-200, 880, "Land", ha="center", va="top")
for ue, s in zip(ues, serving):
    ax.plot([ue["position_m"][0], cells[s]["position_m"][0]], [ue["position_m"][1], cells[s]["position_m"][1]], color="0.7", lw=0.6, ls=":")
for group, names, marker, color in [(cells, CELL_NAMES, "^", ORANGE), (ues, UE_NAMES, "o", BLUE)]:
    for node, name in zip(group, names):
        x, y = node["position_m"][:2]
        vx, vy = node["travel_velocity_m_s"][:2]
        if vx or vy:
            ax.annotate("", (x + vx * duration, y + vy * duration), (x, y), arrowprops=dict(arrowstyle="->", color=color, lw=0.8))
        ax.plot(x, y, marker=marker, color=color, ms=5, ls="", mfc=color if node["kind"] != "buoy" else "none")
        shore = node["kind"] == "shore"
        if node in cells and cells.index(node) not in serving:
            name += " (idle)"
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 6) if shore else (0, 6 if y >= 0 else -11),
                    ha="left" if shore else "center", fontsize=7)
ax.set_xlim(-400, 5400)
ax.set_ylim(-1000, 1000)
ax.set_aspect("equal")
ax.set_xlabel("Distance offshore, $x$ (m)")
ax.set_ylabel("Distance along the coast, $y$ (m)")
ax.grid(False)
save(fig, "network_layout.pdf")

m = load(CONTROL / "maps" / "0.0_2.json")
gain = np.array(m["gain"])
gain_db = 10 * np.log10(np.where(gain > 0, gain, np.nan))
cx, cy = m["center_m"][:2]
sx, sy = m["size_m"]
extent = [cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2]
fig, axes = plt.subplots(2, 2, figsize=(TWO, 3.1), sharex=True, sharey=True)
vmin, vmax = np.floor(np.nanpercentile(gain_db, 1) / 10) * 10, np.ceil(np.nanmax(gain_db) / 10) * 10
for ax, cell, name, g in zip(axes.flat, cells, CELL_NAMES, gain_db):
    image = ax.imshow(g, origin="lower", extent=extent, aspect="equal", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_facecolor("white")
    ax.plot(*np.clip(cell["position_m"][:2], [extent[0], extent[2]], [extent[1], extent[3]]), marker="^", color=ORANGE, ms=5, mec="white", mew=0.5, clip_on=False)
    ax.set_title(name, fontsize=8)
    ax.grid(False)
for ax in axes[1]:
    ax.set_xlabel("Distance offshore (m)")
for ax in axes[:, 0]:
    ax.set_ylabel("Distance along coast (m)")
fig.colorbar(image, ax=axes, label="Power-sum path gain (dB)", shrink=0.9, pad=0.02)
fig.legend(handles=[Patch(facecolor="white", edgecolor=GREY, label="No sampled path")],
           loc="upper center", bbox_to_anchor=(0.5, 0.02))
save(fig, "coverage_map.pdf")
(TAB / "map_settings.tex").write_text(
    f"\\newcommand{{\\mapsettings}}{{{m['cell_size_m']:g} m grid squares, receiver height {m['height_m']:g} m, "
    f"{m['samples_per_tx']:.0e} samples per transmitting cell, {int((gain == 0).sum())} of {gain.size} squares across the four maps without a sampled path}}%\n".replace("e+06", " million"))

metrics = record["metrics"]
rows = [[name, CELL_NAMES[s]] for name, s in zip(UE_NAMES, serving)]
for key, _ in METHODS:
    values = metrics[key]["fifth_percentile_sinr_db"]
    for row, value in zip(rows, values):
        label = db(value)
        row.append(r"\textbf{" + label + "}" if value == min(values) else label)
write_rows("sinr_per_ue.tex", rows)

fig, ax = plt.subplots(figsize=(ONE, 2.3))
for (key, label), color, ls in zip(METHODS, [GREY, BLUE, ORANGE], ["-", "--", "-."]):
    lowest = int(np.argmin(metrics[key]["fifth_percentile_sinr_db"]))
    values = np.sort(np.array(hopping["algorithms"][key]["sinr_db"])[:, lowest])
    ax.plot(values, np.arange(1, values.size + 1) / values.size, color=color, ls=ls, label=f"{label} ({UE_NAMES[lowest]})")
    if key == "adaptive":
        above = int((values > 30).sum())
        ax.annotate(f"{above} of {values.size} snapshots\nabove 30 dB",
                    xy=(27, 1 - above / values.size), xytext=(18, 0.51),
                    fontsize=7, color=BLUE, ha="center",
                    arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.7})
ax.axhline(0.05, color="black", lw=0.6, ls=":")
ax.set_xlim(-5, 30)
ax.set_xlabel("SINR (dB)")
ax.set_ylabel("Share of snapshots at or\nbelow the SINR")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
save(fig, "sinr_distribution.pdf")

summary = load(RES / "network" / "summary.json")
assert summary["completed_runs"] == 20
CASES = [("stationary", "Stationary", "Flat"), ("travelling", "Travel only", "Flat"),
         ("moving_flat", "Wave-driven", "Flat"), ("moving_waves", "Wave-driven", "Directional waves")]
rows = []
for case, motion, surface in CASES:
    runs = sorted((r for r in summary["runs"] if r["case"] == case), key=lambda r: r["run"].replace("H0.5", "H0").replace("H2", "H9"))
    runs.sort(key=lambda r: r["frequency_mhz"])
    for i, r in enumerate(runs):
        height, seed = r["run"].split("_H")[1].split("_seed")
        waves = [f"{float(height):g} m", seed] if case.startswith("moving") else ["--", "--"]
        rows.append([motion if i == 0 else "", surface if i == 0 else "", f"{r['frequency_mhz']:.0f} MHz"] + waves +
                    [db(r["algorithms"][key]["worst_ue_fifth_percentile_db"]) for key, _ in METHODS])
    if case != CASES[-1][0]:
        rows[-1][-1] += r" \\ \addlinespace %"
assert len(rows) == 20
wave_start = next(i for i, row in enumerate(rows) if row[1] == "Directional waves")
rows.insert(wave_start, [r"\midrule \multicolumn{8}{@{}l}{\textbf{Directional waves: solver behaviour only}}"])
rows.insert(0, [r"\multicolumn{8}{@{}l}{\textbf{Flat reflecting surface: allocation comparison}}"])
write_rows("sinr_cases.tex", rows)
for r in summary["runs"]:
    assert r["physical_wave_results_validated"] is False or r["case"] != "moving_waves"

# Equal time per UE in its serving cell, with interference from all cells.
capacity = {}
users_per_cell = np.array([serving.count(cell) for cell in serving])
for key, _ in METHODS:
    sinr_db = np.asarray(hopping["algorithms"][key]["sinr_db"])
    rate = np.log2(1 + 10 ** (sinr_db / 10)) / users_per_cell
    capacity[key] = {
        "mean_per_ue_bit_s_hz": rate.mean(axis=0),
        "per_ue_fifth_percentile_bit_s_hz": np.percentile(rate, 5, axis=0),
    }

import gzip

# ---------------------------------------------------------------- link geometry sketch (not to scale)
fig, ax = plt.subplots(figsize=(4.6, 1.9))
ax.axhspan(-0.6, 0, color="#CFE3F1", lw=0)
ax.plot([0, 0], [0, 1.0], color="black", lw=1.2)
ax.plot([10, 10], [0, 3.2], color="black", lw=1.2)
ax.plot([0, 10], [1.0, 3.2], color=BLUE, label="Direct path")
xr = 10 * 1.0 / (1.0 + 3.2)
ax.plot([0, xr, 10], [1.0, 0, 3.2], color=ORANGE, ls="--", label="Sea reflection")
ax.annotate("grazing angle", (xr + 0.9, 0.12), (xr + 2.6, 0.35), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
ax.text(-0.2, 1.05, "Base station\non the buoy", ha="right", va="bottom", fontsize=7)
ax.text(10.2, 3.2, "UE on\nthe ship", ha="left", va="top", fontsize=7)
ax.text(5, -0.32, "Sea surface", ha="center", va="center", fontsize=7)
ax.set_xlim(-2.6, 12.2)
ax.set_ylim(-0.6, 3.8)
ax.axis("off")
ax.legend(loc="upper left", bbox_to_anchor=(0.18, 1.02))
save(fig, "link_geometry.pdf")

# ---------------------------------------------------------------- regular-swell scene, redrawn from one saved viewer scenario
def swell_scenario(sea):
    """Saved viewer scenario with a 1 m swell, 50 m long, a 2 m float, vertical polarization, and the given reflecting surface."""
    for path in sorted((RES / "step7_sea_buoy_ship" / "viz_scenarios").glob(f"*_{sea}.json")):
        s = load(path)
        if (s["polarization"], s["swell_height_m"], s["swell_length_m"], s["buoy_diameter_m"]) == ("V", 1.0, 50.0, 2.0):
            return s
    raise FileNotFoundError(sea)


SNAPSHOT, BUOY_X, BUOY_MAST, SHIP_MAST, HULL, NEAR_SHIPS = 12, -2500.0, 2.0, 15.0, 40.0, 3
scenes = {sea: swell_scenario(sea) for sea in ("waves", "flat")}
swell_k = 2 * np.pi / scenes["waves"]["swell_length_m"]
swell_w = 2 * np.pi / scenes["waves"]["period_s"]
swell_t = scenes["waves"]["snapshots"][SNAPSHOT]["t"]
swell_z = lambda d: scenes["waves"]["swell_height_m"] / 2 * np.cos(swell_k * (np.asarray(d) + BUOY_X) - swell_w * swell_t)


def draw_scene(ax, sea, d_lo, d_hi, hulls=True):
    """Side view of one snapshot: water, bodies, and the paths the solver returned to the nearest ships."""
    s = scenes[sea]
    d = np.linspace(d_lo, d_hi, 1200)
    top = swell_z(d) if sea == "waves" else np.zeros_like(d)
    ax.fill_between(d, -3.0, top, color="#CFE3F1", lw=0)
    ax.plot(d, top, color="#4A86B5", lw=0.8)
    if sea == "flat":
        ax.plot(d, swell_z(d), color="#4A86B5", lw=0.6, ls=":")
    b = s["snapshots"][SNAPSHOT]
    antenna = np.array([b["x"] - BUOY_X, b["z"]])
    foot = antenna - BUOY_MAST * np.array([np.sin(b["tilt"]), np.cos(b["tilt"])])
    ax.plot(*zip(foot, antenna), color="black", lw=1.2, zorder=4)
    ax.plot(*antenna, marker="o", ms=2.5, color="black", zorder=5)
    if not hulls:                                             # true-scale view: draw the float under the mast
        deck = np.array([np.cos(b["tilt"]), -np.sin(b["tilt"])])
        half = s["buoy_diameter_m"] / 2
        ax.plot(*zip(foot - half * deck, foot + half * deck), color="0.3", lw=3.0, solid_capstyle="butt", zorder=3)
    for (x, z, tilt), paths in list(zip(s["ship_poses"][SNAPSHOT], s["paths_3d"][SNAPSHOT]))[:NEAR_SHIPS]:
        ship = np.array([x - BUOY_X, z])
        up = np.array([np.sin(tilt), np.cos(tilt)])
        base = ship - SHIP_MAST * up
        if d_lo <= base[0] <= d_hi:
            ax.plot(*zip(base, ship), color="black", lw=1.2, zorder=4)
            ax.plot(*ship, marker="o", ms=2.5, color="black", zorder=5)
            if hulls:
                along = np.array([up[1], -up[0]])
                ax.plot(*zip(base - HULL / 2 * along, base + HULL / 2 * along), color="0.3", lw=2.6, solid_capstyle="butt", zorder=3)
        for path in paths:
            bounces = [np.array([q[0] - BUOY_X, q[2]]) for q in path[1]]
            style = dict(color=ORANGE, ls="--", lw=0.8) if bounces else dict(color=BLUE, lw=1.0)
            ax.plot(*zip(antenna, *bounces, ship), zorder=2, **style)
            for q in bounces:
                ax.plot(*q, marker="o", ms=2.2, color=ORANGE, zorder=3)
    ax.set_xlim(d_lo, d_hi)
    ax.grid(False)


fig = plt.figure(figsize=(TWO, 4.3))
grid = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.62], hspace=0.55)
for row, (sea, title) in enumerate([("waves", "(a) Swell as the reflecting surface"), ("flat", "(b) Flat reflecting surface, same antenna motion")]):
    ax = fig.add_subplot(grid[row])
    draw_scene(ax, sea, -15, 520)
    ax.set_ylim(-3, 18)
    ax.set_ylabel("Height (m)")
    ax.set_title(title, fontsize=8, loc="left")
    if row == 0:
        ax.plot([], [], color=BLUE, label="Direct path")
        ax.plot([], [], color=ORANGE, ls="--", marker="o", ms=2.2, label="Sea reflection")
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
ax.set_xlabel("Distance from the buoy (m)")
ax = fig.add_subplot(grid[2])
draw_scene(ax, "waves", -8, 62, hulls=False)
ax.set_ylim(-1.5, 3.5)
ax.set_aspect("equal")
ax.set_ylabel("Height (m)")
ax.set_xlabel("Distance from the buoy (m)")
ax.set_title("(c) Buoy on the swell at true scale", fontsize=8, loc="left")
crest = (swell_w * swell_t / swell_k - BUOY_X) % scenes["waves"]["swell_length_m"]
trough = crest + scenes["waves"]["swell_length_m"] / 2
arrow = dict(arrowstyle="<->", lw=0.5, shrinkA=0, shrinkB=0)
ax.annotate("", (trough, -0.5), (trough, 0.5), arrowprops=arrow)
ax.plot([crest, trough + 1.0], [0.5, 0.5], color="black", lw=0.4)
ax.text(trough + 1.2, 0.05, "Swell height $H$ = 1 m", ha="left", va="center", fontsize=7)
ax.annotate("", (crest, -1.05), (crest + scenes["waves"]["swell_length_m"], -1.05), arrowprops=arrow)
ax.text(trough, -1.05, " Swell length 50 m ", ha="center", va="center", fontsize=7, bbox=dict(facecolor="#CFE3F1", edgecolor="none", pad=0.5))
save(fig, "swell_geometry.pdf")

# ---------------------------------------------------------------- precision floor over distance
fig, ax = plt.subplots(figsize=(ONE, 2.4))
for check in bench["checks"]:
    f_mhz, pol = check["frequency_hz"] / 1e6, check["polarization"]
    ax.plot(dist, np.maximum(np.abs(check["difference_db"]), 1e-4), color={160: BLUE, 450: ORANGE, 900: GREEN}[int(f_mhz)],
            ls="-" if pol == "V" else "--", lw=0.8, label=f"{f_mhz:.0f} MHz, {pol}")
ax.axhline(1.0, color="black", lw=0.6, ls=":")
ax.text(55, 1.15, "1 dB pass criterion", fontsize=7)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e-4, 3)
ax.set_xlabel("Distance (m)")
ax.set_ylabel("Difference from the\ntwo-ray reference (dB)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
save(fig, "precision_floor.pdf")
length_error = max(np.abs(c["path_length_difference_error_mm"]).max() for c in bench["checks"])

# ---------------------------------------------------------------- radio material values
by_f = {c["frequency_hz"]: c["sea_material"] for c in bench["checks"]}
rows = [[f"Baseline sea water, {f / 1e6:.0f} MHz", f"{m_['relative_permittivity']:.1f}", f"{m_['conductivity']:.2f}"] for f, m_ in sorted(by_f.items())]
fw = materials["fresh water 20 degC"]
rows.append(["Fresh water, 900 MHz", f"{fw['relative_permittivity']:.1f}", f"{fw['conductivity_s_per_m']:.2f}"])
rows.append(["Perfect conductor (as modelled)", "1.0", "$10^{7}$"])
rows.append(["Land (assumed)", f"{record['parameters']['land_material']['relative_permittivity']:.1f}", f"{record['parameters']['land_material']['conductivity']:.3f}"])
write_rows("material_values.tex", rows)

# ---------------------------------------------------------------- shadow boundary
rows = []
for off in sorted({abs(o) for o in offsets}, reverse=True):
    below = errors[np.isclose(offsets, -off)][0]
    above = errors[np.isclose(offsets, off)][0]
    label = f"{off * 1000:g} mm" if off else "0 (on the boundary)"
    rows.append([label, f"{below:.2f}", f"{above:.2f}" if off else "--"])
write_rows("shadow_boundary.tex", rows)

# ---------------------------------------------------------------- regular swell in the scene: quantities independent of wave reflection
rows = []
for name, case in s5["swell"].items():
    h, l = name.replace("H ", "").replace(" m", "").split(", L ")
    blocked = np.array(case["V"]["snapshots_with_direct_path_blocked"])
    rows.append([f"{float(h):g} m", f"{float(l):g} m", f"{int((blocked > 0).sum())} of {blocked.size}", f"{case['V']['largest_doppler_hz']:.1f}"])
rows.sort(key=lambda r: (float(r[1].split()[0]), float(r[0].split()[0])))
write_rows("swell_blocking.tex", rows)
hull_changes = [abs(v[p]["change_db"]) for v in s5["hulls"].values() for p in "VH"] + [abs(h["gain_change_db"]) for h in bench["hulls"]]

# ---------------------------------------------------------------- regular swell with buoy and ship motion: solver behaviour on waves
waves7 = {k: v for k, v in s7["scenarios"].items() if k.endswith("V, waves")}
value = lambda x: x["median"] if isinstance(x, dict) else x
rows = []
for i, band in enumerate(BANDS):
    share = [100 * value(v["sea_reflection_share_by_band"][i]) for v in waves7.values()]
    power = [value(v["mean_power_minus_flat_control_db_by_band"][i]) for v in waves7.values()]
    rows.append([band, f"{min(share):.0f}--{max(share):.0f}", span(power)])
write_rows("wave_behaviour.tex", rows)

# ---------------------------------------------------------------- directional wave probe
rows = []
for h in sorted({w["height_m"] for w in probe["wave_checks"]}):
    w = next(w for w in probe["wave_checks"] if w["height_m"] == h and w["spacing_m"] == 2.0 and w["samples"] == 1000000 and w["seed"] == 42)
    label = "0 (flat)" if h == 0 else (f"{h * 1000:g} mm" if h < 0.01 else f"{h:g} m")
    rows.append([label] + [db(g, 1) for g in w["path_gain_db"]] + [str(n) for n in w["paths_found"]])
write_rows("wave_probe.tex", rows)

# ---------------------------------------------------------------- one directional wave surface
heights_file = RES / "network" / "assets" / "waves_H1_seed0_dx4_0000.f32.gz"
surface = np.frombuffer(gzip.decompress(heights_file.read_bytes()), dtype="<f4")
nx, ny = int(5400 / 4) + 1, int(2000 / 4) + 1
assert surface.size == nx * ny
surface = surface.reshape(ny, nx)
fig, ax = plt.subplots(figsize=(TWO, 2.6))
image = ax.imshow(surface, origin="lower", extent=[0, 5400, -1000, 1000], cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
ax.set_xlabel("Distance offshore, $x$ (m)")
ax.set_ylabel("Distance along the coast, $y$ (m)")
ax.grid(False)
fig.colorbar(image, ax=ax, label="Surface height (m)", shrink=0.8, pad=0.02)
save(fig, "wave_surface.pdf")
(TAB / "wave_surface_stats.tex").write_text(
    f"\\newcommand{{\\wavesurfacestats}}{{four times the standard deviation of the plotted heights is {4 * surface.std():.2f} m}}%\n")

# ---------------------------------------------------------------- links over time with identical antenna motion and different reflecting surfaces
control_ch = np.load(CONTROL / "channels.npz")
waves_ch = np.load(RES / "network" / "450MHz_V_moving_waves_H1_seed0" / "channels.npz")
time = control_ch["time_s"]
ue, own, other = 4, serving[4], 1                 # Buoy 5, its serving cell, and the ship small cell without UEs
fig, axes = plt.subplots(2, 1, figsize=(ONE + 0.9, 3.4), sharex=True)
for ax, cell in zip(axes, (own, other)):
    ax.plot(time, 10 * np.log10(control_ch["path_gain"][:, 1, cell, ue]), color=BLUE, lw=0.8, label="Flat reflecting surface")
    ax.plot(time, 10 * np.log10(waves_ch["path_gain"][:, 1, cell, ue]), color=ORANGE, lw=0.6, label="Directional wave surface")
    role = "Serving" if cell == own else "Interfering"
    ax.set_title(f"{role} link to {UE_NAMES[ue]} ({CELL_NAMES[cell].lower()})", fontsize=8)
    ax.set_ylabel("Band-averaged\npath gain (dB)")
axes[1].set_xlabel("Time (s)")
fig.subplots_adjust(hspace=0.45)
axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.20), ncol=1)
save(fig, "link_over_time.pdf")

# ---------------------------------------------------------------- hopping variants and share of snapshots below 0 dB
VARIANT_CASES = CASES[:3]
rows, rows_below = [], []
for case, motion, surface_name in VARIANT_CASES:
    runs = sorted((r for r in summary["runs"] if r["case"] == case), key=lambda r: r["run"].replace("H0.5", "H0").replace("H2", "H9"))
    runs.sort(key=lambda r: r["frequency_mhz"])
    for i, r in enumerate(runs):
        height, seed = r["run"].split("_H")[1].split("_seed")
        waves_ = [f"{float(height):g} m", seed] if case.startswith("moving") else ["--", "--"]
        a = r["algorithms"]
        random_ = [a[k]["worst_ue_fifth_percentile_db"] for k in a if k.startswith("random")]
        assert len(random_) == 20
        head = [motion if i == 0 else "", f"{r['frequency_mhz']:.0f} MHz"] + waves_
        rows.append(head + [db(a["adaptive"]["worst_ue_fifth_percentile_db"]), db(a["adaptive_delayed"]["worst_ue_fifth_percentile_db"]),
                            db(float(np.median(random_))), f"{db(min(random_))} to {db(max(random_))}"])
        rows_below.append(head + [f"{100 * a[key]['mean_fraction_below_0_db']:.2f}" for key, _ in METHODS])
    if case != VARIANT_CASES[-1][0]:
        rows[-1][-1] += r" \\ \addlinespace %"
        rows_below[-1][-1] += r" \\ \addlinespace %"
write_rows("hopping_variants.tex", rows)
write_rows("below_zero.tex", rows_below)

# ---------------------------------------------------------------- capacity of each UE and run cost
write_rows("capacity_per_ue.tex", [[name, str(serving.count(s))] +
                                   [f"{capacity[key]['mean_per_ue_bit_s_hz'][i]:.2f}" for key, _ in METHODS] +
                                   [f"{capacity[key]['per_ue_fifth_percentile_bit_s_hz'][i]:.2f}" for key, _ in METHODS]
                                   for i, (name, s) in enumerate(zip(UE_NAMES, serving))])
rows = []
for case, motion, surface_name in CASES:
    recs = [load(p) for p in sorted((RES / "network").glob(f"*_{case}_*/record.json"))]
    assert len(recs) == (3 if case in ("stationary", "travelling") else 7)
    rows.append([motion, surface_name, str(len(recs)), span([r["elapsed_s"] / 60 for r in recs]),
                 span([r["snapshot_seconds_median"] for r in recs], 2), span([r["peak_host_memory_gb"] for r in recs])])
write_rows("run_cost.tex", rows)
(TAB / "length_error.tex").write_text(f"\\newcommand{{\\lengtherror}}{{{length_error:.2f}}}%\n")

# ================================================================ additions for the discussion of the results
# ---------------------------------------------------------------- roughness limit of the buoy-to-ship link
d_r = np.logspace(np.log10(50), np.log10(5000), 200)
sin_psi = 17.0 / np.hypot(d_r, 17.0)                       # grazing angle of the sea reflection for antennas at 2 m and 15 m
fig, ax = plt.subplots(figsize=(ONE, 2.4))
for f_mhz, color in ((160, BLUE), (450, ORANGE), (900, GREEN)):
    ax.plot(d_r, (299792458.0 / (f_mhz * 1e6)) / (8 * sin_psi), color=color, label=f"{f_mhz} MHz")
recorded = np.array(s5["roughness_limit_m"])
own = (299792458.0 / 900e6) / (8 * 17.0 / np.hypot(d5, 17.0))
assert np.allclose(recorded, own, rtol=1e-3), "roughness limit differs from the recorded one"
for h in (0.5, 1.0, 2.0):
    ax.axhline(h, color=GREY, lw=0.6, ls=":")
    ax.text(6100, h, f"{h:g} m swell", fontsize=7, va="center", ha="left", clip_on=False)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(45, 5600)
ax.set_xlabel("Distance (m)"); ax.set_ylabel("Roughness limit (m)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
save(fig, "roughness_limit.pdf")

# ---------------------------------------------------------------- wave-driven variation of the wanted and interfering links at each UE
gain_mid = control_ch["path_gain"][:, 1]
power_w = np.array([10 ** ((c_["power_dbm"] - 30) / 10) for c_ in cells])
def wave_part(x):                                          # remove the slow trend of ship travel
    return x - np.polyval(np.polyfit(time, x, 2), time)
rows = []
for u, name in enumerate(UE_NAMES):
    received = power_w[:, None] * gain_mid[:, :, u].T
    others = [k for k in range(4) if k != serving[u]]
    strongest = others[int(np.argmax(received[others].mean(1)))]
    wanted = wave_part(10 * np.log10(received[serving[u]]))
    interferer = wave_part(10 * np.log10(received[strongest]))
    rows.append([name, CELL_NAMES[strongest], f"{wanted.std():.2f}", f"{interferer.std():.2f}", f"{(wanted - interferer).std():.2f}",
                 db(float(np.corrcoef(wanted, interferer)[0, 1]))])
write_rows("common_fading.tex", rows)

# ---------------------------------------------------------------- path composition of the network links
MOTION_RUNS = [("Stationary", "450MHz_V_stationary_H1_seed0"), ("Travel only", "450MHz_V_travelling_H1_seed0"), ("Wave-driven", "450MHz_V_moving_flat_H1_seed0")]
rows = []
for motion, run in MOTION_RUNS:
    comp = load(RES / "network" / run / "path_composition.json")["by_cell_kind"]
    for i, (kind, label) in enumerate((("shore", "Shore macro cell"), ("ship", "Ship small cells"))):
        g = comp[kind]
        big = g["strongest_other_path_in_changes_above_3_db"]
        total = sum(big.values())
        names = {"shore": "shore", "hull": "hull", "float": "float", "sea border": "sea border", "sea": "sea"}
        cause = ", ".join(f"{names[k]} {100 * v / total:.0f}\\%" for k, v in sorted(big.items(), key=lambda kv: -kv[1])) if total else "--"
        rows.append([motion if i == 0 else "", label, f"{g['paths_per_link_min']}--{g['paths_per_link_max']}",
                     f"{100 * g['share_changed_by_more_than_1_db']:.1f}", f"{100 * g['share_changed_by_more_than_3_db']:.1f}",
                     f"{g['largest_increase_db']:.1f}", f"{g['largest_decrease_db']:.1f}", cause])
    if motion != MOTION_RUNS[-1][0]: rows[-1][-1] += r" \\ \addlinespace %"

# ---------------------------------------------------------------- the weakest UE under optimized fixed allocation, by motion case
rows = []
for motion, run in MOTION_RUNS:
    hop = load(RES / "network" / run / "hopping.json")
    fixed = hop["algorithms"]["optimized_fixed"]
    weakest = int(np.argmin(fixed["fifth_percentile_sinr_db"]))
    sinr = np.array(fixed["sinr_db"])[:, weakest]
    assign = fixed["channels"][0]
    idle = [k for k in range(4) if k not in hop["serving_cell_index"]]
    assert len(idle) == 1 and assign.count(assign[idle[0]]) == 2, "the idle cell is expected to share its frequency channel"
    rows.append([motion, UE_NAMES[weakest], db(sinr[0]), db(sinr.min()), db(sinr.max()), db(fixed["fifth_percentile_sinr_db"][weakest])])
write_rows("fixed_allocation_over_time.tex", rows)
print("figures:", sorted(p.name for p in FIG.iterdir()))
print("tables:", sorted(p.name for p in TAB.iterdir()))
