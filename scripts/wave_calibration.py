"""Calibration of the wave: estimating the height and length of an unknown regular wave from time-stamped path gains at ships.

Measurement: for each unknown wave, the path gain at every ship at M moments spaced by a fixed
interval (one sample per second), starting at an arbitrary moment of the wave period. It comes from
the full-wave calculation of scripts/wave_strength_reference.py, with no rays and no facets, and
no measurement noise is added to it. The calibration receives the path gains and their time stamps,
counted from the first sample; it does not receive the position of the wave at the first sample.

Score of a tried wave: the ray tracer gives the path gain of the tried wave at K evenly spaced
moments of its wave period; this curve repeats with the period, and its value at any time is read by
straight-line interpolation between the two neighbouring moments. Each measured path gain is
compared with the simulated path gain at its time stamp plus a time shift, the same for all ships.
The score is the mean squared difference over the samples, summed over the ships in use, at the time
shift that makes it smallest; the time shift is tried at evenly spaced values over one wave period
and needs no further run of the ray tracer.

Search range: the waves with a length and a ratio of height to length inside the ranges of the
parameters that keep every part of the sea mesh on or below the straight line from the buoy antenna
to the antenna of each ship in use, at every checked moment of the period. This is decided from
the geometry of the wave and the antennas, before any run of the ray tracer. Under a wave of the
search range every ship has the direct path at every moment, so every path gain is finite.

Search (--anneal): simulated annealing over the height and length of one unknown wave. S searches
start at waves drawn at random in the search range. In each of R rounds every search draws a new
wave in the search range by multiplying its height and length by random factors inside the move
size, scores it, takes it if the score is lower, and takes it with probability
exp(-rise / temperature) if the score is higher. The temperature falls by a constant factor per
round from the standard deviation of the starting scores to the last temperature, a setting per
ship times the number of ships; the move size falls from its first to its last value. The
estimate is the wave with the lowest score seen by any search.

Three calibrating models, each scored and searched in the same way:
- "method": the fork of Sionna RT with the mirror-point test with interpolated normals and the
  divergence factor;
- "original" (--original): the same Sionna RT with no sea mesh registered, i.e., its original sea
  reflection;
- "flat" (--flat): the two-ray formula of a flat sea under the riding buoy antenna (no ray tracer).

Link, sea water, mesh, and rays are those of scripts/realistic_wave_check.py. The script stops with
an error if the installed Sionna is not the fork, if a ship has no path or a channel sum is not
finite, if the checked moments do not include the simulated ones, or if the standard deviation of
the starting scores is not above the last temperature.

Usage:
  wave_calibration.py --truth                 full-wave path gains of the next unknown wave not yet in truth.json
                                              (on the GPU with CuPy; --truth-waves N for N waves in one call)
  wave_calibration.py --truth-check           two samples of the full-wave calculation on the CPU and on the GPU
  wave_calibration.py --anneal --wave 0       simulated annealing on unknown wave 0 with the method
  wave_calibration.py --anneal --wave 0 --ships 100,500 --samples 10 --moments 64 --original
  wave_calibration.py --anneal --wave 0 --repeat 1   the same search with other random numbers
  wave_calibration.py --grid --wave 0         score of unknown wave 0 on a grid of waves over the search range
  wave_calibration.py --collect               summary of the annealing records

Writes results/wave_calibration/{truth,record}.json and
results/wave_calibration/anneal/<model>_wave<u>_<ships>_M<samples>_K<moments>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import realistic_wave_check as cases
from maritime import scene as sea_scene
from maritime import two_ray, water
from maritime.swell import Swell

S = cases.P
PARAMETERS = {
    "ship_distances_m": [50.0, 100.0, 200.0, 500.0],
    "unknown_lengths_m": [10.0, 20.0, 40.0, 80.0, 160.0],
    "unknown_height_over_length": [1 / 120, 1 / 80, 1 / 60, 1 / 40],
    "measured_samples": 30,
    "sample_interval_s": 1.0,
    "measurement_start_seed": 2,
    "simulated_moments": 16,
    "time_shifts": 64,
    "search_length_range_m": [5.0, 320.0],
    "search_height_over_length_range": [1 / 160, 1 / 20],
    "direct_path_check_moments": 256,
    "searches": 8,
    "rounds": 40,
    "first_move_factor": 1.5,
    "last_move_factor": 1.05,
    "last_temperature_per_ship_db2": 0.25,
    "search_seed": 4,
}
P = PARAMETERS
OUT = ROOT / "results" / "wave_calibration"
ships_m = np.array(P["ship_distances_m"])
ALL_SHIPS = list(range(len(ships_m)))
wavelength = cases.wavelength
h1, h2, buoy_x = cases.h1, cases.h2, cases.buoy_x
_, ETA = water.sea_material(S["frequency_hz"], S["sea"]["temperature_c"], S["sea"]["salinity_g_per_kg"], S["sea"]["slab_thickness_m"])
ship_positions = np.stack([buoy_x + ships_m, np.zeros_like(ships_m), np.full_like(ships_m, h2)], axis=-1)
corner_x = sea_scene.swell_corners(cases.x_min, cases.x_max, S["largest_facet_m"])       # corners of the sea mesh


def unknown_waves():
    """(height, length) of the unknown waves, every listed length with every listed height over length, and for each the
    times of its samples [s]: one per sample interval, the first at an arbitrary moment of the wave period."""
    waves = [(float(f"{ratio * length:.4g}"), length) for length in P["unknown_lengths_m"] for ratio in P["unknown_height_over_length"]]
    first = np.random.default_rng(P["measurement_start_seed"]).uniform(0, 1, len(waves)) * np.array([Swell(*w).period for w in waves])
    return waves, first[:, None] + P["sample_interval_s"] * np.arange(P["measured_samples"])[None, :]


def direct_path_clear(height, length, members):
    """True if no corner of the sea mesh lies above the straight line from the buoy antenna to the antenna of
    a ship in `members`, at every checked moment of the wave period. Line and mesh are straight between two
    corners, so this is the blocking of the direct path by the mesh."""
    swell = Swell(height, length)
    x = corner_x[(corner_x > buoy_x - 3 * h1) & (corner_x < buoy_x + ships_m[members].max())]
    for j in range(P["direct_path_check_moments"]):
        t = j * swell.period / P["direct_path_check_moments"]
        _, _, antenna, _ = swell.buoy_pose(t, buoy_x, h1)
        z = swell.elevation(x, t)
        for g in members:
            ship_x = buoy_x + ships_m[g]
            between = (x > antenna[0]) & (x < ship_x)
            line = antenna[2] + (h2 - antenna[2]) * (x[between] - antenna[0]) / (ship_x - antenna[0])
            if np.any(z[between] > line):
                return False
    return True


def in_search_range(height, length, members):
    length_range, ratio_range = P["search_length_range_m"], P["search_height_over_length_range"]
    return bool(length_range[0] <= length <= length_range[1] and ratio_range[0] <= height / length <= ratio_range[1]
                and direct_path_clear(height, length, members))


def simulated_at(simulated, period, times):
    """Simulated path gain at the given times [s] (any shape): `simulated` holds the path gain at K evenly spaced
    moments of the period (moment, ship); it repeats with the period and is read by straight-line interpolation
    between the two neighbouring moments. Returns times + (ship,)."""
    moments = len(simulated)
    position = (np.asarray(times) / period % 1.0) * moments
    before = np.floor(position).astype(int) % moments
    weight = (position - np.floor(position))[..., None]
    return simulated[before] * (1 - weight) + simulated[(before + 1) % moments] * weight


def score_and_shift(simulated, period, times, measured):
    """Mean squared difference between the measured path gains (sample, ship) at `times` and the simulated ones at
    the times plus a time shift, summed over the ships, at the time shift with the smallest value; the time
    shifts are evenly spaced over one period. Returns (score, time shift [s])."""
    shifts = np.arange(P["time_shifts"]) * period / P["time_shifts"]
    values = np.sum(np.mean((simulated_at(simulated, period, times[None, :] + shifts[:, None]) - measured[None]) ** 2, axis=1), axis=-1)
    return float(values.min()), float(shifts[int(np.argmin(values))])


def flat_link(swell, t):
    """Two-ray channel of a flat sea under the riding buoy antenna at time t: (channel, direct path), per ship."""
    _, _, position, tilt = swell.buoy_pose(t, buoy_x, h1)
    link, d1, _ = two_ray.channel(np.asarray(position, dtype=float), ship_positions, wavelength, ETA, S["polarization"],
                                  tx_rotation=two_ray.rotation_about_y(tilt))
    return link, wavelength / (4 * np.pi * d1) * np.exp(-2j * np.pi * d1 / wavelength)


def full_wave_gains(every, waves, times, gpu, start):
    """Full-wave path gain [dB] per ship of each (unknown wave, sample) in `every`, yielded in that order. The flat sea is
    solved once for all of them, then each wavy sea by itself. With gpu the matrix is assembled and solved on the GPU
    (CuPy), otherwise on the CPU (numpy and scipy); kernel, sweeps, and residual check are the same."""
    import wave_strength_reference as ref
    from maritime import surface_field as field

    assemble = field.assemble_gpu if gpu else lambda *a: field.assemble(*a, ref.P["threads"])
    solve = field.solve_gpu if gpu else field.solve
    receivers = [(buoy_x + d, h2) for d in ships_m]
    x = ref.sea_points(ships_m.max())
    taper = field.end_taper(x, ref.P["taper_length_m"])
    zero = np.zeros_like(x)
    k, beta, dx = ref.k, ref.beta, ref.dx
    source = {}
    for w, m in every:
        _, _, position, _ = Swell(*waves[w]).buoy_pose(times[w, m], buoy_x, h1)
        source[(w, m)] = (float(position[0]), float(position[2]))
    matrix = assemble(k, beta, x, zero, zero, zero, dx)
    surfaces, sweeps, residual = solve(matrix, np.stack([field.line_source(k, x, zero, source[c]) * taper for c in every], axis=1))
    del matrix
    flat = {c: field.radiate(k, beta, x, zero, zero, dx, surfaces[:, i], receivers) for i, c in enumerate(every)}
    del surfaces
    ref.log(start, f"{len(x)} surface points; flat sea done on the {'GPU' if gpu else 'CPU'}: {sweeps} sweeps, residual {residual:.1e}")
    for w, m in every:
        swell = Swell(*waves[w])
        t = times[w, m]
        z, dz = swell.elevation(x, t), swell.slope(x, t)
        matrix = assemble(k, beta, x, z, dz, swell.second_derivative(x, t), dx)
        surface, _, _ = solve(matrix, field.line_source(k, x, z, source[(w, m)]) * taper)
        del matrix
        ratio = field.radiate(k, beta, x, z, dz, dx, surface, receivers) / flat[(w, m)]
        link, direct = flat_link(swell, t)
        yield (w, m), 20 * np.log10(np.abs(direct + ratio * (link - direct)))


def truth(count):
    """Full-wave path gains of the next `count` unknown waves not yet in truth.json, computed on the GPU; the waves done
    so far are kept."""
    import wave_strength_reference as ref

    start = time.time()
    waves, times = unknown_waves()
    stored = OUT / "truth.json"
    done, gain = 0, np.zeros((len(waves), P["measured_samples"], len(ships_m)))
    if stored.exists():
        old = json.loads(stored.read_text())
        if old["parameters"] != P or old["waves_height_length_m"] != [list(w) for w in waves] or old["time_s"] != times.tolist():
            sys.exit("FAIL: truth.json was made with other parameters; move it away before a new full-wave run")
        done, gain = old["waves_done"], np.array(old["path_gain_db"])
    todo = list(range(done, min(done + count, len(waves))))
    if not todo:
        sys.exit(f"FAIL: all {len(waves)} unknown waves are already in truth.json")
    every = [(w, m) for w in todo for m in range(P["measured_samples"])]
    for (w, m), value in full_wave_gains(every, waves, times, True, start):
        gain[w, m] = value
        if m == P["measured_samples"] - 1:
            ref.log(start, f"unknown wave {waves[w][0]:g} m x {waves[w][1]:g} m done")
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "truth.json").write_text(json.dumps({"parameters": P, "waves_height_length_m": waves, "time_s": times.tolist(),
                                                        "waves_done": w + 1, "path_gain_db": gain.tolist()}))
    ref.log(start, f"-> {OUT / 'truth.json'}")


def truth_check():
    """The first sample of the first and of the last unknown wave on the CPU and on the GPU: path gains per ship and the
    largest difference. Writes results/wave_calibration/truth_check.json."""
    import wave_strength_reference as ref

    waves, times = unknown_waves()
    every = [(0, 0), (len(waves) - 1, 0)]
    rows, seconds = {}, {}
    for gpu in (False, True):
        start = time.time()
        rows[gpu] = [value for _, value in full_wave_gains(every, waves, times, gpu, start)]
        seconds[gpu] = time.time() - start
        ref.log(start, f"{'GPU' if gpu else 'CPU'} done")
    difference = float(np.max(np.abs(np.array(rows[True]) - np.array(rows[False]))))
    for i, (w, m) in enumerate(every):
        print(f"unknown wave {waves[w][0]:g} m x {waves[w][1]:g} m, sample {m}, ships {P['ship_distances_m']} m: path gain [dB] "
              f"CPU {np.round(rows[False][i], 4).tolist()}, GPU {np.round(rows[True][i], 4).tolist()}")
    print(f"largest difference {difference:.2e} dB; CPU {seconds[False]:.0f} s, GPU {seconds[True]:.0f} s for the flat sea and two samples")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "truth_check.json").write_text(json.dumps(
        {"parameters": P, "cases_wave_sample": every, "waves_height_length_m": [waves[w] for w, _ in every],
         "path_gain_db_cpu": [r.tolist() for r in rows[False]], "path_gain_db_gpu": [r.tolist() for r in rows[True]],
         "largest_difference_db": difference, "seconds_cpu": seconds[False], "seconds_gpu": seconds[True]}, indent=1))
    print(f"-> {OUT / 'truth_check.json'}")


class SionnaPathGain:
    """Path gain [dB] of a regular wave from Sionna RT, per moment and ship in `members`: one scene per moment,
    the moments evenly spaced over one wave period. With original=True no sea mesh is registered, so Sionna
    runs its original sea reflection."""

    def __init__(self, original, mesh_name, members):
        import sionna.rt as rt
        import sionna.rt.path_solvers.image_method as image_method

        from maritime import link

        link.require_cuda()
        if not hasattr(image_method, "NeighbourNormals"):
            sys.exit("FAIL: this project runs on its fork of Sionna RT, installed from requirements.txt")
        self.rt, self.image_method, self.original, self.members = rt, image_method, original, members
        (OUT / "meshes").mkdir(parents=True, exist_ok=True)
        self.ply = OUT / "meshes" / f"{mesh_name}.ply"
        self.f = S["frequency_hz"]
        self.sea, _ = water.sea_material(self.f, S["sea"]["temperature_c"], S["sea"]["salinity_g_per_kg"], S["sea"]["slab_thickness_m"])
        self.solver = rt.PathSolver()
        self.flags = dict(max_depth=1, los=True, specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=False,
                          samples_per_src=S["samples_per_source"], max_num_paths_per_src=S["largest_number_of_paths_per_solve"])
        self.waves_run = 0

    def __call__(self, height, length, moments):
        rt, image_method, f, n_ships = self.rt, self.image_method, self.f, len(self.members)
        if P["direct_path_check_moments"] % moments:
            sys.exit(f"FAIL: the {P['direct_path_check_moments']} checked moments of the search range do not include the {moments} simulated ones")
        swell = Swell(height, length)
        gain = np.full((moments, n_ships), np.nan)
        for j in range(moments):
            t = j * swell.period / moments
            sea_scene.write_ply(self.ply, *sea_scene.swell_mesh(cases.x_min, cases.x_max, S["sea_half_width_m"],
                                                                lambda x: swell.elevation(x, t), S["largest_facet_m"]))
            _, _, antenna, tilt = swell.buoy_pose(t, buoy_x, h1)
            scene = rt.load_scene_from_string(sea_scene.scene_xml([("sea", self.ply, self.sea)]), merge_shapes=False)
            scene.frequency = f
            scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=S["polarization"])
            scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=S["polarization"])
            scene.add(rt.Transmitter("buoy", position=np.asarray(antenna, dtype=float).tolist(), orientation=[0.0, float(tilt), 0.0]))
            for g in self.members:
                scene.add(rt.Receiver(f"ship{g}", position=ship_positions[g].tolist()))
            if not self.original:
                image_method.set_neighbour_normals(scene.objects["sea"].mi_mesh, corner_x[0], corner_x[1] - corner_x[0],
                                                   swell.elevation(corner_x, t), curved_mirror_factor=True)
            paths = self.solver(scene, **self.flags)
            a_real, a_imag = (np.array(v) for v in paths.a)
            a = (a_real + 1j * a_imag).reshape(n_ships, -1).astype(np.complex128)
            tau = np.array(paths.tau).reshape(n_ships, -1).astype(np.float64)
            valid = np.array(paths.valid).reshape(n_ships, -1)
            if not self.original:
                image_method.clear_neighbour_normals()
            total = np.abs(np.sum(np.where(valid, a * np.exp(-2j * np.pi * f * tau), 0), axis=1))
            if not (np.all(np.isfinite(total)) and np.all(total > 0)):
                sys.exit(f"FAIL: a ship has no path or a channel sum is not finite for the wave {height:g} m x {length:g} m at moment {j}: "
                         f"{total.tolist()}")
            gain[j] = 20 * np.log10(total)
        self.waves_run += 1
        return gain


class TwoRayPathGain:
    """Path gain [dB] of the two-ray formula of a flat sea under the riding buoy antenna, per moment and ship in
    `members`, at the same moments as SionnaPathGain."""

    def __init__(self, members):
        self.members, self.waves_run = members, 0

    def __call__(self, height, length, moments):
        swell = Swell(height, length)
        self.waves_run += 1
        return np.stack([20 * np.log10(np.abs(flat_link(swell, j * swell.period / moments)[0]))[self.members] for j in range(moments)])


def anneal(wave, ships, samples, moments, model, repeat=0):
    """Simulated annealing for one unknown wave; see the head of this file. A repeat above 0 is the same search with other
    random numbers (starting waves, moves, acceptances), stored beside the first search."""
    from maritime.common import make_log

    log = make_log()
    truth_file = json.loads((OUT / "truth.json").read_text())
    if truth_file["parameters"] != P:
        sys.exit("FAIL: truth.json is not the full-wave run of these parameters; run --truth")
    if not 0 <= wave < truth_file["waves_done"] or not 2 <= samples <= P["measured_samples"]:
        sys.exit(f"FAIL: --wave or --samples outside the range; the full-wave run holds {truth_file['waves_done']} unknown waves")
    members = [P["ship_distances_m"].index(d) for d in ships]
    true_height, true_length = truth_file["waves_height_length_m"][wave]
    measured = np.array(truth_file["path_gain_db"])[wave][:samples][:, members]        # sample, ship, in order of time; no noise added
    times = np.array(truth_file["time_s"])[wave][:samples]
    times = times - times[0]                                     # time stamps counted from the first sample
    simulate = TwoRayPathGain(members) if model == "flat" else SionnaPathGain(model == "original", f"anneal_{model}_wave{wave}_repeat{repeat}", members)

    def score(height, length):
        return score_and_shift(simulate(height, length, moments), Swell(height, length).period, times, measured)[0]

    n_searches, rounds = P["searches"], P["rounds"]
    rng = np.random.default_rng([P["search_seed"], wave] + ([repeat] if repeat else []))
    draws_outside = 0

    def draw_in_range(propose):
        """A wave from propose(), drawn again until it lies in the search range."""
        nonlocal draws_outside
        while True:
            height, length = propose()
            if in_search_range(height, length, members):
                return float(height), float(length)
            draws_outside += 1

    def start():
        length = np.exp(rng.uniform(*np.log(P["search_length_range_m"])))
        return np.exp(rng.uniform(*np.log(P["search_height_over_length_range"]))) * length, length

    state = [draw_in_range(start) for _ in range(n_searches)]
    began = time.time()
    state_score = [score(*w) for w in state]
    first_temperature = float(np.std(state_score))
    last_temperature = len(members) * P["last_temperature_per_ship_db2"]
    if not first_temperature > last_temperature:
        sys.exit(f"FAIL: the standard deviation of the starting scores, {first_temperature:.3g}, is not above the last temperature, "
                 f"{last_temperature:.3g}")
    cooling = (last_temperature / first_temperature) ** (1 / rounds)
    best = min(zip(state_score, state))
    history = [{"round": 0, "search": i, "height_m": w[0], "length_m": w[1], "score": v, "taken": True}
               for i, (w, v) in enumerate(zip(state, state_score))]
    counts = {"lower_score_taken": 0, "higher_score_taken": 0, "higher_score_refused": 0}
    name = (f"{model}_wave{wave}_"
            f"{'+'.join(f'{d:g}' for d in ships)}m_M{samples}_K{moments}{f'_repeat{repeat}' if repeat else ''}")
    (OUT / "anneal").mkdir(parents=True, exist_ok=True)
    true_in_range = in_search_range(true_height, true_length, members)
    log(f"{name}: true wave {true_height:g} m x {true_length:g} m, {'inside' if true_in_range else 'outside'} the search range; temperature "
        f"{first_temperature:.3g} -> {last_temperature:.3g}, factor {cooling:.4f} per round; best start {best[1][0]:.3g} m x {best[1][1]:.3g} m, "
        f"score {best[0]:.3g}")
    for r in range(1, rounds + 1):
        temperature = first_temperature * cooling**r
        move = P["first_move_factor"] * (P["last_move_factor"] / P["first_move_factor"]) ** ((r - 1) / (rounds - 1))
        for i in range(n_searches):
            def moved():
                factor_height, factor_length = np.exp(rng.uniform(-np.log(move), np.log(move), 2))
                return state[i][0] * factor_height, state[i][1] * factor_length
            height, length = draw_in_range(moved)
            value = score(height, length)
            taken = bool(value <= state_score[i] or rng.uniform() < np.exp(-(value - state_score[i]) / temperature))
            counts["lower_score_taken" if value <= state_score[i] else "higher_score_taken" if taken else "higher_score_refused"] += 1
            history.append({"round": r, "search": i, "height_m": height, "length_m": length, "temperature": temperature, "move_factor": move,
                            "score": value, "taken": taken})
            if taken:
                state[i], state_score[i] = (height, length), value
            best = min(best, (value, (height, length)))
        if r % 5 == 0 or r == rounds:
            log(f"round {r} of {rounds}: temperature {temperature:.3g}, move factor {move:.3f}, best {best[1][0]:.3g} m x {best[1][1]:.3g} m, "
                f"score {best[0]:.3g}; scores of the searches {' '.join(f'{v:.2f}' for v in state_score)}")
    searched = simulate.waves_run
    seconds = time.time() - began
    true_score = score(true_height, true_length) if true_in_range else None           # after the search and not used by it
    (height, length), factor = best[1], lambda a, b: float(max(a / b, b / a))
    record = {"model": model, "parameters": P, "unknown_wave": wave, "search_repeat": repeat, "ship_distances_m": ships, "samples_per_ship": samples,
              "moments_per_scored_wave": moments, "true_height_m": true_height, "true_length_m": true_length,
              "true_wave_in_search_range": true_in_range, "first_temperature": first_temperature, "last_temperature": last_temperature,
              "temperature_factor_per_round": cooling, "estimate_height_m": height, "estimate_length_m": length, "estimate_score": best[0],
              "height_error_factor": factor(height, true_height), "length_error_factor": factor(length, true_length),
              "score_of_true_wave": true_score, "waves_scored_by_search": searched, "draws_outside_search_range_drawn_again": draws_outside,
              "search_seconds": seconds, "rounds": counts,
              "end_of_searches": [{"height_m": w[0], "length_m": w[1], "score": v} for w, v in zip(state, state_score)], "history": history}
    (OUT / "anneal" / f"{name}.json").write_text(json.dumps(record, indent=1))
    log(f"estimate {height:.3g} m x {length:.3g} m, score {best[0]:.3g}; true wave {true_height:g} m x {true_length:g} m, score "
        f"{'%.3g' % true_score if true_in_range else 'not computed, outside the search range'}; "
        f"height factor {record['height_error_factor']:.2f}, length factor {record['length_error_factor']:.2f}")
    log(f"{searched} waves scored in {seconds:.0f} s; {draws_outside} draws outside the search range drawn again; rounds {counts}")
    log(f"-> {OUT / 'anneal' / (name + '.json')}")


def grid(wave, ships, samples, moments, model, n_length, n_steepness):
    """Score of one unknown wave on a grid of candidate waves over the search range: the wave length
    and the height over length at the centres of evenly spaced intervals of their logarithms. A grid wave outside the
    search range is not simulated and has no score; the record counts these waves."""
    from maritime.common import make_log

    log = make_log()
    truth_file = json.loads((OUT / "truth.json").read_text())
    if truth_file["parameters"] != P:
        sys.exit("FAIL: truth.json is not the full-wave run of these parameters; run --truth")
    if not 0 <= wave < truth_file["waves_done"] or not 2 <= samples <= P["measured_samples"]:
        sys.exit(f"FAIL: --wave or --samples outside the range; the full-wave run holds {truth_file['waves_done']} unknown waves")
    members = [P["ship_distances_m"].index(d) for d in ships]
    true_height, true_length = truth_file["waves_height_length_m"][wave]
    measured = np.array(truth_file["path_gain_db"])[wave][:samples][:, members]        # sample, ship, in order of time; no noise added
    times = np.array(truth_file["time_s"])[wave][:samples]
    times = times - times[0]                                     # time stamps counted from the first sample
    simulate = TwoRayPathGain(members) if model == "flat" else SionnaPathGain(model == "original", f"grid_{model}_wave{wave}", members)
    centres = lambda low, high, n: np.exp(np.log(low) + (np.arange(n) + 0.5) * (np.log(high) - np.log(low)) / n)
    lengths = centres(*P["search_length_range_m"], n_length)
    ratios = centres(*P["search_height_over_length_range"], n_steepness)
    began, outside = time.time(), 0
    scores = [[None] * n_length for _ in range(n_steepness)]
    for i, ratio in enumerate(ratios):
        for j, length in enumerate(lengths):
            if in_search_range(ratio * length, length, members):
                scores[i][j] = score_and_shift(simulate(ratio * length, length, moments), Swell(ratio * length, length).period, times, measured)[0]
            else:
                outside += 1
        log(f"height over length {ratio:.4f} done ({i + 1} of {n_steepness})")
    name = f"{model}_wave{wave}_{'+'.join(f'{d:g}' for d in ships)}m_M{samples}_K{moments}_{n_length}x{n_steepness}"
    (OUT / "grid").mkdir(parents=True, exist_ok=True)
    record = {"model": model, "parameters": P, "unknown_wave": wave, "ship_distances_m": ships, "samples_per_ship": samples,
              "moments_per_scored_wave": moments, "true_height_m": true_height, "true_length_m": true_length,
              "grid_lengths_m": lengths.tolist(), "grid_height_over_length": ratios.tolist(), "score": scores,
              "grid_waves_outside_search_range_not_scored": outside, "waves_scored": simulate.waves_run, "seconds": time.time() - began}
    (OUT / "grid" / f"{name}.json").write_text(json.dumps(record, indent=1))
    log(f"{simulate.waves_run} waves scored in {record['seconds']:.0f} s; {outside} grid waves outside the search range not scored")
    log(f"-> {OUT / 'grid' / (name + '.json')}")


def collect():
    """Summary of the annealing records: per model and setting, the error factors over the unknown waves."""
    records = [json.loads(f.read_text()) for f in sorted((OUT / "anneal").glob("*_K*.json"))]
    if not records:
        sys.exit("FAIL: no annealing records")
    if any(r["parameters"] != P for r in records):
        sys.exit("FAIL: an annealing record was made with other parameters")
    groups = {}
    for r in records:
        key = (r["model"], "+".join(f"{d:g}" for d in r["ship_distances_m"]), r["samples_per_ship"], r["moments_per_scored_wave"])
        groups.setdefault(key, []).append(r)
    rows = []
    for key, members in groups.items():
        waves = sorted({r["unknown_wave"] for r in members})
        per_wave = {w: [r for r in members if r["unknown_wave"] == w] for w in waves}
        over_waves = lambda f: float(np.median([np.median([f(r) for r in per_wave[w]]) for w in waves]))
        scored_true = [r for r in members if r["true_wave_in_search_range"]]
        row = {"model": key[0], "ships_m": key[1], "samples_per_ship": key[2], "moments_per_scored_wave": key[3],
               "runs": len(members), "unknown_waves": len(waves),
               "unknown_waves_outside_search_range": sum(not per_wave[w][0]["true_wave_in_search_range"] for w in waves),
               "median_height_error_factor": over_waves(lambda r: r["height_error_factor"]),
               "median_length_error_factor": over_waves(lambda r: r["length_error_factor"]),
               "share_of_runs_with_height_within_factor_1_5": float(np.mean([r["height_error_factor"] <= 1.5 for r in members])),
               "share_of_runs_with_both_within_factor_1_5": float(np.mean([r["height_error_factor"] <= 1.5 and r["length_error_factor"] <= 1.5
                                                                           for r in members])),
               "runs_with_true_wave_in_search_range": len(scored_true),
               "of_these_runs_with_true_wave_score_above_estimate_score": sum(r["score_of_true_wave"] > r["estimate_score"] for r in scored_true),
               "waves_scored": sum(r["waves_scored_by_search"] for r in members),
               "draws_outside_search_range_drawn_again": sum(r["draws_outside_search_range_drawn_again"] for r in members),
               "search_hours": sum(r["search_seconds"] for r in members) / 3600,
               "per_wave": [{"unknown_wave": w, "true_height_m": per_wave[w][0]["true_height_m"], "true_length_m": per_wave[w][0]["true_length_m"],
                             "true_wave_in_search_range": per_wave[w][0]["true_wave_in_search_range"],
                             "height_error_factors": [r["height_error_factor"] for r in per_wave[w]],
                             "length_error_factors": [r["length_error_factor"] for r in per_wave[w]],
                             "estimate_scores": [r["estimate_score"] for r in per_wave[w]],
                             "true_wave_scores": [r["score_of_true_wave"] for r in per_wave[w]]} for w in waves]}
        rows.append(row)
        print(f"{key[0]:>8s} ships {key[1]} M={key[2]} K={key[3]}: {row['runs']} runs, {len(waves)} waves "
              f"({row['unknown_waves_outside_search_range']} outside the search range); height factor "
              f"{row['median_height_error_factor']:.2f}, length factor {row['median_length_error_factor']:.2f}; height within 1.5 in "
              f"{100 * row['share_of_runs_with_height_within_factor_1_5']:.0f}%, both in {100 * row['share_of_runs_with_both_within_factor_1_5']:.0f}%; "
              f"true wave scores above the estimate in {row['of_these_runs_with_true_wave_score_above_estimate_score']} of "
              f"{len(scored_true)} runs; {row['waves_scored']} waves scored, {row['draws_outside_search_range_drawn_again']} draws drawn again; "
              f"{row['search_hours']:.1f} h")
    (OUT / "record.json").write_text(json.dumps({"parameters": P, "rows": rows}, indent=1))
    print(f"-> {OUT / 'record.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", action="store_true")
    parser.add_argument("--truth-check", action="store_true", help="two samples of the full-wave calculation on the CPU and on the GPU")
    parser.add_argument("--truth-waves", type=int, default=1, help="number of unknown waves computed by one --truth call")
    parser.add_argument("--anneal", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--grid-size", type=int, nargs=2, default=[20, 20], help="grid waves along the length and along the height over length")
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--wave", type=int, help="index of the unknown wave")
    parser.add_argument("--repeat", type=int, default=0, help="with --anneal: the same search with other random numbers (0 is the first search)")
    parser.add_argument("--ships", default=",".join(f"{d:g}" for d in P["ship_distances_m"]), help="ship distances [m], separated by commas")
    parser.add_argument("--samples", type=int, default=P["measured_samples"], help="measured samples per ship, from the first one on")
    parser.add_argument("--moments", type=int, default=P["simulated_moments"], help="simulated moments per scored wave")
    args = parser.parse_args()
    if args.truth:
        truth(args.truth_waves)
    elif args.truth_check:
        truth_check()
    elif args.collect:
        collect()
    elif args.anneal or args.grid:
        if args.wave is None or (args.original and args.flat) or (args.anneal and args.grid):
            parser.error("--anneal or --grid needs --wave, and at most one of --original and --flat")
        chosen = [float(d) for d in args.ships.split(",")]
        if any(d not in P["ship_distances_m"] for d in chosen) or len(set(chosen)) != len(chosen):
            parser.error(f"--ships takes distinct distances out of {P['ship_distances_m']}")
        model = "original" if args.original else "flat" if args.flat else "method"
        if args.grid:
            grid(args.wave, chosen, args.samples, args.moments, model, *args.grid_size)
        else:
            anneal(args.wave, chosen, args.samples, args.moments, model, args.repeat)
    else:
        parser.error("one of --truth, --truth-check, --anneal, --grid, --collect is required")
