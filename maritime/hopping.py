"""Downlink frequency hopping evaluated on identical Sionna channel powers.

Input gains: [time, frequency, cell, UE], unitless linear power.
Different cells carry independent signals; their interference powers add.
"""
from itertools import permutations, product

import numpy as np

BOLTZMANN = 1.380649e-23


def noise_power(bandwidth_hz=180e3, temperature_k=290., noise_figure_db=7.):
    return BOLTZMANN * temperature_k * bandwidth_hz * 10 ** (noise_figure_db / 10)


def received_power(gain, powers_dbm):
    return np.asarray(gain, float) * (10 ** ((np.asarray(powers_dbm) - 30) / 10))[..., None]


def association(power):
    """Initial received power averaged over frequencies; -1 for unreachable UE."""
    mean = power[0].mean(axis=0)
    serving = mean.argmax(axis=0)
    serving[mean.max(axis=0) == 0] = -1
    return serving


def sinr(power, channels, serving, noise):
    """One snapshot [frequency,cell,UE], assignments [...,cell] -> [...,UE]."""
    channels = np.asarray(channels, int)
    cell = np.arange(power.shape[1])
    selected = power[channels, cell, :]  # [..., cell, UE]
    reachable = serving >= 0
    target = np.maximum(serving, 0)
    desired = selected[..., target, np.arange(power.shape[2])]
    same = channels[..., :, None] == channels[..., target][..., None, :]
    other = cell[:, None] != target[None, :]
    interference = np.sum(np.where(same & other, selected, 0.), axis=-2)
    return np.where(reachable, desired / (noise + interference), 0.)


def patterns(cells, channels=3):
    """All balanced patterns, stable lexicographic order [candidate,slot,cell]."""
    p = list(permutations(range(channels)))
    return np.asarray(list(product(p, repeat=cells)), dtype=int).transpose(0, 2, 1)


def choose(power, candidates, serving, noise):
    score = sinr(power, candidates, serving, noise).mean(axis=1)
    weakest, average = score.min(axis=1), score.mean(axis=1)
    # lexsort's last key is primary; first pattern wins exact ties.
    index = np.lexsort((np.arange(len(score)), -average, -weakest))[0]
    return candidates[index]


def adaptive_schedule(power, serving, noise, delay_periods=0):
    candidates = patterns(power.shape[2], power.shape[1])
    period = power.shape[1]
    schedule = np.empty((len(power), power.shape[2]), dtype=int)
    for start in range(0, len(power), period):
        observed = max(0, start - delay_periods * period)
        pattern = choose(power[observed], candidates, serving, noise)
        count = min(period, len(power) - start)
        schedule[start:start + count] = pattern[:count]
    return schedule


def metrics(values):
    with np.errstate(divide="ignore"):
        db = 10 * np.log10(values)
    def serial(a):
        a = np.asarray(a)
        return np.where(np.isfinite(a), a, None).tolist()
    # Quantiles in linear power avoid interpolation between -inf dB values.
    with np.errstate(divide="ignore"):
        fifth = 10 * np.log10(np.quantile(values, .05, axis=0))
        mean = 10 * np.log10(values.mean(axis=0))
    return {"sinr_db": serial(db), "minimum_sinr_db": serial(db.min(axis=0)),
            "fifth_percentile_sinr_db": serial(fifth),
            "mean_linear_sinr_db": serial(mean),
            "fraction_below_0_db": (values < 1).mean(axis=0).tolist()}


def evaluate(gain, powers_dbm, random_seeds=range(20), noise=None):
    gain = np.asarray(gain, float)
    if gain.ndim != 4 or gain.shape[1] != 3 or not np.all(np.isfinite(gain)) or np.any(gain < 0):
        raise ValueError("Expected finite nonnegative gain [time,3,cell,UE]")
    noise = noise_power() if noise is None else noise
    power = received_power(gain, powers_dbm)
    serving = association(power)
    slots, _, cells, _ = power.shape
    fixed = np.asarray(list(product(range(3), repeat=cells)))[:, None, :]
    best_fixed = choose(power[0], fixed, serving, noise)[0]
    schedules = {
        "shared_fixed": np.ones((slots, cells), dtype=int),
        "optimized_fixed": np.tile(best_fixed, (slots, 1)),
        "adaptive": adaptive_schedule(power, serving, noise),
        "adaptive_delayed": adaptive_schedule(power, serving, noise, 1),
    }
    for seed in random_seeds:
        rng = np.random.default_rng(seed)
        schedule = np.concatenate([np.stack([rng.permutation(3) for _ in range(cells)], axis=1)
                                   for _ in range((slots + 2) // 3)], axis=0)[:slots]
        schedules[f"random_{seed:02d}"] = schedule
    results = {}
    for name, schedule in schedules.items():
        values = np.stack([sinr(p, c, serving, noise) for p, c in zip(power, schedule)])
        results[name] = {"channels": schedule.tolist(), **metrics(values)}
    return {"serving_cell_index": serving.tolist(), "noise_power_w": noise,
            "random_seeds": list(random_seeds), "algorithms": results,
            "association_rule": "Initial power averaged across channels; fixed for all algorithms",
            "objective": "Maximize minimum UE mean linear SINR over three slots, then mean over UEs",
            "controller": "Current snapshot only; delayed variant uses snapshot three slots earlier"}
