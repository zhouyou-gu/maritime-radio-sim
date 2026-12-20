# Maritime radio simulation with Sionna RT

A buoy rises with a wave. The antenna tilts, the direct path changes length, and the signal reflected from the sea arrives with a different phase. This simulator lets you vary the motion and the reflecting surface independently, then follow the effect from a single radio link to interference across a coastal network.

[First run](#first-run) · [Buoy and ship](#buoy-and-ship) · [Coastal network](#coastal-network) · [Sea reflection](#sea-reflection) · [Replay](#replay)

| Experiment | Comparison | Output |
| --- | --- | --- |
| Buoy to ship, 50 m to 5 km | Flat sea against a two-ray reference, then changes in polarization, water properties, heave and tilt | Path gain, delay, Doppler shift and individual ray paths |
| Four cells and eight receivers | Shared channels, fixed allocation and frequency hopping on the same saved channels | Per-receiver signal-to-interference-plus-noise ratio (SINR), coverage maps and path composition |
| Regular waves | Original Sionna RT, a mirror test using neighbouring surface normals, and that test with a curvature correction | Reflection locations, field strength, phase and path gain |

All scenes and measurements are simulated. The scripts generate their inputs and write records under `results/`. No external dataset is required.

## First run

Use Python 3.12, Git and a virtual environment. The ray-tracing scripts require a CUDA-capable NVIDIA GPU. The network suite also reads Linux host memory statistics. Run commands from the repository root.

```bash
git clone https://github.com/zhouyou-gu/maritime-radio-sim.git
cd maritime-radio-sim
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/check_env.py
python scripts/step2_flat_sea.py
```

The environment check expects a direct path and one reflection. Open `results/step2_flat_sea/path_gain.png` and compare the two curves for each polarization. The check in `record.json` uses a 1 dB error limit. Run this case first because later studies read its precision measurements.

**Without a GPU**, install `wavespectra==4.4.3`, NumPy and SciPy and run the unit tests. They cover band-averaged power, frequency allocation and wave motion. You can also run `python scripts/realistic_wave_check.py --reference` to locate mirror points from geometry alone.

**Solver versions.** The default installation uses the [maritime fork of Sionna RT](https://github.com/zhouyou-gu/sionna-rt-maritime) and CuPy for GPU wave calibration on Linux. The original link and network studies used the released solver. To reproduce that setup in a fresh environment, install `sionna-rt==2.0.1 wavespectra==4.4.3` with pip in place of `-r requirements.txt`. The reflection comparison and calibration require the fork. [requirements.lock](requirements.lock) lists the package versions of the Linux environment and tracks the fork branch.

## Buoy and ship

After the flat-sea run, choose a study. Each script records its settings and outcomes.

| Command | Question |
| --- | --- |
| `python scripts/study_frequencies.py` | Does the flat-sea comparison hold at 160, 450 and 900 MHz? |
| `python scripts/step3_crest.py` | Does the diffraction model handle both a knife edge and a smooth ridge? |
| `python scripts/step4_material.py` | How much do salinity, temperature and polarization affect path gain? |
| `python scripts/step5_swell.py` | Does reflection from a mesh approach flat-sea reflection as wave height tends to zero? |
| `python scripts/step6_buoy_motion.py` | How much does the moving buoy change the channel over a flat reflector? |
| `python scripts/step7_sea_buoy_ship.py --workers 2` | How do float diameter and ship motion change the link over a wave period? |

The crest and swell checks expose known solver limits. The crest script exits with a failure on the smooth-ridge test. Inspect the recorded errors before interpreting the results. For flat surfaces, compare small signal changes with the precision floor at the same antenna heights and distance.

## Coastal network

One shore base station and three ship base stations serve six buoys and two ships. The full suite combines 20 cases at 160, 450 and 900 MHz, including paired runs with identical motion and different reflecting surfaces.

```bash
python scripts/probe_network.py
python scripts/run_network_suite.py --smoke
python scripts/run_network_suite.py --workers 4
python scripts/summarize_network.py
```

The probe measures memory use and checks the solver. The smoke test traces one 0.3 s case. The full suite uses 600 snapshots per case. Use fewer workers on machines with limited host memory.

Compare `moving_flat` with `travelling` to isolate wave-driven motion. Compare `moving_waves` with `moving_flat` to isolate the reflecting surface. Treat directional wave reflections as a solver diagnostic. Their flat-sea limit and convergence are unresolved. Paths via hulls and shore edges also need independent validation.

### Analyse saved channels

Recompute allocation on saved paths without repeating ray tracing. The path composition script separates the direct path and single sea reflection from other paths.

```bash
python scripts/evaluate_hopping.py results/network/450MHz_V_moving_flat_H1_seed0
python scripts/summarize_network.py
python scripts/path_composition.py results/network/450MHz_V_stationary_H1_seed0 \
  results/network/450MHz_V_travelling_H1_seed0 results/network/450MHz_V_moving_flat_H1_seed0
```

After all link studies, the full suite and the analysis commands above, run `python scripts/make_assets.py`. This builds plots and numeric tables in `results/analysis/`. Normalized capacity assumes equal time per receiver in each serving cell and ideal spectral efficiency.

## Sea reflection

The [solver changes](https://github.com/zhouyou-gu/sionna-rt-maritime#sea-reflection-in-sionna-rt) apply to a single specular reflection from a registered strip mesh. In this experiment, 16 waves are sampled at eight instants for eight ship distances. Each variant also runs against a flat surface.

```bash
python scripts/realistic_wave_check.py --reference
for mode in --flat --run; do
  python scripts/realistic_wave_check.py "$mode"
  python scripts/realistic_wave_check.py "$mode" --neighbour
  python scripts/realistic_wave_check.py "$mode" --neighbour --factor
done
python scripts/realistic_wave_check.py --collect
```

Read `results/realistic_wave_check/record.json` for missed, shifted, duplicated and extra reflections. A correct reflection location alone does not establish the strength of the received signal.

- [Wave strength](scripts/wave_strength_reference.py) compares the ray sums with a two-dimensional full-wave calculation and a Kirchhoff surface integral. Start with `--check`, then run `--full-wave`, `--kirchhoff` and `--collect` separately. The full-wave calculation needs about 8 GB of memory at 1 km.
- [Wave calibration](scripts/wave_calibration.py) estimates wave height and length from synthetic time-stamped path gains. Run `--truth-check`, then `--truth` to generate one wave and `--anneal --wave 0` to estimate it. The search assumes a clear direct path.

## Replay

Run `bash scripts/viewer.sh` after the buoy-and-ship study or `bash scripts/viewer.sh network` after the network suite. Open the local address it prints. Stop the server with Ctrl-C. The viewers draw the saved paths. Motion between snapshots is interpolated for display.

[maritime/](maritime/) contains the scene, wave, channel and allocation models. [scripts/](scripts/) contains the experiments and analysis, [tests/](tests/) the unit tests and [viewer/](viewer/) the browser code. The viewer bundles [three.js r160](https://github.com/mrdoob/three.js/tree/r160) under its [MIT licence](viewer/vendor/LICENSE). The line modules use local imports.

## License

Zhouyou Gu is the author of the maritime simulator. The original code in this repository is available under the [MIT License](LICENSE).

Copyright (c) 2026 Zhouyou Gu
