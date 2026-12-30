# Sweep Controller for Window Cleaning with a Small Drone (MSML 642, Group 10)

**Team:** Ravichandra Parvatham and Akhil Kambhatla
**Course:** MSML 642 (Robotics), University of Maryland, Fall 2026
**Repository:** https://github.com/ravi1-7/msml642-wall-sweep-drone

**Graded version:** tag `v1.0` (the commit hash is in the GitHub release notes)

A simulated Crazyflie 2.1 nano drone cleans the windows of a building wall. It flies side to side in horizontal passes (a "sweep"), holds about 30 cm from the wall, and sprays while it sweeps; only window glass counts as cleaned. It knows only the wall's width and height and starts at the bottom left corner. It finds windows, sills, hoods, ledges, mullions and fins with its own range sensors as it goes. A small hand-written controller decides how it moves, and that controller has 9 tunable numbers. We tune those 9 numbers with NSGA-II, a multi-objective genetic algorithm, to clean as much glass as possible in as little time as possible with no crashes. We compare NSGA-II against random search and against our own hand-tuned numbers, on walls the tuning never saw. Everything runs in simulation (PyBullet through gym-pybullet-drones). There is no hardware.

---

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [How the system works](#2-how-the-system-works)
3. [Repository layout](#3-repository-layout)
4. [Requirements](#4-requirements)
5. [Setup, step by step](#5-setup-step-by-step)
6. [Quick start](#6-quick-start)
7. [Full reproduction](#7-full-reproduction)
8. [Checkpoints and saved results](#8-checkpoints-and-saved-results)
9. [Seeds and experiment settings](#9-seeds-and-experiment-settings)
10. [External files](#10-external-files)
11. [Known limitations and future work](#11-known-limitations-and-future-work)
12. [Troubleshooting](#12-troubleshooting)
13. [Citation and acknowledgements](#13-citation-and-acknowledgements)

---

## 1. Results at a glance

Every number below is read from a file in this repository, and the file is named next to it. The tables in `code/results/figures/tables/` and the figures in `code/results/figures/` are made by `scripts/reproduce_figures.py` from the raw run folders in `code/results/round2/` (see [section 7.6](#76-every-figure-and-table)).

**Final test on held-out walls, flown once, from [`code/results/figures/tables/final_test.csv`](code/results/figures/tables/final_test.csv).** Coverage counts each failed flight as 0. Time / T_max and mean time are per wall, in seconds.

| Controller | Setting | `test3` failures (of 300) | `test3` coverage | `test3` time / T_max | `test3` mean time (s) | `harder2` failures (of 50) | `harder2` coverage |
|---|---|---|---|---|---|---|---|
| Hand-tuned | `HAND_TUNED` | 13 | 0.9467 | 0.9116 | 245.4 | 7 | 0.8409 |
| NSGA-II fast | s2:1195 | 6 | 0.9620 | 0.6151 | 165.3 | 6 | 0.8393 |
| NSGA-II balanced | s0:1502 | 1 | 0.9752 | 0.6622 | 177.9 | 2 | 0.9303 |
| NSGA-II thorough | s0:381 | 5 | 0.9739 | 0.8710 | 234.1 | 4 | 0.8997 |
| Random search pick | s0:461 | 9 | 0.9595 | 0.7143 | 192.2 | 8 | 0.8138 |

- On the 300 `test3` flights, all three NSGA-II picks failed less often and covered more glass than the hand-tuned setting, and all were faster. The NSGA-II balanced pick had 1 failure against 13 for hand-tuned, 0.9752 against 0.9467 coverage, and 177.9 s against 245.4 s per wall.
- The random search pick also beat hand-tuned on `test3`, but it had more failures and lower coverage than every NSGA-II pick, and on `harder2` it had the most failures (8 of 50) and the lowest coverage.
- Strong gusts cause most failures. On `test3`, hand-tuned failed 12 of 100 strong-gust flights, NSGA-II fast 5, thorough 2, balanced 0, and the random search pick 8 ([`final_test.png`](code/results/figures/final_test.png), from `code/results/round2/final_test/summary.csv`).
- All 61 failed flights in the final test were facade contacts, and 54 of them were in strong gusts (count over the `failure` and `gust` columns of `code/results/round2/final_test/flights.csv`).

![final test by gust level](code/results/figures/final_test.png)

**The validation picks, from [`code/results/figures/tables/val_picks.csv`](code/results/figures/tables/val_picks.csv).** These come from the 50 `val3` walls, by the rule in [section 2.7](#27-the-search-nsga-ii-and-random-search). Hand-tuned `val3` coverage, used as the threshold, was 0.9522, with 2 failures.

| Pick | Setting | Rule branch | `val3` failures (of 50) | `val3` coverage | `val3` time / T_max |
|---|---|---|---|---|---|
| NSGA-II fast | s2:1195 | coverage threshold met | 0 | 0.9900 | 0.5997 |
| NSGA-II balanced | s0:1502 | lowest distance | 0 | 0.9861 | 0.6554 |
| NSGA-II thorough | s0:381 | highest coverage | 0 | 0.9959 | 0.8508 |
| Random search pick | s0:461 | coverage threshold met, from the fewest-failure pool | 1 | 0.9545 | 0.6950 |

Only 3 of the 52 NSGA-II front settings had no failures on `val3`, and none of the 24 random search settings did (`val_fail` column of `code/results/round2/val3_*_s0-1-2/summary.csv`). So the random search pick comes from the settings with the fewest failures (1 each). The 9 settings of each NSGA-II pick are in [`tables/settings.csv`](code/results/figures/tables/settings.csv).

**Search runs (3 seeds per method), from [`code/results/figures/tables/search_summary.csv`](code/results/figures/tables/search_summary.csv):**

| Method | Seed | Flights flown | Settings tried | Settings with no failed flight | Final Pareto front size | Final hypervolume | Best mean time / time limit (no failures) |
|---|---|---|---|---|---|---|---|
| NSGA-II | 0 | 19,680 | 1,640 | 1,307 | 13 | 0.4387 | 0.5605 |
| NSGA-II | 1 | 19,680 | 1,640 | 1,270 | 18 | 0.4446 | 0.5545 |
| NSGA-II | 2 | 19,680 | 1,640 | 1,251 | 21 | 0.4465 | 0.5528 |
| Random search | 0 | 19,680 | 1,640 | 367 | 7 | 0.4126 | 0.5857 |
| Random search | 1 | 19,680 | 1,640 | 405 | 8 | 0.4251 | 0.5733 |
| Random search | 2 | 19,680 | 1,640 | 389 | 9 | 0.4267 | 0.5714 |

- NSGA-II ends with a higher hypervolume than random search for every seed: mean final hypervolume 0.4433 for NSGA-II against 0.4215 for random search (mean of the three rows above). Higher is better (defined in [section 2.7](#27-the-search-nsga-ii-and-random-search)).
- Random search is ahead early: after 4,800 flights the hypervolume is 0.3263 / 0.4045 / 0.4172 for NSGA-II seeds 0 / 1 / 2 and 0.4111 / 0.3887 / 0.4241 for random search (same file). NSGA-II passes it as the population improves.
- Of the 59,040 search flights per method (3 seeds x 19,680), 1,550 failed for NSGA-II (2.6%) and 10,673 failed for random search (18.1%) (count of rows with a non-empty `failure` column in each run's `evaluations.csv`). NSGA-II spends most of its flights on settings that do not crash, because it learns where they are.
- The pooled Pareto fronts that go to validation hold 52 NSGA-II settings (13 + 18 + 21) and 24 random search settings (7 + 8 + 9) ([`tables/pareto_fronts.csv`](code/results/figures/tables/pareto_fronts.csv)).

| Hypervolume against flights flown | Front settings on the `val3` walls |
|---|---|
| ![hypervolume](code/results/figures/hypervolume.png) | ![validation](code/results/figures/validation.png) |

`validation.png` shows the Pareto-front settings of all six runs flown on the 50 `val3` walls: filled markers had no failures there, and the dashed line is the hand-tuned `val3` coverage.

Files: [`hypervolume.png`](code/results/figures/hypervolume.png), [`validation.png`](code/results/figures/validation.png), [`tables/pareto_fronts.csv`](code/results/figures/tables/pareto_fronts.csv), [`tables/settings.csv`](code/results/figures/tables/settings.csv).

All round 2 runs are complete and saved in `code/results/round2/`: six search runs (NSGA-II and random search, seeds 0, 1 and 2), the two `val3` validation runs and the final test.

---

## 2. How the system works

### 2.1 Words used in this README

| Term | Meaning |
|---|---|
| Facade / wall | The front face of a building. Here a randomly generated wall about 1.6 to 2.4 m wide and high, scaled down to fit a nano drone. |
| Standoff | Distance from the drone to the main wall surface. The target is 0.30 m. Spraying only cleans glass while the standoff is inside the band 0.25 to 0.35 m. |
| Sill, hood, ledge | Parts that stick out of the wall: a sill under a window, a hood over it, a ledge along a floor line. The drone must not hit them. |
| Mullion, fin | On glass curtain walls: thin vertical frames between glass panels (mullions), and deep vertical sun shades (fins). |
| Gusts | Random short pushes of wind. Three levels: none, moderate (0.01 to 0.02 N) and strong (0.03 to 0.05 N), about 0.3 gusts per second, each 0.5 to 2 s long (`code/src/wallsweep/world.py`). |
| Hose | The drone is fed liquid through a hose from a pump on the ground, so it never runs dry, but it lifts more hose the higher it climbs (`code/src/wallsweep/hose.py`). |
| PID | Proportional-integral-derivative controller: a rule that turns an error (here, standoff minus 0.30 m) into a correction. Kp scales the error, Ki its running sum, Kd how fast it changes. |
| Estimator | The part that turns noisy sensor readings into a best guess of the wall distance. Ours is a Kalman filter (a standard way to blend predictions with noisy measurements). |
| Coverage | The fraction of the wall's window glass that was sprayed while inside the standoff band. A failed flight scores coverage 0. |
| Time limit (T_max) | A per-wall time budget, computed from the wall size (`time_limit` in `code/src/wallsweep/scoring.py`). Time is reported as time / T_max so walls of different sizes compare fairly. |
| Failure | The flight ends early: touching the facade, hitting the ground after takeoff, tilting more than 60 degrees (tumble), or leaving the area around the wall (out of bounds) (`_check_failure` in `world.py`). |
| Multi-objective | Two goals that pull against each other, here high coverage and short time. |
| Pareto front | The set of settings where no other setting is both faster and covers more. Each point on it is a different best trade-off. |
| Hypervolume | One number for how good a Pareto front is: the area it dominates between the front and a reference point (coverage 0, time / T_max 1). Higher is better. |
| NSGA-II | Non-dominated Sorting Genetic Algorithm II. A population of 40 settings evolves over generations by mixing (crossover) and small random changes (mutation), keeping the settings closest to the Pareto front. |
| Random search | The baseline: the same number of settings, drawn uniformly at random from the same ranges. |
| Seed | A number that fixes a random number generator, so a run gives the same result every time. |

### 2.2 Pipeline

```
conditions.py  ->  world.py      ->  estimator.py  ->  controller.py  ->  adapter.py  ->  PyBullet physics
(which wall,       (wall, sensors,    (wall distance    (where to go,      (speed command
 gusts, hose)       gusts, hose,       from noisy        when to spray)     to motor thrust,
                    spray push,        readings)                            via DSLPIDControl)
                    crash checks)
                                         fly.py runs one flight and scoring.py scores it
                                         nsga.py runs many flights to tune the 9 settings
                                         validate.py and final_test.py pick and test the winners
```

1. **World generation** (`world.py`, `conditions.py`). Each wall is drawn from a fixed seed. There are three wall types: punched walls (windows set into masonry, with sills, hoods and floor ledges), glass curtain walls (glass panels with mullions), and curtain walls with sun fins. Each flight also draws a gust level, how often glass fails to reflect the laser (glass dropout), the hose weight and the pump position.
2. **Sensors** (`world.py`). Laser range sensors point front, left, right and up (4 m range, like the Crazyflie Multi-ranger deck). The front laser often sees through glass, so a forward ultrasound sensor (10 degree cone, 0.05 to 2.0 m, reflects off glass) fills the gaps. Speed over the ground comes from a simulated optical flow sensor.
3. **Estimator** (`estimator.py`). A Kalman filter keeps one number, the distance to the main wall, and rides through glass dropouts. A reading much farther than expected is treated as a dropout, while a closer one is always trusted, so a sill appearing in front of the drone is never filtered away. It also tracks protrusions and the wall's slope across passes.
4. **Sweep controller** (`controller.py`). A state machine (below) with a PID on the standoff. It outputs a velocity command, a target height and the spray on/off flag.
5. **Adapter** (`adapter.py`). Turns the velocity command into position targets for gym-pybullet-drones' `DSLPIDControl`, with a vertical loop that adapts to the growing hose load. Rates: physics 240 Hz, motor control 48 Hz, estimator and controller 24 Hz, new front reading 12 Hz.
6. **Scoring** (`scoring.py`). The wall is split into 5 cm cells. A cell of glass counts as cleaned when the 10 cm spray footprint passes over it while spraying inside the 0.25 to 0.35 m band. Coverage is cleaned glass cells / all reachable glass cells. A flight succeeds (for reporting) if it does not fail and coverage is at least 0.90.
7. **Search** (`nsga.py`). Each candidate setting flies the same 12 search walls. See [section 2.7](#27-the-search-nsga-ii-and-random-search).
8. **Validation and final test** (`validate.py`, `final_test.py`). Pareto-front settings are flown on 50 unseen validation walls to choose the final controllers, and those are flown once on the held-out test walls.

### 2.3 Controller states

| State | What the drone does |
|---|---|
| TAKEOFF | Lifts off to 10 cm. |
| ALIGN | Turns slowly left and right (a 30 degree yaw scan), fits a straight line to the wall readings, and turns to face the wall square. |
| CLIMB | Moves up to the next row, backing off a little from the wall with the spray off, and checks for ledges on the way. |
| SWEEP | Flies along the row at the sweep speed, holding the standoff with the PID and spraying. At a sill or hood it backs away by `sill_response`. |
| INSET | After passing a wall edge, comes back in onto the wall before the next row. |
| DONE | The top row is finished. The flight ends. |

There is also a recovery move: if the drone loses the wall for more than 1 s, it creeps forward towards any surface it can see and back inside the wall edges.

### 2.4 The 9 tuned settings

Ranges come from `BOUNDS` and hand-tuned values from `HAND_TUNED`, both in `code/src/wallsweep/controller.py` (also written to [`code/results/figures/tables/settings.csv`](code/results/figures/tables/settings.csv)).

| Setting | Meaning | Range | Hand-tuned |
|---|---|---|---|
| `standoff_kp` | PID proportional gain on the standoff error | 0.3 to 5.5 | 1.5 |
| `standoff_ki` | PID integral gain | 0.0 to 2.0 | 0.2 |
| `standoff_kd` | PID derivative gain | 0.0 to 0.5 | 0.1 |
| `sweep_speed` | Speed along a row (m/s) | 0.10 to 0.50 | 0.25 |
| `vertical_step` | Height between rows (m) | 0.04 to 0.09 | 0.08 |
| `sill_response` | Distance kept from a protrusion (m) | 0.15 to 0.28 | 0.20 |
| `yaw_trim_gain` | How much of the measured wall angle is corrected at each row end | 0.0 to 1.0 | 0.5 |
| `cmd_smoothing` | Smoothing of the velocity command (0 = none) | 0.0 to 0.8 | 0.3 |
| `height_gain_scale` | How much the standoff gains grow with height (hose load) | 0.0 to 0.5 | 0.2 |

The hand-tuned values were chosen by us by hand while flying development walls. No script reproduces the hand tuning itself; the values are fixed in `HAND_TUNED` and are flown as a baseline in validation and the final test.

### 2.5 Window-only spraying and wasted liquid

Every reported result (search, validation and final test) uses the controller as tuned: the spray is on throughout SWEEP rows while the standoff is in the band, over glass and wall alike. Spraying only on glass is not part of the tuned controller or of the reported results; tuning the controller with glass-only spraying is future work (section 11). The tools below are an additional study on top of the tuned settings.

The controller's spray flag is on during SWEEP rows, so by default liquid also lands on masonry between windows. We added a window detector (`WindowDetector` in `code/scripts/spray_gating.py`, with presets `perfect`, `good` and `poor` that differ in delay, missed windows and false alarms) that lets liquid reach the wall only while the drone is in front of glass. Wasted liquid is liquid sprayed onto non-glass surfaces. It is measured (as "liquid saved" by `spray_gating.py` and in the `fly_walls.py` printout) and can be painted red live with `--show-waste`. It is not part of the search objective or the score: the search optimizes coverage and time only, and gating only changes what is cleaned, not the score used for tuning.

### 2.6 Diverter valve or on/off spray

The spray jet pushes the drone away from the wall with a small force (0.003 N, `SPRAY_PUSH_N` in `world.py`) whenever it sprays. Two ways to spray only on glass behave differently:

- **Diverter valve** (used by `spray_gating.py` and `fly_walls.py --spray-glass-only`): the pump and jet stay on and a valve sends the liquid either to the nozzle or back, so the push on the drone does not change and the tuned controller sees the same forces it was tuned with.
- **On/off push** (`code/scripts/push_test.py`, mode `switch`): the jet turns on and off with the detector, so the push appears and disappears near window edges. `push_test.py` also flies mode `normal` (always on) and mode `control` (always on with the force scaled) to separate the effect of switching from the effect of force size.

The window detector is an assumed sensor with stated delay and error rates, not a model of a real glass sensor. We use the diverter valve model in this study because it keeps the flight dynamics identical to the tuned ones. Section 7.7 gives the commands for both studies.

### 2.7 The search: NSGA-II and random search

- Objectives, both minimized: minus the mean coverage over the 12 search flights, and the mean time / T_max over the 12 flights.
- Constraint: the number of failed flights out of 12 must be 0. pymoo ranks feasible settings first.
- NSGA-II: population 40, 41 generations (1,640 settings, 19,680 flights), SBX crossover (probability 0.9, eta 15), polynomial mutation (eta 20), duplicates removed, random first population (`make_nsga` in `nsga.py`).
- Random search: 1,640 settings drawn uniformly in the ranges, flown in batches of 40 so its log lines up with NSGA-II generations (`run_random` in `nsga.py`).
- Each run's Pareto front (`pareto.csv`) is the non-dominated set of all no-failure settings over the whole run.
- Validation (`validate.py`): every setting on the pooled Pareto fronts of seeds 0, 1 and 2 is flown on the 50 `val3` walls. NSGA-II gets three picks: **fast** (lowest time among zero-failure settings with coverage at least the hand-tuned coverage), **thorough** (highest coverage) and **balanced** (closest to perfect coverage at zero time after scaling both to 0..1). Random search gets one pick by the fast rule. Ties are broken by higher coverage, then by seed and candidate number (`choose` in `validate.py`).
- Final test (`final_test.py`): the picks and the hand-tuned setting are flown once on `test3` (100 walls, each at all three gust levels, 300 flights) and `harder2` (50 harder walls with strong gusts).

---

## 3. Repository layout

```
.
├── README.md                     this file
├── .github/workflows/ci.yml      Linux check on every push: install, hover, timing
└── code/                         the Python project (run every command from here)
    ├── pyproject.toml            dependencies and build settings
    ├── uv.lock                   exact pinned versions of every package
    ├── .python-version           3.12
    ├── README.md                 pointer to this file
    ├── src/wallsweep/            the package
    │   ├── world.py              facades, sensors, gusts, spray push, crash checks (PyBullet env)
    │   ├── conditions.py         fixed wall sets and per-wall seeds
    │   ├── hose.py               hose load and pull
    │   ├── estimator.py          Kalman filter for the wall distance
    │   ├── controller.py         sweep state machine, the 9 settings, ranges, hand-tuned values
    │   ├── adapter.py            velocity command to DSLPIDControl, load-aware height loop
    │   ├── drones.py             drone choice (Crazyflie or X500 scale model) and spray push
    │   ├── rounds.py             per round: search walls, search ranges, speed cap
    │   ├── quadpid.py            low-level flight controller for the X500 (any X-layout URDF)
    │   ├── assets/x500_s4.urdf   Holybro X500 (PX4 Gazebo model) as a 1:4 scale model
    │   ├── assets/x500_meshes/   its 3D look from PX4's model files (BSD-3-Clause, LICENSE.PX4)
    │   ├── scoring.py            glass coverage, time limit, failure, success
    │   ├── fly.py                one full flight
    │   ├── sim.py                minimal hover helper used by the smoke test
    │   ├── nsga.py               NSGA-II and random search, logging, resume
    │   ├── validate.py           validation run and the picks (choice.json)
    │   └── final_test.py         final test of the picks and the hand-tuned setting
    ├── scripts/
    │   ├── smoke_test.py         5 s hover, proves the install works
    │   ├── time_one_flight.py    times real flights, estimates a full search run
    │   ├── fly_walls.py          fly chosen walls, GUI with live green windows, maps, video
    │   ├── demo.py               world viewer with a scripted path (not the controller)
    │   ├── spray_gating.py       window-only spraying study (diverter valve)
    │   ├── push_test.py          on/off push study
    │   ├── reproduce_figures.py  report figures and tables from saved results
    │   ├── render_walls.py       picture of the three wall types for the report
    │   ├── drone_check.py        fixed settings on development walls, per wall type and gust
    │   ├── render_flight.py      one flight as an animated GIF and key frames, no window needed
    │   ├── convert_px4_meshes.py makes assets/x500_meshes from PX4's X500 model files (run once)
    │   ├── hpc/run_nsga.sbatch   Slurm job for one search run on a cluster
    │   └── aws/                  launch and manage cloud runs (cloud.sh), machine setup, S3 sync
    ├── notebooks/                empty
    └── results/
        ├── round2/               saved search runs (and validation, final test once run)
        ├── round2_*.log          console output of each search run
        └── figures/              figures and tables made by reproduce_figures.py
```

---

## 4. Requirements

| Item | Version / note |
|---|---|
| OS | macOS 26 on Apple Silicon (M4, tested), Ubuntu Linux x86_64 (GitHub Actions CI). `uv.lock` also covers Linux aarch64. A Slurm cluster works through `code/scripts/hpc/run_nsga.sbatch`. Windows is not tested. |
| Python | 3.12 (installed by uv; set in `code/.python-version` and `requires-python = ">=3.12,<3.13"`) |
| uv | 0.13.10 used locally, 0.9.7 in CI. Any recent uv works; with uv 0.13 a harmless warning about `uv-build` version appears. |
| PyBullet | 3.2.7 (built from source on macOS by `uv sync`, about a minute) |
| gym-pybullet-drones | 2.2.0, git commit `348b5c18a4bb770a48928b9d044decf77ca33302` of https://github.com/utiasDSL/gym-pybullet-drones |
| Other pinned packages | pymoo 0.6.2, numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, matplotlib 3.11.2, torch 2.15.0 (CPU build on Linux; only pulled in by gym-pybullet-drones). All 76 packages are pinned in `code/uv.lock`. |
| Hardware | CPU only, no GPU. Flights run in parallel, one per core. Memory use is small (the Slurm job asks for 16 GB for 32 workers). |
| Optional | `ffmpeg` for `fly_walls.py --record` videos (`brew install ffmpeg`). A display for `--gui`. |

Rough run times:

- One flight: about 3 to 4.5 s on one core of an Apple M4 for about 200 s of simulated flight (measured with `scripts/time_one_flight.py`).
- One full search run (19,680 flights): 2.4 to 4.1 h for NSGA-II and 2.9 to 5.3 h for random search across seeds 0 to 2 (sum of the `gen_s` column in each run's `generations.csv`).
- Validation: 28 min (NSGA-II, 2,650 flights) and 18 min (random search, 1,250 flights). Final test: 26 min (1,750 flights). All on a 10-core Apple M4 laptop (from the run logs, see sections 7.4 and 7.5).

---

## 5. Setup, step by step

1. **Install uv** (a Python package and environment manager):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh     # macOS or Linux
   # or on macOS: brew install uv
   ```

   Open a new terminal afterwards so `uv` is on your PATH, and check with `uv --version`.

2. **Clone the repository** and go into the project folder:

   ```bash
   git clone https://github.com/ravi1-7/msml642-wall-sweep-drone.git
   cd msml642-wall-sweep-drone
   git checkout v1.0
   cd code
   ```

3. **Install Python 3.12 and every pinned package** into `code/.venv`:

   ```bash
   uv sync --locked
   ```

4. **macOS only: clear the hidden flag on the package link.** On macOS the file `wallsweep.pth` in the virtual environment can get the "hidden" file flag, and Python 3.12 then skips it, so `import wallsweep` fails with `ModuleNotFoundError`. Clear the flag (and do it again after every `uv sync`):

   ```bash
   chflags nohidden .venv/lib/python3.12/site-packages/wallsweep.pth
   ```

5. **Quick check that the install works:**

   ```bash
   uv run python scripts/smoke_test.py
   ```

   Expected: some `[INFO]` and `UserWarning` lines from gym-pybullet-drones and gymnasium, then `final position: [...]` and `last second height: mean ... m, max error ... cm`, with a mean within about 1 cm of 1.00 m. The drone holds 1 m.

All later commands are run from `code/`. If you activate the environment (`source .venv/bin/activate`), you can drop the `uv run` prefix.

---

## 6. Quick start

**Fly one wall with the hand-tuned settings, no window (prints coverage, time and failure):**

```bash
uv run python scripts/fly_walls.py --set search2 --index 0
```

**Watch the drone clean a wall, with window glass turning green live as it is cleaned (needs a display):**

```bash
uv run python scripts/fly_walls.py --set search2 --index 1 --gui
uv run python scripts/fly_walls.py --set search2 --index 6 --gui --spray-glass-only --show-waste
```

In the window: green trail = spraying inside the 25 to 35 cm band, red = spraying outside it, grey = spray off. Cleaned glass cells turn green. With `--spray-glass-only` the window detector gates the liquid, and `--show-waste` paints liquid on non-glass surfaces faint red. `--speed 8` plays 8 times faster than real time; `--camera fixed` holds the camera still.

**Fly the final tuned controller** (loads the saved picks from `code/results/round2/val3_*_s0-1-2/choice.json`):

```bash
uv run python scripts/fly_walls.py --set search2 --index 0 --gui --controller nsga     # NSGA-II fast pick
uv run python scripts/fly_walls.py --set search2 --index 0 --gui --controller random   # random search pick
```

**Look at the world only** (scripted path, not the controller):

```bash
uv run python scripts/demo.py --seed 5 --gust strong
```

---

## 7. Full reproduction

All commands run from `code/`. Seeds are fixed, so the same command on the same code gives the same flights. A search folder that already exists is resumed by the exact same command, not overwritten, and the run refuses to continue if the settings differ (see [section 8](#8-checkpoints-and-saved-results)). The repository already holds every run in `results/round2/`, so to rerun one from scratch pass `--out` with a new folder, for example `--out results/rerun/nsga_s0`.

**Which machine reproduces which run exactly.** The walls, gusts and sensor noise are drawn from seeds and are identical on every machine, but small floating-point differences between processor types make individual flights diverge after a while, so a flight is reproduced to the last digit only on the same kind of processor. The saved runs were made as follows:

| Saved run | Machine |
|---|---|
| Search seed 0, both methods | Apple Silicon Mac (M-series) |
| Search seed 1, both methods | Linux x86_64 (AWS EC2 `c7a.8xlarge`, AMD EPYC) |
| Search seed 2, both methods; validation; final test | Apple Silicon Mac (M4) |

On an Apple Silicon Mac, seed 0, seed 2, the validation and the final test reproduce exactly; seed 1 reproduces exactly on Linux x86_64. On any other machine the reruns give the same kind of result (similar hypervolume and fronts) but not identical flights. The figures and tables are rebuilt from the saved runs, so they are identical on every machine.

### 7.1 Hand-tuned baseline

There is no tuning to run: `HAND_TUNED` is fixed in `controller.py`. It is flown automatically as the reference in validation (7.4) and the final test (7.5). To fly it on the 12 search walls:

```bash
uv run python scripts/fly_walls.py --set search2 --index 0 1 2 3 4 5 6 7 8 9 10 11
```

Gust levels come from `SEARCH_WALLS` in `conditions.py` only when the search code flies the walls. `fly_walls.py` uses each wall's own drawn gust level unless you pass `--gust`.

### 7.2 Random search baseline

```bash
uv run python -m wallsweep.nsga --algo random --seed 0 2>&1 | tee -a results/round2_random_s0.log
uv run python -m wallsweep.nsga --algo random --seed 1 2>&1 | tee -a results/round2_random_s1.log
uv run python -m wallsweep.nsga --algo random --seed 2 2>&1 | tee -a results/round2_random_s2.log
```

Output per seed: `results/round2/random_s<seed>/` with `config.json`, `evaluations.csv`, `candidates.csv`, `generations.csv`, `pareto.csv` and `checkpoint.pkl`. Run time: about 3 to 5 h per seed (see section 4).

### 7.3 NSGA-II search

**Laptop:**

```bash
uv run python -m wallsweep.nsga --algo nsga --seed 0 2>&1 | tee -a results/round2_nsga_s0.log
uv run python -m wallsweep.nsga --algo nsga --seed 1 2>&1 | tee -a results/round2_nsga_s1.log
uv run python -m wallsweep.nsga --algo nsga --seed 2 2>&1 | tee -a results/round2_nsga_s2.log
```

Output: `results/round2/nsga_s<seed>/` with the same six files. Run time: about 2.5 to 4 h per seed. Use `--workers N` to limit the cores used. One line per generation shows the hypervolume and the best coverage and time.

**Short version to try it (seconds to minutes):**

```bash
uv run python -m wallsweep.nsga --algo nsga --seed 0 --pop 4 --gens 2 --out results/try_nsga
uv run python -m wallsweep.nsga --algo random --seed 0 --pop 4 --n 8 --out results/try_random
```

**Slurm cluster (headless, no display needed):** add your account and partition with `sbatch` options, then submit from `code/`:

```bash
mkdir -p results
ALGO=nsga SEED=0 sbatch --account=<your_allocation> --export=ALL scripts/hpc/run_nsga.sbatch
ALGO=random SEED=0 sbatch --account=<your_allocation> --export=ALL scripts/hpc/run_nsga.sbatch
```

The job installs uv if needed, runs `uv sync --locked` and the smoke test, then the search with one worker per allocated CPU (32 by default). Output goes to the same `results/round2/<algo>_s<seed>/` folder, the log to `results/round2_<algo>_s<seed>.log`, and Slurm's own output to `results/slurm-<jobid>.out`.

### 7.4 Validation on unseen walls (choosing the final controllers)

Needs the `pareto.csv` of seeds 0, 1 and 2 for the method:

```bash
uv run python -m wallsweep.validate --method nsga
uv run python -m wallsweep.validate --method random
```

Output: `results/round2/val3_nsga_s0-1-2/` and `results/round2/val3_random_s0-1-2/`, each with `flights.csv` (one row per flight), `summary.csv` (one row per setting), `config.json` and `choice.json` (the picks with their 9 settings). If your search runs are in another folder, add `--results <that folder>` (the same flag exists for `final_test` and `reproduce_figures.py`). With fewer seeds (for example `--seeds 2`) the folder is named `val3_provisional_...` and cannot be used by the final test. It flies (number of pooled front settings + 1) x 50 flights: 2,650 for NSGA-II and 1,250 for random search, which took 1,675 s and 1,069 s on a 10-core Apple M4 laptop (last progress line of `code/results/round2_val3_nsga.log` and `round2_val3_random.log`).

### 7.5 Final test on held-out walls

Run once, after 7.4:

```bash
uv run python -m wallsweep.final_test
```

Output: `results/round2/final_test/` with `flights.csv`, `summary.csv` (by set, gust level and wall type) and `config.json`. It flies 5 controllers x (300 `test3` + 50 `harder2`) = 1,750 flights. It took 1,577 s on a 10-core Apple M4 laptop (`code/results/round2_final_test.log`). The script refuses provisional validation runs. Use `--resume` to finish an interrupted test.

### 7.6 Every figure and table

```bash
uv run python scripts/reproduce_figures.py
```

Reads `results/round2/` and writes to `results/figures/` (seconds, no simulation). Every figure is written as a PNG and as a vector PDF; the report uses the PDFs. The picture of the three wall types is rendered separately (a few seconds, no flights):

```bash
uv run python scripts/render_walls.py
```

The state-machine diagram in the report is drawn in the report itself and has no script.

| Report figure or table | File | Made from |
|---|---|---|
| Hypervolume against flights flown, per method and seed (report Fig. 3) | `figures/hypervolume.png` | `round2/<algo>_s<seed>/generations.csv` |
| Hypervolume at 4,800 / 9,600 / 19,680 flights, settings with no failures | `figures/tables/search_summary.csv` | `generations.csv`, `candidates.csv` |
| The three wall types (report Fig. 1) | `figures/wall_types.png` | `render_walls.py`, walls 0 and 1 of `test3` and wall 2 of `harder2` |
| Front settings of all six runs on the `val3` walls (report Fig. 4) | `figures/validation.png` | `val3_*/summary.csv`, `val3_*/choice.json` |
| All Pareto-front settings | `figures/tables/pareto_fronts.csv` | `pareto.csv` |
| The validation picks | `figures/tables/val_picks.csv` | `val3_*/choice.json`, `summary.csv` |
| Final test by gust level: fail rate, coverage, mean time (report Fig. 5) | `figures/final_test.png` | `final_test/summary.csv` |
| Final test table (`test3` and `harder2`, overall and by wall type) | `figures/tables/final_test.csv` | `final_test/summary.csv` |
| The 9 settings: ranges, hand-tuned values, NSGA-II picks | `figures/tables/settings.csv` | `controller.py`, `val3_nsga_s0-1-2/choice.json` |

Parts whose inputs do not exist yet are skipped with a message. Use `--results` and `--out` to point at other folders.

### 7.7 Spray studies (optional)

Window-only spraying with a diverter valve, on the 50 `val3` walls, 5 detector seeds each:

```bash
uv run python scripts/spray_gating.py --settings hand_tuned nsga:s2:1362
```

On/off push against the diverter valve, 3 detector seeds each (needs the `val3` runs from 7.4: it first checks that its always-on flights reproduce the saved `val3` flights exactly, and stops if they do not):

```bash
uv run python scripts/push_test.py --settings hand_tuned
```

Settings are named `hand_tuned` or `<method>:s<seed>:<cand>`, a candidate from `results/round2/<method>_s<seed>/pareto.csv` (default `--results results/round2`). Add `--walls 0 1 2` for a short run. Outputs: `results/spray_gating.csv` and `.png` (plus position logs in `results/spray_gating_logs/`, about 0.3 MB per setting and wall), and `results/push_test.csv` and `.png`.

### 7.8 Third round (in progress): drone choice, new wall sets, cloud runs

The commands above reproduce the graded version and are unchanged. The third round adds:

**Drone choice.** The environment variable `WALLSWEEP_DRONE` picks the drone for every script: `cf2x` (default, the Crazyflie, as in rounds 1 and 2) or `x500`. The X500 is the Holybro X500 from PX4's open Gazebo model (2.06 kg, 0.25 m arms, 0.28 m propellers), simulated as a dynamically similar 1:4 scale model in the same facade world. Multiply distances by 4 and times and speeds by 2 for the full-size drone on a full-size building (facades 6.4 to 9.6 m, standoff 1.2 m). It is flown by `quadpid.py`, because the library's DSLPIDControl accepts only the Crazyflie. With the default `cf2x` every earlier flight is reproduced exactly.

**Spray push.** `WALLSWEEP_SPRAY_PUSH` sets the spray push in newtons (default 0.003; 0 switches it off).

Both choices are saved in every run's `config.json`, and a run refuses to resume under different ones.

**Drone check.** Fixed settings on 20 development walls of each wall type, at every gust level:

```bash
uv run python scripts/drone_check.py --drone x500
uv run python scripts/drone_check.py --drone cf2x
```

**New wall sets** (`conditions.py`): `search3` (18 walls, every wall type at every gust level, twice), `val4` (200), `test4` (900, each flown once at its own gust level) and `harder3` (150), plus the development set `dev3` (60) built the same way. Fin walls in these sets have horizontal fins only; the earlier sets keep their vertical fins, so earlier results are unchanged. `round3_flights("search")` and the other roles give the flights.

**Round-3 search** (Crazyflie; 18 balanced walls, sweep speed 0.10 to 0.80 m/s, speed cap 0.9 m/s; results in `results/round3/`):

```bash
uv run python -m wallsweep.nsga --round 3 --algo nsga --seed 0
uv run python -m wallsweep.nsga --round 3 --algo random --seed 0
```

Without `--round 3` the search is the graded round 2, unchanged.

**Watch a flight without the GUI:**

```bash
uv run python scripts/render_flight.py --drone x500 --set dev --index 9 --gust moderate
```

**Cloud runs.** `scripts/aws/cloud.sh` runs everything from your own computer with the AWS CLI. `init` writes the settings file `scripts/aws/cloud.env` (profile, region, role, bucket, git ref, drone, machine type), and `setup` creates the SSH key, security group and bucket. `launch <jobs file>` starts spot machines (Ubuntu 24.04, x86_64). Each one installs the project at the given git ref, runs its jobs one after another, copies the results to S3 every 5 minutes, and switches itself off. `status`, `ssh`, `log`, `fetch`, `relaunch` (unfinished jobs only, after spot interruptions) and `stop-all` manage the runs. A jobs file has one `<name> <command>` per line; see `scripts/aws/jobs/`. An interrupted search resumes to exactly the same results.

---

## 8. Checkpoints and saved results

In this project the "trained model" is a set of 9 numbers. Saved here:

| File | What it is |
|---|---|
| `code/src/wallsweep/controller.py` `HAND_TUNED` | The hand-tuned setting |
| `code/results/round2/<algo>_s<seed>/config.json` | The exact run settings: method, seed, population, generations, walls, ranges, git commit |
| `code/results/round2/<algo>_s<seed>/evaluations.csv` | Every flight: setting, wall, gust, coverage, time, failure, closest standoff |
| `code/results/round2/<algo>_s<seed>/candidates.csv` | Every setting tried, with its mean coverage, time and failures |
| `code/results/round2/<algo>_s<seed>/generations.csv` | One row per generation: hypervolume, front size, best values, run time |
| `code/results/round2/<algo>_s<seed>/pareto.csv` | The Pareto front: the best tuned settings of that run |
| `code/results/round2/<algo>_s<seed>/checkpoint.pkl` | Full search state; rerunning the same command resumes from it |
| `code/results/round2/val3_<method>_s0-1-2/choice.json` | The final picks (NSGA-II fast, balanced, thorough; random search pick), with their 9 settings |
| `code/results/round2/final_test/` | Final test flights and summary |
| `code/results/round2_<algo>_s<seed>.log` | Console output of each search run |

**Load a tuned setting in Python** (from `code/`):

```python
import csv
from wallsweep.conditions import conditions
from wallsweep.controller import Params
from wallsweep.fly import fly

row = next(r for r in csv.DictReader(open("results/round2/nsga_s2/pareto.csv")) if r["cand"] == "1362")
params = Params.from_vector([float(row[n]) for n in Params.names()])
flight = fly(params, conditions("search2", 0, "none"))
print(flight.score.coverage, flight.score.time, flight.score.failure)
```

From a validation pick: `p = json.load(open("results/round2/val3_nsga_s0-1-2/choice.json"))["picks"]["fast"]` and `Params.from_vector([p["params"][n] for n in Params.names()])`.

**Evaluate without rerunning the search:** the validation and final test read only `pareto.csv` and `choice.json`, so with the saved run folders you can go straight to 7.4, 7.5 and 7.6. `fly_walls.py --controller nsga` (or `random`) loads the picks from `choice.json` directly.

`checkpoint.pkl` is a Python pickle of the search state. Only load pickles you trust.

---

## 9. Seeds and experiment settings

| Item | Value | Set in |
|---|---|---|
| Search seed | 0, 1, 2 per method (`--seed`). Seeds pymoo's NSGA-II, or `np.random.default_rng(seed)` for random search | `code/src/wallsweep/nsga.py` |
| Wall, gust and sensor noise seeds | Per wall from `np.random.SeedSequence([set_code, index, stream])`, stream 0 facade, 1 gusts, 2 sensor noise, 3 wall type | `conditions.py` (`_seed`) |
| Gust level, glass dropout, hose weight, pump position | `np.random.default_rng([set_code, index, 642])` | `conditions.py` (`conditions`) |
| Window detector seed | `--detector-seed` (default 0) in `fly_walls.py`; `[wall, seed]` for seeds 0 to 4 in `spray_gating.py`, 0 to 2 in `push_test.py` | the scripts |
| Demo wall seed | `--seed` (default 0), also used for gusts and noise | `scripts/demo.py` |
| Population / generations | 40 / 41 (1,640 settings, 19,680 flights per run) | `nsga.py` defaults, saved in each `config.json` |
| Random search budget | 1,640 settings in batches of 40 | `nsga.py` (`--n`, `--pop`) |
| NSGA-II operators | SBX crossover p 0.9, eta 15; polynomial mutation eta 20; duplicates removed | `nsga.py` (`make_nsga`) |
| Hypervolume reference point | (minus coverage 0, time / T_max 1) | `nsga.py` (`HV_REF`) |
| The 9 parameter ranges | See [section 2.4](#24-the-9-tuned-settings) | `controller.py` (`BOUNDS`) |
| Standoff target / band | 0.30 m / 0.25 to 0.35 m | `controller.py`, `scoring.py` (`STANDOFF`, `BAND`) |
| Spray footprint / grid cell | 0.10 m / 0.05 m | `scoring.py` |
| Failure rule | Facade contact, ground contact after reaching 0.15 m, roll or pitch over 60 degrees, more than 1 m past the wall's sides, bottom or top or more than 1.5 m from the wall. Coverage 0 and time T_max on failure | `world.py` (`_check_failure`), `scoring.py` |
| Success (reporting) | No failure and coverage at least 0.90 | `scoring.py` |
| Search constraint | 0 failed flights out of 12 | `nsga.py` |
| Time limit T_max | Per wall: 1.3 x reference path length / 0.25 m/s + 2 s per row + 20 s, rows every 0.09 m | `scoring.py` (`time_limit`) |
| Gust levels | none 0 N; moderate 0.01 to 0.02 N; strong 0.03 to 0.05 N; 0.3 gusts/s, 0.5 to 2 s each | `world.py` (`GUST_LEVELS`) |
| Search walls | `search2`, 12 walls: 6 punched, 4 curtain, 2 curtain with fins; gusts 2 none, 4 moderate, 6 strong | `conditions.py` (`SEARCH_WALLS`, `SEARCH_TYPES`) |
| Validation walls | `val3`, 50 walls, wall type by index mod 3, each at its own drawn gust level | `conditions.py` |
| Test walls (held out) | `test3`, 100 walls x 3 gust levels = 300 flights; `harder2`, 50 harder walls, strong gusts | `conditions.py` |
| Disjoint sets | No wall seed appears in two sets (`check_disjoint()`) | `conditions.py` |
| Rates | Physics 240 Hz, motor control 48 Hz, controller 24 Hz, front range 12 Hz | `adapter.py` |
| Sensors and recovery | Forward ultrasound and recovery move on (`fly(..., ultrasound=True, recovery=True)`) | `fly.py` |

`fly_walls.py` and `demo.py` refuse the held-out sets (`val3`, `test3`, `harder2`) unless `--allow-heldout` is passed, so they are not flown by accident.

---

## 10. External files

Nothing outside this repository is needed. There are no datasets or pretrained models to download: every wall is generated from its seed, and every result is produced by the commands above. `uv sync` downloads the pinned Python packages, including gym-pybullet-drones from its GitHub commit.

Not included: flight videos and per-flight position logs from development (large, regenerable with `fly_walls.py --record` and `spray_gating.py`).

---

## 11. Known limitations and future work

- **Simulation only.** The drone, sensors, gusts, hose and spray push are models. Nothing has been flown on a real Crazyflie.
- **Strong gusts.** All 61 final test failures were facade contacts and 54 were in strong gusts. By controller state, 50 happened during SWEEP, 10 during CLIMB and 1 during INSET (`end_state` and `gust` columns of `code/results/round2/final_test/flights.csv`). Holding the standoff against strong gusts near protrusions is the main open problem.
- **Search walls vs unseen walls.** Every Pareto setting has zero failures on its 12 search walls by construction, but on `val3` 49 of 52 NSGA-II and 24 of 24 random search front settings failed at least once. Twelve search walls are too few to rule out rare failures; this is why validation picks from a pool and why the final test is run on separate walls.
- **Spray push model.** The jet's push is a constant 0.003 N while spraying. The on/off push study shows the effect of switching it, but the real force of a valve or pump cycling would need measurement.
- **Spray gating is not tuned for.** The search optimizes coverage and time with the spray always on during rows. Wasted liquid is measured but not penalized in the objective, and the window detector is assumed, not sensed.
- **Search speed limits reached.** Of the 52 NSGA-II front settings, 37 have `sweep_speed` of at least 0.48 m/s and 39 have `vertical_step` of at least 0.087 m, against upper limits of 0.5 m/s and 0.09 m (`figures/tables/pareto_fronts.csv`), so the fastest results are capped by the chosen ranges.
- **Hand tuning is not scripted.** The hand-tuned values were set by hand and are fixed in `controller.py`.
- **Future work:**
  - Widen the search ranges for `sweep_speed` and `vertical_step`, which the fastest settings reach.
  - Tune on more search walls per candidate, so rare failures show up during the search.
  - A full-size cleaning drone model in simulation, with the final controllers checked in a second simulator.
  - Ablation studies: spray push on and off, glass-only spraying with the push switching at window edges (`push_test.py` is a first step), and the ultrasound sensor and recovery move each switched off.
  - Tune the controller with glass-only spraying, a sensed window detector and wasted liquid as an objective.
  - Statistical tests on larger test sets and more search seeds.
  - Flights on hardware.

---

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'wallsweep'` on macOS | The `.pth` file got the hidden flag: `chflags nohidden .venv/lib/python3.12/site-packages/wallsweep.pth` (from `code/`). Repeat after each `uv sync`. Check with `ls -lO .venv/lib/python3.12/site-packages/wallsweep.pth` (no `hidden` shown). |
| PyBullet fails to build on macOS | `uv sync` passes `-Dfdopen=fdopen` to the build (set in `pyproject.toml`). Make sure Xcode command line tools are installed: `xcode-select --install`. |
| The GUI window does not open on macOS, or `--gui` hangs | Run from a normal Terminal (not over SSH), and run one GUI flight at a time. Closing the window stops the flight with a message. |
| Running on a cluster or a server with no display | Leave out `--gui`. The search, validation, final test and figures never open a window. `reproduce_figures.py` uses the Agg backend. |
| `--record` says ffmpeg is not installed | `brew install ffmpeg` (macOS) or `sudo apt install ffmpeg` (Linux). |
| `... has results but no checkpoint; use a new --out folder` | The output folder already has files from another run. Pick a new `--out`. |
| `... holds a different run` | Same `--out` with different settings. Pick a new `--out`. |
| `--set val3 is held out` | Intended. Add `--allow-heldout` only if you mean to fly held-out walls. |
| `warning: build_system.requires ... does not contain the current uv version` | Harmless with newer uv versions. |
| Many `[INFO] BaseAviary...` lines or `UserWarning: Box low's precision lowered` | Printed by gym-pybullet-drones and gymnasium on each new simulator; harmless. |
| `warning: VIRTUAL_ENV=... does not match the project environment` | Another virtual environment is active in your shell. Harmless; run `deactivate` or ignore it. |

---

## 13. Citation and acknowledgements

This project uses:

- **gym-pybullet-drones**: J. Panerati, H. Zheng, S. Zhou, J. Xu, A. Prorok, and A. P. Schoellig, "Learning to Fly: a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control," IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2021. https://github.com/utiasDSL/gym-pybullet-drones. We use its `CtrlAviary` environment, Crazyflie 2.x model and `DSLPIDControl`.
- **PyBullet**: E. Coumans and Y. Bai, "PyBullet, a Python module for physics simulation for games, robotics and machine learning," 2016 to 2021. https://pybullet.org
- **pymoo**: J. Blank and K. Deb, "pymoo: Multi-Objective Optimization in Python," IEEE Access, 8, 2020. Used for NSGA-II and the hypervolume.
- **NSGA-II**: K. Deb, A. Pratap, S. Agarwal, and T. Meyarivan, "A fast and elitist multiobjective genetic algorithm: NSGA-II," IEEE Transactions on Evolutionary Computation, 6(2), 2002.

The Crazyflie 2.1 is made by Bitcraze AB. The hose-fed cleaning setup follows commercial window-cleaning drones such as the Lucid Bots Sherpa.

To cite this project:

```
R. Parvatham and A. Kambhatla, "Sweep Controller for Window Cleaning with a Small Drone,"
MSML 642 course project, University of Maryland, 2026.
https://github.com/ravi1-7/msml642-wall-sweep-drone (tag v1.0)
```
