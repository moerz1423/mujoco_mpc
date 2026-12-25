# A7 experiments: predictive sampling vs. gradient descent vs. iLQG

Course project (Intelligent Robots, FH Technikum Wien) based on
T. Howell et al., "Predictive Sampling: Real-time Behaviour Synthesis with
MuJoCo", 2022 (arXiv:2212.00541), using the authors' code
(google-deepmind/mujoco_mpc, upstream commit `ff572a2`).

## Changes to the upstream code

Run `git diff ff572a2` for the full list. In short:

- **Build fixes** for Apple Silicon, Apple Clang 21 and CMake 4
  (`CMakeLists.txt`, `cmake/MpcOptions.cmake`).
- **Optional seed for predictive sampling**
  (`mjpc/planners/sampling/planner.{h,cc}`). When the `<numeric>` field
  `sampling_seed` is set to a value >= 0, the sampling noise depends only on
  the seed, the planning time and the candidate index, so a run can be repeated
  exactly, also with several threads. Without it, the planner behaves as
  before.
- **New headless benchmark** `mjpc/planner_benchmark.cc` (new target in
  `mjpc/CMakeLists.txt`), based on `mjpc/testspeed.cc`.
- **Experiment scripts** in this folder.

## Build

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j 8 --target planner_benchmark mjpc
```

## Python environment (plots only)

```sh
python3 -m venv experiments/.venv
experiments/.venv/bin/pip install -r experiments/requirements.txt
```

## Running experiments

All commands are run from the repository root.

```sh
# 1. run every combination listed in a config (skips runs that already exist)
experiments/.venv/bin/python experiments/run.py experiments/configs/smoke.json

# 2. figures and summary table
experiments/.venv/bin/python experiments/plot.py results/smoke                    # cost over time
experiments/.venv/bin/python experiments/plot.py results/sweep_samples --kind sweep --x samples
experiments/.venv/bin/python experiments/plot.py results/sweep_horizon --kind sweep --x horizon
```

| Config | Purpose |
|---|---|
| `configs/smoke.json` | Quick check: Cartpole, 3 planners, 3 seeds (about 30 s) |
| `configs/reproduction.json` | Reproduction: 3 tasks x 3 planners, task defaults, 5 seeds |
| `configs/sweep_horizon.json` | Analysis: planning horizon for all planners |
| `configs/sweep_samples.json` | Analysis: number of samples for predictive sampling |

Output per experiment, in `results/<name>/`:

- `runs/*.csv`: one file per run. The header lines (`# key=value`) record the
  full configuration and summary values; then the cost of every simulation
  step and the planning time of every planning iteration.
- `summary.jsonl`: one summary line per run, appended as the runs finish.
- `meta.json`: config, git commit, whether the working tree had uncommitted
  changes, and hardware.
- `summary_table.{csv,md}`, `curves.{png,pdf}` or `sweep_<x>.{png,pdf}`:
  produced by `plot.py`.

## Running the benchmark directly

```sh
build-release/bin/planner_benchmark --task=Cartpole --planner=ilqg \
    --horizon=1.0 --seed=0 --init_noise=0.1 --duration=10 --out=run.csv
```

| Flag | Meaning (default) |
|---|---|
| `--task` | Task name as in the GUI, e.g. `Cartpole`, `Acrobot`, `Swimmer` |
| `--planner` | `sampling`, `gradient` or `ilqg` (task default) |
| `--horizon` | Planning horizon in seconds (task default) |
| `--samples` | Sampled trajectories for predictive sampling, max 128 (task default) |
| `--seed` | Seed for the sampling noise and the initial-state noise (0) |
| `--init_noise` | Std. dev. of noise on the initial joint velocities (0) |
| `--threads` | Planner threads (4) |
| `--steps_per_plan` | Physics steps between planning iterations (4) |
| `--duration` | Simulated time in seconds (10) |
| `--out` | CSV output path (none) |

## How the benchmark works, and what that means for the results

- **Synchronous planning:** the simulation pauses while the planner runs. Every
  planner gets one planning iteration every `steps_per_plan` physics steps, no
  matter how long that iteration takes. This makes runs repeatable and
  independent of the machine's load, but it is *not* real time: a slower
  planner is not penalised for being slow. The planning time per iteration is
  therefore logged separately (`plan_ms`), so that results can also be compared
  at equal compute time.
- **Seeds:** gradient descent and iLQG contain no randomness. Different seeds
  only give different results for them when `--init_noise` > 0, which
  randomises the initial state. With `--init_noise=0`, all seeds of these two
  planners give identical runs.
- **Cost:** the task's total cost (as shown in the GUI) after every physics
  step; `mean_cost` is its average over the run.
