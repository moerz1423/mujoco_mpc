#!/usr/bin/env python3
"""Runs a grid of planner_benchmark experiments described by a JSON config.

Usage (from the repository root):
    python experiments/run.py experiments/configs/smoke.json [--force]

Each run writes one CSV with the cost of every simulation step to
results/<config name>/runs/. The JSON summary line of every run is appended
to results/<config name>/summary.jsonl, and meta.json records the config,
git commit and hardware. Existing runs are skipped unless --force is given,
so an interrupted grid can simply be restarted.

Runs are executed one after another on purpose: running them in parallel
would distort the measured planning times.
"""

import argparse
import datetime
import itertools
import json
import pathlib
import platform
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

# Command-line flags of planner_benchmark that a config may set.
FLAGS = ["task", "planner", "horizon", "samples", "seed", "init_noise",
         "threads", "steps_per_plan", "duration"]


def git(*args):
  try:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.strip()
  except (subprocess.CalledProcessError, FileNotFoundError):
    return "unknown"


def hardware():
  info = {"platform": platform.platform(), "machine": platform.machine()}
  if sys.platform == "darwin":
    for key, name in [("cpu", "machdep.cpu.brand_string"),
                      ("cores", "hw.ncpu")]:
      try:
        info[key] = subprocess.run(["sysctl", "-n", name], capture_output=True,
                                   text=True, check=True).stdout.strip()
      except (subprocess.CalledProcessError, FileNotFoundError):
        pass
  else:
    info["cpu"] = platform.processor()
  return info


def run_id(params):
  """File name for one run, e.g. Cartpole__planner=ilqg__seed=0."""
  parts = [str(params["task"]).replace(" ", "_")]
  for key in FLAGS[1:]:
    if key in params and params[key] is not None:
      parts.append(f"{key}={params[key]}")
  return "__".join(parts)


def expand(config):
  """All parameter combinations of config['grid'] merged with config['fixed']."""
  grid = config.get("grid", {})
  keys = list(grid)
  for values in itertools.product(*(grid[k] for k in keys)):
    params = dict(config.get("fixed", {}))
    params.update(zip(keys, values))
    unknown = set(params) - set(FLAGS)
    if unknown:
      sys.exit(f"Unknown parameter(s) in config: {sorted(unknown)}")
    yield params


def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("config", type=pathlib.Path)
  parser.add_argument("--force", action="store_true",
                      help="re-run experiments whose CSV already exists")
  args = parser.parse_args()

  config = json.loads(args.config.read_text())
  name = config.get("name", args.config.stem)
  binary = REPO / config.get("binary", "build-release/bin/planner_benchmark")
  if not binary.exists():
    sys.exit(f"Benchmark binary not found: {binary}")

  out_dir = REPO / "results" / name
  runs_dir = out_dir / "runs"
  runs_dir.mkdir(parents=True, exist_ok=True)

  meta = {
      "config_file": str(args.config),
      "config": config,
      "git_commit": git("rev-parse", "HEAD"),
      "git_dirty": git("status", "--porcelain", "--untracked-files=no") != "",
      "hardware": hardware(),
      "started": datetime.datetime.now().isoformat(timespec="seconds"),
  }
  (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
  if meta["git_dirty"]:
    print("WARNING: uncommitted changes in tracked files; commit before final "
          "runs so that results match a commit.")

  all_params = list(expand(config))
  with open(out_dir / "summary.jsonl", "a") as summary:
    for n, params in enumerate(all_params, 1):
      rid = run_id(params)
      csv_path = runs_dir / f"{rid}.csv"
      if csv_path.exists() and not args.force:
        print(f"[{n}/{len(all_params)}] skip (exists) {rid}")
        continue
      cmd = [str(binary), f"--out={csv_path}"]
      cmd += [f"--{k}={v}" for k, v in params.items() if v is not None]
      print(f"[{n}/{len(all_params)}] {rid}", flush=True)
      result = subprocess.run(cmd, capture_output=True, text=True)
      if result.returncode != 0:
        print(result.stdout + result.stderr)
        sys.exit(f"Run failed: {' '.join(cmd)}")
      line = json.loads(result.stdout.strip().splitlines()[-1])
      line["run_id"] = rid
      line["init_noise"] = params.get("init_noise", 0)
      summary.write(json.dumps(line) + "\n")
      summary.flush()

  print(f"Done. Results in {out_dir.relative_to(REPO)}")


if __name__ == "__main__":
  main()
