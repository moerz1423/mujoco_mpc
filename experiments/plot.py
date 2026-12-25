#!/usr/bin/env python3
"""Turns the CSV logs of one experiment into figures and a summary table.

Usage (from the repository root):
    python experiments/plot.py results/smoke
    python experiments/plot.py results/sweep --kind sweep --x samples

--kind curves (default): cost over simulated time, one panel per task, one
    line per configuration; mean over seeds with a band of +/- 1 std.
--kind sweep: mean cost per run against a parameter (--x), one panel per
    task, one line per planner; mean over seeds with +/- 1 std error bars.

Always writes summary_table.csv and summary_table.md: for every
configuration the number of seeds, mean +/- std of the average cost per step,
and the mean planning time per iteration.
"""

import argparse
import collections
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PLANNER_ORDER = ["sampling", "gradient", "ilqg"]
PLANNER_LABEL = {"sampling": "Predictive sampling", "gradient": "Gradient",
                 "ilqg": "iLQG"}
PLANNER_COLOR = {"sampling": "#1b7837", "gradient": "#2166ac",
                 "ilqg": "#b2182b"}


def load_run(path):
  meta, rows = {}, []
  with open(path) as f:
    for line in f:
      if line.startswith("#"):
        key, _, value = line[1:].strip().partition("=")
        meta[key] = value
      else:
        break
    reader = csv.DictReader([line] + f.readlines())
    for row in reader:
      rows.append((float(row["time"]), float(row["cost"])))
  data = np.array(rows)
  meta["time"], meta["cost"] = data[:, 0], data[:, 1]
  for key in ["horizon", "init_noise", "mean_cost", "mean_plan_ms", "duration"]:
    meta[key] = float(meta[key])
  for key in ["samples", "seed", "threads", "steps_per_plan"]:
    meta[key] = int(meta[key])
  return meta


def config_key(run):
  """Everything that defines a configuration except the seed."""
  return (run["task"], run["planner"], run["horizon"], run["samples"],
          run["init_noise"], run["threads"], run["steps_per_plan"],
          run["duration"])


def label(run, varying):
  text = PLANNER_LABEL.get(run["planner"], run["planner"])
  extras = [f"{k}={run[k]:g}" for k in ["horizon", "samples"]
            if k in varying and (k != "samples" or run["planner"] == "sampling")]
  return text + (f" ({', '.join(extras)})" if extras else "")


def planner_rank(name):
  return PLANNER_ORDER.index(name) if name in PLANNER_ORDER else len(PLANNER_ORDER)


def write_table(groups, out_dir):
  header = ["task", "planner", "horizon", "samples", "init_noise", "n_seeds",
            "mean_cost", "std_cost", "mean_plan_ms"]
  rows = []
  for key, runs in sorted(groups.items(),
                          key=lambda kv: (kv[0][0], planner_rank(kv[0][1]),
                                          kv[0][2:])):
    costs = np.array([r["mean_cost"] for r in runs])
    plan = np.array([r["mean_plan_ms"] for r in runs])
    rows.append([key[0], key[1], key[2], key[3], key[4], len(runs),
                 costs.mean(), costs.std(ddof=1) if len(runs) > 1 else 0.0,
                 plan.mean()])
  with open(out_dir / "summary_table.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)
  with open(out_dir / "summary_table.md", "w") as f:
    f.write("| " + " | ".join(header) + " |\n")
    f.write("|" + "---|" * len(header) + "\n")
    for r in rows:
      f.write("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v)
                                for v in r) + " |\n")
  print((out_dir / "summary_table.md").read_text())


def panels(tasks):
  fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3.4),
                           squeeze=False)
  return fig, dict(zip(tasks, axes[0]))


def plot_curves(groups, varying, args):
  tasks = sorted({k[0] for k in groups})
  fig, axes = panels(tasks)
  for key, runs in sorted(groups.items(),
                          key=lambda kv: (planner_rank(kv[0][1]), kv[0][2:])):
    n = min(len(r["cost"]) for r in runs)
    costs = np.stack([r["cost"][:n] for r in runs])
    t = runs[0]["time"][:n]
    step = max(1, n // 1000)  # thin out for plotting
    mean, std = costs.mean(0)[::step], costs.std(0)[::step]
    ax = axes[key[0]]
    color = PLANNER_COLOR.get(key[1]) if len(groups) <= 3 * len(tasks) else None
    line, = ax.plot(t[::step], mean, lw=1.2, color=color,
                    label=f"{label(runs[0], varying)}, n={len(runs)}")
    if len(runs) > 1:
      ax.fill_between(t[::step], mean - std, mean + std, alpha=0.2,
                      color=line.get_color(), lw=0)
  for task, ax in axes.items():
    ax.set_title(task)
    ax.set_xlabel("simulated time [s]")
    ax.set_ylabel("cost per step")
    if args.logy:
      ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
  fig.suptitle("Cost over time (mean ± 1 std over seeds)", fontsize=10)
  return fig


def plot_sweep(groups, args):
  tasks = sorted({k[0] for k in groups})
  fig, axes = panels(tasks)
  series = collections.defaultdict(list)  # (task, planner) -> [(x, costs)]
  for runs in groups.values():
    r = runs[0]
    series[(r["task"], r["planner"])].append(
        (r[args.x], [x["mean_cost"] for x in runs]))
  for (task, planner), points in sorted(series.items(),
                                        key=lambda kv: planner_rank(kv[0][1])):
    points.sort()
    xs = np.array([p[0] for p in points], dtype=float)
    means = np.array([np.mean(p[1]) for p in points])
    stds = np.array([np.std(p[1], ddof=1) if len(p[1]) > 1 else 0
                     for p in points])
    n = min(len(p[1]) for p in points)
    axes[task].errorbar(xs, means, yerr=stds, marker="o", ms=3, capsize=2,
                        color=PLANNER_COLOR.get(planner),
                        label=f"{PLANNER_LABEL.get(planner, planner)}, n={n}")
  for task, ax in axes.items():
    ax.set_title(task)
    ax.set_xlabel(args.x)
    ax.set_ylabel("average cost per step")
    if args.x == "samples":
      ax.set_xscale("log", base=2)
    if args.logy:
      ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
  fig.suptitle(f"Average cost against {args.x} (mean ± 1 std over seeds)",
               fontsize=10)
  return fig


def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("results", type=pathlib.Path,
                      help="experiment folder, e.g. results/smoke")
  parser.add_argument("--kind", choices=["curves", "sweep"], default="curves")
  parser.add_argument("--x", default="samples",
                      choices=["samples", "horizon", "init_noise"],
                      help="parameter on the x axis for --kind sweep")
  parser.add_argument("--logy", action="store_true", help="log-scale cost axis")
  args = parser.parse_args()

  runs = [load_run(p) for p in sorted((args.results / "runs").glob("*.csv"))]
  if not runs:
    raise SystemExit(f"No runs found in {args.results / 'runs'}")
  groups = collections.defaultdict(list)
  for run in runs:
    groups[config_key(run)].append(run)
  varying = {k for k in ["horizon", "samples"]
             if len({r[k] for r in runs}) > 1}

  write_table(groups, args.results)
  fig = (plot_curves(groups, varying, args) if args.kind == "curves"
         else plot_sweep(groups, args))
  fig.tight_layout()
  stem = args.results / (f"{args.kind}" + (f"_{args.x}" if args.kind == "sweep"
                                           else ""))
  for ext in ["png", "pdf"]:
    fig.savefig(f"{stem}.{ext}", dpi=200)
  print(f"Wrote {stem}.png and {stem}.pdf")


if __name__ == "__main__":
  main()
