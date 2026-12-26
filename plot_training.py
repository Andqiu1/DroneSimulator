"""Draw the learning curves from a training run.

    python plot_training.py                             # reads logs/hover/progress.csv
    python plot_training.py --run-name myrun
    python plot_training.py --run-name exact brake windy  # a run followed by its --resume continuations (lessons)

Saves logs/<run-name>/training.png. You can run it while training is still going.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed
import matplotlib.pyplot as plt

PANELS = (
    ("rollout/ep_rew_mean", "Reward per episode", "higher is better; a perfect hover scores about 2400"),
    ("rollout/ep_len_mean", "Episode length (steps)", "1200 = survived the whole 20 seconds"),
    ("rollout/crash_rate", "Crash rate", "share of recent episodes that ended in a crash"),
    ("rollout/final_distance", "Distance from target at the end (m)", "includes the wobble from exploration noise"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", nargs="+", default=["hover"], help="one run, or a run and its continuations")
    args = parser.parse_args()

    folder = Path("logs") / args.run_name[0]
    rows, starts = [], []  # starts: (millions of steps, name) where each run begins
    for name in args.run_name:
        log = Path("logs") / name / "progress.csv"
        if not log.is_file():
            parser.error(f"there is no run called {name}: {log} is not there (train.py --run-name {name} writes it)")
        with open(log, newline="") as f:
            run = [row for row in csv.DictReader(f) if row.get("time/total_timesteps")]
        if not run:  # (the file is made when training starts, and filled in at the end of its first round)
            parser.error(f"{log} has nothing in it yet: the run has only just started. Try again in a minute")
        starts.append((float(run[0]["time/total_timesteps"]) / 1e6, name))
        rows += run

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for axis, (column, title, note) in zip(axes.flat, PANELS):
        points = [(float(r["time/total_timesteps"]) / 1e6, float(r[column])) for r in rows if r.get(column)]
        axis.plot(*zip(*points), color="#2f6fde", linewidth=2)
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=20)
        axis.text(0.0, 1.02, note, transform=axis.transAxes, va="bottom", fontsize=8, color="#666666")
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        if len(starts) > 1:  # several lessons: mark where each one begins
            for at, name in starts:
                axis.axvline(at, color="#999999", linewidth=1, linestyle=":")
                axis.annotate(name, (at, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 4),
                              textcoords="offset points", fontsize=8, color="#666666")  # fmt: skip
    for axis in axes[1]:
        axis.set_xlabel("training steps (millions)")
    figure.tight_layout()
    out = folder / "training.png"
    figure.savefig(out, dpi=120)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
