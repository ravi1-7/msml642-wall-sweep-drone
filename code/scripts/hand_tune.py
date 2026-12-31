"""Hand-tuning baseline for the third round: tune one setting at a time, with a fixed budget.

    uv run python scripts/hand_tune.py
    uv run python scripts/hand_tune.py --out results/round3/hand_tune

The way an engineer tunes by hand, written down so anyone gets the same answer:

- Start from the old hand-tuned setting (HAND_TUNED in controller.py).
- Walls and scoring: the 18 third-round search walls, scored exactly as the search scores a
  setting (failures, mean coverage, mean time / T_max), so the hand tuner sees the same walls
  as NSGA-II and random search, with a far smaller budget.
- Pass 1: for each setting in ORDER (steadiness first, then speed), try 5 evenly spaced values
  across its third-round range, keep the others fixed, and keep the best value by RULE.
- Pass 2: for each setting in the same order, try the current value plus and minus half of the
  pass-1 spacing (clipped to the range) and keep the best by RULE.
- RULE: settings with no failure beat settings with failures (fewest failures if none has
  zero); then the highest mean coverage, where coverage within COVERAGE_TIE counts as equal;
  then the lowest mean time / T_max. The current value wins exact ties.
- Budget: 1 + 9 x 5 + 9 x 2 = 64 settings at most, 1,152 flights (values already flown are
  not flown again).

Never uses validation or test walls. Writes trials.csv (every setting flown) and choice.json
(the final setting) to --out.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ORDER = ("standoff_kp", "standoff_kd", "standoff_ki", "cmd_smoothing", "yaw_trim_gain",
         "height_gain_scale", "sill_response", "vertical_step", "sweep_speed")
POINTS = 5
COVERAGE_TIE = 0.005


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/round3/hand_tune")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)

    from wallsweep import drones
    from wallsweep.controller import BOUNDS_R3, HAND_TUNED
    from wallsweep.nsga import _git_hash, _quiet, evaluate
    from wallsweep.rounds import ROUNDS

    rnd = ROUNDS[3]
    names = list(BOUNDS_R3)
    out = Path(a.out)
    if (out / "choice.json").exists():
        sys.exit(f"{out} already holds a finished tuning; use a new --out folder")
    out.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple, dict] = {}
    log: list[dict] = []

    def key(x) -> tuple:
        return tuple(round(float(v), 6) for v in x)

    def fly_all(X, step: str, pool) -> list[dict]:
        new = [x for x in X if key(x) not in seen]
        new = list({key(x): x for x in new}.values())
        if new:
            _, _, summaries, _ = evaluate(np.array(new), pool, rnd)
            for x, s in zip(new, summaries):
                row = {"trial": len(log), "step": step, **dict(zip(names, map(float, x))),
                       "n_fail": s["n_fail"], "mean_coverage": s["mean_coverage"],
                       "mean_time_ratio": s["f_time_ratio"], "mean_time": s["mean_time"]}
                seen[key(x)] = row
                log.append(row)
        return [seen[key(x)] for x in X]

    def pick(rows: list[dict]) -> dict:
        """RULE; rows[0] is the current setting and wins exact ties."""
        least = min(r["n_fail"] for r in rows)
        pool = [r for r in rows if r["n_fail"] == least]
        best_cov = max(r["mean_coverage"] for r in pool)
        pool = [r for r in pool if r["mean_coverage"] >= best_cov - COVERAGE_TIE]
        return min(pool, key=lambda r: r["mean_time_ratio"])  # min keeps the first on ties

    x = HAND_TUNED.to_vector().astype(float)
    with ProcessPoolExecutor(a.workers, initializer=_quiet) as pool:
        cur = fly_all([x], "start", pool)[0]
        print(f"start: fail {cur['n_fail']}, coverage {cur['mean_coverage']:.4f}, "
              f"t/T {cur['mean_time_ratio']:.4f}")
        for p in (1, 2):
            for name in ORDER:
                j = names.index(name)
                lo, hi = BOUNDS_R3[name]
                spacing = (hi - lo) / (POINTS - 1)
                values = np.round(np.linspace(lo, hi, POINTS) if p == 1
                                  else np.clip([x[j] - spacing / 2, x[j] + spacing / 2], lo, hi), 6)
                X = [x] + [np.where(np.arange(len(x)) == j, v, x) for v in values]
                rows = fly_all(X, f"pass{p}:{name}", pool)
                cur = pick(rows)
                x = np.array([cur[n] for n in names])
                print(f"pass {p} {name:<18} -> {x[j]:.4f}  fail {cur['n_fail']}, coverage "
                      f"{cur['mean_coverage']:.4f}, t/T {cur['mean_time_ratio']:.4f}  "
                      f"({len(log)} settings flown)")

    with open(out / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    choice = {"setting": dict(zip(names, map(float, x))), "n_fail": cur["n_fail"],
              "mean_coverage": cur["mean_coverage"], "mean_time_ratio": cur["mean_time_ratio"],
              "settings_flown": len(log), "flights": len(log) * len(rnd.search_walls),
              "walls": f"{rnd.search_set} ({len(rnd.search_walls)})", "order": ORDER,
              "points": POINTS, "coverage_tie": COVERAGE_TIE, "platform": drones.describe(),
              "git": _git_hash()}
    (out / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(f"done: {len(log)} settings, {choice['flights']} flights; results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
