"""Third-round validation: fly every Pareto setting of every seed of one method on the val4
walls, and make one balanced pick per seed.

    uv run python -m wallsweep.validate3 --method nsga
    uv run python -m wallsweep.validate3 --method random
    uv run python -m wallsweep.validate3 --method nsga --seeds 0 1      # provisional

Settings flown: the Pareto settings of each seed (results/round3/<method>_s<seed>/pareto.csv)
and the two hand-tuned settings (HAND_TUNED and HAND_TUNED_R3) as references. Each is flown
once on every val4 wall at the wall's own gust level, with the third-round speed cap.

Pick per seed (the rule fixed before the runs): the pool is that seed's settings with no
failure on val4 (the fewest failures if none has zero); the pick is the pool setting closest to
perfect coverage at zero time, after scaling coverage and time / T_max to 0..1 within the pool;
ties go to higher coverage, then the lower candidate number. The hand-tuned settings take no
part in the pick.

Writes flights.csv, summary.csv, choice.json and config.json to
results/round3/val4_<method>_s<seeds> (val4_provisional_... for fewer than all seeds). An
interrupted run continues with --resume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pybullet

from wallsweep import drones
from wallsweep.conditions import ROUND3, conditions, set_size
from wallsweep.controller import HAND_TUNED, HAND_TUNED_R3, Params
from wallsweep.fly import fly
from wallsweep.nsga import _git_hash, _quiet
from wallsweep.rounds import ROUNDS
from wallsweep.validate import distances, select_pool

RND = ROUNDS[3]
VAL = ROUND3["val"]
NAMES = Params.names()
SEEDS = tuple(range(7))
HANDS = {"hand_tuned": HAND_TUNED, "hand_tuned_r3": HAND_TUNED_R3}

FLIGHT_FIELDS = (
    "setting", *NAMES, "set", "wall", "wall_type", "gust", "coverage", "raw_coverage", "time",
    "T_max", "time_ratio", "failure", "completed", "end_state", "min_standoff", "rms_standoff",
    "ledges", "run_s",
)
SUMMARY_FIELDS = (
    "setting", "seed", "cand", *NAMES, "train_coverage", "train_time_ratio", "train_fail",
    "val_flights", "val_fail", "val_coverage", "val_time_ratio", "val_time", "val_done", "status",
    "distance", "pick",
)
CONFIG_KEYS = ("method", "seeds", "provisional", "pareto_sha256", "set", "walls", "settings",
               "platform", "max_speed_xy")


def fly_one(job) -> dict:
    """One flight. job: (setting id, vector, set, wall index, gust). Third-round speed cap."""
    setting, x, set_name, index, gust = job
    cond = conditions(set_name, index, gust)
    base = {"setting": setting, **dict(zip(NAMES, map(float, x))), "set": set_name,
            "wall": index, "wall_type": cond.wall_type, "gust": gust}
    t0 = time.perf_counter()
    try:
        f = fly(Params.from_vector(x), cond, max_speed_xy=RND.max_speed_xy)
    except (pybullet.error, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        return {
            **base, "coverage": 0.0, "raw_coverage": 0.0, "time": math.nan, "T_max": math.nan,
            "time_ratio": 1.0, "failure": f"error:{type(e).__name__}:{e}", "completed": False,
            "end_state": "error", "min_standoff": None, "rms_standoff": None, "ledges": 0,
            "run_s": time.perf_counter() - t0,
        }
    s = f.score
    return {
        **base, "coverage": s.coverage, "raw_coverage": s.raw_coverage, "time": s.time,
        "T_max": s.T_max, "time_ratio": s.time / s.T_max, "failure": s.failure or "",
        "completed": f.completed, "end_state": f.end_state, "min_standoff": f.min_standoff,
        "rms_standoff": f.rms_standoff_error, "ledges": f.ledges_logged,
        "run_s": time.perf_counter() - t0,
    }


def fly_many(jobs: list, path: Path, workers: int | None, label: str) -> None:
    """Fly jobs in parallel, appending each flight to path as it lands (safe to interrupt)."""
    if not jobs:
        return
    print(f"flying {len(jobs)} {label} flights", flush=True)
    t0 = time.perf_counter()
    new = not path.exists()
    with ProcessPoolExecutor(workers, initializer=_quiet) as pool, \
            open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FLIGHT_FIELDS)
        if new:
            w.writeheader()
            fh.flush()
        futures = [pool.submit(fly_one, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            w.writerow(fut.result())
            fh.flush()
            if k % 200 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} flights, {time.perf_counter() - t0:.0f} s", flush=True)


def read_flights(path: Path) -> list[dict]:
    """Flights from path, first copy of each (setting, set, wall) only."""
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        raw = list(csv.DictReader(fh))
    seen, out = set(), []
    for r in raw:
        key = (r["setting"], r["set"], r["wall"])
        if key in seen:
            continue
        seen.add(key)
        out.append({**r, "wall": int(r["wall"]), "coverage": float(r["coverage"]),
                    "raw_coverage": float(r["raw_coverage"]),
                    "time": math.nan if r["time"] in ("", "nan") else float(r["time"]),
                    "time_ratio": float(r["time_ratio"]), "completed": r["completed"] == "True",
                    "min_standoff": (math.nan if r["min_standoff"] in ("", "None")
                                     else float(r["min_standoff"]))})
    return out


def load_settings(results: Path, method: str, seeds: list[int]) -> dict[str, dict]:
    settings = {name: {"x": [float(v) for v in p.to_vector()], "seed": None, "cand": None,
                       "train_coverage": None, "train_time_ratio": None, "train_fail": None}
                for name, p in HANDS.items()}
    for seed in seeds:
        with open(results / f"{method}_s{seed}" / "pareto.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                settings[f"s{seed}:{r['cand']}"] = {
                    "x": [float(r[n]) for n in NAMES], "seed": seed, "cand": int(r["cand"]),
                    "train_coverage": float(r["mean_coverage"]),
                    "train_time_ratio": float(r["f_time_ratio"]), "train_fail": int(r["n_fail"]),
                }
    return settings


def summarize(settings: dict, flights: list[dict], n_walls: int) -> list[dict]:
    by = defaultdict(list)
    for r in flights:
        by[r["setting"]].append(r)
    out = []
    for sid, s in settings.items():
        rows = by[sid]
        times = [r["time"] for r in rows if not math.isnan(r["time"])]
        out.append({
            "setting": sid, "seed": s["seed"], "cand": s["cand"], **dict(zip(NAMES, s["x"])),
            "train_coverage": s["train_coverage"], "train_time_ratio": s["train_time_ratio"],
            "train_fail": s["train_fail"], "val_flights": len(rows),
            "val_fail": sum(bool(r["failure"]) for r in rows),
            "val_coverage": float(np.mean([r["coverage"] for r in rows])) if rows else math.nan,
            "val_time_ratio": float(np.mean([r["time_ratio"] for r in rows])) if rows else math.nan,
            "val_time": float(np.mean(times)) if times else math.nan,
            "val_done": sum(r["completed"] for r in rows),
            "status": "reference" if s["seed"] is None else "", "distance": "", "pick": "",
        })
    missing = [s["setting"] for s in out if s["val_flights"] != n_walls]
    if missing:
        sys.exit(f"incomplete {VAL} flights for {len(missing)} settings; run again with --resume")
    return out


def pick_seed(cands: list[dict]) -> dict:
    """The balanced pick among one seed's settings (rule in the module description)."""
    branch, pool = select_pool(cands)
    dist = distances(pool)
    for s in cands:
        s["status"] = "pool" if s in pool else "failures"
        s["distance"] = dist.get(s["setting"], "")
    best = min(pool, key=lambda s: (dist[s["setting"]], -s["val_coverage"], s["cand"]))
    best["pick"] = "balanced"
    return {"setting": best["setting"], "seed": best["seed"], "cand": best["cand"],
            "params": {n: best[n] for n in NAMES}, "branch": branch, "pool_size": len(pool),
            "candidates": len(cands), "distance": dist[best["setting"]],
            **{k: best[k] for k in ("val_fail", "val_coverage", "val_time_ratio", "val_time",
                                    "val_done")}}


def report(summary: list[dict], picks: dict, n_walls: int) -> None:
    print(f"\n{'':<16}{'fail':>8}{'coverage':>10}{'t/T':>8}{'mean s':>8}  pool")
    for s in summary:
        if s["seed"] is None:
            print(f"{s['setting']:<16}{s['val_fail']:>4}/{n_walls:<3}{s['val_coverage']:>10.2%}"
                  f"{s['val_time_ratio']:>8.4f}{s['val_time']:>8.1f}  reference")
    for seed, p in picks.items():
        print(f"{seed + ' ' + p['setting']:<16}{p['val_fail']:>4}/{n_walls:<3}"
              f"{p['val_coverage']:>10.2%}{p['val_time_ratio']:>8.4f}{p['val_time']:>8.1f}  "
              f"{p['pool_size']}/{p['candidates']} ({p['branch']})")


def run(method: str, seeds: list[int], out: Path, workers: int | None, resume: bool,
        results: Path) -> dict:
    seeds = sorted(set(seeds))
    paretos = {s: results / f"{method}_s{s}" / "pareto.csv" for s in seeds}
    missing = [str(p) for p in paretos.values() if not p.exists()]
    if missing:
        sys.exit(f"not found: {', '.join(missing)}")
    provisional = seeds != list(SEEDS)
    if provisional != ("provisional" in out.name):
        sys.exit(f"{out}: a {'provisional' if provisional else 'final'} run must write to a folder "
                 f"whose name {'contains' if provisional else 'does not contain'} 'provisional'")
    settings = load_settings(results, method, seeds)
    walls = [(i, conditions(VAL, i).gust_level) for i in range(set_size(VAL))]
    config = {
        "round": 3, "method": method, "seeds": seeds, "provisional": provisional,
        "pareto_sha256": {str(k): hashlib.sha256(p.read_bytes()).hexdigest()
                          for k, p in paretos.items()},
        "set": VAL, "walls": [list(w) for w in walls], "settings": list(settings),
        "platform": drones.describe(), "max_speed_xy": RND.max_speed_xy, "git": _git_hash(),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    out.mkdir(parents=True, exist_ok=True)
    path, cfg_path = out / "flights.csv", out / "config.json"
    if path.exists():
        if not resume:
            sys.exit(f"{out} already has flights; pass --resume to continue it")
        saved = json.loads(cfg_path.read_text())
        diff = [k for k in CONFIG_KEYS if saved.get(k) != config[k]]
        if diff:
            sys.exit(f"{out} holds a different validation run (differs in {', '.join(diff)})")
    else:
        cfg_path.write_text(json.dumps(config, indent=2))

    done = {(r["setting"], r["wall"]) for r in read_flights(path)}
    jobs = [(sid, s["x"], VAL, i, g) for sid, s in settings.items() for i, g in walls
            if (sid, i) not in done]
    fly_many(jobs, path, workers, f"{VAL} ({len(settings)} settings x {len(walls)} walls)")

    summary = summarize(settings, read_flights(path), len(walls))
    picks = {f"s{seed}": pick_seed([s for s in summary if s["seed"] == seed]) for seed in seeds}
    choice = {"round": 3, "method": method, "seeds": seeds, "provisional": provisional,
              "rule": "balanced pick per seed", "picks": picks,
              "references": {s["setting"]: {k: s[k] for k in ("val_fail", "val_coverage",
                                                              "val_time_ratio", "val_time")}
                             for s in summary if s["seed"] is None}}
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)
    (out / "choice.json").write_text(json.dumps(choice, indent=2))
    report(summary, picks, len(walls))
    print(f"\nresults in {out}")
    return choice


def default_out(results: Path, method: str, seeds: list[int]) -> Path:
    seeds = sorted(set(seeds))
    tag = VAL if seeds == list(SEEDS) else f"{VAL}_provisional"
    return results / f"{tag}_{method}_s{'-'.join(map(str, seeds))}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=("nsga", "random"), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--results", default=RND.results, help="folder holding the search runs")
    ap.add_argument("--out", help="output folder (default: <results>/val4_<method>_s0-1-2-3-4-5-6)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    results = Path(a.results)
    out = Path(a.out) if a.out else default_out(results, a.method, a.seeds)
    run(a.method, a.seeds, out, a.workers, a.resume, results)
    return 0


if __name__ == "__main__":
    from wallsweep.validate3 import main as _main

    sys.exit(_main())
