"""Third-round final test: fly the 14 balanced picks (one per seed per method) and the two
hand-tuned settings once on the held-out walls.

    uv run python -m wallsweep.final_test3

Settings: HAND_TUNED, HAND_TUNED_R3, and the balanced pick of each seed from
results/round3/val4_nsga_s0-1-2-3-4-5-6/choice.json and val4_random_s0-1-2-3-4-5-6/choice.json
(both must be final, not provisional). Walls: every test4 wall (900) and every harder3 wall
(150), each at its own gust level, with the third-round speed cap: 1,050 flights per setting.
The final test is flown once; --resume only finishes an interrupted run. Writes flights.csv,
summary.csv and config.json to results/round3/final_test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from wallsweep import drones
from wallsweep.conditions import GUST_LEVELS, ROUND3, WALL_TYPES, conditions, set_size
from wallsweep.final_test import group_row
from wallsweep.nsga import _git_hash
from wallsweep.validate3 import HANDS, NAMES, RND, SEEDS, VAL, default_out, fly_many, read_flights

SETS = (ROUND3["test"], ROUND3["harder"])
METHODS = ("nsga", "random")
SUMMARY_FIELDS = (
    "controller", "method", "seed", "setting", "set", "wall_type", "gust", "flights", "fail",
    "coverage", "coverage_no_crash", "time_ratio", "time", "done", "min_standoff",
)
CONFIG_KEYS = ("controllers", "settings", "choices_sha256", "sets", "platform", "max_speed_xy")


def load_controllers(results: Path) -> tuple[dict, dict, dict]:
    """controller -> setting id, setting id -> vector, method -> choice.json path."""
    names = {h: h for h in HANDS}
    vectors = {h: [float(v) for v in p.to_vector()] for h, p in HANDS.items()}
    paths = {}
    for m in METHODS:
        path = default_out(results, m, list(SEEDS)) / "choice.json"
        if not path.exists():
            sys.exit(f"not found: {path}")
        choice = json.loads(path.read_text())
        if choice.get("provisional", True) or choice.get("round") != 3:
            sys.exit(f"{path} is not a final third-round validation")
        paths[m] = path
        for seed in SEEDS:
            p = choice["picks"][f"s{seed}"]
            sid = f"{m}:{p['setting']}"
            names[f"{m}_s{seed}"] = sid
            vectors[sid] = [float(p["params"][n]) for n in NAMES]
    return names, vectors, paths


def summarize(names: dict, flights: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for r in flights:
        by[(r["setting"], r["set"])].append(r)
    out = []
    for controller, setting in names.items():
        method, _, seed = controller.rpartition("_s") if controller not in HANDS else (
            controller, "", "")
        for set_name in SETS:
            rows = by[(setting, set_name)]
            groups = [("all", "all", rows)]
            groups += [("all", g, [r for r in rows if r["gust"] == g]) for g in GUST_LEVELS]
            groups += [(t, "all", [r for r in rows if r["wall_type"] == t]) for t in WALL_TYPES]
            for t, g, sel in groups:
                if sel:
                    out.append({"method": method, "seed": seed,
                                **group_row(controller, setting, set_name, g, sel, t)})
    return out


def report(names: dict, summary: list[dict]) -> None:
    for set_name in SETS:
        print(f"\n{set_name} ({set_size(set_name)} flights per setting)")
        print(f"{'controller':<15}{'fail':>9}{'coverage':>10}{'t/T':>8}{'mean s':>8}")
        for controller in names:
            s = next(r for r in summary if r["controller"] == controller and r["set"] == set_name
                     and r["gust"] == "all" and r["wall_type"] == "all")
            print(f"{controller:<15}{s['fail']:>4}/{s['flights']:<4}{s['coverage']:>10.2%}"
                  f"{s['time_ratio']:>8.4f}{s['time']:>8.1f}")


def run(results: Path, out: Path, workers: int | None, resume: bool) -> None:
    names, vectors, paths = load_controllers(results)
    walls = [(s, i, conditions(s, i).gust_level) for s in SETS for i in range(set_size(s))]
    config = {
        "round": 3, "controllers": names,
        "settings": {k: dict(zip(NAMES, v)) for k, v in vectors.items()},
        "choices": {m: str(p) for m, p in paths.items()},
        "choices_sha256": {m: hashlib.sha256(p.read_bytes()).hexdigest() for m, p in paths.items()},
        "sets": {s: set_size(s) for s in SETS}, "validation_set": VAL,
        "platform": drones.describe(), "max_speed_xy": RND.max_speed_xy, "git": _git_hash(),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    out.mkdir(parents=True, exist_ok=True)
    path, cfg_path = out / "flights.csv", out / "config.json"
    if path.exists():
        if not resume:
            sys.exit(f"{out} already has flights; the final test is flown once "
                     "(pass --resume only to finish an interrupted run)")
        saved = json.loads(cfg_path.read_text())
        diff = [k for k in CONFIG_KEYS if saved.get(k) != config[k]]
        if diff:
            sys.exit(f"{out} holds a different final test (differs in {', '.join(diff)})")
    else:
        cfg_path.write_text(json.dumps(config, indent=2))

    done = {(r["setting"], r["set"], r["wall"]) for r in read_flights(path)}
    jobs = [(sid, x, s, i, g) for sid, x in vectors.items() for s, i, g in walls
            if (sid, s, i) not in done]
    fly_many(jobs, path, workers, f"final test ({len(vectors)} settings x {len(walls)} walls)")

    flights = read_flights(path)
    expected = len(vectors) * len(walls)
    if len(flights) != expected:
        sys.exit(f"{len(flights)} of {expected} final test flights recorded; run again with --resume")
    summary = summarize(names, flights)
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)
    report(names, summary)
    print(f"\nresults in {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=RND.results, help="folder holding the validation runs")
    ap.add_argument("--out", help="output folder (default: <results>/final_test)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    results = Path(a.results)
    run(results, Path(a.out) if a.out else results / "final_test", a.workers, a.resume)
    return 0


if __name__ == "__main__":
    from wallsweep.final_test3 import main as _main

    sys.exit(_main())
