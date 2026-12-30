"""Go/no-go check for a drone: fly fixed settings on the development walls of every wall type,
at every gust level, and report failures, coverage, time and time in the standoff band.

    uv run python scripts/drone_check.py --drone x500
    uv run python scripts/drone_check.py --drone cf2x          # the same walls on the Crazyflie

Walls: dev3, the development set built like the third-round sets (no vertical fins): the first
--walls walls of each type (punched, curtain, curtain with horizontal fins), each flown at none,
moderate and strong gusts. --old flies the round-2 development sets instead (dev, dev_curtain,
dev_curtain_harder, with vertical fins). Development sets only, so nothing here touches the
held-out walls. Writes results/drone_check/<drone>/flights.csv and
prints one row per wall type and gust level.

The proposed "go" rule for a drone: no failure in calm or moderate air, and at least 90% of the
spraying time inside the 25-35 cm standoff band (scaled for a scale-model drone), on every wall
type.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

GUSTS = ("none", "moderate", "strong")
OLD_SETS = (("dev", "punched"), ("dev_curtain", "curtain"), ("dev_curtain_harder", "curtain_fins"))
KINDS = ("punched", "curtain", "curtain_fins")
FIELDS = ("drone", "set", "wall_type", "wall", "gust", "failure", "completed", "coverage",
          "time", "T_max", "time_ratio", "in_band", "min_standoff", "rms_standoff")


def _init(drone: str) -> None:
    os.environ["WALLSWEEP_DRONE"] = drone
    import warnings

    warnings.filterwarnings("ignore")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)


def job(args):
    drone, set_name, kind, index, gust, x = args
    from wallsweep.conditions import conditions
    from wallsweep.controller import Params
    from wallsweep.fly import fly

    f = fly(Params.from_vector(x), conditions(set_name, index, gust))
    s = f.score
    return {
        "drone": drone, "set": set_name, "wall_type": kind, "wall": index, "gust": gust,
        "failure": s.failure or "", "completed": f.completed, "coverage": s.coverage,
        "time": s.time, "T_max": s.T_max, "time_ratio": s.time / s.T_max,
        "in_band": f.in_band_fraction, "min_standoff": f.min_standoff,
        "rms_standoff": f.rms_standoff_error,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drone", default="x500")
    ap.add_argument("--walls", type=int, default=20, help="walls per wall type")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="results/drone_check")
    ap.add_argument("--old", action="store_true", help="round-2 development sets (vertical fins)")
    a = ap.parse_args(argv)

    os.environ["WALLSWEEP_DRONE"] = a.drone
    from wallsweep.controller import HAND_TUNED
    from wallsweep.drones import describe

    print(describe())
    x = HAND_TUNED.to_vector().tolist()
    if a.old:
        walls = [(s, k, i) for s, k in OLD_SETS for i in range(a.walls)]
    else:
        from wallsweep.conditions import set_size, wall_type

        walls = [("dev3", k, i) for k in KINDS
                 for i in [j for j in range(set_size("dev3")) if wall_type("dev3", j) == k][:a.walls]]
    jobs = [(a.drone, s, k, i, g, x) for s, k, i in walls for g in GUSTS]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.drone,)) as pool:
        rows = list(pool.map(job, jobs, chunksize=2))

    out = Path(a.out) / (a.drone + ("_old" if a.old else ""))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "flights.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"{'wall type':<14}{'gust':<10}{'fail':>6}{'coverage':>10}{'time/T':>8}{'in band':>9}")
    go = True
    for kind in KINDS:
        for g in GUSTS:
            rs = [r for r in rows if r["wall_type"] == kind and r["gust"] == g]
            fail = sum(bool(r["failure"]) for r in rs)
            band = [r["in_band"] for r in rs if r["in_band"] is not None]
            cov = sum(r["coverage"] for r in rs) / len(rs)
            tr = sum(r["time_ratio"] for r in rs) / len(rs)
            ib = sum(band) / len(band) if band else float("nan")
            print(f"{kind:<14}{g:<10}{fail:>3}/{len(rs):<3}{cov:>9.1%}{tr:>8.2f}{ib:>9.1%}")
            if g != "strong" and fail:
                go = False
            if not ib >= 0.90:
                go = False
    print(f"results in {out / 'flights.csv'}")
    print("GO" if go else "NO-GO (by the proposed rule)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
