import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

from wallsweep.conditions import SEARCH_SET, SEARCH_WALLS, conditions
from wallsweep.controller import HAND_TUNED
from wallsweep.fly import fly
from wallsweep.nsga import _quiet

POP = 40
GENS = 41


def one(job) -> tuple[float, float]:
    index, gust = job
    t = time.perf_counter()
    f = fly(HAND_TUNED, conditions(SEARCH_SET, index, gust))
    return time.perf_counter() - t, f.score.time


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Time hand-tuned flights on the search walls and "
                                            "estimate a full search run.")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--walls", type=int, default=len(SEARCH_WALLS),
                   help="how many of the search walls to fly")
    a = p.parse_args()

    jobs = list(SEARCH_WALLS[: a.walls])
    total = POP * len(SEARCH_WALLS) * GENS

    single, sim_s = one(jobs[0])
    print(f"one flight ({SEARCH_SET}[{jobs[0][0]}], {jobs[0][1]} gusts): {sim_s:.0f} s simulated "
          f"in {single:.1f} s wall-clock")

    t = time.perf_counter()
    with ProcessPoolExecutor(a.workers, initializer=_quiet) as pool:
        out = list(pool.map(one, jobs))
    per_flight = (time.perf_counter() - t) / len(jobs)
    mean_single = sum(w for w, _ in out) / len(out)
    print(f"{len(jobs)} flights on {a.workers} workers: {per_flight:.2f} s per flight on average "
          f"({mean_single:.1f} s each on one core)")
    print(f"one full search run ({POP} x {len(SEARCH_WALLS)} walls x {GENS} generations = "
          f"{total:,} flights): ~{total * per_flight / 3600:.1f} h on {a.workers} workers")
