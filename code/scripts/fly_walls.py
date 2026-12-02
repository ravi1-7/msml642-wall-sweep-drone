"""Fly the sweep controller on chosen walls and print the scores.

Examples (from the code/ folder):
    uv run python scripts/fly_walls.py                          # hand-tuned settings, 5 training walls
    uv run python scripts/fly_walls.py --set dev_val --index 0 1 2  # old validation walls at their own gusts
    uv run python scripts/fly_walls.py --set train --index 4 --gust strong --gui   # watch a flight
    uv run python scripts/fly_walls.py --gui --speed 8          # watch all 5, 8x faster than real time
    uv run python scripts/fly_walls.py --set train --index 4 --gust strong --change sill_response=0.28
    uv run python scripts/fly_walls.py --maps results/maps      # also save cleaned/missed glass maps
    uv run python scripts/fly_walls.py --set train --index 4 --gust strong --gui --spray-glass-only --detector poor
"""

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from demo import add_heldout_flag, camera, check_heldout

from wallsweep.adapter import PID_HZ, SWEEP_HZ
from wallsweep.conditions import SETS, conditions, training_flights
from wallsweep.controller import HAND_TUNED
from wallsweep.fly import fly
from wallsweep.scoring import CELL_M, FOOTPRINT_M, Scorer

DETECTORS = ("perfect", "good", "poor")
GREEN = (0.1, 0.75, 0.2, 1.0)
RED = (0.9, 0.1, 0.1, 0.35)
SQUARE_GAP_M = 0.003


def surface_front(facade, cmap):
    vv, zz = np.meshgrid(cmap.v_centers, cmap.z_centers)
    front = np.full(vv.shape, np.inf)
    for b in facade.boxes:
        (cu, cv, cz), (hu, hv, hz) = b.center, b.half
        inside = (np.abs(vv - cv) <= hv) & (np.abs(zz - cz) <= hz)
        front = np.where(inside, np.minimum(front, cu - hu), front)
    return front


class Viewer:
    """Draws the flight in the simulator window and keeps it to `speed` x real time.

    Trail: green while spraying inside the 25-35 cm band, red while spraying outside it,
    grey with the spray off. The label shows the controller state, the distances and the share
    of glass cleaned so far. Cleaned glass cells are painted green on the glass, from a display
    only Scorer that is not the official score. With `detector`, a WindowDetector gates the
    liquid reaching the wall (the spray push stays on): only gated spray cleans glass, and
    liquid that lands on non-glass surfaces is painted faint red.
    Drawing is the slow part, so the trail is drawn 8 times and the label 4 times per second of
    flight, and the squares are painted once per row, merged into strips."""

    def __init__(self, cond, speed, detector=None, seed=0):
        self.facade, self.speed = cond.facade, speed
        self.last = None
        self.label = None
        self.start = None
        self.n = 0
        self.scorer = Scorer(cond.facade)
        self.front = surface_front(cond.facade, self.scorer.map)
        self.drawn = np.zeros_like(self.scorer.cleaned)
        self.wasted = np.zeros_like(self.scorer.cleaned)
        self.wasted_drawn = np.zeros_like(self.scorer.cleaned)
        self.shapes = {}
        self.state = None
        self.detector = None
        if detector is not None:
            from spray_gating import WindowDetector

            self.detector = WindowDetector.preset(detector, cond.facade, seed=seed)
        self.prev = None
        self.liquid_always = 0.0
        self.liquid_gated = 0.0

    @property
    def coverage(self):
        n = self.scorer.n_cleanable
        return int(self.scorer.cleaned.sum()) / n if n else 0.0

    def footprint(self, v, z):
        h = FOOTPRINT_M / 2
        s = self.scorer
        i0 = max(math.floor((z - h) / CELL_M), 0)
        i1 = min(math.ceil((z + h) / CELL_M), s.n_z)
        j0 = max(math.floor((v - h - s.map.v_min) / CELL_M), 0)
        j1 = min(math.ceil((v + h - s.map.v_min) / CELL_M), s.n_v)
        return slice(i0, max(i1, i0)), slice(j0, max(j1, j0))

    def track(self, env, t):
        if self.detector is None:
            self.scorer.update(env, t)
            return
        spraying = bool(env.spraying) and env.failure is None
        _, v, z = self.facade.to_local(env.pos[0])
        _, vv, vz = self.facade.to_local(env.vel[0])
        pv, pz = (v, z) if self.prev is None else self.prev
        self.detector.step(t - 1.0 / PID_HZ, (pv + v) / 2, (pz + z) / 2, vv, vz)
        glass = self.detector.step(t, v, z, vv, vz)
        self.prev = (v, z)
        valve = spraying and glass
        self.liquid_always += spraying / SWEEP_HZ
        self.liquid_gated += valve / SWEEP_HZ
        gated = SimpleNamespace(pos=env.pos, spraying=valve, failure=env.failure, failure_time=env.failure_time)
        self.scorer.update(gated, t)
        if valve:
            rows, cols = self.footprint(v, z)
            self.wasted[rows, cols] |= ~self.scorer.cleanable[rows, cols] & np.isfinite(self.front[rows, cols])

    def strips(self, cells):
        m = self.scorer.map
        out = {}
        for i in np.flatnonzero(cells.any(axis=1)):
            j = np.flatnonzero(cells[i])
            cut = np.flatnonzero((np.diff(j) > 1) | (np.diff(self.front[i, j]) != 0)) + 1
            for run in np.split(j, cut):
                u = self.front[i, run[0]] - SQUARE_GAP_M
                out.setdefault(len(run), []).append([u, m.v_centers[run].mean(), m.z_centers[i]])
        return out

    def paint(self, cells, color, cid):
        import pybullet as p

        quat = p.getQuaternionFromEuler([0, 0, self.facade.yaw])
        for n, local in self.strips(cells).items():
            if (color, n) not in self.shapes:
                self.shapes[color, n] = p.createVisualShape(
                    p.GEOM_BOX, halfExtents=[0.001, n * CELL_M / 2, CELL_M / 2], rgbaColor=list(color),
                    physicsClientId=cid)
            world = self.facade.to_world(np.array(local).T).T
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=self.shapes[color, n],
                              baseOrientation=quat, batchPositions=world.tolist(), physicsClientId=cid)

    def __call__(self, env, t, a, est):
        import pybullet as p

        cid = env.CLIENT
        if self.start is None:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
            target, _, dist, yaw, pitch = camera(self.facade)
            p.resetDebugVisualizerCamera(dist, yaw, pitch, target.tolist(), physicsClientId=cid)
            self.start = time.perf_counter()
        self.track(env, t)
        if a.done or (self.state is not None and a.state != self.state):
            self.paint(self.scorer.cleaned & ~self.drawn, GREEN, cid)
            self.drawn |= self.scorer.cleaned
            self.paint(self.wasted & ~self.wasted_drawn, RED, cid)
            self.wasted_drawn |= self.wasted
        self.state = a.state
        self.n += 1
        if self.n % 3:
            return
        pos = env.pos[0].tolist()
        standoff = -float(self.facade.to_local(env.pos[0])[0])
        if a.spraying:
            color = [0, 0.7, 0] if 0.25 <= standoff <= 0.35 else [0.9, 0, 0]
        else:
            color = [0.5, 0.5, 0.5]
        if self.last is not None:
            p.addUserDebugLine(self.last, pos, color, 3, physicsClientId=cid)
        self.last = pos
        wall = "-" if est.wall is None else f"{100 * est.wall:.0f}"
        text = (f"{a.state.value}  true {100 * standoff:.0f} cm  estimate {wall} cm  t {t:.0f} s"
                f"  glass {100 * self.coverage:.0f}%")
        if self.n % 6 == 0:
            kw = {"replaceItemUniqueId": self.label} if self.label is not None else {}
            self.label = p.addUserDebugText(text, [pos[0], pos[1], pos[2] + 0.25], [0, 0, 0], 1.2,
                                            physicsClientId=cid, **kw)
        ahead = t / self.speed - (time.perf_counter() - self.start)
        if ahead > 0:
            time.sleep(ahead)


def one(args):
    cond, gui, maps, params, speed, detector, seed = args
    t0 = time.perf_counter()
    viewer = Viewer(cond, speed, detector, seed) if gui else None
    f = fly(params, cond, gui=gui, trace=maps is not None, on_sweep_step=viewer)
    if maps is not None:
        save_map(cond, f, maps)
    return cond, f, time.perf_counter() - t0, viewer


def save_map(cond, f, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f.scorer.save_map(folder / f"{cond.set}_{cond.index}_{cond.gust_level}.png")
    f.scorer = None  # not needed back in the main process


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=list(SETS), help="fly walls from this set instead of the training walls")
    ap.add_argument("--index", type=int, nargs="+", default=[0], help="wall numbers within --set")
    ap.add_argument("--gust", choices=["none", "moderate", "strong"], help="override the gust level")
    ap.add_argument("--gui", action="store_true", help="watch the flight (one wall at a time)")
    ap.add_argument("--maps", help="folder for glass maps (cleaned green, missed red)")
    ap.add_argument("--workers", type=int, default=None, help="parallel flights (default: all cores)")
    ap.add_argument("--speed", type=float, default=4.0, help="with --gui: times faster than real time")
    ap.add_argument("--change", nargs="+", default=[], metavar="NAME=VALUE",
                    help="change hand-tuned settings, e.g. sill_response=0.28 sweep_speed=0.4")
    ap.add_argument("--spray-glass-only", action="store_true",
                    help="with --gui: a window detector gates the liquid (the spray push stays on); "
                         "liquid on non-glass shows red and liquid saved is printed")
    ap.add_argument("--detector", choices=DETECTORS, default="good",
                    help="with --spray-glass-only: detector error preset from spray_gating.py")
    ap.add_argument("--detector-seed", type=int, default=0, help="with --spray-glass-only: detector random seed")
    add_heldout_flag(ap)
    a = ap.parse_args()
    check_heldout(ap, a)
    if a.spray_glass_only and not a.gui:
        ap.error("--spray-glass-only needs --gui")

    params = replace(HAND_TUNED, **{k: float(v) for k, v in (c.split("=") for c in a.change)})
    if a.change:
        print("settings:", ", ".join(f"{k}={v:g}" for k, v in zip(params.names(), params.to_vector())))

    conds = [conditions(a.set, i, a.gust) for i in a.index] if a.set else training_flights()
    detector = a.detector if a.spray_glass_only else None
    jobs = [(c, a.gui, a.maps, params, a.speed, detector, a.detector_seed) for c in conds]
    if a.gui:
        import pybullet

        results = []
        for j in jobs:
            try:
                results.append(one(j))
            except pybullet.error:
                print("The simulator window was closed, so the flight stopped.")
                break
        if not results:
            return 0
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(one, jobs))

    print(f"{'wall':<18}{'gusts':<10}{'coverage':>9}{'time':>8}{'T_max':>8}{'done':>6}"
          f"{'in band':>9}{'rms cm':>8}{'min cm':>8}  failure / end state   run s")
    for c, f, secs, _ in results:
        s = f.score
        band = "-" if f.in_band_fraction is None else f"{f.in_band_fraction:.0%}"
        rms = "-" if f.rms_standoff_error is None else f"{100 * f.rms_standoff_error:.1f}"
        mn = "-" if f.min_standoff is None else f"{100 * f.min_standoff:.1f}"
        print(f"{c.set + '[' + str(c.index) + ']':<18}{c.gust_level:<10}{s.raw_coverage:>9.1%}{s.time:>8.1f}"
              f"{s.T_max:>8.1f}{'yes' if f.completed else 'no':>6}{band:>9}{rms:>8}{mn:>8}  "
              f"{(s.failure or '-') + ' / ' + f.end_state:<21}{secs:>6.1f}")
    ok = [f for _, f, _, _ in results]
    print(f"mean coverage {sum(f.score.coverage for f in ok) / len(ok):.1%} "
          f"(failed flights count 0), mean time {sum(f.score.time for f in ok) / len(ok):.1f} s, "
          f"failures {sum(f.score.failure is not None for f in ok)}/{len(ok)}")
    gated = [(c, v) for c, _, _, v in results if v is not None and v.detector is not None]
    if gated:
        print(f"\nspray glass only: detector {a.detector}, seed {a.detector_seed}, "
              f"viewer sampled at {SWEEP_HZ} Hz (the score above is unchanged)")
        print(f"{'wall':<18}{'liquid always s':>16}{'gated s':>9}{'saved':>8}{'gated coverage':>16}")
        for c, v in gated:
            saved = 1 - v.liquid_gated / v.liquid_always if v.liquid_always else math.nan
            print(f"{c.set + '[' + str(c.index) + ']':<18}{v.liquid_always:>16.1f}{v.liquid_gated:>9.1f}"
                  f"{saved:>8.1%}{v.coverage:>16.1%}")


if __name__ == "__main__":
    sys.exit(main())
