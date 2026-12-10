"""Fly the sweep controller on chosen walls and print the scores.

Examples (from the code/ folder):
    uv run python scripts/fly_walls.py                          # hand-tuned settings, 5 training walls
    uv run python scripts/fly_walls.py --set dev_val --index 0 1 2  # old validation walls at their own gusts
    uv run python scripts/fly_walls.py --set train --index 4 --gust strong --gui   # watch a flight
    uv run python scripts/fly_walls.py --gui --speed 8          # watch all 5, 8x faster than real time
    uv run python scripts/fly_walls.py --set train --index 4 --gust strong --change sill_response=0.28
    uv run python scripts/fly_walls.py --maps results/maps      # also save cleaned/missed glass maps
    uv run python scripts/fly_walls.py --set train --index 4 --gust strong --gui --spray-glass-only --detector poor
    uv run python scripts/fly_walls.py --set train --index 4 --gust strong --gui --spray-glass-only --show-waste
    uv run python scripts/fly_walls.py --set train --index 0 --gui --controller nsga --record results/videos/nsga.mp4
    uv run python scripts/fly_walls.py --set train --index 0 --gui --camera fixed
"""

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from demo import add_heldout_flag, check_heldout

from wallsweep.adapter import PID_HZ, SWEEP_HZ
from wallsweep.conditions import SETS, VAL_SET, conditions, training_flights
from wallsweep.controller import HAND_TUNED, Params
from wallsweep.fly import fly
from wallsweep.scoring import CELL_M, FOOTPRINT_M, Scorer

DETECTORS = ("perfect", "good", "poor")
GREEN = (0.1, 0.75, 0.2, 1.0)
RED = (0.9, 0.1, 0.1, 0.35)
SQUARE_GAP_M = 0.003
RESULTS = Path(__file__).resolve().parents[1] / "results" / "round2"
CHOICES = {"nsga": (f"{VAL_SET}_nsga_s0-1-2", "fast", "NSGA fast"), "random": (f"{VAL_SET}_random_s0-1-2", "pick", "random search")}
FOLLOW_DIST_M = 1.4
FOLLOW_YAW_DEG = 20.0
FOLLOW_PITCH_DEG = -10.0
FOLLOW_TAU_S = 0.5
FIXED_PITCH_DEG = -5.0
VIDEO_SIZE = "--width=1280 --height=720"
COMMAND_TIMEOUT_S = 120.0
VIEW_W_PER_M = 3.44
VIEW_H_PER_M = 1.93
LABEL_LEFT = 0.3
LABEL_UP = 0.38
LABEL_NEAR = 0.6


def load_controller(name):
    if name == "hand":
        return HAND_TUNED, "hand-tuned"
    folder, pick, label = CHOICES[name]
    path = RESULTS / folder / "choice.json"
    if not path.exists():
        sys.exit(f"{path} not found")
    choice = json.loads(path.read_text())
    if choice.get("provisional", True):
        sys.exit(f"{path} is provisional; use the pooled seeds 0, 1 and 2 run")
    p = choice["picks"].get(pick)
    if p is None:
        sys.exit(f"{path} has no '{pick}' pick")
    return Params.from_vector([p["params"][n] for n in Params.names()]), f"{label} {p['setting']}"


def big_window():
    import pybullet as p

    connect = p.connect

    def wrapped(mode, *args, **kw):
        if mode != p.GUI or args:
            return connect(mode, *args, **kw)
        kw.setdefault("options", VIDEO_SIZE)
        cid = connect(mode, *args, **kw)
        p.setTimeOut(COMMAND_TIMEOUT_S, physicsClientId=cid)
        return cid

    p.connect = wrapped


def label_spot(cid):
    import pybullet as p

    cam = p.getDebugVisualizerCamera(physicsClientId=cid)
    fwd = np.array(cam[5]) / np.linalg.norm(cam[5])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    dist, target = cam[10], np.array(cam[11])
    depth = dist * (1 - LABEL_NEAR)
    spot = target - fwd * dist * LABEL_NEAR - right * LABEL_LEFT * VIEW_W_PER_M * depth + up * LABEL_UP * VIEW_H_PER_M * depth
    return spot.tolist()


def head_on_yaw(facade):
    d = -facade.outward_normal
    return float(np.degrees(np.arctan2(-d[0], d[1])))


def fixed_camera(facade):
    target = facade.to_world([0, 0, facade.height / 2])
    dist = max(facade.width / (0.7 * VIEW_W_PER_M), facade.height / (0.75 * VIEW_H_PER_M))
    return target, dist, head_on_yaw(facade), FIXED_PITCH_DEG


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
    liquid that lands on non-glass surfaces is painted faint red when `show_waste` is set.
    Every square is created hidden (alpha 0) in one batched call before the flight and is only
    recoloured as its cell is cleaned, so green follows the drone live. Drawing is the slow part,
    so the trail is drawn 8 times and the label 4 times per second of flight."""

    def __init__(self, cond, speed, detector=None, seed=0, show_waste=False, name="", view="follow", record=None):
        self.facade, self.speed = cond.facade, speed
        self.name, self.view, self.record = name, view, record
        self.focus = None
        self.log = None
        self.last = None
        self.label = None
        self.start = None
        self.n = 0
        self.scorer = Scorer(cond.facade)
        self.front = surface_front(cond.facade, self.scorer.map)
        self.drawn = np.zeros_like(self.scorer.cleaned)
        self.wasted = np.zeros_like(self.scorer.cleaned)
        self.wasted_drawn = np.zeros_like(self.scorer.cleaned)
        self.ids = None
        self.waste_ids = None
        self.setup_s = 0.0
        self.paint_s = 0.0
        self.paint_max = 0.0
        self.updates = 0
        self.squares = 0
        self.detector = None
        if detector is not None:
            from spray_gating import WindowDetector

            self.detector = WindowDetector.preset(detector, cond.facade, seed=seed)
        self.prev = None
        self.liquid_always = 0.0
        self.liquid_gated = 0.0
        self.show_waste = show_waste and self.detector is not None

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

    def hidden_squares(self, cells, color, cid):
        import pybullet as p

        ids = np.full(cells.shape, -1, dtype=int)
        i, j = np.nonzero(cells)
        if len(i) == 0:
            return ids
        m = self.scorer.map
        local = np.stack([self.front[i, j] - SQUARE_GAP_M, m.v_centers[j], m.z_centers[i]])
        world = self.facade.to_world(local).T
        shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.001, CELL_M / 2, CELL_M / 2],
                                    rgbaColor=[*color[:3], 0.0], physicsClientId=cid)
        quat = p.getQuaternionFromEuler([0, 0, self.facade.yaw])
        bodies = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=shape,
                                   baseOrientation=quat, batchPositions=world.tolist(), physicsClientId=cid)
        ids[i, j] = np.atleast_1d(bodies)
        self.squares += len(i)
        return ids

    def setup(self, cid):
        import pybullet as p

        t0 = time.perf_counter()
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=cid)
        self.ids = self.hidden_squares(self.scorer.cleanable, GREEN, cid)
        if self.show_waste:
            self.waste_ids = self.hidden_squares(~self.scorer.cleanable & np.isfinite(self.front), RED, cid)
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=cid)
        self.setup_s = time.perf_counter() - t0

    def recolor(self, new, ids, color, cid):
        import pybullet as p

        for b in ids[new]:
            if b >= 0:
                p.changeVisualShape(int(b), -1, rgbaColor=list(color), physicsClientId=cid)

    def paint(self, cid):
        t0 = time.perf_counter()
        new = self.scorer.cleaned & ~self.drawn
        if new.any():
            self.recolor(new, self.ids, GREEN, cid)
            self.drawn |= new
        if self.waste_ids is not None:
            new = self.wasted & ~self.wasted_drawn
            if new.any():
                self.recolor(new, self.waste_ids, RED, cid)
                self.wasted_drawn |= new
        dt = time.perf_counter() - t0
        self.paint_s += dt
        self.paint_max = max(self.paint_max, dt)
        self.updates += 1

    def follow(self, env, cid):
        import pybullet as p

        _, v, z = self.facade.to_local(env.pos[0])
        target = self.facade.to_world([0, v / 2, (z + self.facade.height / 2) / 2])
        if self.focus is None:
            self.focus = target
        else:
            self.focus = self.focus + (1 - math.exp(-1 / (SWEEP_HZ * FOLLOW_TAU_S))) * (target - self.focus)
        p.resetDebugVisualizerCamera(FOLLOW_DIST_M, head_on_yaw(self.facade) + FOLLOW_YAW_DEG, FOLLOW_PITCH_DEG,
                                     self.focus.tolist(), physicsClientId=cid)

    def start_recording(self, env, cid):
        import pybullet as p

        Path(self.record).parent.mkdir(parents=True, exist_ok=True)
        self.log = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, str(self.record), physicsClientId=cid)
        close = env.close

        def stop_then_close():
            try:
                p.stopStateLogging(self.log, physicsClientId=cid)
            except p.error:
                pass
            close()

        env.close = stop_then_close

    def __call__(self, env, t, a, est):
        import pybullet as p

        cid = env.CLIENT
        if self.start is None:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
            p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0, physicsClientId=cid)
            if self.view == "fixed":
                target, dist, yaw, pitch = fixed_camera(self.facade)
                p.resetDebugVisualizerCamera(dist, yaw, pitch, target.tolist(), physicsClientId=cid)
            self.setup(cid)
            if self.record is not None:
                self.start_recording(env, cid)
            self.start = time.perf_counter()
        if self.view == "follow":
            self.follow(env, cid)
        self.track(env, t)
        self.paint(cid)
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
        text = (f"{self.name} | {a.state.value}  true {100 * standoff:.0f} cm  estimate {wall} cm  t {t:.0f} s"
                f"  glass {100 * self.coverage:.0f}%")
        if self.n % 6 == 0:
            kw = {"replaceItemUniqueId": self.label} if self.label is not None else {}
            self.label = p.addUserDebugText(text, label_spot(cid), [0, 0, 0], 1.2,
                                            physicsClientId=cid, **kw)
        ahead = t / self.speed - (time.perf_counter() - self.start)
        if ahead > 0:
            time.sleep(ahead)


def one(args):
    cond, gui, maps, params, speed, detector, seed, show_waste, name, view, record = args
    t0 = time.perf_counter()
    viewer = Viewer(cond, speed, detector, seed, show_waste, name, view, record) if gui else None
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
    ap.add_argument("--show-waste", action="store_true",
                    help="with --spray-glass-only: paint liquid that lands on non-glass surfaces faint red")
    ap.add_argument("--controller", choices=["hand", "nsga", "random"], default="hand",
                    help="hand-tuned, NSGA-II fast pick or random search pick (from the pooled val3 choice.json)")
    ap.add_argument("--camera", choices=["follow", "fixed"], default="follow",
                    help="with --gui: follow the drone along the wall, or show the whole wall from the front")
    ap.add_argument("--record", metavar="PATH.mp4",
                    help="with --gui and one wall: save an MP4 of the window from takeoff to the end of the flight")
    add_heldout_flag(ap)
    a = ap.parse_args()
    check_heldout(ap, a)
    if a.spray_glass_only and not a.gui:
        ap.error("--spray-glass-only needs --gui")
    if a.show_waste and not a.spray_glass_only:
        ap.error("--show-waste needs --spray-glass-only")
    if a.record:
        if not a.gui:
            ap.error("--record needs --gui")
        if not a.record.endswith(".mp4"):
            ap.error("--record needs a .mp4 path")
        if not a.set or len(a.index) != 1:
            ap.error("--record needs --set and exactly one --index")
        if shutil.which("ffmpeg") is None:
            print("ffmpeg is not installed. Install it with:  brew install ffmpeg")
            return 1
        big_window()

    base, name = load_controller(a.controller)
    params = replace(base, **{k: float(v) for k, v in (c.split("=") for c in a.change)})
    if a.change:
        print("settings:", ", ".join(f"{k}={v:g}" for k, v in zip(params.names(), params.to_vector())))

    conds = [conditions(a.set, i, a.gust) for i in a.index] if a.set else training_flights()
    detector = a.detector if a.spray_glass_only else None
    jobs = [(c, a.gui, a.maps, params, a.speed, detector, a.detector_seed, a.show_waste, name, a.camera, a.record)
            for c in conds]
    if a.gui:
        import pybullet

        results = []
        for j in jobs:
            try:
                results.append(one(j))
            except pybullet.error as e:
                print(f"The simulator stopped the flight ({e}); was the window closed?")
                break
        if not results:
            return 0
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(one, jobs))

    print(f"controller: {name}{' (changed)' if a.change else ''}")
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
    for c, _, _, v in results:
        if v is not None and v.updates:
            print(f"viewer {c.set}[{c.index}]: {v.squares} squares set up in {1000 * v.setup_s:.1f} ms, "
                  f"paint {1000 * v.paint_s:.1f} ms over {v.updates} updates "
                  f"(mean {1e6 * v.paint_s / v.updates:.0f} us, max {1000 * v.paint_max:.2f} ms)")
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
