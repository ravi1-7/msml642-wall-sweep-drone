"""Fly one wall and save it as an animated GIF plus a sheet of key frames, without a window.

From code/:
    uv run python scripts/render_flight.py --drone x500 --set dev3 --index 2 --gust none
    uv run python scripts/render_flight.py --drone cf2x --set dev --index 3 --gust moderate

Headless (PyBullet's software renderer), so it works where the GUI does not. The camera
follows the drone from behind and to one side. Each frame shows the drone, the time, the
controller state, whether the spray is on and the gap between the drone's collision shape and
the nearest part of the wall; the last frames show the result. --view side looks along the wall
from beside the drone, so gaps to ledges and fins are visible; --view both puts the two views
side by side. Writes
<out>.gif and <out>_frames.png (default out: results/videos/<drone>_<set>_<index>_<gust>).
Development sets only, unless --allow-heldout.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HELDOUT = ("test2", "test3", "harder", "harder2", "test4", "harder3")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drone", default="x500")
    ap.add_argument("--set", default="dev3")
    ap.add_argument("--index", type=int, default=2)
    ap.add_argument("--gust", choices=["none", "moderate", "strong"], default=None)
    ap.add_argument("--every", type=float, default=0.5, help="seconds of flight per frame")
    ap.add_argument("--size", type=int, nargs=2, default=(640, 400), metavar=("W", "H"))
    ap.add_argument("--fps", type=float, default=12.0, help="GIF frames per second")
    ap.add_argument("--view", choices=["follow", "side", "both"], default="both")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    if a.set in HELDOUT and not a.allow_heldout:
        ap.error(f"{a.set} is held out; pass --allow-heldout to render it anyway")

    os.environ["WALLSWEEP_DRONE"] = a.drone
    import pybullet as p
    from PIL import Image, ImageDraw

    from wallsweep.adapter import SWEEP_HZ
    from wallsweep.conditions import conditions
    from wallsweep.controller import HAND_TUNED
    from wallsweep.fly import fly

    cond = conditions(a.set, a.index, a.gust)
    facade = cond.facade
    stride = max(1, round(a.every * SWEEP_HZ))
    W, H = a.size
    views = ("follow", "side") if a.view == "both" else (a.view,)
    frames: list[Image.Image] = []
    gaps: list[float] = []
    count = {"n": 0}
    proj = p.computeProjectionMatrixFOV(60, W / H, 0.02, 20)

    def snap(env, t, action, est):
        count["n"] += 1
        if count["n"] % stride:
            return
        pos = np.array(env.pos[0])
        u, v, z = facade.to_local(pos)
        gap = min((q[8] for fid in env.facade_ids
                   for q in p.getClosestPoints(env.DRONE_IDS[0], fid, 1.0,
                                               physicsClientId=env.CLIENT) or ()),
                  default=1.0)
        im = Image.new("RGB", (W * len(views), H))
        for k, view in enumerate(views):
            if view == "follow":
                eye = facade.to_world([u - 0.75, v - 0.55, z + 0.30])
                target = facade.to_world([0.0, v + 0.05, z - 0.05])
            else:
                eye = facade.to_world([u - 0.04, v - 0.42, z + 0.03])
                target = facade.to_world([u + 0.06, v, z - 0.01])
            img = p.getCameraImage(W, H, p.computeViewMatrix(eye.tolist(), target.tolist(),
                                                             [0, 0, 1]),
                                   proj, renderer=p.ER_TINY_RENDERER,
                                   physicsClientId=env.CLIENT)[2]
            im.paste(Image.fromarray(np.reshape(img, (H, W, 4))[:, :, :3].astype(np.uint8)),
                     (k * W, 0))
        d = ImageDraw.Draw(im)
        label = (f"{a.drone}  t = {t:5.1f} s  {action.state.value}"
                 f"{'  SPRAY' if action.spraying else ''}  standoff {-u:.2f} m"
                 f"  gap to wall {max(gap, 0.0) * 100:4.1f} cm")
        d.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
        d.text((6, 3), label, fill=(255, 255, 255))
        if len(views) == 2:
            d.text((W + 6, 22), "side view (along the wall)", fill=(0, 0, 0))
        frames.append(im)
        gaps.append(gap)

    flight = fly(HAND_TUNED, cond, on_sweep_step=snap)
    s = flight.score
    if s.failure:
        verdict = f"FAILED: {s.failure} at {s.failure_time:.1f} s"
    else:
        verdict = f"done: glass coverage {s.coverage:.1%}, time {s.time:.0f} s"
    for im in frames[-1:]:
        end = im.copy()
        d = ImageDraw.Draw(end)
        d.rectangle([0, H - 24, end.width, H], fill=(150, 0, 0) if s.failure else (0, 110, 0))
        d.text((6, H - 18), verdict, fill=(255, 255, 255))
        frames.extend([end] * int(a.fps * 2))

    out = Path(a.out or f"results/videos/{a.drone}_{a.set}_{a.index}_{cond.gust_level}")
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out.with_suffix(".gif"), save_all=True, append_images=frames[1:],
                   duration=int(1000 / a.fps), loop=0, optimize=True)

    picks = np.linspace(0, len(gaps) - 1, 4).astype(int).tolist()
    closest = int(np.argmin(gaps))  # the closest approach to the wall gets its own frame
    picks = sorted(set(picks) | {closest}) + [len(frames) - 1]
    FW = frames[0].width
    cols = 3 if len(views) == 1 else 2
    sheet = Image.new("RGB", (FW * cols, H * ((len(picks) + cols - 1) // cols)))
    for k, i in enumerate(picks):
        sheet.paste(frames[i], ((k % cols) * FW, (k // cols) * H))
    sheet.save(f"{out}_frames.png")
    print(f"{cond}\n{verdict}\nwrote {out.with_suffix('.gif')} and {out}_frames.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
