"""Render one wall of each type (punched, curtain, curtain with fins) for the report.

From code/: uv run python scripts/render_walls.py [--out results/figures/wall_types.png]
Headless (PyBullet's software renderer), takes a few seconds.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data

from wallsweep.conditions import HARDER_TEST_SET, TEST_SET, conditions
from wallsweep.world import build_facade

# One wall of each type: test walls 0 and 1 are punched and curtain, harder wall 2 has fins.
WALLS = ((TEST_SET, 0), (TEST_SET, 1), (HARDER_TEST_SET, 2))
NAMES = {"punched": "Punched windows", "curtain": "Glass curtain wall",
         "curtain_fins": "Curtain wall with fins"}


def render(facade, side_deg: float = 30.0) -> np.ndarray:
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.loadURDF("plane.urdf", physicsClientId=cid)
    build_facade(facade, cid)
    mid = np.array(facade.to_world([0, 0, facade.height / 2]))
    normal = np.array(facade.outward_normal)
    along = np.array(facade.to_world([1, 0, 0]))
    a = np.deg2rad(side_deg)
    eye = mid + 3.0 * (np.cos(a) * normal - np.sin(a) * along) + [0, 0, 0.25]
    img = p.getCameraImage(1600, 1280, p.computeViewMatrix(eye.tolist(), mid.tolist(), [0, 0, 1]),
                           p.computeProjectionMatrixFOV(55, 1.25, 0.05, 20),
                           renderer=p.ER_TINY_RENDERER, physicsClientId=cid)[2]
    p.disconnect(cid)
    return np.reshape(img, (1280, 1600, 4))[220:1120, 220:1380, :3].astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render one wall of each type.")
    ap.add_argument("--out", default="results/figures/wall_types.png")
    out = Path(ap.parse_args().out)
    fig, axes = plt.subplots(1, len(WALLS), figsize=(12, 3.6), dpi=300)
    for ax, (set_name, index) in zip(axes, WALLS):
        c = conditions(set_name, index)
        ax.imshow(render(c.facade))
        ax.axis("off")
        ax.set_title(f"{NAMES[c.wall_type]} ({c.facade.width:.1f} m x {c.facade.height:.1f} m)",
                     fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"Software": None})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
