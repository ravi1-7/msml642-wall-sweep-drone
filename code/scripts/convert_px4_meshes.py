"""Make the X500's 3D look from PX4's open model files (used once; the output is in the repo).

    curl the five files from PX4-gazebo-models/models/x500_base/meshes into <folder>, then
    uv run python scripts/convert_px4_meshes.py <folder>

Input (PX4-gazebo-models, BSD-3-Clause): NXP-HGD-CF.dae (frame), 5010Base.dae and 5010Bell.dae
(motor), 1345_prop_cw.stl and 1345_prop_ccw.stl (propellers). Every part is placed where PX4's
x500_base model.sdf puts it, in the drone's body frame at full size, the frame is thinned out
(vertex clustering) so it loads quickly, and the result is written as one OBJ file per colour
to src/wallsweep/assets/x500_meshes/. The URDF shrinks them to the 1:4 scale model. Visual
only: nothing here changes the physics.
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
OUT = Path(__file__).resolve().parents[1] / "src" / "wallsweep" / "assets" / "x500_meshes"
ROTORS = {0: (0.174, -0.174, "ccw"), 1: (-0.174, 0.174, "ccw"),
          2: (0.174, 0.174, "cw"), 3: (-0.174, -0.174, "cw")}
CLUSTER_M = 0.004  # frame vertices closer than this are merged
COLOURS = {"frame": (0.12, 0.12, 0.13), "frame_light": (0.55, 0.55, 0.57),
           "motor": (0.25, 0.25, 0.27), "bell": (0.05, 0.05, 0.05),
           "prop": (0.85, 0.85, 0.87)}


def pose(x, y, z, yaw=0.0, scale=1.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = scale * np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    m[:3, 3] = (x, y, z)
    return m


def apply(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    return v @ m[:3, :3].T + m[:3, 3]


def read_dae(path: Path) -> list[tuple[np.ndarray, float]]:
    """(triangles (n, 3, 3), brightness of the diffuse colour) per material, node transforms applied."""
    root = ET.parse(path).getroot()
    effects = {}
    for e in root.findall(".//c:effect", NS):
        col = e.find(".//c:diffuse/c:color", NS)
        effects[e.get("id")] = (float(np.mean([float(x) for x in col.text.split()[:3]]))
                                if col is not None else 0.3)
    materials = {m.get("id"): effects.get(m.find("c:instance_effect", NS).get("url")[1:], 0.3)
                 for m in root.findall(".//c:material", NS)}
    geoms = {g.get("id"): g for g in root.findall(".//c:geometry", NS)}
    out = []

    def walk(node, parent):
        m = parent
        mat = node.find("c:matrix", NS)
        if mat is not None:
            m = parent @ np.array([float(x) for x in mat.text.split()]).reshape(4, 4)
        for inst in node.findall("c:instance_geometry", NS):
            bind = {b.get("symbol"): b.get("target")[1:]
                    for b in inst.findall(".//c:instance_material", NS)}
            mesh = geoms[inst.get("url")[1:]].find("c:mesh", NS)
            sources = {s.get("id"): np.array([float(x) for x in s.find("c:float_array", NS).text.split()])
                       for s in mesh.findall("c:source", NS)}
            verts = mesh.find("c:vertices", NS)
            pos_id = verts.find("c:input[@semantic='POSITION']", NS).get("source")[1:]
            pos = apply(m, sources[pos_id].reshape(-1, 3))
            for tri in mesh.findall("c:triangles", NS):
                inputs = tri.findall("c:input", NS)
                stride = max(int(i.get("offset")) for i in inputs) + 1
                voff = int(next(i for i in inputs if i.get("semantic") == "VERTEX").get("offset"))
                p = np.array([int(x) for x in tri.find("c:p", NS).text.split()])
                idx = p.reshape(-1, stride)[:, voff].reshape(-1, 3)
                out.append((pos[idx], materials.get(bind.get(tri.get("material")), 0.3)))
        for child in node.findall("c:node", NS):
            walk(child, m)

    for node in root.find(".//c:visual_scene", NS).findall("c:node", NS):
        walk(node, np.eye(4))
    return out


def read_stl(path: Path) -> np.ndarray:
    """Binary STL (PX4's propeller files are binary although their header starts with 'solid')."""
    data = path.read_bytes()
    n = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    assert len(data) == 84 + 50 * n, f"{path} is not a binary STL"
    rec = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    return rec["v"].astype(float)


def cluster(tris: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: merge vertices in the same cell, drop collapsed triangles."""
    v = tris.reshape(-1, 3)
    keys = np.floor(v / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inv, v)
    verts = sums / np.bincount(inv)[:, None]
    faces = inv.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = np.unique(np.sort(faces[ok], axis=1), axis=0, return_index=True)[1]
    return verts, inv.reshape(-1, 3)[ok][np.sort(faces)]


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    n = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    lines = ["# X500 visual from PX4-gazebo-models (BSD-3-Clause); see LICENSE.PX4"]
    lines += [f"v {a:.4f} {b:.4f} {c:.4f}" for a, b, c in verts]
    lines += [f"vn {a:.3f} {b:.3f} {c:.3f}" for a, b, c in n]
    lines += [f"f {a + 1}//{k + 1} {b + 1}//{k + 1} {c + 1}//{k + 1}"
              for k, (a, b, c) in enumerate(faces)]
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path.name}: {len(faces)} triangles, {path.stat().st_size / 1e6:.2f} MB")


def main(folder: str) -> None:
    src = Path(folder)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in COLOURS}
    frame_pose = pose(0, 0, 0.025, math.pi)
    for tris, bright in read_dae(src / "NXP-HGD-CF.dae"):
        key = "frame_light" if bright > 0.5 else "frame"
        parts[key].append(apply(frame_pose, tris.reshape(-1, 3)).reshape(-1, 3, 3))
    base = np.concatenate([t for t, _ in read_dae(src / "5010Base.dae")])
    bell = np.concatenate([t for t, _ in read_dae(src / "5010Bell.dae")])
    props = {d: read_stl(src / f"1345_prop_{d}.stl") for d in ("cw", "ccw")}
    for x, y, d in ROTORS.values():
        parts["motor"].append(apply(pose(x, y, 0.032, -0.45), base.reshape(-1, 3)).reshape(-1, 3, 3))
        link = pose(x, y, 0.06)
        parts["bell"].append(apply(link @ pose(0, 0, -0.032), bell.reshape(-1, 3)).reshape(-1, 3, 3))
        prop = link @ pose(-0.022, -0.14638461538461536, -0.016, scale=0.8461538461538461)
        parts["prop"].append(apply(prop, props[d].reshape(-1, 3)).reshape(-1, 3, 3))
    OUT.mkdir(parents=True, exist_ok=True)
    for key, chunks in parts.items():
        if not chunks:
            continue
        tris = np.concatenate(chunks)
        verts, faces = cluster(tris, CLUSTER_M if key.startswith("frame") else 0.0015)
        write_obj(OUT / f"{key}.obj", verts, faces)
    (OUT / "LICENSE.PX4").write_text((src / "LICENSE").read_text())
    print(f"copied LICENSE to {OUT / 'LICENSE.PX4'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
