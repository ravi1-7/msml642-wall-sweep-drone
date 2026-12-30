"""Which drone flies, and run-wide physical options, chosen by environment variables.

    WALLSWEEP_DRONE        cf2x (default) or x500
    WALLSWEEP_SPRAY_PUSH   spray push in newtons (simulation units); default SPRAY_PUSH_N.
                           0 switches the spray push off (ablation).

Environment variables reach every worker process, so the search, validation and test
scripts need no extra options. Each run records `describe()` in its config.json.

cf2x: the Crazyflie 2.x from gym-pybullet-drones, flown by its DSLPIDControl (rounds 1 and 2).

x500: the Holybro X500 from PX4's open Gazebo model (PX4-gazebo-models, models/x500_base and
models/x500, BSD-3-Clause): 2.064 kg, rotors 0.246 m from the centre, 0.28 m propellers,
motor constant 8.54858e-6 N/(rad/s)^2, moment constant 0.016 m, 1000 rad/s maximum. It is
simulated as a dynamically similar (Froude) scale model at 1:SCALE in the same facade world:

    length / SCALE, time / sqrt(SCALE), speed / sqrt(SCALE), mass / SCALE^3,
    force / SCALE^3, inertia / SCALE^5, rotor speed * sqrt(SCALE)

so every distance, time and speed in the results converts to the full-size drone flying a
full-size building by multiplying by SCALE, sqrt(SCALE) and sqrt(SCALE). With SCALE = 4, the
facades are 6.4 to 9.6 m wide and tall, windows 1.0 to 1.6 m wide, floors 2.1 to 4.8 m, and
the standoff is 1.2 m. Gusts, hose and spray push keep the same share of the drone's weight.
It is flown by QuadPID (quadpid.py), because DSLPIDControl accepts only the Crazyflie.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

ASSETS = Path(__file__).parent / "assets"
SPRAY_PUSH_N = 0.003  # default spray push (N, simulation units); see world.py


@dataclass(frozen=True)
class Drone:
    name: str
    urdf: str | None  # None: the library's own cf2x.urdf
    ray_start: float  # range rays start just outside the drone's collision disc (m)
    scale: float  # full-size length = simulated length x scale (1: no scaling)
    controller: str  # "dsl" (DSLPIDControl) or "quadpid"
    source: str


DRONES = {
    "cf2x": Drone("cf2x", None, 0.065, 1.0, "dsl",
                  "gym-pybullet-drones cf2x.urdf (Crazyflie 2.x)"),
    "x500": Drone("x500", str(ASSETS / "x500_s4.urdf"), 0.105, 4.0, "quadpid",
                  "PX4-gazebo-models x500 (Holybro X500), Froude scale model 1:4"),
}


def drone() -> Drone:
    name = os.environ.get("WALLSWEEP_DRONE", "cf2x")
    if name not in DRONES:
        raise ValueError(f"WALLSWEEP_DRONE={name!r}; choose one of {', '.join(DRONES)}")
    return DRONES[name]


def spray_push() -> float:
    raw = os.environ.get("WALLSWEEP_SPRAY_PUSH")
    if raw is None:
        return SPRAY_PUSH_N
    value = float(raw)
    if value < 0:
        raise ValueError(f"WALLSWEEP_SPRAY_PUSH={raw}; must be 0 or more")
    return value


def describe() -> dict:
    """What a run's config.json records about the platform."""
    d = asdict(drone())
    d["urdf"] = Path(d["urdf"]).name if d["urdf"] else "cf2x.urdf"
    return {"drone": d, "spray_push_n": spray_push()}
