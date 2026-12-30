"""Low-level flight controller for any X-layout quadrotor URDF (used for the x500).

gym-pybullet-drones' DSLPIDControl accepts only the Crazyflie: its gains and its thrust-to-PWM
conversion are Crazyflie numbers. QuadPID works in physical units, so it fits any drone whose
URDF follows the library's layout (base_link, then prop0..prop3 at (+x,-y), (-x,-y), (-x,+y),
(+x,+y), spinning so that the yaw torque is km/kf x (-f0 + f1 - f2 + f3)).

Same interface as DSLPIDControl (reset, computeControlFromState), at the same 48 Hz:

  position loop: PID on position error with gains per unit mass (so they mean the same thing
    for any drone), plus gravity and the hose feed-forward, gives the wanted force vector;
  attitude loop: the force vector and the target yaw give the wanted orientation; a PD on the
    rotation error (Lee et al. 2010 form) gives the body torques, scaled by the inertia;
  mixer: total thrust and torques to the four rotor forces, clipped to [0, max], to rpm.

Position gains match DSLPIDControl's on the Crazyflie divided by its mass (0.027 kg), and the
integral clamps match LoadPID, so both drones get the same position response on paper.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p

G = 9.8
CF_MASS = 0.027
KP_POS = np.array([0.4, 0.4, 1.25]) / CF_MASS  # 1/s^2
KI_POS = np.array([0.05, 0.05, 0.05]) / CF_MASS
KD_POS = np.array([0.2, 0.2, 0.5]) / CF_MASS  # 1/s
I_LIMIT_XY = 2.0  # m s, as LoadPID
I_LIMIT_Z = 3.0
ATT_WN = 18.0  # attitude loop natural frequency (rad/s), below the 48 Hz update
ATT_ZETA = 0.9
YAW_WN = 6.0
MAX_TILT = math.radians(35.0)


def read_urdf(path: str) -> dict:
    """Mass, inertia, kf, km, thrust-to-weight and rotor positions from a library-style URDF."""
    root = ET.parse(path).getroot()
    props = root.find("properties").attrib
    base = root.find("link")
    inertial = base.find("inertial")
    inertia = inertial.find("inertia").attrib
    rotors = []
    for i in range(4):
        link = root.find(f"link[@name='prop{i}_link']")
        xyz = [float(v) for v in link.find("inertial/origin").attrib["xyz"].split()]
        rotors.append(xyz[:2])
    return {
        "mass": float(inertial.find("mass").attrib["value"]),
        "J": np.array([float(inertia["ixx"]), float(inertia["iyy"]), float(inertia["izz"])]),
        "kf": float(props["kf"]),
        "km": float(props["km"]),
        "t2w": float(props["thrust2weight"]),
        "rotors": np.array(rotors),
    }


class QuadPID:
    def __init__(self, urdf: str, g: float = G, hose_ff_g_per_m: float = 3.0):
        d = read_urdf(urdf)
        self.M, self.J, self.KF, self.KM = d["mass"], d["J"], d["kf"], d["km"]
        self.g = g
        self.hose_ff_g_per_m = hose_ff_g_per_m
        self.max_rpm = math.sqrt(d["t2w"] * self.M * g / (4 * self.KF))
        self.f_max = self.KF * self.max_rpm**2
        x, y = d["rotors"][:, 0], d["rotors"][:, 1]
        c = self.KM / self.KF
        # rows: thrust, torque x, torque y, torque z; columns: rotor forces
        A = np.vstack([np.ones(4), y, -x, c * np.array([-1.0, 1.0, -1.0, 1.0])])
        self.mix = np.linalg.inv(A)
        self.kr = self.J * ATT_WN**2
        self.kw = self.J * 2 * ATT_ZETA * ATT_WN
        self.kr[2] = self.J[2] * YAW_WN**2
        self.kw[2] = self.J[2] * 2 * ATT_ZETA * YAW_WN
        self.reset()

    def reset(self) -> None:
        self.integral_pos_e = np.zeros(3)
        self.control_counter = 0

    def hose_feedforward(self, z: float) -> float:
        """Extra vertical thrust (N) for the hose hanging below height z (as LoadPID)."""
        return 0.001 * self.hose_ff_g_per_m * max(float(z), 0.0) * self.g

    def computeControlFromState(self, control_timestep, state, target_pos,
                                target_rpy=None, target_vel=None, target_rpy_rates=None):
        """Motor rpm (4,), position error (3,), yaw error, like DSLPIDControl."""
        target_rpy = np.zeros(3) if target_rpy is None else target_rpy
        target_vel = np.zeros(3) if target_vel is None else target_vel
        target_rpy_rates = np.zeros(3) if target_rpy_rates is None else target_rpy_rates
        self.control_counter += 1
        dt = float(control_timestep)
        pos, quat, vel, w_world = state[0:3], state[3:7], state[10:13], state[13:16]
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)

        pos_e = np.asarray(target_pos, dtype=float) - pos
        vel_e = np.asarray(target_vel, dtype=float) - vel
        self.integral_pos_e = self.integral_pos_e + pos_e * dt
        self.integral_pos_e[0:2] = np.clip(self.integral_pos_e[0:2], -I_LIMIT_XY, I_LIMIT_XY)
        self.integral_pos_e[2] = np.clip(self.integral_pos_e[2], -I_LIMIT_Z, I_LIMIT_Z)
        acc = KP_POS * pos_e + KI_POS * self.integral_pos_e + KD_POS * vel_e
        force = self.M * (acc + np.array([0.0, 0.0, self.g]))
        force[2] += self.hose_feedforward(pos[2])
        force[2] = max(force[2], 0.1 * self.M * self.g)
        horiz = math.hypot(force[0], force[1])
        max_h = force[2] * math.tan(MAX_TILT)
        if horiz > max_h:
            force[0:2] *= max_h / horiz

        z_des = force / np.linalg.norm(force)
        yaw = float(target_rpy[2])
        x_c = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        y_des = np.cross(z_des, x_c)
        y_des /= np.linalg.norm(y_des)
        x_des = np.cross(y_des, z_des)
        R_des = np.column_stack([x_des, y_des, z_des])

        e_mat = 0.5 * (R_des.T @ R - R.T @ R_des)
        e_R = np.array([e_mat[2, 1], e_mat[0, 2], e_mat[1, 0]])
        w = R.T @ np.asarray(w_world, dtype=float)
        w_des = R.T @ R_des @ np.array([0.0, 0.0, float(target_rpy_rates[2])])
        e_w = w - w_des
        torque = -self.kr * e_R - self.kw * e_w + np.cross(w, self.J * w)

        thrust = float(force @ R[:, 2])
        f = self.mix @ np.array([thrust, *torque])
        f = np.clip(f, 0.0, self.f_max)
        rpm = np.sqrt(f / self.KF)
        yaw_e = math.remainder(yaw - float(state[9]), math.tau)
        return rpm, pos_e, yaw_e
