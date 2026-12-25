"""Airframe: what the quadcopter is built from and where its mass sits.

A standard "X" quadcopter: four arms, four motors, two spinning each way.

Body frame (metres)
    origin  centre of the frame
    +x      toward the nose (where the camera is)
    +y      toward the left side
    +z      up through the top plate (the direction the rotors push)

Motor layout, seen from above, nose at the top (PX4 "Quad X" numbering):

        3 (CW)     1 (CCW)
              \\   /
               \\ /
               / \\
              /   \\
        2 (CCW)    4 (CW)

Diagonal pairs spin the same way. A rotor spinning one way twists the body the
other way, so with two of each the twists cancel, and speeding up one pair
relative to the other is how the drone turns (yaws).

Mass, centre of mass (COM) and the inertia tensor are *computed* from the
component list rather than typed in. Move the battery or fit a heavier camera
and the flight behaviour changes the way it would on a real airframe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Component:
    """A box-shaped part of the drone with uniform density."""

    name: str
    mass: float  # kg
    pos: tuple[float, float, float]  # centre of the part in the body frame (m)
    size: tuple[float, float, float]  # length, width, height of the box (m)
    yaw: float = 0.0  # the box is turned this many degrees about the vertical axis
    color: tuple[int, int, int] = (150, 150, 150)

    def inertia(self) -> np.ndarray:
        """3x3 inertia tensor about the part's own centre, in body axes (kg*m^2)."""
        lx, ly, lz = self.size
        own = np.diag([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2]) * self.mass / 12.0
        c, s = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return turn @ own @ turn.T


ARM = 0.115  # each motor sits at (+-ARM, +-ARM): 325 mm diagonal motor-to-motor


def _default_components() -> tuple[Component, ...]:
    a = ARM
    arm_len = math.hypot(a, a)
    parts = [
        Component("centre_plate", 0.140, (0.0, 0.0, 0.0), (0.150, 0.090, 0.026), color=(96, 104, 124)),
        Component("battery", 0.240, (-0.014, 0.0, -0.030), (0.110, 0.036, 0.034), color=(236, 184, 64)),
        Component("avionics", 0.070, (0.0, 0.0, 0.024), (0.045, 0.045, 0.022), color=(64, 148, 110)),
        Component("camera", 0.060, (0.090, 0.0, -0.012), (0.030, 0.036, 0.030), color=(28, 30, 36)),
        Component("skid_left", 0.025, (0.0, 0.070, -0.062), (0.180, 0.012, 0.012), color=(120, 126, 138)),
        Component("skid_right", 0.025, (0.0, -0.070, -0.062), (0.180, 0.012, 0.012), color=(120, 126, 138)),
    ]
    for i, (sx, sy) in enumerate(((1, -1), (-1, 1), (1, 1), (-1, -1)), start=1):
        heading = math.degrees(math.atan2(sy, sx))
        parts.append(
            Component(f"arm_{i}", 0.020, (sx * a / 2, sy * a / 2, 0.0), (arm_len, 0.020, 0.012), heading, (70, 76, 92))
        )
        parts.append(
            Component(f"motor_{i}", 0.065, (sx * a, sy * a, 0.022), (0.030, 0.030, 0.034), 0.0, (196, 200, 208))
        )
    return tuple(parts)


DEFAULT_COMPONENTS: tuple[Component, ...] = _default_components()


@dataclass(frozen=True)
class Rotor:
    x: float  # hub position in the body frame (m)
    y: float
    z: float
    spin: int  # +1 spins counter-clockwise seen from above, -1 clockwise


class Airframe:
    """Geometry and mass properties of the drone."""

    def __init__(
        self,
        components: tuple[Component, ...] = DEFAULT_COMPONENTS,
        arm: float = ARM,
        rotor_z: float = 0.045,
        rotor_radius: float = 0.076,  # 6-inch propellers
        imu_pos: tuple[float, float, float] = (0.0, 0.0, 0.024),
        camera_pos: tuple[float, float, float] = (0.108, 0.0, -0.012),
        camera_tilt: float = math.radians(30.0),  # the camera looks this far below straight ahead
    ):
        self.components = tuple(components)
        self.arm = arm
        self.rotor_radius = rotor_radius
        self.rotors = (
            Rotor(arm, -arm, rotor_z, +1),  # 1 front-right, CCW
            Rotor(-arm, arm, rotor_z, +1),  # 2 rear-left,   CCW
            Rotor(arm, arm, rotor_z, -1),  # 3 front-left,  CW
            Rotor(-arm, -arm, rotor_z, -1),  # 4 rear-right,  CW
        )
        self.imu_pos = imu_pos  # where the gyro/accelerometer chip is mounted
        self.camera_pos = camera_pos  # lens position
        self.camera_tilt = camera_tilt

        # --- mass properties ------------------------------------------------
        self.mass = sum(c.mass for c in self.components)
        com = sum(c.mass * np.array(c.pos) for c in self.components) / self.mass
        self.com = (float(com[0]), float(com[1]), float(com[2]))
        # Parallel-axis theorem: shift each part's own inertia out to where the
        # part sits relative to the overall centre of mass, then add them up.
        inertia = np.zeros((3, 3))
        for c in self.components:
            d = np.array(c.pos) - com
            inertia += c.inertia() + c.mass * (d @ d * np.eye(3) - np.outer(d, d))
        self.inertia = inertia

        # --- collision hull: points on the outline, relative to the COM ---------
        pts = []
        for r in self.rotors:  # rim of each propeller disc
            for k in range(8):
                ang = 2.0 * math.pi * k / 8
                pts.append((r.x + rotor_radius * math.cos(ang), r.y + rotor_radius * math.sin(ang), r.z))
        first_leg = len(pts)
        for sx in (-0.09, 0.0, 0.09):  # landing skids
            for sy in (-0.07, 0.07):
                pts.append((sx, sy, -0.068))
        last_leg = len(pts)
        pts += [(0.125, 0.0, -0.012), (0.0, 0.0, 0.04), (0.0, 0.0, -0.05)]  # camera, top, belly
        self.hull_samples = np.array(pts) - com
        #: True for the hull points that are on the landing skids (the only parts allowed to touch the floor)
        self.is_leg = np.zeros(len(pts), dtype=bool)
        self.is_leg[first_leg:last_leg] = True

        # --- landing gear: the four ends of the two skids are the "feet" -----------
        self.feet = tuple((sx, sy, -0.068) for sx in (0.09, -0.09) for sy in (0.07, -0.07))

    # ------------------------------------------------------------------ helpers
    def from_com(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Body-frame point expressed relative to the centre of mass."""
        return x - self.com[0], y - self.com[1], z - self.com[2]

    @property
    def radius(self) -> float:
        """Distance from the centre to the farthest prop tip (m)."""
        return math.hypot(self.arm, self.arm) + self.rotor_radius

    def summary(self) -> str:
        lines = [f"{'component':<14}{'mass (g)':>9}{'x (mm)':>9}{'y (mm)':>9}{'z (mm)':>9}"]
        for c in self.components:
            x, y, z = (1000 * v for v in c.pos)
            lines.append(f"{c.name:<14}{c.mass * 1000:>9.0f}{x:>9.0f}{y:>9.0f}{z:>9.0f}")
        i = self.inertia * 1000
        lines.append(f"total mass      {self.mass * 1000:.0f} g")
        com_mm = [1000 * v for v in self.com]
        lines.append("centre of mass  ({:+.1f}, {:+.1f}, {:+.1f}) mm from frame centre".format(*com_mm))
        lines.append(f"inertia         roll {i[0, 0]:.2f}  pitch {i[1, 1]:.2f}  yaw {i[2, 2]:.2f}  g*m^2 about the COM")
        return "\n".join(lines)
