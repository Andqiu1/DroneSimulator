"""Rotation maths for the 3D drone, written with plain floats so it is fast.

Frames
    world   x east, y north, z up
    body    x toward the nose, y toward the left side, z up through the top

A *quaternion* ``(w, x, y, z)`` stores the drone's attitude: it rotates
body-frame vectors into the world frame. It is four numbers instead of a 3x3
matrix, and unlike roll/pitch/yaw angles it never gets stuck (no gimbal lock).

Roll, pitch and yaw are ordinary right-hand rotations about the body x, y and
z axes. With z up, that means:
    roll  > 0   left side rises, the drone leans (and slides) to its right
    pitch > 0   nose dips, the drone flies forward
    yaw   > 0   nose swings left (counter-clockwise seen from above)
"""

from __future__ import annotations

import math

Quat = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]

IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)


def quat_multiply(a: Quat, b: Quat) -> Quat:
    """Combine two rotations: first ``b``, then ``a``."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_conjugate(q: Quat) -> Quat:
    """The opposite rotation."""
    return (q[0], -q[1], -q[2], -q[3])


def quat_normalize(q: Quat) -> Quat:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_from_euler(roll: float, pitch: float, yaw: float) -> Quat:
    """Yaw about z, then pitch about the new y, then roll about the new x."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def euler_from_quat(q: Quat) -> Vec3:
    """Roll, pitch, yaw (radians)."""
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def quat_from_rotvec(rx: float, ry: float, rz: float) -> Quat:
    """Rotation by angle ``|r|`` about the axis ``r``."""
    angle = math.sqrt(rx * rx + ry * ry + rz * rz)
    if angle < 1e-9:
        return quat_normalize((1.0, 0.5 * rx, 0.5 * ry, 0.5 * rz))
    k = math.sin(angle / 2) / angle
    return (math.cos(angle / 2), k * rx, k * ry, k * rz)


def quat_to_matrix(q: Quat) -> tuple[float, ...]:
    """3x3 rotation matrix, row by row, as nine floats. Its columns are the
    body x, y, z axes expressed in the world frame."""
    w, x, y, z = q
    return (
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
        2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
        2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
    )  # fmt: skip


def quat_from_matrix(m: tuple[float, ...]) -> Quat:
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = m
    trace = r00 + r11 + r22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = (0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s)
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        q = ((r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s)
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        q = ((r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s)
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        q = ((r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s)
    return quat_normalize(q)


def rotate(q: Quat, v: Vec3) -> Vec3:
    """Body-frame vector -> world frame."""
    m = quat_to_matrix(q)
    return (
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    )


def rotate_inverse(q: Quat, v: Vec3) -> Vec3:
    """World-frame vector -> body frame."""
    m = quat_to_matrix(q)
    return (
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    )


def tilt_angle(q: Quat) -> float:
    """Angle between the drone's "up" and true up. 0 = level, pi/2 = on its side."""
    return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))))


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
