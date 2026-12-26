"""Onboard sensors. Everything the drone "knows" comes through here.

    Gyroscope        spin rate about its three axes, with a slowly wandering bias and noise
    Accelerometer    *proper* acceleration along its three axes (see below)
    AHRS             attitude estimate made by fusing the gyro with a reference
    Optical flow     velocity estimate from the downward-facing flow sensor
    Position fix     where the next waypoint is relative to the drone
    Battery monitor  charge remaining and present voltage
    Camera           the 32x32 forward/downward depth picture (see camera.py)

About the accelerometer: it does not measure acceleration, it measures
acceleration *minus gravity*, in the drone's own axes. Hovering perfectly still
it reads 1 g straight up; in free fall it reads zero. It is mounted on the
flight controller, which is not exactly at the centre of mass, so it also
picks up a little centripetal and tangential acceleration whenever the drone
rotates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .camera import Camera, CameraParams
from .dynamics import DroneDynamics
from .rotations import (
    Quat,
    Vec3,
    cross,
    euler_from_quat,
    quat_conjugate,
    quat_from_rotvec,
    quat_multiply,
    quat_normalize,
    quat_to_matrix,
    rotate_inverse,
)
from .world import World


@dataclass(frozen=True)
class SensorNoise:
    gyro_noise: float = 0.010  # rad/s, white noise per axis (1 sigma)
    gyro_bias: float = 0.005  # rad/s, offset left over after the power-up calibration (1 sigma)
    gyro_bias_walk: float = 0.0005  # rad/s per sqrt(second), slow drift of that offset
    accel_noise: float = 0.08  # m/s^2
    accel_bias: float = 0.05  # m/s^2
    ahrs_reference_noise: float = math.radians(2.0)  # rad, noise on the absolute attitude reference
    flow_noise: float = 0.04  # m/s
    position_noise: float = 0.015  # m
    camera_noise: float = 2.0  # grey levels

    @staticmethod
    def none() -> "SensorNoise":
        return SensorNoise(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass
class SensorReadings:
    """One snapshot of every sensor, in physical units."""

    quat: Quat  # AHRS attitude estimate (body -> world)
    gyro: Vec3  # rad/s about body x, y, z (roll, pitch, yaw rate)
    accel: Vec3  # m/s^2 along body x (nose), y (left), z (up)
    velocity: Vec3  # m/s, world frame, from optical flow + AHRS
    to_waypoint: Vec3  # m, world frame vector from drone to waypoint
    motors: tuple[float, float, float, float]  # rotor speeds, 0..1 of maximum
    battery: float  # 0..1, charge remaining
    voltage: float  # V, battery voltage right now (dips when the motors work hard)
    camera: np.ndarray  # (32, 32, 3) uint8
    feet: int = 0  # how many of the four feet are pressed against the floor (a switch in each foot)

    @property
    def euler(self) -> Vec3:
        """Roll, pitch, yaw (rad) according to the AHRS."""
        return euler_from_quat(self.quat)

    @property
    def up(self) -> Vec3:
        """True "up" as seen from the drone (body frame). (0, 0, 1) when level."""
        m = quat_to_matrix(self.quat)
        return m[6], m[7], m[8]


class SensorSuite:
    AHRS_TIME_CONSTANT = 1.5  # s, how quickly the attitude estimate trusts the reference over the gyro

    def __init__(self, noise: SensorNoise | None = None, camera: CameraParams | None = None):
        self.noise = noise or SensorNoise()
        self.camera = Camera(camera)
        self._gyro_bias = [0.0, 0.0, 0.0]
        self._accel_bias = (0.0, 0.0, 0.0)
        self._quat_est: Quat = (1.0, 0.0, 0.0, 0.0)
        self._gyro_last: tuple[float, ...] | None = None
        self._image: np.ndarray | None = None
        self._frames = 0

    def reset(self, dyn: DroneDynamics, rng: np.random.Generator) -> None:
        nz = self.noise
        self._gyro_bias = (rng.standard_normal(3) * nz.gyro_bias).tolist()
        self._accel_bias = tuple((rng.standard_normal(3) * nz.accel_bias).tolist())
        self._quat_est = dyn.quat  # the AHRS is aligned before take-off
        self._gyro_last = None
        self._image = None
        self._frames = 0

    def camera_pose(self, dyn: DroneDynamics) -> tuple[Vec3, np.ndarray]:
        """Lens position, and the camera axes (rows: forward, right, down) in the world."""
        af = dyn.airframe
        return dyn.body_to_world(*af.camera_pos), Camera.basis(dyn.quat, af.camera_tilt)

    def read(
        self,
        dyn: DroneDynamics,
        world: World,
        waypoint: Vec3,
        dt: float,
        rng: np.random.Generator,
    ) -> SensorReadings:
        nz = self.noise
        g = rng.standard_normal(18).tolist()  # one batch of random numbers for all the scalar sensors
        omega = dyn.omega

        # --- gyroscope -------------------------------------------------------
        walk = nz.gyro_bias_walk * math.sqrt(dt)
        for i in range(3):
            self._gyro_bias[i] += walk * g[i]
        gyro = tuple(omega[i] + self._gyro_bias[i] + nz.gyro_noise * g[3 + i] for i in range(3))

        # --- accelerometer ---------------------------------------------------
        # Proper acceleration of the COM in body axes: (acceleration - gravity),
        # where gravity is (0, 0, -g), so we add g to the vertical part.
        a = dyn.accel
        f = rotate_inverse(dyn.quat, (a[0], a[1], a[2] + dyn.gravity))
        # The chip is offset from the COM by r, so it also feels
        # tangential (alpha x r) and centripetal (omega x (omega x r)) terms.
        r = dyn.airframe.from_com(*dyn.airframe.imu_pos)
        tangential = cross(dyn.alpha, r)
        centripetal = cross(omega, cross(omega, r))
        accel = tuple(
            f[i] + tangential[i] + centripetal[i] + self._accel_bias[i] + nz.accel_noise * g[6 + i] for i in range(3)
        )

        # --- AHRS (complementary filter) ---------------------------------------
        # Integrating the gyro is smooth but drifts, because of its bias. An
        # absolute attitude reference is noisy but does not drift. Blend the
        # two: follow the gyro moment to moment, lean on the reference over seconds.
        # A real gyro is read hundreds of times a second. Here it is read once
        # per step, so the turn made during the step is taken from the average
        # of the reading at its start and at its end. (Using the end reading
        # alone would run ahead of the truth by half a step whenever the drone
        # is spinning up, and the correction below would then "fix" an error
        # that was never there, leaving the estimate tilted after every
        # manoeuvre.)
        last = self._gyro_last or gyro
        self._gyro_last = gyro
        turn = [0.5 * (a + b) * dt for a, b in zip(last, gyro)]
        est = quat_multiply(self._quat_est, quat_from_rotvec(turn[0], turn[1], turn[2]))
        ref_noise = nz.ahrs_reference_noise
        reference = quat_multiply(dyn.quat, quat_from_rotvec(ref_noise * g[9], ref_noise * g[10], ref_noise * g[11]))
        err = quat_multiply(quat_conjugate(est), reference)  # rotation from estimate to reference
        sign = 2.0 if err[0] >= 0.0 else -2.0
        blend = dt / self.AHRS_TIME_CONSTANT
        est = quat_multiply(est, quat_from_rotvec(blend * sign * err[1], blend * sign * err[2], blend * sign * err[3]))
        self._quat_est = quat_normalize(est)

        # --- optical flow and position fix ---------------------------------------
        velocity = tuple(v + nz.flow_noise * g[12 + i] for i, v in enumerate(dyn.velocity))
        pos = dyn.position
        to_waypoint = tuple(waypoint[i] - pos[i] + nz.position_noise * g[15 + i] for i in range(3))

        # --- camera (slower than the control loop, like a real one) ----------------
        if self._image is None or self._frames % self.camera.params.every == 0:
            cam_pos, cam_basis = self.camera_pose(dyn)
            self._image = self.camera.render(world, cam_pos, cam_basis, waypoint, rng, nz.camera_noise)
        self._frames += 1

        return SensorReadings(
            quat=self._quat_est,
            gyro=gyro,
            accel=accel,
            velocity=velocity,
            to_waypoint=to_waypoint,
            motors=tuple(dyn.n),
            battery=max(0.0, dyn.charge),
            voltage=dyn.voltage,
            camera=self._image,
            feet=dyn.feet_on_ground,
        )
