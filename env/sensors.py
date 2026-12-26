"""Onboard sensors. Everything the drone "knows" comes through here.

    Gyroscope        spin rate about its three axes, with a slowly wandering bias and noise
    Accelerometer    *proper* acceleration along its three axes (see below)
    AHRS             attitude estimate made by fusing the gyro with a reference
    Optical flow     velocity estimate from the downward-facing flow sensor
    Position fix     where the next waypoint is relative to the drone
    Rangefinders     one looking down: how far the feet are above whatever is underneath
                     (floor or obstacle). One looking up: how much clear air is overhead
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


STEP = 0.02  # m: ground this little above a foot still counts as under it (a standing leg is pressed in a little)
HEAD = 0.05  # m: how far the top of the drone (its propellers) is above its centre of mass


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
    range_noise: float = 0.01  # m, each of the two rangefinders (down and up)

    @staticmethod
    def none() -> "SensorNoise":
        return SensorNoise(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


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
    camera: np.ndarray | None  # (32, 32, 3) uint8. None while the camera is turned off (DroneEnv.use_camera)
    feet: int = 0  # how many of the four feet are pressed against the floor (a switch in each foot)
    below: float = 0.0  # m, rangefinder: how far the feet are above whatever is underneath them (0 = standing on it)
    above: float = math.inf  # m, rangefinder: how much clear air there is over the drone (to the ceiling, or a box)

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
        #: False: pictures are not taken, and ``SensorReadings.camera`` is None. Taking the picture is half the
        #: work of a step, so a game in which nothing is looking through the camera can save it (the web page
        #: does). Nothing else changes: the same flight is flown, tick for tick. Use ``DroneEnv.use_camera``.
        self.camera_on = True
        self._shot: tuple | None = None  # the picture that was due and not taken: where from, which way, its grain
        self._gyro_bias = [0.0, 0.0, 0.0]
        self._accel_bias = (0.0, 0.0, 0.0)
        self._quat_est: Quat = (1.0, 0.0, 0.0, 0.0)
        self._gyro_last: tuple[float, ...] | None = None
        self._image: np.ndarray | None = None
        self._frames = 0
        self._range_rng: np.random.Generator = np.random.default_rng(0)
        self._up_rng: np.random.Generator = np.random.default_rng(0)

    def reset(self, dyn: DroneDynamics, rng: np.random.Generator) -> None:
        nz = self.noise
        self._gyro_bias = (rng.standard_normal(3) * nz.gyro_bias).tolist()
        self._accel_bias = tuple((rng.standard_normal(3) * nz.accel_bias).tolist())
        # The rangefinder's noise has a stream of random numbers of its own, split off from
        # the episode's. (Drawing it from the episode's stream would shift every number that
        # comes after, and change every flight that was ever measured.) So has the one looking up.
        self._range_rng, self._up_rng = rng.spawn(2)
        self._quat_est = dyn.quat  # the AHRS is aligned before take-off
        self._gyro_last = None
        self._image = None
        self._shot = None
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
        if self._frames % self.camera.params.every == 0:  # (the first step of an episode is one of them)
            cam_pos, cam_basis = self.camera_pose(dyn)
            if self.camera_on:
                self._image = self.camera.render(world, cam_pos, cam_basis, waypoint, rng, nz.camera_noise)
            else:
                # Not taken: but everything it would take is kept, its share of the random numbers too.
                self._shot = (cam_pos, cam_basis, waypoint, self.camera.grain_for(rng, nz.camera_noise), nz.camera_noise)
                self._image = None  # (never an old picture: a map drawn from one would put things where they are not)
        self._frames += 1

        # --- rangefinder: straight down to whatever is underneath ---------------------
        below, above = self._below(dyn, world), self._above(dyn, world)
        if nz.range_noise > 0.0:
            below = max(0.0, below + nz.range_noise * float(self._range_rng.standard_normal()))
            above = max(0.0, above + nz.range_noise * float(self._up_rng.standard_normal()))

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
            below=below,
            above=above,
        )

    @staticmethod
    def _below(dyn: DroneDynamics, world: World) -> float:
        """How far the feet are above the ground: the floor, or the top of a box.

        A sonar rangefinder has a wide beam and hears the nearest thing in
        it. Here that is the nearest ground under the middle of the drone or
        under any of its feet, so coming down half over the edge of a roof
        it reports the roof, not the floor far below.
        """
        if not len(world.obstacles):
            return max(0.0, min(dyn.z - dyn.foot_drop, min(z for _, _, z in dyn.feet_positions())))
        least = dyn.z - dyn.foot_drop - world.top_under(dyn.x, dyn.y, dyn.z)
        for x, y, z in dyn.feet_positions():
            least = min(least, z - world.top_under(x, y, z + STEP))
        return max(0.0, least)

    @staticmethod
    def _above(dyn: DroneDynamics, world: World) -> float:
        """How much clear air there is over the drone: up to the ceiling, or to the underside of a box.

        The camera looks forwards and down and cannot see what is overhead,
        so a second rangefinder on the drone's back looks straight up. Its
        beam is as wide as the drone: anything over any part of it counts.
        """
        top = dyn.z + HEAD
        return max(0.0, world.underside_over(dyn.x, dyn.y, top, dyn.airframe.radius) - top)

    def latest_picture(self, world: World) -> np.ndarray | None:
        """The camera's latest picture, taken now if it was not taken when it was due (the camera was off).

        It is the picture that would have been taken then: from where the
        lens was, with the grain that was drawn for it. So a camera turned
        back on shows at once exactly what one that was never off would show.
        """
        if self._image is None and self._shot is not None:
            cam_pos, cam_basis, waypoint, grain, noise = self._shot
            self._image = self.camera.render(world, cam_pos, cam_basis, waypoint, None, noise, grain)
            self._shot = None
        return self._image

    def exact(self, dyn: DroneDynamics, world: World, waypoint: Vec3) -> SensorReadings:
        """What perfect instruments would read right now: the simulator's own numbers, with nothing added.

        No noise, no bias, no drift, and an attitude that is simply the true
        one. This is what a "fully aware" pilot flies on (see play_manual.py).
        Nothing is drawn from the random numbers and nothing is remembered, so
        asking for it changes nothing about the flight. The picture is the
        camera's latest (the camera is the one instrument with no exact twin).
        """
        omega = dyn.omega
        a = dyn.accel
        f = rotate_inverse(dyn.quat, (a[0], a[1], a[2] + dyn.gravity))
        r = dyn.airframe.from_com(*dyn.airframe.imu_pos)
        tangential = cross(dyn.alpha, r)
        centripetal = cross(omega, cross(omega, r))
        pos = dyn.position
        return SensorReadings(
            quat=dyn.quat,
            gyro=tuple(omega),
            accel=tuple(f[i] + tangential[i] + centripetal[i] for i in range(3)),
            velocity=tuple(dyn.velocity),
            to_waypoint=tuple(waypoint[i] - pos[i] for i in range(3)),
            motors=tuple(dyn.n),
            battery=max(0.0, dyn.charge),
            voltage=dyn.voltage,
            camera=self._image,
            feet=dyn.feet_on_ground,
            below=self._below(dyn, world),
            above=self._above(dyn, world),
        )
