"""Rigid-body flight dynamics for the 3D quadcopter.

World frame: x east, y north, z up. Body frame: x nose, y left, z up. SI units.

The simulated state is
    position and velocity of the *centre of mass*      (world frame)
    attitude, as a quaternion                          (body -> world)
    angular velocity                                   (body frame: roll, pitch, yaw rates)
    the four rotor speeds, and the battery charge

What is modelled
    * thrust proportional to rotor speed squared, with spool-up / spool-down lag
    * the twist each rotor puts on the body (how a quadcopter yaws), including
      the extra kick when a rotor speeds up or slows down
    * gyroscopic effects of the body and of the spinning rotors
    * battery voltage sag, which shrinks the available thrust under load
    * weight acting at the centre of mass, which is not the frame centre
    * body drag (more when moving flat-on), rotor drag, spin damping
    * ground effect close to the floor
    * wind, by computing every aerodynamic force from air-relative velocity

Integration is classic 4th-order Runge-Kutta. The maths is written out with
plain floats instead of numpy arrays because that is several times faster for
vectors this small, and the simulator has to run millions of steps to train.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .airframe import Airframe
from .rotations import IDENTITY, Quat, Vec3, euler_from_quat, quat_normalize, quat_to_matrix, tilt_angle

GRAVITY = 9.81  # m/s^2


@dataclass(frozen=True)
class MotorParams:
    max_thrust: float = 6.0  # N per motor at full rotor speed and full battery voltage
    torque_coeff: float = 0.016  # N*m of twist on the body per N of thrust
    rotor_inertia: float = 1.2e-5  # kg*m^2, propeller plus motor bell
    tau_spool_up: float = 0.045  # s, time constant when speeding up
    tau_spool_down: float = 0.070  # s, props coast down slower than they spin up
    max_rpm: float = 16000.0


@dataclass(frozen=True)
class BatteryParams:
    cells: int = 4  # 4S LiPo
    capacity_ah: float = 2.2
    cell_v_full: float = 4.2
    cell_v_empty: float = 3.3
    internal_resistance: float = 0.05  # ohm, whole pack
    avionics_power: float = 6.0  # W drawn by the electronics
    efficiency: float = 0.5  # electrical power -> ideal induced power
    drain_scale: float = 1.0  # >1 drains faster than real time (handy for demos)


@dataclass(frozen=True)
class AeroParams:
    air_density: float = 1.225  # kg/m^3
    cd_area: Vec3 = (0.020, 0.022, 0.075)  # drag coefficient * area, moving along body x, y, z (m^2)
    rotor_drag: float = 0.125  # N per (m/s) per unit of total rotor speed
    angular_damping: Vec3 = (0.010, 0.010, 0.004)  # N*m per (rad/s), about body x, y, z
    angular_damping_quadratic: Vec3 = (0.002, 0.002, 0.001)  # N*m per (rad/s)^2
    ground_effect: bool = True


@dataclass(frozen=True)
class LegParams:
    """The landing gear. Each of the four feet is a stiff spring with a damper.

    When a foot is pushed into the floor it pushes back: harder the deeper it
    goes (the spring), and harder the faster it is going in (the damper, which
    is what stops the drone bouncing). Friction resists sliding.

    The top of an obstacle is ground too. A foot stands on one if it came down
    onto it from above (or slid onto it less than ``step_up`` below its top):
    a foot that arrives lower than that has hit the side, and that is a crash.
    """

    stiffness: float = 1100.0  # N per metre, per foot: the drone's weight squashes the legs about 2 mm
    damping: float = 22.0  # N per (m/s), per foot
    friction: float = 0.7  # sideways grip, as a fraction of the weight on the foot
    slip_speed: float = 0.08  # m/s; friction fades smoothly to zero below this, so resting feet do not jitter
    max_grip: float = 15.0  # N per (m/s), per foot: keeps friction well-behaved during a hard touchdown
    step_up: float = 0.01  # m: a foot this far below the top of a box, or less, rides up onto it


class DroneDynamics:
    """Simulates one drone. Call :meth:`reset`, then :meth:`step` repeatedly."""

    def __init__(
        self,
        airframe: Airframe | None = None,
        motor: MotorParams | None = None,
        battery: BatteryParams | None = None,
        aero: AeroParams | None = None,
        gravity: float = GRAVITY,
        legs: LegParams | None = None,
    ):
        self.airframe = airframe or Airframe()
        self.motor = motor or MotorParams()
        self.battery = battery or BatteryParams()
        self.aero = aero or AeroParams()
        self.legs = legs or LegParams()
        self.gravity = gravity
        #: Set True to make the floor (z = 0) solid for the landing legs. Off by
        #: default: then the floor is just a boundary, and touching it is a crash.
        self.ground_contact = False
        self.feet_on_ground = 0  # how many feet are touching the floor (or the top of something) right now
        #: Things near the drone that are ground too: the tops of boxes, each as
        #: (xmin, ymin, xmax, ymax, top). The environment keeps this up to date
        #: while ``ground_contact`` is on. Empty: there is only the floor.
        self.platforms: tuple = ()
        self.support = [0.0, 0.0, 0.0, 0.0]  # how high the ground is under each foot (0 = the floor)
        self._floor = 0.0  # the highest of those

        af = self.airframe
        self.mass = af.mass
        self.inertia = af.inertia  # 3x3 numpy array, for anyone who wants it
        i = af.inertia
        self._I = tuple(float(v) for v in (i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]))
        self._I_inv = tuple(float(v) for v in np.linalg.inv(i).flatten())
        # Lever arms, all measured from the centre of mass (body frame).
        self._rotors = tuple((*af.from_com(r.x, r.y, r.z), r.spin) for r in af.rotors)
        self._centre = af.from_com(0.0, 0.0, 0.0)  # centre of pressure for body drag
        self._hub_z = af.rotors[0].z - af.com[2]  # height at which rotor drag acts
        self._feet = tuple(af.from_com(*foot) for foot in af.feet)
        self._foot_reach = max(math.sqrt(x * x + y * y + z * z) for x, y, z in self._feet)
        self._omega_max = self.motor.max_rpm * 2.0 * math.pi / 60.0  # rad/s

        # Momentum theory: the ideal power to make thrust T with a rotor of disc
        # area A is T^1.5 / sqrt(2*rho*A).
        disc_area = math.pi * af.rotor_radius**2
        self._power_coeff = 1.0 / math.sqrt(2.0 * self.aero.air_density * disc_area) / self.battery.efficiency
        self._v_full = self.battery.cells * self.battery.cell_v_full

        self.reset((0.0, 0.0, 0.0))

    # ------------------------------------------------------------------ setup
    def reset(
        self,
        position: Vec3,
        velocity: Vec3 = (0.0, 0.0, 0.0),
        quat: Quat = IDENTITY,
        omega: Vec3 = (0.0, 0.0, 0.0),
        rotor_speed: tuple[float, float, float, float] | None = None,
        charge: float = 1.0,
    ) -> None:
        """Place the drone. By default the rotors are already spinning at hover trim."""
        self.x, self.y, self.z = (float(v) for v in position)
        self.vx, self.vy, self.vz = (float(v) for v in velocity)
        self.qw, self.qx, self.qy, self.qz = quat_normalize(tuple(float(v) for v in quat))
        self.wx, self.wy, self.wz = (float(v) for v in omega)  # body rates: roll, pitch, yaw
        self.charge = float(charge)  # state of charge, 1 = full, 0 = empty
        self.time = 0.0
        self.support = [0.0, 0.0, 0.0, 0.0]
        self._floor = 0.0
        if self.ground_contact and self.platforms:
            self._find_the_ground()

        # Settle the battery voltage at hover load so the first step has no jump.
        self.current = 0.0
        self.voltage = self._open_circuit_voltage()
        each = 0.25 * self.mass * self.gravity
        for _ in range(4):
            self.power = 4.0 * self._power_coeff * each**1.5 + self.battery.avionics_power
            self.current = self.power / max(self.voltage, 1.0)
            self.voltage = self._open_circuit_voltage() - self.current * self.battery.internal_resistance

        self.n = list(rotor_speed if rotor_speed is not None else self.hover_trim())  # rotor speeds, 0..1
        self.cmd = list(self.n)  # latest throttle commands, 0..1
        self.thrust = [0.0, 0.0, 0.0, 0.0]
        self._set_thrusts(self.n, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.accel = (0.0, 0.0, 0.0)  # of the COM, world frame
        self.alpha = (0.0, 0.0, 0.0)  # angular acceleration, body frame
        self.refresh_accelerations()

    # ------------------------------------------------------------------ queries
    @property
    def position(self) -> Vec3:
        return self.x, self.y, self.z

    @property
    def velocity(self) -> Vec3:
        return self.vx, self.vy, self.vz

    @property
    def quat(self) -> Quat:
        return self.qw, self.qx, self.qy, self.qz

    @property
    def omega(self) -> Vec3:
        return self.wx, self.wy, self.wz

    @property
    def euler(self) -> Vec3:
        """Roll, pitch, yaw in radians."""
        return euler_from_quat(self.quat)

    @property
    def tilt(self) -> float:
        """Angle between the drone's "up" and true up (rad)."""
        return tilt_angle(self.quat)

    @property
    def voltage_scale(self) -> float:
        """How much of the rated thrust is available at the present voltage."""
        if self.charge <= 0.0:
            return 0.0
        return (self.voltage / self._v_full) ** 2

    def hover_trim(self) -> tuple[float, float, float, float]:
        """Rotor speeds that hold a level, non-turning hover right now.

        Four unknowns (the thrusts), four conditions: total thrust equals the
        weight, and no net roll, pitch or yaw torque. The speeds come out
        slightly different because the centre of mass is not at the centre.
        """
        k = self.motor.torque_coeff
        a = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [r[1] for r in self._rotors],  # roll torque  =  sum(y * T)
                [-r[0] for r in self._rotors],  # pitch torque = -sum(x * T)
                [-r[3] * k for r in self._rotors],  # yaw torque   = -sum(spin * k * T)
            ]
        )
        thrusts = np.linalg.solve(a, [self.mass * self.gravity, 0.0, 0.0, 0.0])
        if self.charge <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)  # a flat battery turns nothing: no speed would hold a hover
        full = max(self.motor.max_thrust * self.voltage_scale, 1e-6)
        return tuple(min(1.0, math.sqrt(max(0.0, t) / full)) for t in thrusts)

    @property
    def rest_height(self) -> float:
        """Height of the centre of mass when the drone stands level on its legs (m)."""
        squash = self.mass * self.gravity / (4.0 * self.legs.stiffness)
        return -self._feet[0][2] - squash

    @property
    def foot_drop(self) -> float:
        """How far below the centre of mass the feet are when the drone is level (m)."""
        return -self._feet[0][2]

    def feet_positions(self) -> list[Vec3]:
        """Where the four feet are in the room."""
        m = quat_to_matrix(self.quat)
        return [
            (
                self.x + m[0] * rx + m[1] * ry + m[2] * rz,
                self.y + m[3] * rx + m[4] * ry + m[5] * rz,
                self.z + m[6] * rx + m[7] * ry + m[8] * rz,
            )
            for rx, ry, rz in self._feet
        ]

    def body_to_world(self, bx: float, by: float, bz: float) -> Vec3:
        """World position of a body-frame point (given relative to the frame centre)."""
        rx, ry, rz = self.airframe.from_com(bx, by, bz)
        m = quat_to_matrix(self.quat)
        return (
            self.x + m[0] * rx + m[1] * ry + m[2] * rz,
            self.y + m[3] * rx + m[4] * ry + m[5] * rz,
            self.z + m[6] * rx + m[7] * ry + m[8] * rz,
        )

    def apply_impulse(self, dv: Vec3 = (0.0, 0.0, 0.0), domega: Vec3 = (0.0, 0.0, 0.0)) -> None:
        """Knock the drone: an instantaneous change of velocity (world) and spin (body)."""
        self.vx += dv[0]
        self.vy += dv[1]
        self.vz += dv[2]
        self.wx += domega[0]
        self.wy += domega[1]
        self.wz += domega[2]

    # ------------------------------------------------------------------ stepping
    def step(
        self,
        commands,
        dt: float,
        wind: Vec3 = (0.0, 0.0, 0.0),
        ext_torque: Vec3 = (0.0, 0.0, 0.0),
    ) -> None:
        """Advance by ``dt`` seconds with four throttle commands (each 0..1)."""
        mp = self.motor
        dead = self.charge <= 0.0  # dead battery: the motors cut out
        n_mid = [0.0, 0.0, 0.0, 0.0]
        n_rate = [0.0, 0.0, 0.0, 0.0]

        # 1) Motors: rotor speed chases the command with a first-order lag.
        for i in range(4):
            cmd = 0.0 if dead else min(1.0, max(0.0, commands[i]))
            self.cmd[i] = cmd
            n = self.n[i]
            tau = mp.tau_spool_up if cmd > n else mp.tau_spool_down
            n_new = n + (cmd - n) * (1.0 - math.exp(-dt / tau))
            n_mid[i] = n + (cmd - n) * (1.0 - math.exp(-0.5 * dt / tau))  # speed at mid-step
            n_rate[i] = (n_new - n) / dt
            self.n[i] = n_new

        # 2) Battery: power -> current -> charge used and voltage sag.
        self._update_battery(dt)

        # 3) Thrust and rotor torques (held constant across this small step).
        if self.ground_contact and (self.platforms or self._floor > 0.0):
            self._find_the_ground()  # (with only the floor about, there is nothing to find)
        self._set_thrusts(n_mid, n_rate, wind, ext_torque)

        # 4) Rigid body: RK4 on (velocity, attitude, spin); position follows.
        y = (self.vx, self.vy, self.vz, self.qw, self.qx, self.qy, self.qz, self.wx, self.wy, self.wz)
        f = self._derivative
        h = 0.5 * dt
        if self.ground_contact and self.z - self._floor < self._foot_reach + 0.05:
            # Near the floor the legs may be touching, and how hard they push
            # depends on height, so each RK4 stage needs its own height.
            z = self.z
            k1 = f(y, z)
            k2 = f(tuple(a + h * b for a, b in zip(y, k1)), z + h * self.vz)
            k3 = f(tuple(a + h * b for a, b in zip(y, k2)), z + h * (self.vz + h * k1[2]))
            k4 = f(tuple(a + dt * b for a, b in zip(y, k3)), z + dt * (self.vz + h * k2[2]))
        else:
            k1 = f(y)
            k2 = f(tuple(a + h * b for a, b in zip(y, k1)))
            k3 = f(tuple(a + h * b for a, b in zip(y, k2)))
            k4 = f(tuple(a + dt * b for a, b in zip(y, k3)))
        sixth = dt / 6.0
        self.x += dt * (self.vx + sixth * (k1[0] + k2[0] + k3[0]))
        self.y += dt * (self.vy + sixth * (k1[1] + k2[1] + k3[1]))
        self.z += dt * (self.vz + sixth * (k1[2] + k2[2] + k3[2]))
        new = tuple(a + sixth * (b + 2.0 * c + 2.0 * d + e) for a, b, c, d, e in zip(y, k1, k2, k3, k4))
        self.vx, self.vy, self.vz = new[0], new[1], new[2]
        self.qw, self.qx, self.qy, self.qz = quat_normalize(new[3:7])
        self.wx, self.wy, self.wz = new[7], new[8], new[9]
        self.time += dt

    def refresh_accelerations(self) -> None:
        """Recompute ``accel`` and ``alpha`` for the present state (the accelerometer reads these)."""
        self.feet_on_ground = 0
        near_floor = self.ground_contact and self.z - self._floor < self._foot_reach + 0.05
        d = self._derivative(
            (self.vx, self.vy, self.vz, self.qw, self.qx, self.qy, self.qz, self.wx, self.wy, self.wz),
            self.z if near_floor else None,
        )
        self.accel = (d[0], d[1], d[2])
        self.alpha = (d[7], d[8], d[9])

    # ------------------------------------------------------------------ internals
    def _open_circuit_voltage(self) -> float:
        b = self.battery
        soc = min(1.0, max(0.0, self.charge))
        return b.cells * (b.cell_v_empty + (b.cell_v_full - b.cell_v_empty) * soc)

    def _update_battery(self, dt: float) -> None:
        b = self.battery
        if self.charge <= 0.0:
            self.charge = 0.0
            self.power = self.current = 0.0
            self.voltage = self._open_circuit_voltage()
            return
        self.power = self._power_coeff * sum(t**1.5 for t in self.thrust) + b.avionics_power
        self.current = self.power / max(self.voltage, 1.0)
        # (Never below empty, not even for the one step in which the last of it is used.)
        self.charge = max(0.0, self.charge - b.drain_scale * self.current * dt / 3600.0 / b.capacity_ah)
        self.voltage = self._open_circuit_voltage() - self.current * b.internal_resistance

    def _find_the_ground(self) -> None:
        """Work out what is under each foot: the floor, or the top of a box (``support``).

        A box is under a foot when the foot is over it on the map and either
        is above its top (or within ``step_up`` below it), or was standing on
        ground of that height a moment ago. The second half matters: a foot
        that is standing on a box is pressed a little way *into* its top.
        """
        m = quat_to_matrix(self.quat)
        slip = self.legs.step_up
        highest = 0.0
        for i, (rx, ry, rz) in enumerate(self._feet):
            px = self.x + m[0] * rx + m[1] * ry + m[2] * rz
            py = self.y + m[3] * rx + m[4] * ry + m[5] * rz
            pz = self.z + m[6] * rx + m[7] * ry + m[8] * rz
            was, ground = self.support[i], 0.0
            for x0, y0, x1, y1, top in self.platforms:
                if top > ground and x0 <= px <= x1 and y0 <= py <= y1 and (top <= pz + slip or top == was):
                    ground = top
            self.support[i] = ground
            if ground > highest:
                highest = ground
        self._floor = highest

    def _ground_under(self, x: float, y: float, z: float) -> float:
        """How high the ground is straight below a point: the top of the highest box under it, or 0 (the floor)."""
        ground = 0.0
        for x0, y0, x1, y1, top in self.platforms:
            if top > ground and top <= z and x0 <= x <= x1 and y0 <= y <= y1:
                ground = top
        return ground

    def _set_thrusts(self, n, n_rate, wind: Vec3, ext_torque: Vec3) -> None:
        """Work out each rotor's thrust and the torques that do not change during a step."""
        mp = self.motor
        full = mp.max_thrust * self.voltage_scale
        m = quat_to_matrix(self.quat)
        up = m[8]  # how much of the drone's "up" points at the sky
        over_boxes = self.ground_contact and self.platforms  # (then the top of a box under a rotor is ground too)
        total = tx = ty = tz = spin_sum = 0.0
        for i, (rx, ry, rz, spin) in enumerate(self._rotors):
            t = full * n[i] * n[i]
            if self.aero.ground_effect and up > 0.0:
                hub_height = self.z + m[6] * rx + m[7] * ry + m[8] * rz
                if over_boxes:
                    hub_height -= self._ground_under(
                        self.x + m[0] * rx + m[1] * ry + m[2] * rz, self.y + m[3] * rx + m[4] * ry + m[5] * rz, hub_height
                    )
                t *= 1.0 + up * (self._ground_gain(hub_height) - 1.0)
            self.thrust[i] = t
            total += t
            tx += ry * t  # thrust pushes along body z, so torque = r x (0, 0, T)
            ty -= rx * t
            # A rotor is driven one way, so the body is twisted the other way.
            # Speeding a rotor up twists the body harder still, for a moment.
            tz -= spin * (mp.torque_coeff * t + mp.rotor_inertia * self._omega_max * n_rate[i])
            spin_sum += spin * n[i]
        # Net angular momentum of the four rotors (zero when they are balanced).
        rotor_momentum = mp.rotor_inertia * self._omega_max * spin_sum
        self._ctx = (
            total,
            tx + ext_torque[0],
            ty + ext_torque[1],
            tz + ext_torque[2],
            rotor_momentum,
            n[0] + n[1] + n[2] + n[3],
            wind[0],
            wind[1],
            wind[2],
        )

    def _ground_gain(self, hub_height: float) -> float:
        """Cheeseman-Bennett ground effect: a rotor near the floor gets extra lift."""
        radius = self.airframe.rotor_radius
        ratio = radius / (4.0 * max(hub_height, 0.5 * radius))
        return min(1.3, 1.0 / (1.0 - ratio * ratio))

    def _derivative(self, y, height=None):
        """Rates of change of (velocity, quaternion, body spin) for a given state.

        ``height`` is the centre of mass's height above the floor. It is only
        given when the landing legs might be touching (the floor, or the top of
        a box: ``support`` says how high the ground is under each foot).
        """
        vx, vy, vz, qw, qx, qy, qz, p, q, r = y
        thrust, t0x, t0y, t0z, rotor_momentum, n_sum, wind_x, wind_y, wind_z = self._ctx
        aero = self.aero

        # Rotation matrix (body -> world) from the quaternion.
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy - qz * qw)
        r02 = 2.0 * (qx * qz + qy * qw)
        r10 = 2.0 * (qx * qy + qz * qw)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz - qx * qw)
        r20 = 2.0 * (qx * qz - qy * qw)
        r21 = 2.0 * (qy * qz + qx * qw)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

        # Velocity of the frame centre through the air, in body axes. The
        # centre is offset from the COM, so spinning adds a little (omega x r).
        cx, cy, cz = self._centre
        ax, ay, az = vx - wind_x, vy - wind_y, vz - wind_z
        ub = r00 * ax + r10 * ay + r20 * az + (q * cz - r * cy)
        vb = r01 * ax + r11 * ay + r21 * az + (r * cx - p * cz)
        wb = r02 * ax + r12 * ay + r22 * az + (p * cy - q * cx)

        half_rho = 0.5 * aero.air_density
        dx = -half_rho * aero.cd_area[0] * abs(ub) * ub  # body drag
        dy = -half_rho * aero.cd_area[1] * abs(vb) * vb
        dz = -half_rho * aero.cd_area[2] * abs(wb) * wb
        k = aero.rotor_drag * n_sum
        hx, hy = -k * ub, -k * vb  # spinning props resist sideways motion

        # Torque about the COM, body frame.
        hz = self._hub_z
        lin, quad = aero.angular_damping, aero.angular_damping_quadratic
        tx = t0x + (cy * dz - cz * dy) - hz * hy - (lin[0] + quad[0] * abs(p)) * p - q * rotor_momentum
        ty = t0y + (cz * dx - cx * dz) + hz * hx - (lin[1] + quad[1] * abs(q)) * q + p * rotor_momentum
        tz = t0z + (cx * dy - cy * dx) + (cx * hy - cy * hx) - (lin[2] + quad[2] * abs(r)) * r

        # Landing legs: every foot that is below the floor gets pushed back up.
        gx = gy = gz = 0.0  # total force from the floor, world frame
        if height is not None:
            legs = self.legs
            down = 0
            for (rx, ry, rz), ground in zip(self._feet, self.support):
                depth = ground - (height + r20 * rx + r21 * ry + r22 * rz)  # how far this foot is into the ground
                if depth <= 0.0:
                    continue
                down += 1
                # Velocity of the foot = velocity of the COM + (spin x lever arm).
                sx, sy, sz = q * rz - r * ry, r * rx - p * rz, p * ry - q * rx
                fvx = vx + r00 * sx + r01 * sy + r02 * sz
                fvy = vy + r10 * sx + r11 * sy + r12 * sz
                fvz = vz + r20 * sx + r21 * sy + r22 * sz
                push = legs.stiffness * depth - legs.damping * fvz  # spring + damper
                if push <= 0.0:
                    continue  # the floor can push, but it cannot pull
                grip = min(legs.max_grip, legs.friction * push / math.sqrt(fvx * fvx + fvy * fvy + legs.slip_speed**2))
                wfx, wfy = -grip * fvx, -grip * fvy  # friction opposes sliding
                gx += wfx
                gy += wfy
                gz += push
                # The same force seen in body axes, to get its torque about the COM (r x F).
                bx = r00 * wfx + r10 * wfy + r20 * push
                by = r01 * wfx + r11 * wfy + r21 * push
                bz = r02 * wfx + r12 * wfy + r22 * push
                tx += ry * bz - rz * by
                ty += rz * bx - rx * bz
                tz += rx * by - ry * bx
            self.feet_on_ground = down

        # Euler's equation:  I * d(omega)/dt = torque - omega x (I * omega)
        ixx, iyy, izz, ixy, ixz, iyz = self._I
        lx = ixx * p + ixy * q + ixz * r
        ly = ixy * p + iyy * q + iyz * r
        lz = ixz * p + iyz * q + izz * r
        nx = tx - (q * lz - r * ly)
        ny = ty - (r * lx - p * lz)
        nz = tz - (p * ly - q * lx)
        ii = self._I_inv
        p_dot = ii[0] * nx + ii[1] * ny + ii[2] * nz
        q_dot = ii[3] * nx + ii[4] * ny + ii[5] * nz
        r_dot = ii[6] * nx + ii[7] * ny + ii[8] * nz

        # Newton: rotate the body-frame force into the world, add gravity.
        fx, fy, fz = dx + hx, dy + hy, dz + thrust
        inv_m = 1.0 / self.mass
        return (
            (r00 * fx + r01 * fy + r02 * fz + gx) * inv_m,
            (r10 * fx + r11 * fy + r12 * fz + gy) * inv_m,
            (r20 * fx + r21 * fy + r22 * fz + gz) * inv_m - self.gravity,
            # Quaternion kinematics: how the attitude changes for a given spin.
            -0.5 * (qx * p + qy * q + qz * r),
            0.5 * (qw * p + qy * r - qz * q),
            0.5 * (qw * q + qz * p - qx * r),
            0.5 * (qw * r + qx * q - qy * p),
            p_dot,
            q_dot,
            r_dot,
        )
