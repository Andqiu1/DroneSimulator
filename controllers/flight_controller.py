"""A classical flight controller: this is what makes the drone self-stabilising.

It is the same layered ("cascaded") design a real quadcopter runs. Each layer
turns an error into a request for the layer below it:

    position error  ->  wanted velocity               (position loop, P)
    velocity error  ->  wanted lean + total thrust    (velocity loop, PI)
    attitude error  ->  wanted spin rates             (angle loop, P)
    spin error      ->  wanted torques                (rate loop, PI)
    thrust, torques ->  four throttles                (mixer)

Inner loops are fast and outer loops are slow, so each layer can treat the one
below as "it just does what I ask".

The controller only ever looks at sensor readings (`SensorReadings`): the AHRS
attitude, the gyro, the optical-flow velocity, the vector to the waypoint and
the battery voltage. It never touches the simulator's true state.

It also only knows the drone's *spec sheet* (mass, arm length, rated thrust).
It does not know the centre of mass is slightly off-centre, or that the
attitude estimate is a degree or so out. The integral terms quietly learn
those offsets in flight.

This is the baseline the neural network has to beat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from env.rotations import (
    Quat,
    Vec3,
    cross,
    quat_conjugate,
    quat_from_euler,
    quat_from_matrix,
    quat_from_rotvec,
    quat_multiply,
    quat_normalize,
    rotate,
)
from env.sensors import SensorReadings


@dataclass
class Gains:
    # position loop
    pos_p: float = 1.3  # m/s of wanted speed per metre of error
    max_speed: float = 2.5  # m/s
    # velocity loop
    vel_p: float = 3.0  # m/s^2 of wanted acceleration per m/s of error
    vel_i: float = 2.5  # m/s^2 per (m/s * s)
    vel_i_limit: float = 3.0  # m/s^2
    vel_i_band: float = 0.15  # m/s; the integral only learns while hovering (see _velocity_axis)
    vel_i_turns: bool = True  # the sideways integrals turn with the drone (see fly_velocity)
    # "Held back": asked to move, yet standing still. Something steady is pushing (wind). See hold_position.
    held_speed: float = 0.3  # m/s; slower than this counts as standing still...
    held_after: float = 1.0  # s; ...and after this long of it, the integral may learn after all...
    held_learn: float = 0.4  # m/s; ...as if the speed error were no bigger than this, so that it creeps back
    # Feeling the wind through the accelerometer (see _wind_push).
    wind_feel: float = 1.0  # how much of the wind's push is leant against straight away (0 = none of it)
    wind_tau: float = 0.1  # s; the push is smoothed over about this long
    wind_ignore: float = 0.2  # m/s^2; a push smaller than this is left alone (it may only be sensor error)
    wind_limit: float = 3.0  # m/s^2; never lean against more than this (the push of a 7 m/s wind)
    vel_lead: float = 0.1  # s; how far ahead the sideways speed is predicted (see fly_velocity)
    max_tilt: float = math.radians(30.0)
    lean_thrust: float = 2.0  # leaning costs lift, so thrust is turned up to make up for it: by this much at most (see _thrust_for)
    # angle loop
    angle_p: float = 4.5  # rad/s of wanted roll/pitch rate per rad of lean error
    yaw_p: float = 4.0  # rad/s of wanted yaw rate per rad of heading error
    max_rate: float = 6.0  # rad/s, roll and pitch
    yaw_feed: float = 1.0  # how much of a turn rate being asked for goes straight to the rate loop
    max_yaw_rate: float = 2.5  # rad/s
    # rate loop: wanted angular acceleration per rad/s of error, for roll/pitch and for yaw
    rate_p: float = 14.0
    rate_i: float = 20.0
    yaw_rate_p: float = 10.0
    yaw_rate_i: float = 5.0
    rate_i_limit: float = 20.0  # rad/s^2
    drag_twist: float = 0.012  # N*m of nose-up twist per m/s of forward speed (see fly_rates)
    # acro (see fly_acro)
    acro_rate: float = 12.0  # rad/s: the fastest it will roll or pitch when asked to
    acro_yaw_rate: float = 6.0  # rad/s: and the fastest it will turn
    acro_lead: float = math.radians(50.0)  # the attitude asked for is never further than this ahead of the drone
    acro_twist: float = 0.3  # the share of a motor's thrust that turning may use (0.15 in the other modes)


class FlightController:
    def __init__(
        self,
        mass: float,
        inertia: Vec3,
        rotors: tuple[tuple[float, float, int], ...],
        max_thrust: float,
        torque_coeff: float,
        full_voltage: float,
        gravity: float = 9.81,
        gains: Gains | None = None,
        drag: tuple[float, float] | None = None,
    ):
        self.mass = mass
        self.inertia = inertia  # roll, pitch, yaw moments of inertia (kg*m^2)
        self.rotors = rotors  # (x, y, spin) of each motor, from the frame centre
        self.max_thrust = max_thrust  # rated thrust per motor (N), on a fully charged battery
        self.torque_coeff = torque_coeff  # N*m of yaw twist per N of thrust
        self.full_voltage = full_voltage  # V
        self.gravity = gravity
        # How hard still air holds the drone back when it flies sideways (see
        # _own_drag). Without these figures it cannot tell wind from its own headwind.
        self.drag = drag
        self.gains = gains or Gains()
        self.reset()

    @classmethod
    def for_drone(cls, dyn, gains: Gains | None = None) -> "FlightController":
        """Build a controller from the drone's spec sheet."""
        i = dyn.inertia
        return cls(
            mass=dyn.mass,
            inertia=(float(i[0, 0]), float(i[1, 1]), float(i[2, 2])),
            rotors=tuple((r.x, r.y, r.spin) for r in dyn.airframe.rotors),
            max_thrust=dyn.motor.max_thrust,
            torque_coeff=dyn.motor.torque_coeff,
            full_voltage=dyn.battery.cells * dyn.battery.cell_v_full,
            gravity=dyn.gravity,
            gains=gains,
            drag=(
                dyn.aero.rotor_drag / dyn.mass,  # the rotors: per m/s, per unit of rotor speed (all four added up)
                0.5 * dyn.aero.air_density * 0.5 * (dyn.aero.cd_area[0] + dyn.aero.cd_area[1]) / dyn.mass,  # the body: per (m/s)^2
            ),
        )

    def reset(self) -> None:
        self._vel_i = [0.0, 0.0, 0.0]
        self._vel_i_yaw: float | None = None  # the heading the sideways integrals were last lined up with
        self._slow = [0.0, 0.0, 0.0]  # the measured velocity, smoothed over about a third of a second
        self._held_for = 0.0  # s: how long it has been standing still although asked to move
        self._wind = [0.0, 0.0]  # m/s^2, world axes: the wind's push as last felt, smoothed
        self._rate_i = [0.0, 0.0, 0.0]
        self.yaw_target: float | None = None  # heading to hold; set from the first reading
        self.acro_target: Quat | None = None  # acro: the attitude to hold; set from the first reading

    # ------------------------------------------------------------------ flight modes
    def hold_position(self, s: SensorReadings, dt: float, yaw_rate: float = 0.0) -> tuple[float, ...]:
        """Fly to the waypoint and stay there."""
        g = self.gains
        v = [g.pos_p * e for e in s.to_waypoint]
        speed = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if speed > g.max_speed:
            v = [c * g.max_speed / speed for c in v]
        # Is the drone being held back? The integral terms normally learn only
        # while it hovers close to the waypoint (see _velocity_axis). A steady
        # wind can push it further off than that and hold it there: the
        # position loop is pushing back as hard as it can, nothing moves, and
        # nothing is learned. So if the drone has been standing still for a
        # while although the waypoint is somewhere else, the integral terms
        # are allowed to learn after all, gently, and it creeps back.
        blend = min(1.0, dt / 0.3)
        self._slow = [old + blend * (new - old) for old, new in zip(self._slow, s.velocity)]
        still = math.sqrt(self._slow[0] ** 2 + self._slow[1] ** 2 + self._slow[2] ** 2) < g.held_speed
        asked_to_move = speed >= g.vel_i_band
        self._held_for = self._held_for + dt if still and asked_to_move else 0.0
        return self.fly_velocity(s, v, dt, yaw_rate, held_back=self._held_for > g.held_after, feel_wind=True)

    def fly_velocity(
        self,
        s: SensorReadings,
        velocity,
        dt: float,
        yaw_rate: float = 0.0,
        learn=(True, True),
        held_back: bool = False,
        feel_wind: bool = False,
    ) -> tuple[float, ...]:
        """Hold a velocity (m/s, world frame). ``(0, 0, 0)`` means "stop and stay put".

        ``learn`` says whether the integral terms may learn right now, sideways
        and vertically. A pilot who is braking to a stop turns it off: the speed
        that is still left while braking is not a steady error, and "learning"
        it would push the drone backwards once it has stopped.

        ``held_back``: see ``hold_position``. ``feel_wind``: lean against the
        wind as soon as the accelerometer feels it push (see ``_wind_push``).
        Only for a drone in the air: standing on the floor, the accelerometer
        feels the floor instead.
        """
        g = self.gains
        limit = self.gravity * math.tan(g.max_tilt)
        # What the sideways integrals have learned belongs to the drone, not to
        # the room: mostly it cancels the drone's slightly tilted idea of
        # "level". So when the drone turns, what was learned turns with it.
        if g.vel_i_turns:
            yaw_now = s.euler[2]
            if self._vel_i_yaw is not None:
                c, sn = math.cos(yaw_now - self._vel_i_yaw), math.sin(yaw_now - self._vel_i_yaw)
                ix, iy = self._vel_i[0], self._vel_i[1]
                self._vel_i[0], self._vel_i[1] = c * ix - sn * iy, sn * ix + c * iy
            self._vel_i_yaw = yaw_now
        # Leaning takes time, so a drone that is braking is still leaning back,
        # and still slowing, at the moment its speed reaches zero: it would end
        # up going backwards. So steer by the speed it is about to have: the
        # speed now plus what the acceleration it already has will add in the
        # next `vel_lead` seconds. That acceleration comes from the
        # accelerometer, turned into world axes (gravity has no sideways part).
        now = rotate(s.quat, s.accel)
        ax = self._velocity_axis(0, velocity[0], s.velocity[0], -limit, limit, dt, g.vel_lead * now[0], learn[0], held_back)
        ay = self._velocity_axis(1, velocity[1], s.velocity[1], -limit, limit, dt, g.vel_lead * now[1], learn[0], held_back)
        az = self._climb_acceleration(s, velocity[2], dt, learn[1], held_back)
        if feel_wind and self.drag is not None:
            push = self._wind_push(s, dt, self._thrust_for(s, az))
            ax, ay = _clamp(ax - push[0], limit), _clamp(ay - push[1], limit)

        # The rotors only push along the drone's own "up". To accelerate
        # sideways it must lean so that "up" points along the push we want.
        fx, fy, fz = ax, ay, az + self.gravity
        sideways = math.hypot(fx, fy)
        most = fz * math.tan(g.max_tilt)
        if sideways > most:
            fx, fy = fx * most / sideways, fy * most / sideways
        norm = math.sqrt(fx * fx + fy * fy + fz * fz)
        up = (fx / norm, fy / norm, fz / norm)

        # Build the wanted attitude: "up" as above, nose toward the wanted heading.
        yaw = self._advance_yaw(s, yaw_rate, dt)
        heading = (math.cos(yaw), math.sin(yaw), 0.0)
        left = _unit(cross(up, heading))
        nose = cross(left, up)
        wanted = quat_from_matrix(
            (nose[0], left[0], up[0], nose[1], left[1], up[1], nose[2], left[2], up[2])
        )
        return self.fly_attitude(s, wanted, self._thrust_for(s, az), dt, yaw_rate)

    def _own_drag(self, s: SensorReadings, thrust: float) -> float:
        """How hard still air holds the drone back, in m/s^2 for every m/s it flies sideways.

        Most of it is the rotors: a spinning rotor resists being dragged
        sideways through the air, the more so the faster it spins (and how fast
        they spin follows from the thrust being asked for). The rest is the
        body, whose drag grows with the square of the speed.
        """
        full = self.max_thrust * (s.voltage / self.full_voltage) ** 2
        spinning = 4.0 * math.sqrt(max(0.0, thrust) / (4.0 * full))  # the four rotor speeds added up (1 each = flat out)
        return self.drag[0] * spinning + self.drag[1] * math.hypot(s.velocity[0], s.velocity[1])

    def _wind_push(self, s: SensorReadings, dt: float, thrust: float) -> tuple[float, float]:
        """How hard the wind is pushing the drone sideways right now (m/s^2, world axes).

        The rotors can only push along the drone's own "up". So whatever the
        accelerometer feels along the nose, or out to the left, was not the
        rotors: it was the air. Some of that is the drone's own doing (flying
        through still air it meets a headwind, see ``_own_drag``). What is
        left over is wind.

        Leaning against that push straight away is much quicker than waiting
        to be blown off course and then flying back. A very small push is left
        alone: it may be nothing but sensor error, and the integral terms deal
        with what is small and steady.
        """
        g = self.gains
        air = rotate(s.quat, (s.accel[0], s.accel[1], 0.0))
        drag = self._own_drag(s, thrust)
        felt = (air[0] + drag * s.velocity[0], air[1] + drag * s.velocity[1])
        blend = min(1.0, dt / g.wind_tau)
        self._wind = [old + blend * (new - old) for old, new in zip(self._wind, felt)]
        size = math.hypot(self._wind[0], self._wind[1])
        if size <= g.wind_ignore:
            return 0.0, 0.0
        keep = g.wind_feel * min(size - g.wind_ignore, g.wind_limit) / size
        return keep * self._wind[0], keep * self._wind[1]

    def fly_tilt(
        self,
        s: SensorReadings,
        roll: float,
        pitch: float,
        climb_rate: float,
        yaw_rate: float,
        dt: float,
        most: float | None = None,
    ) -> tuple[float, ...]:
        """Pilot-style "stabilise" mode: hold a lean angle, a climb rate and a turn rate.

        Let go of the sticks (all zeros) and the drone levels itself and stops
        climbing, but it keeps whatever sideways speed it had. ``most``: the
        furthest it will lean each way (rad). Left out: ``Gains.max_tilt``.
        """
        g = self.gains
        most = g.max_tilt if most is None else most
        az = self._climb_acceleration(s, climb_rate, dt)
        yaw = self._advance_yaw(s, yaw_rate, dt)
        wanted = quat_from_euler(_clamp(roll, most), _clamp(pitch, most), yaw)
        return self.fly_attitude(s, wanted, self._thrust_for(s, az), dt, yaw_rate)

    def fly_attitude(
        self, s: SensorReadings, wanted: Quat, thrust: float, dt: float, yaw_rate: float = 0.0
    ) -> tuple[float, ...]:
        """Hold an attitude (quaternion) while producing a total thrust (N).

        ``yaw_rate`` is how fast the wanted heading is itself turning (rad/s).
        Passing it straight on to the rate loop lets the drone keep up with a
        heading that is being swept round, instead of trailing behind it.
        """
        g = self.gains
        # The rotation still needed, expressed in the drone's own axes. For
        # small errors its x, y, z parts are half the roll, pitch, yaw error.
        err = quat_multiply(quat_conjugate(s.quat), wanted)
        sign = 2.0 if err[0] >= 0.0 else -2.0  # take the short way round
        rates = (
            _clamp(g.angle_p * sign * err[1], g.max_rate),
            _clamp(g.angle_p * sign * err[2], g.max_rate),
            _clamp(g.yaw_p * sign * err[3] + g.yaw_feed * yaw_rate, g.max_yaw_rate),
        )
        return self.fly_rates(s, rates, thrust, dt)

    def fly_acro(self, s: SensorReadings, rates: Vec3, thrust: float, dt: float) -> tuple[float, ...]:
        """FPV "acro" mode: the pilot asks for a roll, pitch and turn rate (rad/s, about the drone's own axes)
        and a total thrust (N), and that is all.

        Nothing here knows which way is up. There is no lean it levels out
        from and none it stops at: asked to keep pitching, it goes on over,
        upside down and round again. Asked for nothing, it stays at whatever
        attitude it has got to.

        That last part is the one thing done for the pilot. Holding rates of
        zero is not the same as holding still: a knock, or a gyro that reads a
        little off, and the drone has turned a few degrees and stays turned.
        So the rates asked for are added up into an attitude, and that
        attitude is held (the layer above the rate loop, as in every other
        mode). It never gets more than ``acro_lead`` ahead of the drone, or a
        drone that could not keep up would go on turning after the pilot let go.
        """
        g = self.gains
        if self.acro_target is None:
            self.acro_target = s.quat  # keep whatever attitude we start with
        rates = (_clamp(rates[0], g.acro_rate), _clamp(rates[1], g.acro_rate), _clamp(rates[2], g.acro_yaw_rate))
        wanted = quat_normalize(quat_multiply(self.acro_target, quat_from_rotvec(rates[0] * dt, rates[1] * dt, rates[2] * dt)))
        # How far ahead of the drone is that? (As a rotation in the drone's own axes: an axis, times an angle.)
        err = quat_multiply(quat_conjugate(s.quat), wanted)
        if err[0] < 0.0:
            err = (-err[0], -err[1], -err[2], -err[3])  # the short way round
        half = math.sqrt(err[1] ** 2 + err[2] ** 2 + err[3] ** 2)
        angle = 2.0 * math.atan2(half, err[0])
        ahead = [0.0, 0.0, 0.0] if half < 1e-12 else [angle * v / half for v in err[1:]]
        if angle > g.acro_lead:
            ahead = [v * g.acro_lead / angle for v in ahead]
            wanted = quat_normalize(quat_multiply(s.quat, quat_from_rotvec(*ahead)))
        self.acro_target = wanted
        follow = (
            _clamp(rates[0] + g.angle_p * ahead[0], g.acro_rate),
            _clamp(rates[1] + g.angle_p * ahead[1], g.acro_rate),
            _clamp(rates[2] + g.yaw_p * ahead[2], g.acro_yaw_rate),
        )
        return self.fly_rates(s, follow, thrust, dt, twist=g.acro_twist)

    def fly_rates(self, s: SensorReadings, rates: Vec3, thrust: float, dt: float, twist: float = 0.15) -> tuple[float, ...]:
        """Innermost layer: hold roll, pitch and yaw rates (rad/s) at a total thrust (N)."""
        g = self.gains
        torque = [0.0, 0.0, 0.0]
        for axis in range(3):
            kp, ki = (g.rate_p, g.rate_i) if axis < 2 else (g.yaw_rate_p, g.yaw_rate_i)
            error = rates[axis] - s.gyro[axis]
            self._rate_i[axis] = _clamp(self._rate_i[axis] + ki * error * dt, g.rate_i_limit)
            torque[axis] = self.inertia[axis] * (kp * error + self._rate_i[axis])
        # The air drags on the spinning rotors, and they sit above the centre of
        # mass, so flying forward twists the nose up (and flying left rolls the
        # drone right). The integrals above would learn to cancel that, but
        # slowly, and then keep cancelling it for a second or two after the
        # drone has stopped, tipping it the other way. The twist is known from
        # the speed, so cancel it straight away and leave the integrals out of it.
        if g.drag_twist:
            forward, left, _ = rotate(quat_conjugate(s.quat), s.velocity)
            torque[0] -= g.drag_twist * left
            torque[1] += g.drag_twist * forward
        return self.mix(thrust, torque, s.voltage, twist)

    # ------------------------------------------------------------------ mixer
    def mix(self, thrust: float, torque, voltage: float, twist: float = 0.15) -> tuple[float, ...]:
        """Turn "this much total thrust and these three torques" into four throttles.

        ``twist``: the share of one motor's full thrust that turning (yaw) may use.
        """
        # Voltage compensation: a sagging battery spins the motors slower, so the
        # same throttle gives less thrust. Thrust available goes with voltage squared.
        full = self.max_thrust * (voltage / self.full_voltage) ** 2
        # Each motor's share of the torques. A motor on the left (y > 0) pushing
        # harder rolls the drone right (+roll); one at the front (x > 0) pushing
        # harder lifts the nose (-pitch); a counter-clockwise rotor pushing
        # harder twists the body clockwise (-yaw).
        lean = [torque[0] / (4.0 * y) - torque[1] / (4.0 * x) for x, y, _ in self.rotors]
        turn = [_clamp(-spin * torque[2] / (4.0 * self.torque_coeff), twist * full) for _, _, spin in self.rotors]
        share = [a + b for a, b in zip(lean, turn)]
        spread = max(share) - min(share)
        if spread > full:  # asking for more difference than the motors have: scale it down
            share = [v * full / spread for v in share]
        # If everything cannot be satisfied, staying upright wins over holding
        # altitude: slide the average so that no motor saturates.
        base = min(full - max(share), max(-min(share), 0.25 * thrust))
        # Thrust goes with rotor speed squared, so throttle is the square root.
        return tuple(math.sqrt(max(0.0, base + v) / full) for v in share)

    # ------------------------------------------------------------------ pieces
    def _advance_yaw(self, s: SensorReadings, yaw_rate: float, dt: float) -> float:
        if self.yaw_target is None:
            self.yaw_target = s.euler[2]  # keep whatever heading we start with
        self.yaw_target = _wrap(self.yaw_target + yaw_rate * dt)
        return self.yaw_target

    def _climb_acceleration(
        self, s: SensorReadings, climb_rate: float, dt: float, learn: bool = True, held_back: bool = False
    ) -> float:
        low, high = -0.6 * self.gravity, 0.9 * self.gravity
        return self._velocity_axis(2, climb_rate, s.velocity[2], low, high, dt, learn=learn, held_back=held_back)

    def _velocity_axis(
        self,
        axis: int,
        target: float,
        measured: float,
        low: float,
        high: float,
        dt: float,
        gaining: float = 0.0,
        learn: bool = True,
        held_back: bool = False,
    ) -> float:
        """PI controller for one velocity axis. Returns the wanted acceleration (m/s^2).

        ``gaining`` is the speed the drone is about to gain anyway (m/s); it is
        taken off the push, but the integral only ever learns from the speed
        that was really measured.
        """
        g = self.gains
        error = target - measured
        accel = g.vel_p * (error - gaining) + self._vel_i[axis]
        # Anti-windup: the integral exists to cancel small persistent offsets
        # while hovering (a slightly wrong attitude estimate, wind). It must not
        # charge up while cruising or braking, or the drone arrives with a
        # wrong correction and gets pushed back off the target.
        # The exception is a drone that is being held back (see hold_position).
        hovering = abs(target) < g.vel_i_band and abs(error) < g.vel_i_band
        if learn and (hovering or held_back) and low < accel < high:
            push = error if hovering else _clamp(error, g.held_learn)
            self._vel_i[axis] = _clamp(self._vel_i[axis] + g.vel_i * push * dt, g.vel_i_limit)
        return min(high, max(low, accel))

    def _thrust_for(self, s: SensorReadings, az: float) -> float:
        """Total thrust (N) for a vertical acceleration. Leaning costs lift, so divide by cos(tilt).

        (By no more than ``lean_thrust``: 2, which is a lean of 60 degrees. A pilot that leans further than
        that on purpose sets it higher, or it would be short of thrust all the time it does: the racing
        pilot in a hurry, controllers/racer.py. And upside down there is no thrust that would lift:
        every newton pushes the drone at the ground. So none is asked for until it has turned itself the right
        way up again, which the rotors can still do. It loses half as much height that way.)
        """
        if s.up[2] <= 0.0:
            return 0.0
        return self.mass * (az + self.gravity) / max(1.0 / self.gains.lean_thrust, s.up[2])


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _unit(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    return (v[0] / n, v[1] / n, v[2] / n)


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
