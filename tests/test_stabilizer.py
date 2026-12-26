"""Does the classical flight controller keep the drone steady in still air?

These fly the whole stack: sensors (with noise) -> controller -> motors -> physics.
"""

import math

import numpy as np
import pytest

from controllers import FlightController
from controllers.flight_controller import Gains
from env import DroneEnv, EnvConfig
from env.dynamics import MotorParams
from env.rotations import euler_from_quat, rotate
from env.sensors import SensorNoise

CALM = dict(euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))


def fly(env, seconds, seed=0, options=None, before_step=None, yaw_rate=0.0):
    """Fly position-hold and return per-step arrays of distance (m), tilt (rad) and yaw (rad)."""
    env.reset(seed=seed, options=options)
    controller = FlightController.for_drone(env.dyn)
    log = []
    for i in range(int(seconds * 60)):
        if before_step:
            before_step(i, env)
        action = controller.hold_position(env.readings, env.dt, yaw_rate)
        _, _, terminated, _, info = env.step(np.array(action, dtype=np.float32))
        assert not terminated, f"crashed ({info['crash']}) after {i / 60:.2f} s"
        log.append((info["distance"], info["state"]["tilt"], euler_from_quat(info["state"]["quat"])[2]))
    return np.array(log).T


def settle_time(distance, within=0.1):
    away = np.flatnonzero(distance > within)
    return (away[-1] + 1) / 60 if len(away) else 0.0


@pytest.fixture(scope="module")
def env():
    return DroneEnv(EnvConfig(num_obstacles=0))


# ---------------------------------------------------------------- the day-1 goal
@pytest.mark.parametrize("seed", range(10))
def test_steadies_itself_from_a_random_tumbling_start(env, seed):
    distance, tilt, _ = fly(env, 10, seed=seed)
    assert settle_time(distance) < 4.0
    assert distance[-120:].max() < 0.05  # within 5 cm for the last two seconds
    assert np.degrees(tilt[-120:].max()) < 2.5


def test_recovers_from_a_violent_start(env):
    start = dict(
        target=(4, 3, 2), position=(4, 3, 2.3), euler=(0.9, -0.7, 2.0), omega=(4, -3, 2), velocity=(1.5, -1, -1)
    )
    distance, tilt, _ = fly(env, 8, options=start)
    assert np.degrees(tilt.max()) > 50  # it really did start badly
    assert settle_time(distance) < 4.5
    assert distance[-60:].max() < 0.05


def test_recovers_from_lying_almost_on_its_side(env):
    start = dict(CALM, target=(4, 3, 2.5), position=(4, 3, 2.5), euler=(1.4, 0.0, 0.0))  # 80 degrees of roll
    distance, tilt, _ = fly(env, 8, options=start)
    assert distance[-60:].max() < 0.05 and np.degrees(tilt[-60:].max()) < 2.5


def test_recovers_from_a_knock(env):
    def knock(i, env):
        if i == 180:
            env.dyn.apply_impulse(dv=(1.5, -1.0, 0.5), domega=(4.0, -3.0, 2.0))

    distance, tilt, _ = fly(env, 10, options=dict(CALM, target=(4, 3, 2), position=(4, 3, 2)), before_step=knock)
    assert distance[170:180].max() < 0.05  # steady before
    assert distance[180:300].max() > 0.2  # properly disturbed
    assert distance[-120:].max() < 0.05  # steady again


def test_flies_to_a_new_waypoint(env):
    def hop(i, env):
        if i == 120:
            env.set_waypoint(5.0, 2.0, 2.5)

    distance, tilt, _ = fly(env, 9, options=dict(CALM, target=(3, 3, 2), position=(3, 3, 2)), before_step=hop)
    assert distance[120] > 2.0
    assert distance[120 + 300 :].max() < 0.15  # there within five seconds
    assert distance[-60:].max() < 0.04
    assert np.degrees(tilt.max()) < 35


# ---------------------------------------------------------------- wind
def in_wind(steady, turbulence=0.0, seconds=14.0, gains=None):
    """Hover in a wind blowing along +x, which starts all at once.

    Returns the distance from the target at every step, the controller, and the
    longest time the drone stood still although it was being asked to move.
    """
    from env.wind import WindConfig

    windy = DroneEnv(EnvConfig(num_obstacles=0, wind=WindConfig(steady=(steady, 0.0, 0.0), turbulence=turbulence)))
    windy.reset(seed=1, options={**CALM, "position": (4.0, 3.0, 2.0), "target": (4.0, 3.0, 2.0)})
    controller = FlightController.for_drone(windy.dyn, gains)
    distance, held = [], 0.0
    for _ in range(int(seconds * 60)):
        _, _, terminated, _, info = windy.step(np.array(controller.hold_position(windy.readings, windy.dt), dtype=np.float32))
        assert not terminated, f"crashed ({info['crash']})"
        distance.append(info["distance"])
        held = max(held, controller._held_for)
    return np.array(distance), controller, held


NUMB = dict(wind_feel=0.0)  # a controller that cannot feel the wind, and has only its integral terms to fall back on


def test_it_feels_a_wind_and_leans_into_it_before_being_blown_far():
    """A 4 m/s wind that starts all at once. The accelerometer feels the push within a tenth of a second."""
    distance, controller, _ = in_wind(4.0)
    numb, _, _ = in_wind(4.0, gains=Gains(**NUMB))
    assert distance.max() < 0.45 and distance.max() < 0.7 * numb.max()  # blown less far...
    assert distance[60:300].mean() < 0.5 * numb[60:300].mean()  # ...and back much sooner
    assert distance[-180:].max() < 0.04
    assert 1.3 < controller._wind[0] < 1.9 and abs(controller._wind[1]) < 0.15  # m/s^2: what a 4 m/s wind along +x does
    assert abs(controller._vel_i[0]) < 0.6  # the integral is left with only the little that was not felt


def test_gusts_do_less_when_they_are_felt():
    distance, _, _ = in_wind(3.0, turbulence=0.9, seconds=20.0)
    numb, _, _ = in_wind(3.0, turbulence=0.9, seconds=20.0, gains=Gains(**NUMB))
    assert distance[-600:].mean() < 0.9 * numb[-600:].mean() and distance[-600:].max() < 0.75 * numb[-600:].max()


def test_in_still_air_feeling_for_wind_changes_nothing(env):
    """Flying through still air makes a headwind. That is the drone's own doing, and must not be leant against."""

    def hops(gains):
        env.reset(seed=3, options={**CALM, "position": (2.0, 2.0, 1.5), "target": (2.0, 2.0, 1.5)})
        controller = FlightController.for_drone(env.dyn, gains)
        track, felt = [], []
        for step in range(900):
            if step == 120:
                env.set_waypoint(5.0, 4.0, 2.5)  # a long hop, at over 2 m/s
            if step == 480:
                env.set_waypoint(2.5, 2.0, 1.2)
            env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
            track.append(env.dyn.position)
            felt.append(math.hypot(*controller._wind))
        return np.array(track), np.array(felt), controller

    track, felt, controller = hops(None)
    numb, _, _ = hops(Gains(**NUMB))
    assert np.linalg.norm(np.diff(track, axis=0), axis=1).max() * 60 > 2.0  # it did fly fast
    assert felt.max() < 0.5  # m/s^2: at worst the push of a 1.3 m/s breeze, for a moment, as it tips over to set off
    assert felt[-120:].max() < controller.gains.wind_ignore  # and hovering, nothing it would act on
    assert np.linalg.norm(track - numb, axis=1).max() < 0.02  # the two flights are the same to within 2 cm


def test_the_drones_own_drag_is_what_the_simulator_says_it_is():
    """Cruising through still air, the accelerometer feels a headwind. The controller's figure for it must match."""
    env = DroneEnv(EnvConfig(num_obstacles=0, noise=SensorNoise.none()))
    env.reset(seed=0, options={**CALM, "position": (1.0, 3.0, 2.0), "target": (1.0, 3.0, 2.0)})
    controller = FlightController.for_drone(env.dyn)
    felt, expected = [], []
    for step in range(240):
        env.step(np.array(controller.fly_velocity(env.readings, (1.5, 0.0, 0.0), env.dt), dtype=np.float32))
        if step > 150:
            s = env.readings
            felt.append(-rotate(s.quat, (s.accel[0], s.accel[1], 0.0))[0] / s.velocity[0])
            expected.append(controller._own_drag(s, controller._thrust_for(s, 0.0)))
    assert 1.2 < env.dyn.vx < 1.6
    assert 0.3 < np.mean(felt) < 0.45  # m/s^2 of headwind for every m/s
    assert np.mean(expected) == pytest.approx(np.mean(felt), rel=0.1)


def test_only_position_hold_feels_for_wind():
    """The game flies with fly_velocity, on and off the floor. Standing on the floor, an accelerometer feels the floor."""
    from env.wind import WindConfig

    windy = DroneEnv(EnvConfig(num_obstacles=0, wind=WindConfig(steady=(4.0, 0.0, 0.0))))
    windy.reset(seed=1, options={**CALM, "position": (4.0, 3.0, 2.0), "target": (4.0, 3.0, 2.0)})
    controller = FlightController.for_drone(windy.dyn)
    for _ in range(120):
        windy.step(np.array(controller.fly_velocity(windy.readings, (0.0, 0.0, 0.0), windy.dt), dtype=np.float32))
    assert controller._wind == [0.0, 0.0]
    for _ in range(30):
        windy.step(np.array(controller.fly_velocity(windy.readings, (0.0, 0.0, 0.0), windy.dt, feel_wind=True), dtype=np.float32))
    assert controller._wind[0] > 1.0  # asked to, it does


# The integral terms are what is left when the wind cannot be felt (or for the part of it that is too small to act on).
def test_a_steady_wind_is_leaned_into_until_the_drone_is_back_on_target():
    distance, controller, held = in_wind(4.0, gains=Gains(**NUMB))
    assert distance[:180].max() > 0.3  # the wind did blow it well off target at first
    assert held > controller.gains.held_after  # and held it there, until the rule switched on
    assert distance[-180:].max() < 0.04  # and it is back, within 4 cm, leaning into the wind
    assert controller._vel_i[0] < -1.0  # the push against the wind is in the integral (m/s^2, upwind)
    assert abs(controller._vel_i[1]) < 0.3  # and only there


def test_without_the_held_back_rule_the_wind_would_keep_it_off_target_for_good():
    """Why the rule exists: pushed further off than the integral's "only while hovering" band, nothing is learned."""
    distance, controller, _ = in_wind(4.0, gains=Gains(held_after=math.inf, **NUMB))
    assert distance[-180:].min() > 0.3 and abs(controller._vel_i[0]) < 0.3


def test_a_light_wind_is_dealt_with_too():
    distance, controller, _ = in_wind(1.0, gains=Gains(**NUMB))
    assert distance.max() < 0.25 and distance[-180:].max() < 0.03
    assert -0.6 < controller._vel_i[0] < -0.02  # a little lean is enough


def test_gusts_push_it_about_but_it_stays_near_the_target():
    distance, _, _ = in_wind(3.0, turbulence=0.9, seconds=20.0)
    assert distance[-600:].mean() < 0.25 and distance[-600:].max() < 0.6


def test_in_still_air_the_held_back_rule_never_switches_on(env):
    """Flying to a waypoint must not look like being held back: the integral would wind up on the way."""
    env.reset(seed=3, options={**CALM, "position": (2.0, 2.0, 1.5), "target": (2.0, 2.0, 1.5)})
    controller = FlightController.for_drone(env.dyn)
    longest = 0.0
    for step in range(900):
        if step == 120:
            env.set_waypoint(5.0, 4.0, 2.5)  # a long hop, from a standing start
        if step == 480:
            env.set_waypoint(2.5, 2.0, 1.2)  # and back again
        env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
        longest = max(longest, controller._held_for)
    assert 0.1 < longest < 0.6 * controller.gains.held_after  # it noticed the standing starts, and was nowhere near switching on


def test_holds_its_heading(env):
    _, _, yaw = fly(env, 6, options=dict(CALM, target=(4, 3, 2), position=(4, 3, 2), euler=(0.0, 0.0, 1.0)))
    assert np.abs(yaw - 1.0).max() < 0.05


def test_turns_on_command_without_drifting_off(env):
    distance, _, yaw = fly(env, 4, options=dict(CALM, target=(4, 3, 2), position=(4, 3, 2)), yaw_rate=1.0)
    turned = np.unwrap(yaw)[-1]
    assert 3.2 < turned < 4.1  # 1 rad/s for 4 s, trailing the command slightly
    assert distance.max() < 0.1


def test_copes_with_sluggish_motors():
    """Motors twice as slow as the controller was tuned for: a check on stability margin."""
    slow = DroneEnv(EnvConfig(num_obstacles=0, motor=MotorParams(tau_spool_up=0.09, tau_spool_down=0.14)))
    distance, tilt, _ = fly(slow, 10, seed=1)
    assert distance[-120:].max() < 0.05
    assert np.degrees(tilt[-120:].max()) < 3.0


def test_holds_within_a_millimetre_with_perfect_sensors():
    """Whatever error is left with real sensors comes from sensor noise, not from the controller."""
    perfect = DroneEnv(EnvConfig(num_obstacles=0, noise=SensorNoise.none()))
    distance, _, _ = fly(perfect, 12, seed=2)
    assert distance[-60:].max() < 0.001


# ---------------------------------------------------------------- stopping dead
def cruise_then_stop(env, controller, speed=2.0, cruise=2.5, watch=3.0, learn=(True, True)):
    """Fly east at ``speed``, then ask for a stop. Returns the eastward speed (m/s) at every step after that."""
    env.reset(seed=0, options=dict(CALM, target=(2.0, 3.0, 2.0), position=(2.0, 3.0, 2.0), obstacles=[]))
    for _ in range(int(cruise * 60)):
        env.step(np.array(controller.fly_velocity(env.readings, (speed, 0.0, 0.0), env.dt), dtype=np.float32))
    after = []
    for _ in range(int(watch * 60)):
        action = controller.fly_velocity(env.readings, (0.0, 0.0, 0.0), env.dt, learn=learn)
        _, _, terminated, _, _ = env.step(np.array(action, dtype=np.float32))
        assert not terminated
        after.append(env.dyn.vx)
    return np.array(after)


def test_braking_to_a_stop_does_not_swing_back(env):
    """Leaning takes time, so a plain velocity loop is still leaning back when the speed reaches zero."""
    after = cruise_then_stop(env, FlightController.for_drone(env.dyn), learn=(False, False))
    assert after[0] > 1.8 and abs(after[-1]) < 0.06
    assert after.min() > -0.06  # sensor noise alone is about 0.04 m/s
    plain = cruise_then_stop(env, FlightController.for_drone(env.dyn, Gains(vel_lead=0.0)), learn=(False, False))
    assert plain.min() < -0.12  # without looking ahead it does swing back


def test_the_twist_from_rotor_drag_is_cancelled_straight_away():
    """Left to the rate integral, the correction lingers for seconds after the drone has stopped."""
    learned = {}
    for name, gains in (("fed forward", Gains()), ("integral only", Gains(drag_twist=0.0))):
        quiet = DroneEnv(EnvConfig(num_obstacles=0, noise=SensorNoise.none()))
        quiet.reset(seed=0, options=dict(CALM, target=(2.0, 3.0, 2.0), position=(2.0, 3.0, 2.0), obstacles=[]))
        controller = FlightController.for_drone(quiet.dyn, gains)
        for _ in range(180):  # hover: the integral learns where the centre of mass is
            quiet.step(np.array(controller.fly_velocity(quiet.readings, (0.0, 0.0, 0.0), quiet.dt), dtype=np.float32))
        hovering = controller._rate_i[1]
        for _ in range(180):  # cruise
            quiet.step(np.array(controller.fly_velocity(quiet.readings, (2.0, 0.0, 0.0), quiet.dt), dtype=np.float32))
        learned[name] = abs(controller._rate_i[1] - hovering)
    assert learned["integral only"] > 4.0  # rad/s^2 that then has to be un-learned after stopping
    assert learned["fed forward"] < 0.3 * learned["integral only"]


def test_the_integrals_stand_still_when_told_not_to_learn(env):
    env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 3.0, 2.0)))
    controller = FlightController.for_drone(env.dyn)
    controller._vel_i[:] = [0.2, -0.1, 0.3]
    for _ in range(30):
        action = controller.fly_velocity(env.readings, (0.0, 0.0, 0.0), env.dt, learn=(False, False))
        env.step(np.array(action, dtype=np.float32))
    assert controller._vel_i == pytest.approx([0.2, -0.1, 0.3], abs=0.02)  # only the turn with the heading moves them
    for _ in range(30):
        action = controller.fly_velocity(env.readings, (0.0, 0.0, 0.0), env.dt, learn=(False, True))
        env.step(np.array(action, dtype=np.float32))
    assert controller._vel_i[:2] == pytest.approx([0.2, -0.1], abs=0.02) and controller._vel_i[2] != pytest.approx(0.3)


def test_what_the_sideways_integral_learned_turns_with_the_drone(env):
    """It mostly cancels the drone's own slightly tilted idea of level, so it belongs to the drone, not the room."""
    controller = FlightController.for_drone(env.dyn)
    env.reset(seed=0, options=dict(CALM, euler=(0.0, 0.0, 0.0), target=(4.0, 3.0, 2.0), position=(4.0, 3.0, 2.0)))
    controller.fly_velocity(env.readings, (0.0, 0.0, 0.0), env.dt, learn=(False, False))
    controller._vel_i[:2] = [0.5, 0.0]
    env.reset(seed=0, options=dict(CALM, euler=(0.0, 0.0, math.pi / 2), target=(4.0, 3.0, 2.0), position=(4.0, 3.0, 2.0)))
    controller.fly_velocity(env.readings, (0.0, 0.0, 0.0), env.dt, learn=(False, False))
    assert controller._vel_i[:2] == pytest.approx([0.0, 0.5], abs=0.03)


# ---------------------------------------------------------------- stabilise mode
def lean(env, roll, pitch, yaw=0.0):
    """Hover level for 2 s, then hold a lean for 1 s. Returns the drone and its change in velocity.

    The level hover first gives the controller time to trim out the drone's
    nose-heaviness, so what we measure afterwards is the effect of the lean alone.
    """
    env.reset(seed=0, options=dict(CALM, target=(4, 3, 2), position=(4, 3, 2), euler=(0.0, 0.0, yaw)))
    controller = FlightController.for_drone(env.dyn)

    def hold(roll, pitch, steps):
        for _ in range(steps):
            env.step(np.array(controller.fly_tilt(env.readings, roll, pitch, 0.0, 0.0, env.dt), dtype=np.float32))
        return env.dyn.velocity

    before = hold(0.0, 0.0, 120)
    after = hold(roll, pitch, 60)
    return env.dyn, tuple(a - b for a, b in zip(after, before))


def test_leaning_forward_flies_forward(env):
    dyn, (dvx, dvy, dvz) = lean(env, 0.0, 0.2)
    assert dyn.euler[1] == pytest.approx(0.2, abs=0.04)
    assert dvx > 0.8 and abs(dvy) < 0.15
    assert abs(dvz) < 0.3  # it adds thrust to make up for the lean, so it does not sink


def test_leaning_right_flies_right(env):
    dyn, (dvx, dvy, _) = lean(env, 0.2, 0.0)
    assert dyn.euler[0] == pytest.approx(0.2, abs=0.04)
    assert dvy < -0.8 and abs(dvx) < 0.15  # +y is left


def test_forward_means_wherever_the_nose_points(env):
    _, (dvx, dvy, _) = lean(env, 0.0, 0.2, yaw=math.pi / 2)  # facing north
    assert dvy > 0.8 and abs(dvx) < 0.15


def test_letting_go_of_the_sticks_levels_the_drone(env):
    start = dict(target=(4, 3, 2), position=(4, 3, 2.5), euler=(0.5, -0.4, 0.3), omega=(2, 2, 1), velocity=(0, 0, 0))
    env.reset(seed=0, options=start)
    controller = FlightController.for_drone(env.dyn)
    for _ in range(120):
        env.step(np.array(controller.fly_tilt(env.readings, 0.0, 0.0, 0.0, 0.0, env.dt), dtype=np.float32))
    assert math.degrees(env.dyn.tilt) < 2.0
    assert abs(env.dyn.vz) < 0.15


# ---------------------------------------------------------------- mixer
@pytest.fixture()
def controller(env):
    env.reset(seed=0)
    return FlightController.for_drone(env.dyn)


def test_mixer_pure_thrust_is_shared_equally(controller):
    throttles = controller.mix(8.0, (0.0, 0.0, 0.0), controller.full_voltage)
    assert throttles == pytest.approx([math.sqrt(2.0 / controller.max_thrust)] * 4)


def test_mixer_torques_go_to_the_right_motors(controller):
    """Motor order: 1 front-right, 2 rear-left, 3 front-left, 4 rear-right."""
    volts = controller.full_voltage
    m1, m2, m3, m4 = controller.mix(8.0, (0.05, 0.0, 0.0), volts)  # roll right: left side up
    assert m2 > m1 and m3 > m4 and m2 == pytest.approx(m3) and m1 == pytest.approx(m4)
    m1, m2, m3, m4 = controller.mix(8.0, (0.0, 0.05, 0.0), volts)  # nose down: rear up
    assert m2 > m1 and m4 > m3 and m2 == pytest.approx(m4) and m1 == pytest.approx(m3)
    m1, m2, m3, m4 = controller.mix(8.0, (0.0, 0.0, 0.01), volts)  # turn left: clockwise pair (3, 4) up
    assert m3 > m1 and m4 > m2 and m3 == pytest.approx(m4) and m1 == pytest.approx(m2)


def test_mixer_output_produces_the_requested_thrust_and_torque(controller, env):
    """Feed the mixer's answer through the motor model and check we get back what we asked for."""
    wanted_thrust, wanted = 8.5, (0.04, -0.03, 0.008)
    throttles = controller.mix(wanted_thrust, wanted, controller.full_voltage)
    thrusts = [controller.max_thrust * t * t for t in throttles]
    assert sum(thrusts) == pytest.approx(wanted_thrust)
    rotors = env.dyn.airframe.rotors
    assert sum(r.y * t for r, t in zip(rotors, thrusts)) == pytest.approx(wanted[0])
    assert sum(-r.x * t for r, t in zip(rotors, thrusts)) == pytest.approx(wanted[1])
    assert sum(-r.spin * controller.torque_coeff * t for r, t in zip(rotors, thrusts)) == pytest.approx(wanted[2])


def test_mixer_never_asks_for_the_impossible(controller):
    for thrust, torque in [(0.0, (0.5, 0.5, 0.1)), (40.0, (-0.5, 0.3, -0.1)), (9.0, (3.0, -3.0, 1.0))]:
        throttles = controller.mix(thrust, torque, 14.0)
        assert all(0.0 <= t <= 1.0 for t in throttles)


def test_mixer_keeps_attitude_authority_when_thrust_is_maxed(controller, env):
    """Asked for far too much thrust *and* a roll, it gives up thrust, not the roll."""
    throttles = controller.mix(100.0, (0.1, 0.0, 0.0), controller.full_voltage)
    thrusts = [controller.max_thrust * t * t for t in throttles]
    assert max(throttles) == pytest.approx(1.0)
    assert sum(r.y * t for r, t in zip(env.dyn.airframe.rotors, thrusts)) == pytest.approx(0.1)  # the full roll torque


def test_mixer_compensates_for_a_sagging_battery(controller):
    fresh = controller.mix(8.0, (0.0, 0.0, 0.0), controller.full_voltage)
    tired = controller.mix(8.0, (0.0, 0.0, 0.0), 0.9 * controller.full_voltage)
    assert tired[0] == pytest.approx(fresh[0] / 0.9)


def _righting(roll_degrees: float, pitch_degrees: float = 0.0):
    """Let go of the drone at an angle in open air, holding position: how far it falls (m), and how it ends up."""
    from env.dynamics import DroneDynamics
    from env.rotations import quat_from_euler
    from env.sensors import SensorSuite
    from env.world import World

    start = (500.0, 500.0, 500.0)
    dyn = DroneDynamics()
    dyn.reset(start, quat=quat_from_euler(math.radians(roll_degrees), math.radians(pitch_degrees), 0.0))
    world, sensors, rng = World((1000.0, 1000.0, 1000.0)), SensorSuite(), np.random.default_rng(0)
    sensors.reset(dyn, rng)
    controller = FlightController.for_drone(dyn)
    lowest, dt = start[2], 1.0 / 60.0
    for _ in range(600):
        throttles = controller.hold_position(sensors.read(dyn, world, start, dt, rng), dt)
        dyn.step(throttles, dt / 2)
        dyn.step(throttles, dt / 2)
        dyn.refresh_accelerations()
        lowest = min(lowest, dyn.z)
    return start[2] - lowest, math.dist(dyn.position, start), dyn.tilt


def test_upside_down_it_asks_for_no_thrust_until_it_is_the_right_way_up():
    """Thrust was divided by the cosine of the lean, floored at a half: upside down that doubled it, straight at the ground."""
    from types import SimpleNamespace

    controller = FlightController.for_drone(DroneEnv(EnvConfig(num_obstacles=0)).dyn)
    weight = controller.mass * controller.gravity
    thrust = lambda up: controller._thrust_for(SimpleNamespace(up=(0.0, math.sqrt(max(0.0, 1.0 - up * up)), up)), 0.0)  # noqa: E731
    assert thrust(1.0) == pytest.approx(weight) and thrust(0.8) == pytest.approx(weight / 0.8)
    assert thrust(0.3) == pytest.approx(2.0 * weight)  # (never more than twice the weight)
    assert thrust(0.0) == 0.0 and thrust(-0.4) == 0.0 and thrust(-1.0) == 0.0
    # Let go of upside down, it rights itself, and falls about half as far as it used to (5.6 m).
    fell, off, tilt = _righting(180.0)
    assert fell < 3.2 and off < 0.03 and tilt < 0.02
    fell, off, tilt = _righting(135.0)
    assert fell < 1.3 and off < 0.03 and tilt < 0.02  # (used to be 1.6 m)
    # Leaning as far as it ever does in the game (past a right angle it counts as a crash), nothing has changed.
    assert _righting(60.0)[0] < 0.05 and _righting(89.0)[0] < 0.25
