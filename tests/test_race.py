"""The race: the gates, the racing line, the clock, the pilot that flies it, and the game played on it."""

import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from controllers.racer import LEAN, Racer, racing_gains
from env import TELEMETRY_FIELDS, DroneEnv, EnvConfig, RaceEnv, race_config
from env import race as rc
from env.drone_env import FAST_SCALE, ROOMS
from env.factory import hover_throttle, make_race_env, to_action, to_throttle
from env.rotations import rotate_inverse
from game import ACRO, CRASHED, EASY, FLYING, LANDED, SPORT, Controls
from race_game import GATE_AFTER, NEXT_GATE, RACER, RaceAutoPilot, RaceGame, clock

HUGE = ROOMS["huge"]
PACE = TELEMETRY_FIELDS.index("pace")


def course(seed: int = 3):
    gates = rc.build(HUGE, seed)
    return gates, rc.RaceLine(gates)


# ---------------------------------------------------------------- a gate
def test_a_gate_is_a_frame_of_boxes_round_an_opening():
    gate = rc.Gate(40.0, 30.0, 8.0, 0)  # flown through eastwards
    boxes = np.array(gate.boxes())
    assert len(boxes) == 4  # two posts, the bar across the top, and the sill (the opening is off the floor)
    # Nothing of the frame is inside the opening, and the frame closes it in on all four sides.
    for y, z in ((30.0, 8.0), (27.6, 5.6), (32.4, 10.4)):
        inside = (boxes[:, 0] <= 40.0) & (40.0 <= boxes[:, 3]) & (boxes[:, 1] <= y) & (y <= boxes[:, 4]) & (boxes[:, 2] <= z) & (z <= boxes[:, 5])
        assert not inside.any()
    for y, z in ((27.3, 8.0), (32.7, 8.0), (30.0, 10.7), (30.0, 5.3)):  # just outside the opening: in the frame
        inside = (boxes[:, 0] <= 40.0) & (40.0 <= boxes[:, 3]) & (boxes[:, 1] <= y) & (y <= boxes[:, 4]) & (boxes[:, 2] <= z) & (z <= boxes[:, 5])
        assert inside.any()
    assert boxes[:, 2].min() == 0.0  # the posts stand on the floor
    # An opening that stands on the floor has no sill.
    assert len(rc.Gate(40.0, 30.0, rc.OPENING / 2, 1).boxes()) == 3


@pytest.mark.parametrize("facing", [0, 1, 2, 3])
def test_a_gate_is_only_flown_through_the_right_way_and_through_the_opening(facing):
    gate = rc.Gate(40.0, 30.0, 8.0, facing)
    n, left = np.array(gate.normal), np.array(gate.across)
    centre = np.array(gate.centre)
    assert gate.crossed(centre - n, centre + n)  # straight through the middle
    assert not gate.crossed(centre + n, centre - n)  # the wrong way
    assert not gate.crossed(centre - 2 * n, centre - n)  # not there yet
    assert not gate.crossed(centre + n, centre + 2 * n)  # already past
    assert gate.crossed(centre - n + 2.4 * left, centre + n + 2.4 * left)  # just inside a post
    assert not gate.crossed(centre - n + 2.6 * left, centre + n + 2.6 * left)  # round the outside of it
    assert not gate.crossed(centre - n + (0, 0, 2.6), centre + n + (0, 0, 2.6))  # over the top
    assert gate.ahead_of(centre + 3 * n) == pytest.approx(3.0) and gate.ahead_of(centre - 3 * n) == pytest.approx(-3.0)


# ---------------------------------------------------------------- a course
def test_the_same_number_builds_the_same_course_and_another_number_another():
    assert rc.build(HUGE, 7) == rc.build(HUGE, 7)
    assert rc.build(HUGE, 7) != rc.build(HUGE, 8)
    assert len(rc.build(HUGE, 7, gates=5)) == 5


@pytest.mark.parametrize("seed", range(40))
def test_every_course_can_be_raced(seed):
    gates, line = course(seed)
    assert 7 <= len(gates) <= 10
    for k, gate in enumerate(gates):
        # Inside the room, clear of the walls, the floor and the ceiling.
        assert rc.EDGE - 1e-6 <= gate.x <= HUGE[0] - rc.EDGE + 1e-6 and rc.EDGE - 1e-6 <= gate.y <= HUGE[1] - rc.EDGE + 1e-6
        assert gate.z - gate.height / 2 >= 0.0 and gate.z + gate.height / 2 + rc.POST <= HUGE[2] - 1.0
        assert math.dist(gate.centre, gates[k - 1].centre) >= rc.APART
    # The racing line keeps clear of every frame (through a gate it is 2.5 m from the posts).
    assert rc.clearance(gates, line) >= rc.CLEAR
    boxes = np.array(rc.frames(gates))
    assert (boxes[:, :3] >= -1e-9).all() and (boxes[:, 3:] <= np.array(HUGE) + 1e-9).all()


def test_the_line_keeps_clear_because_courses_that_do_not_are_drawn_again():
    """(Reversing the fix: the first ring drawn is not always one that can be raced.)"""
    first = [rc._ring(HUGE, np.random.default_rng([seed, 6021, 0])) for seed in range(60)]
    tight = [ring for ring in first if rc.clearance(ring, rc.RaceLine(ring)) < rc.CLEAR]
    assert tight, "every first ring could be raced: the redraw is no longer tested by this"
    assert all(rc.clearance(*course(seed)) >= rc.CLEAR for seed in range(60))


# ---------------------------------------------------------------- the racing line
@pytest.mark.parametrize("seed", [0, 3, 11])
def test_the_line_goes_through_the_middle_of_every_gate_in_order(seed):
    gates, line = course(seed)
    assert line.marks == sorted(line.marks) and line.marks[0] == 0.0 and line.marks[-1] < line.length
    for gate, mark in zip(gates, line.marks):
        assert math.dist(line.point(mark), gate.centre) < 0.05
        # ...and through it the right way.
        before, after = line.point(mark - 1.0), line.point(mark + 1.0)
        assert gate.crossed(before, after)
    assert line.point(line.length + 3.0) == pytest.approx(line.point(3.0))  # it goes on round
    assert 100.0 < line.length < 200.0


@pytest.mark.parametrize("seed", [0, 3, 11])
def test_the_lines_speeds_can_be_flown(seed):
    gates, line = course(seed)
    speeds, spacing = line.speeds, line.spacing
    assert speeds.max() <= 20.0 + 1e-9 and speeds.min() > 3.0
    # Never more sideways acceleration than the grip allowed, never braking or gathering speed harder than allowed.
    assert (speeds**2 * line.bend <= 13.0 + 1e-6).all()
    gain = (np.roll(speeds, -1) ** 2 - speeds**2) / (2.0 * spacing)
    assert gain.max() <= 10.0 + 1e-6 and gain.min() >= -8.0 - 1e-6
    # A slower line is slower everywhere, and no quicker anywhere.
    gentle = rc.RaceLine(gates, fastest=14.0, grip=7.0, push=6.0, brake=5.0)
    assert (gentle.speeds <= speeds + 1e-9).all() and gentle.speeds.max() <= 14.0 + 1e-9


def test_nearest_finds_the_place_on_the_stretch_that_leads_to_a_gate():
    gates, line = course(3)
    start, end = line.stretch(2)
    assert start == line.marks[1] and end == line.marks[2]
    start, end = line.stretch(0)  # the stretch that leads to the first gate runs round the end of the line
    assert start == line.marks[-1] and end == pytest.approx(line.length)
    along = 0.5 * (line.marks[1] + line.marks[2])
    spot = np.array(line.point(along)) + (0.0, 0.0, 0.7)
    found, off = line.nearest(spot, 2)
    assert found == pytest.approx(along, abs=0.6) and off == pytest.approx(0.7, abs=0.2)


def test_the_start_is_on_the_floor_under_the_line_before_the_first_gate():
    gates, line = course(3)
    x, y, bearing = rc.start_spot(gates, line)
    assert rc.EDGE / 2 < x < HUGE[0] - rc.EDGE / 2 and rc.EDGE / 2 < y < HUGE[1] - rc.EDGE / 2
    first = gates[0]
    assert first.ahead_of((x, y, 0.0)) < -3.0  # short of the first gate
    to_gate = math.atan2(first.y - y, first.x - x)
    assert abs(math.atan2(math.sin(to_gate - bearing), math.cos(to_gate - bearing))) < math.radians(60)
    # Nothing stands on it.
    boxes = np.array(rc.frames(gates))
    over = (boxes[:, 0] - 0.6 <= x) & (x <= boxes[:, 3] + 0.6) & (boxes[:, 1] - 0.6 <= y) & (y <= boxes[:, 4] + 0.6)
    assert not over.any()


# ---------------------------------------------------------------- the rules
def through(race, k, dt=0.5):
    """Fly straight through gate ``k``."""
    gate = race.course[k]
    centre, n = np.array(gate.centre), np.array(gate.normal)
    return race.update(centre - n, centre + n, dt)


def test_the_clock_starts_at_the_first_gate_and_a_lap_is_every_gate_in_order():
    gates, _ = course(3)
    race = rc.Race(gates, laps=2)
    assert race.clock is None and not race.running and race.next == 0 and race.best_lap is None
    race.update((1.0, 1.0, 1.0), (1.5, 1.0, 1.0), 0.5)  # flying about before the start: nothing is timed
    assert race.clock is None
    assert not through(race, 1) and race.next == 0  # the second gate first: it does not count
    assert through(race, 0) and race.just_passed == 0
    assert race.clock == 0.0 and race.running and race.next == 1 and race.passed == 1 and race.lap == 0
    race.update((1.0, 1.0, 1.0), (1.5, 1.0, 1.0), 0.5)
    assert race.clock == 0.5 and race.just_passed is None
    assert not through(race, 0)  # the first gate again, out of turn
    for k in range(1, len(gates)):
        assert through(race, k)
    assert race.lap == 0 and race.next == 0  # every gate flown, and the lap is not over until the first comes round again
    assert through(race, 0)
    assert race.lap == 1 and race.lap_times == [pytest.approx(race.clock)] and race.lap_clock == 0.0 and race.finished is None
    for k in range(1, len(gates)):
        through(race, k)
    through(race, 0)
    assert race.lap == 2 and race.finished == pytest.approx(race.clock) and not race.running
    assert sum(race.lap_times) == pytest.approx(race.finished) and race.best_lap == min(race.lap_times)
    stopped = race.clock
    through(race, 1)  # flying on after the finish: the clock has stopped, and no more laps are counted
    through(race, 2)
    assert race.clock == stopped and race.lap == 2 and len(race.lap_times) == 2
    race.restart()
    assert race.clock is None and race.passed == 0 and race.lap_times == [] and race.finished is None


# ---------------------------------------------------------------- the guide
def test_the_guide_leads_along_the_line_at_the_lines_speed():
    gates, line = course(3)
    race = rc.Race(gates)
    guide = rc.Guide(line, race)
    guide.joined = True
    along = line.marks[-1] + 6.0
    here = line.point(along)
    carrot, pace = guide.update(here, line.speed(along))
    ahead = np.array(carrot) - here
    way = np.array(line.point(along + 1.0)) - here
    assert 3.0 - 1e-6 <= np.linalg.norm(ahead) <= 8.0 + 1e-6  # the faster, the further ahead
    assert float(ahead @ way) / (np.linalg.norm(ahead) * np.linalg.norm(way)) > 0.8  # the way the line runs
    assert guide.off < 0.3 and not guide.missed  # (measured to the nearest point of the line: they are half a metre apart)
    assert 0.6 * line.speed(along) <= pace <= 1.6 * line.speed(along)


def test_in_a_bend_the_guide_leans_in_by_the_speed_that_is_being_flown():
    """Going round a bend takes a push towards its middle, by the square of the speed. A drone that is
    flying slower than the line needs less of it: given the line's full share, it cut the corner into a post."""
    gates, line = course(3)
    sharpest = float(np.argmax(line.bend)) * line.spacing
    here, way = np.array(line.point(sharpest)), np.array(line.point(sharpest + 0.5)) - line.point(sharpest)
    inward = np.array(line.curl(sharpest))
    inward = inward / np.linalg.norm(inward)

    def leans_in(speed: float) -> float:
        race = rc.Race(gates)
        race.next = next((k for k, mark in enumerate(line.marks) if mark > sharpest), 0)
        guide = rc.Guide(line, race)
        guide.joined = True
        carrot, _ = guide.update(here, speed)
        ahead = np.array(carrot) - here
        return float(ahead @ inward) / float(np.linalg.norm(ahead))

    fast, slow = leans_in(line.speed(sharpest)), leans_in(1.0)
    assert fast > slow + 0.05 and fast > 0.1


def test_from_the_pad_the_guide_first_goes_to_the_line_and_only_then_along_it():
    gates, line = course(3)
    race = rc.Race(gates)
    guide = rc.Guide(line, race)
    x, y, _ = rc.start_spot(gates, line)
    carrot, pace = guide.update((x, y, 0.2), 0.0)
    assert not guide.joined and guide.off > 3.0
    assert carrot[2] > 2.0 and math.hypot(carrot[0] - x, carrot[1] - y) < 3.0  # up to the line, not off along it
    assert pace <= math.sqrt(2.0 * rc.Guide.JOIN * guide.off) + 1e-6  # no faster than it can stop at the line
    on_the_line = line.point(guide.along)
    guide.update(on_the_line, 2.0)
    assert guide.joined


def test_a_gate_flown_past_on_the_outside_is_gone_back_for():
    gates, line = course(3)
    race = rc.Race(gates)
    guide = rc.Guide(line, race)
    guide.joined = True
    gate = gates[0]
    n, left = np.array(gate.normal), np.array(gate.across)
    past = np.array(gate.centre) + 4.0 * n + 6.0 * left  # beyond the gate's plane, outside its post
    for _ in range(3):
        carrot, pace = guide.update(past, 6.0)
    assert guide.missed and race.next == 0
    assert gate.ahead_of(carrot) < gate.ahead_of(past)  # led back, not on to the next gate
    assert pace <= rc.Guide.SLOWLY + 1e-6


# ---------------------------------------------------------------- the pilot
def race_env(seed: int = 3, start: str = "pad", **changes):
    env = RaceEnv(race_config(episode_seconds=1e9, **changes))
    env.use_camera(False)
    env.reset(seed=seed, options={"start": start})
    return env


def fly(env, pilot, seconds: float):
    """Fly the racing pilot for this long, or until the race is over or the drone lost."""
    for _ in range(int(seconds * env.config.control_hz)):
        _, _, crashed, _, info = env.step(np.array(pilot.act(env.readings, env.pace, env.dt), dtype=np.float32))
        if crashed or env.race.finished is not None:
            break
    return info


@pytest.mark.parametrize("seed", [1, 3, 8])
def test_the_racing_pilot_flies_three_laps_from_the_pad(seed):
    env = race_env(seed)
    info = fly(env, Racer(env.dyn), 90.0)
    race = env.race
    assert env.crash is None and race.finished is not None, info["race"]
    assert race.lap == 3 and race.passed == 3 * len(race.course) + 1
    assert all(9.0 < lap < 20.0 for lap in race.lap_times), race.lap_times
    assert info["race"]["finished"] == race.finished and info["race"]["missed"] is False


def test_the_racing_pilot_is_the_flight_controller_leaning_further():
    gains = racing_gains()
    assert gains.max_tilt == LEAN == pytest.approx(math.radians(55.0))
    env = race_env(3)
    pilot = Racer(env.dyn)
    most = 0.0
    for _ in range(900):
        env.step(np.array(pilot.act(env.readings, env.pace, env.dt), dtype=np.float32))
        most = max(most, math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (env.dyn.quat[1] ** 2 + env.dyn.quat[2] ** 2))))))
    assert env.crash is None
    assert 35.0 < most < 75.0  # it leans hard, and it is not allowed to go over


def nose_off(env) -> float:
    """Degrees between the drone's nose and the way to the point it is flying at (left of it: positive)."""
    yaw = env.dyn.euler[2]
    return math.degrees(math.atan2(math.sin(env.heading - yaw), math.cos(env.heading - yaw)))


def test_the_racing_pilot_keeps_its_nose_the_way_it_is_going():
    env = race_env(3)
    pilot = Racer(env.dyn)
    off = []
    for _ in range(1500):
        env.step(np.array(pilot.act(env.readings, env.pace, env.dt), dtype=np.float32))
        off.append(abs(nose_off(env)))
    assert env.crash is None and env.race.passed >= 12
    assert np.median(off) < 15.0 and np.percentile(off, 90) < 25.0 and max(off) < 45.0  # (measured: 11, 19 and 27 degrees)


def test_the_racing_pilot_turns_from_where_its_nose_is_and_not_from_where_it_meant_it_to_be():
    """The flight controller keeps a heading of its own, moved on by each turn it is asked for. A pilot that
    steered by that would answer, when asked what it would do while a network flies (teach.py), for a heading the
    drone was never on. It did, and the network taught by it raced with its nose pointing anywhere."""
    env = race_env(3, "air")
    pilot = Racer(env.dyn)
    for _ in range(120):
        env.step(np.array(pilot.act(env.readings, env.pace, env.dt), dtype=np.float32))
    first, second = Racer(env.dyn), Racer(env.dyn)
    second.controller.yaw_target = env.readings.euler[2] + 2.0  # (it had meant to be facing somewhere else by now)
    assert second.act(env.readings, env.pace, env.dt) == first.act(env.readings, env.pace, env.dt)


def test_asked_what_it_would_do_while_another_flies_the_racing_pilot_still_says_turn_toward_the_point():
    """Flown by a pilot that never turns its nose, the racing pilot (only asked) goes on saying which way to turn it."""
    env = race_env(3, "air")
    asked, flier = Racer(env.dyn), Racer(env.dyn)
    spin = np.array([rotor.spin for rotor in env.dyn.airframe.rotors])
    agreed = []
    for _ in range(900):
        said = np.array(asked.act(env.readings, env.pace, env.dt))
        flown = np.array(flier.act(env.readings, env.pace, env.dt))
        flown = flown - spin * (flown @ spin) / 4.0  # the same flying with the turning taken out of it
        off = nose_off(env)
        if abs(off) > 30.0 and abs(env.dyn.omega[2]) < 0.5:
            left = -(said @ spin)  # (the rotors that turn one way, speeded up, turn the drone the other)
            agreed.append(math.copysign(1.0, left) == math.copysign(1.0, off))
        _, _, crashed, _, _ = env.step(np.clip(flown, 0.0, 1.0).astype(np.float32))
        assert not crashed
    assert len(agreed) > 200 and np.mean(agreed) > 0.97
    assert env.race.passed >= 4  # (and the one that flew got round, nose or no nose)


def test_a_pilot_at_half_the_pace_gets_round_too():
    """(The lesson's student flies slower than its teacher at first: the guide has to lead that as well.)"""
    env = race_env(5, "air")
    pilot = Racer(env.dyn)
    for _ in range(1800):
        _, _, crashed, _, _ = env.step(np.array(pilot.act(env.readings, 0.5 * env.pace, env.dt), dtype=np.float32))
        if crashed:
            break
    assert env.crash is None and env.race.passed >= 6


# ---------------------------------------------------------------- the simulator
def test_a_race_is_reset_onto_the_pad_or_onto_the_line():
    env = RaceEnv()
    env.use_camera(False)
    observation, info = env.reset(seed=3, options={"start": "pad"})
    assert env.dyn.feet_on_ground == 4 and env.race.clock is None and env.race.next == 0 and not env.guide.joined
    assert info["race"]["course"] == 3 and info["race"]["next"] == 0
    assert np.array_equal(env.world.obstacles, np.array(rc.frames(env.course)))  # the gates are what stands in the room
    assert observation["telemetry"].shape == (len(TELEMETRY_FIELDS),) == (31,)
    env.reset(seed=3, options={"start": "air"})
    assert env.dyn.z > 1.0 and env.race.clock == 0.0 and env.guide.joined
    speed = math.sqrt(env.dyn.vx**2 + env.dyn.vy**2 + env.dyn.vz**2)
    assert speed > 1.0
    # On the line, before the gate that is next.
    assert env.guide.off < 1.5 and env.race.gate.ahead_of(env.dyn.position) < 0.5
    # The same number is the same course; left to itself it starts in the air three times in four.
    gates = list(env.course)
    env.reset(seed=3)
    assert env.course == gates
    starts = []
    for seed in range(40):
        env.reset(seed=seed)
        starts.append(env.race.clock is not None)
    assert 20 <= sum(starts) <= 38


def test_the_network_is_told_how_fast_to_fly_and_how_fast_it_is_flying():
    env = race_env(3, "air")
    pilot = Racer(env.dyn)
    for _ in range(240):
        observation, *_ = env.step(np.array(pilot.act(env.readings, env.pace, env.dt), dtype=np.float32))
    telemetry = observation["telemetry"]
    assert env.pace > 3.0 and telemetry[PACE] == pytest.approx(env.pace / FAST_SCALE, abs=1e-5)
    # Its speed, in its own axes (nose, left, up), on a scale that does not run out at 5 m/s as the old one does.
    own = rotate_inverse(env.readings.quat, env.readings.velocity)
    assert math.sqrt(sum(v * v for v in own)) > 5.0
    for name, speed in zip(("fast_x", "fast_y", "fast_z"), own):
        assert telemetry[TELEMETRY_FIELDS.index(name)] == pytest.approx(speed / FAST_SCALE, abs=1e-5)
    assert abs(telemetry[TELEMETRY_FIELDS.index("vel_x")]) == 1.0 and abs(own[0]) > 5.0  # (the old one has run out)
    # Outside a race no pace is asked for: the network flies as it always did.
    plain = DroneEnv()
    observation, _ = plain.reset(seed=1)
    assert plain.pace == 0.0 and observation["telemetry"][PACE] == 0.0
    plain.set_pace(8.0)
    observation, *_ = plain.step(np.full(4, hover_throttle(plain.dyn), dtype=np.float32))
    assert observation["telemetry"][PACE] == pytest.approx(8.0 / FAST_SCALE)
    observation, _ = plain.reset(seed=1)
    assert plain.pace == 0.0 and observation["telemetry"][PACE] == 0.0  # (a new episode asks for none again)


def test_the_reward_pays_for_racing_and_not_for_hovering_or_crashing():
    def total(act, seconds=10.0, seed=4):
        env = race_env(seed, "air")
        pilot = Racer(env.dyn)
        reward, terms = 0.0, {}
        for _ in range(int(seconds * 60)):
            _, r, crashed, _, info = env.step(np.array(act(env, pilot), dtype=np.float32))
            reward += r
            for name, value in info["reward_terms"].items():
                terms[name] = terms.get(name, 0.0) + value
            if crashed:
                break
        return reward, terms, env

    racing, terms, env = total(lambda env, pilot: pilot.act(env.readings, env.pace, env.dt))
    assert set(terms) == {"progress", "gate", "off", "face", "spin", "jerk", "crash"}
    assert terms["progress"] > 300.0 and terms["gate"] >= 30.0 and terms["crash"] == 0.0 and env.crash is None
    assert -0.25 * terms["progress"] < terms["face"] < 0.0  # (its nose is a few degrees behind in the bends: a small cost)
    dawdling, _, _ = total(lambda env, pilot: pilot.act(env.readings, 0.4 * env.pace, env.dt))
    assert racing > dawdling > 0.0

    def nose_anywhere(env, pilot):  # the same flying with the turning taken out of it: it gets round, looking anywhere
        spin = np.array([rotor.spin for rotor in env.dyn.airframe.rotors])
        flown = np.array(pilot.act(env.readings, env.pace, env.dt))
        return np.clip(flown - spin * (flown @ spin) / 4.0, 0.0, 1.0)

    sideways, terms, env = total(nose_anywhere)
    assert env.crash is None and terms["progress"] > 300.0  # it races as well...
    assert terms["face"] < -150.0 and racing > 1.25 * sideways  # ...and is paid a good deal less for it (339 against 243)
    falling, terms, env = total(lambda env, pilot: np.zeros(4))  # motors off: it falls out of the air
    assert env.crash is not None and terms["crash"] < 0.0 and falling < 0.0 < dawdling


def test_the_other_lessons_practice_settings_do_nothing_in_a_race():
    env = RaceEnv()
    env.use_camera(False)
    env.set_terrain("hills")
    env.set_turning_practice(True, 1.0)
    env.set_landing_practice(1.0)
    env.set_spawn(3.0, 3.0)
    env.reset(seed=6, options={"start": "pad"})
    assert np.array_equal(env.world.obstacles, np.array(rc.frames(env.course))) and env.landing_spot is None


def test_the_race_as_the_network_sees_it_takes_actions_about_hover():
    env = make_race_env()
    env.unwrapped.use_camera(False)
    env.reset(seed=3, options={"start": "air"})
    hover = hover_throttle(env.unwrapped.dyn)
    assert env.action_space.shape == (4,) and env.action_space.low.min() == -1.0
    teacher = Racer(env.unwrapped.dyn)
    for _ in range(600):
        base = env.unwrapped
        said = to_action(teacher.act(base.readings, base.pace, base.dt), hover)
        assert np.abs(said).max() <= 1.0
        _, _, crashed, _, _ = env.step(said)
        assert not crashed
    assert env.unwrapped.race.passed >= 3  # the teacher still races when its throttles go through the network's range
    assert to_throttle(np.ones(4), hover).max() == 1.0 and to_throttle(-np.ones(4), hover).min() == pytest.approx(hover - 0.5)


# ---------------------------------------------------------------- the game
def play(game, controls, seconds):
    for _ in range(int(round(seconds * 60))):
        game.update(controls)
        if game.state == CRASHED:
            break


def test_a_race_game_starts_on_the_pad_in_fpv_mode_with_the_clock_stopped():
    game = RaceGame(seed=3)
    assert game.state == LANDED and game.mode == ACRO and game.course == 3 and game.laps == 3
    assert game.race.clock is None and game.charger is None
    assert game.status == ("TIME --.--", "LAP 1/3   --.--", "GATE 1/8", "BEST LAP --.--")
    assert game.course_note == "race course 3: 8 gates, 3 laps, a clear track (O: obstacles)"
    headline, note, _ = game.banner()
    assert headline is None and "SPACE" in note and "first gate" in note
    lit = game.gates_drawn
    first, second = game.race.course[0], game.race.course[1]
    assert [gate[:4] for gate in lit] == [(*first.centre, first.facing), (*second.centre, second.facing)]
    assert lit[0][6] == NEXT_GATE and lit[1][6] == GATE_AFTER
    assert game.aim == first.centre and game.aim_name == "NEXT GATE" and game.beacon is None
    assert len(game.pads_drawn) == 1 and game.pads_drawn[0][:2] == game.home
    assert game.env.config.arena == HUGE and game.env.config.flips
    assert RaceGame(seed=3, mode=EASY).mode == EASY and RaceGame(seed=3, laps=5).laps == 5


def test_the_racing_pilot_wins_the_game_and_the_screen_says_so():
    game = RaceGame(seed=3)
    pilot = game.autopilot
    assert isinstance(pilot, RaceAutoPilot)
    said = []
    for _ in range(60 * 70):
        game.update(pilot.controls())
        headline = game.banner()[0]
        if headline and (not said or said[-1] != headline):
            said.append(headline)
        if game.race.finished is not None or game.state == CRASHED:
            break
    race = game.race
    assert game.state == FLYING and race.finished is not None and race.lap == 3
    assert said[0] == "GO" and said[1].startswith("LAP 1   ") and said[2].startswith("LAP 2   ")
    assert said[-1] == f"FINISHED   {clock(race.finished)}"
    assert game.best_lap == min(race.lap_times) and game.best_race == race.finished
    assert game.status[0] == f"TIME {clock(race.finished)}" and game.status[3] == f"BEST LAP {clock(game.best_lap)}"
    assert game.gates_drawn == []  # nothing left to fly through
    assert "R to race again" in game.banner()[1]
    # R: back on the pad, the clock at nothing, the best lap kept. N: another course, and its best lap is its own.
    best = game.best_lap
    game.respawn()
    assert game.state == LANDED and game.race.clock is None and game.race.passed == 0 and game.best_lap == best
    assert game.course == 3 and len(game.gates_drawn) == 2
    game.new_game()
    assert game.course == 4 and game.best_lap is None and game.best_race is None and game.state == LANDED


def test_the_racing_pilot_at_the_f_key_can_be_in_a_hurry():
    """The faster mode in a race (T; --race --faster; ?race=1&faster=1 on the page): the same game, with the other racing pilot."""
    times = {}
    for hurry in (False, True):
        game = RaceGame(seed=3, faster=hurry)
        assert game.faster is hurry and game.racer.hurry is hurry
        assert game.faster_note == ("FASTER MODE (T): the easy keys and the racing pilot" if hurry else None)
        assert game.auto_note == ("AUTOPILOT: the racing pilot, in a hurry" if hurry else "AUTOPILOT: the racing pilot")
        pilot = game.autopilot
        for _ in range(60 * 70):
            game.update(pilot.controls())
            if game.race.finished is not None or game.state == CRASHED:
                break
        assert game.state == FLYING and game.race.finished is not None and game.race.lap == 3, hurry
        times[hurry] = game.race.finished
        if hurry:  # R and N keep the mode: it is the game's, not the race's
            game.respawn()
            assert game.faster and game.racer.hurry
            game.new_game()
            assert game.faster and game.racer.hurry and game.course == 4
    assert times[True] < 0.87 * times[False]  # 31 s where the racing pilot takes 40
    assert not RaceGame(seed=3).faster  # (as it comes: the racing pilot as it is)
    # A network at the F key is named as itself, and flies as it was taught to, whatever the mode.
    game = RaceGame(seed=3, faster=True)
    game.fly_with(Stand_in(game.env.dyn))
    assert game.auto_note == "AUTOPILOT: the neural network"
    assert game.faster_note == "FASTER MODE (T): the easy keys, not the neural network"


def test_t_switches_the_racing_pilot_in_the_middle_of_a_race():
    """The faster mode switched on and off as the racing pilot flies: the other pilot takes over where the drone is."""
    from evaluate import clearance

    game = RaceGame(seed=3)
    game.env.use_camera(False)
    pilot, usual = game.autopilot, game.racer
    rng = np.random.default_rng(3)
    switch_at, switches, closest, top = 2.0, 0, math.inf, {False: 0.0, True: 0.0}
    for tick in range(60 * 70):
        if tick / 60 >= switch_at:
            game.set_faster(not game.faster)
            assert game.racer.hurry is game.faster and game._flying_as is None  # (a pilot with nothing in its head)
            switches += 1
            switch_at += rng.uniform(0.5, 5.0)
        game.update(pilot.controls())
        assert game.state != CRASHED, (tick / 60, switches)
        if game.race.clock is not None:
            top[game.faster] = max(top[game.faster], float(np.linalg.norm(game.env.dyn.velocity)))
            closest = min(closest, clearance(game.env))
        if game.race.finished is not None:
            break
    assert game.race.finished is not None and game.race.lap == 3 and switches >= 8
    assert 30.5 < game.race.finished < 41.0  # (between the two pilots' races: 31 s and 40 s)
    assert closest > 0.9  # m: as far from the frames as either pilot keeps by itself
    assert top[True] > top[False] + 1.0
    # Switched to what it already is, nothing happens: the pilot is the same one, with what it has in its head.
    game.set_faster(game.faster)
    kept = game.racer
    game.update(pilot.controls())
    game.set_faster(game.faster)
    assert game.racer is kept and game._flying_as == RACER and usual is not kept
    # With the pilot's own hands on the keys, T does not take the drone off them.
    game.update(Controls())
    flown = game._flying_as
    game.set_faster(not game.faster)
    assert game._flying_as == flown != RACER


def test_the_racing_line_is_what_p_shows_in_a_race():
    game = RaceGame(seed=3)
    path = game.autopilot.path
    assert path[0] == path[-1] and len(path) > 40
    line = game.env.line
    assert all(min(np.linalg.norm(line.points - np.array(point), axis=1)) < 1e-6 for point in path[:5])
    assert game.autopilot.path is path  # (the same list until the course changes: it is not built again every frame)
    game.new_game()
    assert game.autopilot.path is not path
    game.autopilot.refresh()  # (nothing to plan)
    assert game.autopilot.mapper is None and not game.autopilot.lost and not game.autopilot.set_down and not game.autopilot.feeling


def test_a_crash_ends_the_race_and_r_starts_it_again():
    game = RaceGame(seed=3, mode=EASY)
    play(game, Controls(up=1), 2.0)
    assert game.state == FLYING
    # Fly at the nearest post of the first gate.
    gate = game.race.course[0]
    post = np.array(gate.centre) + (gate.width / 2 + rc.POST / 2) * np.array(gate.across)
    for _ in range(60 * 40):
        dyn = game.env.dyn
        to = post[:2] - (dyn.x, dyn.y)
        yaw = dyn.euler[2]
        forward = (to[0] * math.cos(yaw) + to[1] * math.sin(yaw)) / max(1e-6, np.linalg.norm(to))
        right = (to[0] * math.sin(yaw) - to[1] * math.cos(yaw)) / max(1e-6, np.linalg.norm(to))
        game.update(Controls(forward=forward, right=right, up=1.0 if dyn.z < 1.5 else 0.0))
        if game.state == CRASHED:
            break
    assert game.state == CRASHED
    headline, note, _ = game.banner()
    assert headline.startswith("CRASHED") and note == "press R to start the race again"
    game.respawn()
    assert game.state == LANDED and game.race.clock is None and game.env.dyn.charge == pytest.approx(1.0)
    game.respawn()  # ...as often as you like: there is no "game over" in a race
    assert game.state == LANDED


def test_flown_by_hand_the_clock_starts_at_the_first_gate():
    game = RaceGame(seed=3, mode=EASY)
    play(game, Controls(up=1), 1.0)
    assert game.state == FLYING and game.race.clock is None
    assert "green gate" in game.banner()[1]
    # Hand the controls to the racing pilot for the first gate, then take them back: the mode is the pilot's own again.
    for _ in range(60 * 20):
        game.update(game.autopilot.controls())
        if game.race.passed:
            break
    assert game.race.passed == 1 and game.race.clock is not None and game.banner()[0] == "GO"
    assert game.race.next == 1 and game.gates_drawn[0][:3] == game.race.course[1].centre
    play(game, Controls(), 1.0)
    assert game.state == FLYING and game._flying_as == EASY
    assert game.status[2] == f"GATE 2/{len(game.race.course)}"


def test_clock_writes_times_as_a_stopwatch_does():
    assert clock(None) == "--.--" and clock(0.0) == "0.00" and clock(12.345) == "12.35" or clock(12.345) == "12.34"
    assert clock(59.99) == "59.99" and clock(62.5) == "1:02.50" and clock(125.0) == "2:05.00"


def test_sport_mode_leans_twice_as_far_where_there_is_the_room():
    from game import FAR_LEAN, SPORT_LEAN, Game

    assert Game(seed=1, obstacles=0).sport_lean == SPORT_LEAN and RaceGame(seed=3).sport_lean == FAR_LEAN > SPORT_LEAN
    game = RaceGame(seed=3, mode=SPORT)
    play(game, Controls(up=1), 1.5)
    play(game, Controls(forward=1, up=0), 1.0)
    pitch = game.env.dyn.euler[1]
    assert math.degrees(abs(pitch)) == pytest.approx(math.degrees(FAR_LEAN), abs=8.0)


# ---------------------------------------------------------------- the window, the page and the scores
def test_the_window_plays_a_race():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from play_manual import RACE_HELP, App

    game = RaceGame(seed=3)
    app = App(game, window=False, demo=True)
    for _ in range(240):
        app.frame(1)
    renderer = app.renderer
    assert app.race and renderer.waypoint_name == "NEXT GATE"
    assert renderer.gates == game.gates_drawn and renderer.aim == game.race.gate.centre and renderer.beacon is None
    assert len(renderer.pads) == 1 and renderer.path == game.autopilot.path
    # The compass marker and the panel point at the next gate, from where the drone's own instruments put it.
    to_gate = np.array(game.race.gate.centre) - game.env.dyn.position
    assert np.linalg.norm(np.array(renderer.to_aim()) - to_gate) < 1.0
    assert len(RACE_HELP) == 4
    app.close()


def test_the_window_refuses_what_a_race_is_not():
    for extra, said in ((["--room", "big"], "--room is for the delivery game"), (["--knows", "map"], "--knows is for the delivery game")):
        done = subprocess.run(
            [sys.executable, "play_manual.py", "--race", "--max-frames", "1", *extra],
            capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
        )  # fmt: skip
        assert done.returncode == 2 and said in done.stderr
    done = subprocess.run(
        [sys.executable, "play_manual.py", "--laps", "2", "--max-frames", "1"],
        capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
    )  # fmt: skip
    assert done.returncode == 2 and "--laps is for --race" in done.stderr


def test_the_window_runs_a_race_with_the_pilot_in_a_hurry():
    gates = {}
    for words in ([], ["--faster"]):
        done = subprocess.run(
            [sys.executable, "play_manual.py", "--race", "--demo", "--seed", "3", "--max-frames", "900", *words],
            capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        gates[bool(words)] = int(re.search(r"gates (\d+)", done.stdout).group(1))
    assert gates[True] > gates[False] >= 5  # fifteen seconds from the pad: further round, in a hurry


def test_the_window_runs_a_race_from_the_command_line():
    done = subprocess.run(
        [sys.executable, "play_manual.py", "--race", "--demo", "--seed", "3", "--laps", "1", "--max-frames", "400"],
        capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "gates " in done.stdout and "race not finished" in done.stdout


# ---------------------------------------------------------------- another pilot at the F key (a trained network)
class Stand_in:
    """A pilot for the F key that flies as the racing pilot does, and keeps count of what it was asked."""

    def __init__(self, dyn):
        self.racer, self.resets, self.looks, self.seen = Racer(dyn), 0, [], []

    def reset(self):
        self.resets += 1
        self.racer.reset()

    def look(self, bearing):
        self.looks.append(bearing)

    def act(self, observation, env):
        self.seen.append(observation)
        return np.array(self.racer.act(env.readings, env.pace, env.dt), dtype=np.float32)


def test_the_f_key_can_be_given_to_another_pilot():
    game = RaceGame(seed=3, noise=False)
    assert game.flier is None and not game.wants_pictures and game.auto_note == "AUTOPILOT: the racing pilot"
    pilot = Stand_in(game.env.dyn)
    game.fly_with(pilot)
    assert game.wants_pictures and game.auto_note == "AUTOPILOT: the neural network"
    auto = game.autopilot.controls()
    for _ in range(600):
        game.update(auto)
    assert game.state == FLYING and game.race.passed >= 4
    assert pilot.resets == 1 and len(pilot.seen) >= 590 and len(pilot.looks) == len(pilot.seen)
    # It is shown what a network is shown in training: the drone's picture and its telemetry, with the pace in it.
    shown = pilot.seen[-1]
    assert shown["camera"].shape == (32, 32, 3) and shown["telemetry"].shape == (len(TELEMETRY_FIELDS),)
    assert shown["telemetry"][TELEMETRY_FIELDS.index("pace")] > 0.2 and shown["camera"].any()  # (the camera is on for it)
    assert pilot.looks[-1] == pytest.approx(game.env.heading, abs=0.1)  # (asked before the tick: the heading has moved on a little)
    # The pilot at the keys takes over, and gives it back: it starts afresh.
    for _ in range(30):
        game.update(Controls(up=0.2))
    count = len(pilot.seen)
    game.update(auto)
    assert pilot.resets == 2 and len(pilot.seen) == count + 1
    game.fly_with(None)  # ...and the racing pilot has the F key again
    game.update(auto)
    assert len(pilot.seen) == count + 1 and not game.wants_pictures and game.auto_note == "AUTOPILOT: the racing pilot"


def test_the_window_keeps_the_camera_on_for_a_pilot_that_looks_through_it():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from play_manual import App

    game = RaceGame(seed=3)
    game.fly_with(Stand_in(game.env.dyn), "a stand-in")
    app = App(game, window=False, demo=True)
    for _ in range(20):
        app.frame(1)
    assert game.env.sensors.camera_on and game.env.readings.camera is not None and game.auto_note == "AUTOPILOT: a stand-in"
    plain = App(RaceGame(seed=3), window=False, demo=True)  # the racing pilot does not look: the camera stays off
    for _ in range(20):
        plain.frame(1)
    assert not plain.game.env.sensors.camera_on
    app.close()
    plain.close()


def test_a_network_for_the_race_is_asked_for_on_the_command_line():
    quiet = {**os.environ, "SDL_VIDEODRIVER": "dummy"}
    done = subprocess.run(
        [sys.executable, "play_manual.py", "--network", "checkpoints/hover_latest.zip", "--max-frames", "1"],
        capture_output=True, text=True, env=quiet,
    )  # fmt: skip
    assert done.returncode == 2 and "--network is for --race" in done.stderr
    done = subprocess.run(
        [sys.executable, "play_manual.py", "--race", "--network", "checkpoints/no_such_network.zip", "--max-frames", "1"],
        capture_output=True, text=True, env=quiet,
    )  # fmt: skip
    assert done.returncode == 2 and "no file called" in done.stderr
    old = "checkpoints/lessons/7_land.zip"  # a network from before the racing lesson: it flies, in its own time
    if not os.path.exists(old):
        pytest.skip("no lesson networks in checkpoints/lessons")
    done = subprocess.run(
        [sys.executable, "play_manual.py", "--race", "--demo", "--seed", "3", "--network", old, "--max-frames", "300"],
        capture_output=True, text=True, env=quiet,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "was never taught to race" in done.stdout and "gates " in done.stdout


def test_a_network_asked_for_by_no_name_is_the_one_that_races_best():
    from race_game import RACING_NETWORK

    assert RACING_NETWORK == "checkpoints/lessons/10_faster.zip"  # (lesson 10: three laps in 33 s, where lesson 9's takes 40)
    if not os.path.exists(RACING_NETWORK):
        pytest.skip("no lesson networks in checkpoints/lessons")
    quiet = {**os.environ, "SDL_VIDEODRIVER": "dummy"}
    done = subprocess.run(
        [sys.executable, "play_manual.py", "--race", "--demo", "--seed", "3", "--network", "--max-frames", "900"],
        capture_output=True, text=True, env=quiet,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "was never taught to race" not in done.stdout
    gates = re.search(r"gates (\d+)", done.stdout)
    assert gates and int(gates.group(1)) >= 6, done.stdout  # fifteen seconds from the pad: it is well into its first lap


def test_the_page_plays_a_race():
    from web_game import RACE_HELP, WebGame

    page = WebGame(seed=3, race=True, demo=True, clear=True)  # (with obstacles: tests/test_hurdles.py)
    for _ in range(240):
        state = json.loads(page.frame(1))
    assert state["mode"] == ACRO and state["auto"] and state["hud"][0] == "AUTOPILOT: the racing pilot"
    assert state["hud"][2] == "race course 3: 8 gates, 3 laps, a clear track (O: obstacles)" and state["status"][0].startswith("TIME ")
    assert len(state["gates"]) == 2 and state["gates"][0][6] == list(NEXT_GATE) and state["beacon"] is None
    assert state["aim_name"] == "NEXT GATE" and len(state["pads"]) == 1 and state["charger"] is None
    assert state["footer"] == list(RACE_HELP) and len(state["path"]) > 40
    gate = page.game.race.gate
    to_gate = np.array(gate.centre) - page.game.env.dyn.position
    assert np.linalg.norm(np.array(state["panel"]["to_pad"]) - to_gate) < 1.0
    room = json.loads(page.room())
    assert room["size"] == list(HUGE) and len(room["boxes"]) == len(rc.frames(page.game.race.course))
    # A race flown by hand: FPV unless the address says otherwise; I does nothing (there is nothing to brief).
    page = WebGame(seed=3, race=True, laps=5)
    assert page.game.mode == ACRO and page.game.laps == 5 and not page.auto
    knows = page.game.knows
    page.key("KeyI", True)
    assert page.game.knows == knows
    assert WebGame(seed=3, race=True, mode="easy").game.mode == EASY
    for wrong in (dict(room="big"), dict(knows="map"), dict(terrain_kind="hills"), dict(laps=0), dict(laps=100)):
        with pytest.raises(ValueError):
            WebGame(seed=3, race=True, **wrong)
    with pytest.raises(ValueError, match="laps is for a race"):
        WebGame(seed=3, laps=3)
    # ?race=1&demo=1&faster=1: the racing pilot in a hurry. And T, which switches it as the race is flown.
    page = WebGame(seed=3, race=True, demo=True, faster=True)
    for _ in range(240):
        state = json.loads(page.frame(1))
    assert page.game.faster and page.game.racer.hurry and state["hud"][0] == "AUTOPILOT: the racing pilot, in a hurry"
    assert "FASTER MODE (T): the easy keys and the racing pilot" in state["hud"]
    page.key("KeyT", True)
    page.key("KeyT", False)
    state = json.loads(page.frame(1))
    assert not page.game.faster and not page.game.racer.hurry and state["hud"][0] == "AUTOPILOT: the racing pilot"
    assert not any("FASTER" in line for line in state["hud"])
    assert not WebGame(seed=3, race=True).game.faster


def test_a_demonstration_race_goes_on_to_the_next_course_by_itself():
    from web_game import RACE_WAIT, WebGame

    page = WebGame(seed=3, race=True, demo=True, laps=1)
    game = page.game
    for _ in range(60 * 40):
        state = json.loads(page.frame(1))
        if game.race.finished is not None:
            break
    assert game.race.finished is not None and state["banner"].startswith("FINISHED")
    assert state["note"] == "the next course is coming up"
    for _ in range(int(60 * RACE_WAIT) + 2):
        state = json.loads(page.frame(1))
    assert game.course == 4 and game.race.finished is None and state["trail"] == 1


def test_races_are_scored_for_the_racing_pilot():
    from evaluate import RacerPilot, fly_race, race_room

    env = race_room()
    env.use_camera(False)
    run = fly_race(env, RacerPilot(env), 3)
    assert run["finished"] and not run["crashed"] and run["laps"] == 3 and len(run["lap_times"]) == 3
    assert run["time"] == pytest.approx(sum(run["lap_times"])) and 10.0 < run["top_speed"] < 22.0
    assert run["closest"] > 0.3 and run["off_line"] < 3.0 and run["missed"] == 0
    stopped = fly_race(env, RacerPilot(env), 3, limit=8.0)  # (a race that is stopped is not finished)
    assert not stopped["finished"] and not stopped["crashed"] and stopped["flew_for"] == pytest.approx(8.0, abs=0.05)


def test_evaluate_says_what_goes_with_a_race():
    def refused(*words):
        done = subprocess.run([sys.executable, "evaluate.py", "--pid", "--race", *words], capture_output=True, text=True)
        assert done.returncode == 2
        return done.stderr

    assert "--race is scored here: add --episodes" in refused()
    assert "still air" in refused("--episodes", "2", "--wind", "3")
    assert "choose one of" in refused("--episodes", "2", "--mission")
    assert "--charge is for a hover" in refused("--episodes", "2", "--charge", "0.5")
