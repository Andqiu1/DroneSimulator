"""The faster racing lesson: the racing pilot in a hurry, and the lesson it teaches."""

import math
import os
from dataclasses import replace

import numpy as np
import pytest
from stable_baselines3 import PPO

import teach
from controllers.flight_controller import FlightController, Gains
from controllers.racer import COUNTS_ON, HURRY_LEAN, LEAN, STEEP, Racer, hurried_gains, racing_gains, shown_gains
from env import TELEMETRY_FIELDS, RaceEnv
from env.dynamics import DroneDynamics
from env.factory import hover_throttle, make_race_env, to_action
from env.race import GRIP, RaceLine, build
from teach import ShownHow, hurried_env_factory, racing_env_factory
from train import reward_stats_file

LESSON_9 = "checkpoints/lessons/9_practice.zip"  # the network the faster lesson was given to
needs_lesson_9 = pytest.mark.skipif(not os.path.exists(LESSON_9), reason="no lesson 9 network in checkpoints/lessons")
LESSON_10 = "checkpoints/lessons/10_faster.zip"  # ...and what the lesson made of it
needs_lesson_10 = pytest.mark.skipif(
    not (os.path.exists(LESSON_9) and os.path.exists(LESSON_10)), reason="no lesson 9 and 10 networks in checkpoints/lessons"
)
INPUTS = len(TELEMETRY_FIELDS)


def no_camera(env):
    env.unwrapped.use_camera(False)
    return env


@pytest.fixture(scope="module")
def pilot():
    return Racer(DroneDynamics(), hurry=True)


# ---------------------------------------------------------------- how far it leans, and how fast it then flies
def test_in_a_hurry_it_leans_as_far_as_its_battery_can_hold_it_up(pilot):
    c = pilot.controller
    weight = c.mass * c.gravity
    # A full battery with nothing drawn from it: more thrust than a lean of 70 degrees needs. It stops at 70.
    assert 4.0 * c.max_thrust * COUNTS_ON / weight > 1.0 / math.cos(HURRY_LEAN)
    assert pilot.lean(c.full_voltage) == pytest.approx(HURRY_LEAN) and math.degrees(HURRY_LEAN) == pytest.approx(70.0)
    # A full battery with the rotors flat out sags to about 15.4 V: 20 N of thrust, 2.3 times its weight.
    thrust = 4.0 * c.max_thrust * (15.4 / c.full_voltage) ** 2
    assert thrust / weight == pytest.approx(2.28, abs=0.03)
    lean = pilot.lean(15.4)
    assert 65.0 < math.degrees(lean) < 68.0
    # Leaning that far, staying up takes 1.1 times the thrust it has: a little more than it could hold for long.
    assert weight / math.cos(lean) == pytest.approx(COUNTS_ON * thrust, rel=1e-6)
    # The lower the voltage, the less it leans...
    leans = [pilot.lean(volts) for volts in np.linspace(c.full_voltage, 11.0, 40)]
    assert all(later <= earlier for earlier, later in zip(leans, leans[1:])) and leans[0] > leans[-1]
    # ...down to what the racing pilot leans anyway, and no less than that. (Nor does a dead battery stop the sum.)
    assert pilot.lean(12.3) == pytest.approx(LEAN) and pilot.lean(5.0) == pytest.approx(LEAN) and pilot.lean(0.0) == pytest.approx(LEAN)


def test_it_flies_the_line_as_fast_as_that_lean_holds_it_in_a_bend(pilot):
    g = pilot.controller.gravity
    # The line's own speeds are what 13 m/s^2 sideways allows. At 55 degrees it can pull 14: 4% faster. At 70, 27: 44%.
    assert GRIP == 13.0 and RaceLine(build((80.0, 60.0, 20.0), 3)).speeds.max() <= 20.0
    assert pilot.haste(LEAN) == pytest.approx(math.sqrt(g * math.tan(LEAN) / GRIP)) == pytest.approx(1.038, abs=0.002)
    assert pilot.haste(HURRY_LEAN) == pytest.approx(1.440, abs=0.002)
    # In a bend flown at the line's speed times that, the sideways acceleration is what the lean can give.
    bend = 0.1  # 1/m: a bend of 10 m radius
    line_speed = math.sqrt(GRIP / bend)
    for lean in (LEAN, math.radians(62.0), HURRY_LEAN):
        assert (pilot.haste(lean) * line_speed) ** 2 * bend == pytest.approx(g * math.tan(lean))


def test_it_does_not_hurry_into_a_steep_climb_or_a_dive(pilot):
    lean, pace = HURRY_LEAN, 10.0
    flat_out = pilot.haste(lean) * pace  # 14.4 m/s
    assert STEEP == 4.0
    assert pilot.hurried(pace, lean, (5.0, 0.0, 0.0)) == pytest.approx(flat_out)  # on the level: all of it
    assert pilot.hurried(pace, lean, (3.0, 4.0, 0.5)) == pytest.approx(flat_out)  # a gentle rise: 1.4 m/s of climb
    assert pilot.hurried(pace, lean, (0.0, 0.0, 0.0)) == pytest.approx(flat_out)  # (no way to the point at all)
    for down in (1.0, -1.0):
        # One in three and a half: flat out would be 4.1 m/s of climb or sink. It keeps to 4.
        way = (5.0, 0.0, down * 1.5)
        fast = pilot.hurried(pace, lean, way)
        assert pace < fast < flat_out and fast * 1.5 / math.hypot(5.0, 1.5) == pytest.approx(STEEP)
        # Steeper than the pace itself can be flown at 4 m/s of climb: then the pace is what it flies, and no slower.
        assert pilot.hurried(pace, lean, (4.0, 0.0, down * 3.0)) == pytest.approx(pace)
        assert pilot.hurried(pace, lean, (0.0, 0.0, down * 3.0)) == pytest.approx(pace)
    # The steeper the way, the less it hurries.
    speeds = [pilot.hurried(pace, lean, (5.0, 0.0, -rise)) for rise in np.linspace(0.0, 5.0, 30)]
    assert all(later <= earlier + 1e-12 for earlier, later in zip(speeds, speeds[1:]))


def test_thrust_is_turned_up_for_a_lean_by_no_more_than_the_pilot_says():
    """Every other pilot: by no more than 2 (a lean of 60 degrees), as ever. The pilot in a hurry: as far as it leans."""
    assert Gains().lean_thrust == 2.0 and racing_gains().lean_thrust == 2.0 and shown_gains().lean_thrust == 2.0
    assert hurried_gains().lean_thrust == pytest.approx(1.0 / math.cos(HURRY_LEAN)) == pytest.approx(2.92, abs=0.01)
    dyn = DroneDynamics()
    weight = dyn.mass * dyn.gravity

    class Leaning:  # all that the sum looks at: how much of the drone's own up is true up
        def __init__(self, degrees):
            self.up = (math.sin(math.radians(degrees)), 0.0, math.cos(math.radians(degrees)))

    usual, hurried = FlightController.for_drone(dyn), FlightController.for_drone(dyn, hurried_gains())
    for degrees in (0.0, 30.0, 55.0, 60.0):  # up to 60 degrees there is nothing between them
        wanted = weight / math.cos(math.radians(degrees))
        assert usual._thrust_for(Leaning(degrees), 0.0) == pytest.approx(wanted)
        assert hurried._thrust_for(Leaning(degrees), 0.0) == pytest.approx(wanted)
    # At 70 degrees, staying up takes 2.9 times the weight. The usual settings ask for twice it: a third short.
    assert usual._thrust_for(Leaning(70.0), 0.0) == pytest.approx(2.0 * weight)
    assert hurried._thrust_for(Leaning(70.0), 0.0) == pytest.approx(weight / math.cos(math.radians(70.0)))
    assert hurried._thrust_for(Leaning(80.0), 0.0) == pytest.approx(weight / math.cos(HURRY_LEAN))  # (and no more than that)
    assert usual._thrust_for(Leaning(120.0), 0.0) == hurried._thrust_for(Leaning(120.0), 0.0) == 0.0  # upside down: none


def test_the_lean_it_may_take_is_set_from_the_battery_as_it_flies(pilot):
    env = no_camera(make_race_env())
    env.reset(seed=5, options={"start": "air", "velocity": (0.0, 0.0, 0.0)})
    base = env.unwrapped
    hurried, plain = Racer(base.dyn, hurry=True), Racer(base.dyn, shown_gains())
    readings = base.readings
    hurried.act(readings, 10.0, base.dt)
    plain.act(readings, 10.0, base.dt)
    assert hurried.controller.gains.max_tilt == pytest.approx(hurried.lean(readings.voltage))
    assert hurried.controller.gains.max_tilt > math.radians(65.0)  # (a full battery)
    assert plain.controller.gains.max_tilt == pytest.approx(LEAN)
    assert not plain.hurry and hurried.hurry
    # The same moment on a battery that is nearly flat: it may lean no further than the racing pilot does.
    low = replace(readings, voltage=12.0)
    hurried.act(low, 10.0, base.dt)
    assert hurried.controller.gains.max_tilt == pytest.approx(LEAN)


def test_its_settings_are_its_own():
    gains = hurried_gains()
    assert gains.max_tilt == HURRY_LEAN and gains.angle_p == 8.0 and gains.max_rate == 10.0
    assert gains == Gains(max_tilt=HURRY_LEAN, max_yaw_rate=4.0, yaw_rate_i=0.0, rate_i=0.0, angle_p=8.0, max_rate=10.0, lean_thrust=gains.lean_thrust)
    assert gains.rate_i == 0.0 and gains.yaw_rate_i == 0.0  # it keeps nothing from one moment to the next: a teacher
    assert racing_gains().angle_p == 4.5 and racing_gains().max_rate == 6.0 and racing_gains().max_tilt == LEAN
    dyn = DroneDynamics()
    first, second = Racer(dyn, hurry=True), Racer(dyn, gains, hurry=True)
    assert first.controller.gains is not second.controller.gains and second.controller.gains is not gains
    first.controller.gains.max_tilt = LEAN  # (as a low battery would set it)
    assert second.controller.gains.max_tilt == HURRY_LEAN and gains.max_tilt == HURRY_LEAN
    assert Racer(dyn).controller.gains.max_tilt == LEAN and not Racer(dyn).hurry  # the racing pilot is as it was


# ---------------------------------------------------------------- as a teacher
def test_a_hurried_simulator_hands_over_what_the_pilot_in_a_hurry_would_do():
    shown = no_camera(hurried_env_factory())
    twin = no_camera(make_race_env())  # the same race, with a pilot in a hurry of its own alongside
    assert isinstance(shown.unwrapped, RaceEnv) and shown.racer.hurry and not racing_env_factory().racer.hurry
    observation, _ = shown.reset(seed=5, options={"start": "air"})
    twin.reset(seed=5, options={"start": "air"})
    pilot, hover = Racer(twin.unwrapped.dyn, hurry=True), hover_throttle(twin.unwrapped.dyn)
    plain = Racer(twin.unwrapped.dyn, shown_gains())
    rng = np.random.default_rng(0)
    apart = 0.0
    for step in range(200):
        base = twin.unwrapped
        answer = to_action(pilot.act(base.readings, base.pace, base.dt), hover)
        apart = max(apart, float(np.abs(answer - to_action(plain.act(base.readings, base.pace, base.dt), hover)).max()))
        assert observation["shown"] == pytest.approx(answer, abs=1e-6), step
        flown = np.clip(answer + 0.05 * rng.standard_normal(4), -1.0, 1.0).astype(np.float32)
        observation, _, crashed, _, _ = shown.step(flown)
        twin.step(flown)
        assert not crashed
    assert apart > 0.2  # (and that is not what the first racing lesson's teacher would say)


def test_the_pilot_in_a_hurry_keeps_nothing_in_its_head():
    """Its lean and its speed follow from the battery's voltage at that moment: nothing is carried from step to step."""
    env = no_camera(make_race_env())
    env.reset(seed=6, options={"start": "air"})
    base = env.unwrapped
    hover = hover_throttle(base.dyn)
    flier, watched = Racer(base.dyn, hurry=True), Racer(base.dyn, hurry=True)
    rng = np.random.default_rng(1)
    for _ in range(240):  # four seconds, flown clumsily, with `watched` asked at every step what it would do
        watched.act(base.readings, base.pace, base.dt)
        flown = to_action(flier.act(base.readings, base.pace, base.dt), hover) + 0.15 * rng.standard_normal(4)
        env.step(np.clip(flown, -1.0, 1.0).astype(np.float32))
    fresh = Racer(base.dyn, hurry=True)  # one that has seen none of it
    assert np.array_equal(np.array(watched.act(base.readings, base.pace, base.dt)), np.array(fresh.act(base.readings, base.pace, base.dt)))


# ---------------------------------------------------------------- round a race
def race(pilot_settings: dict, course: int, charge: float | None = None) -> dict:
    from evaluate import RacerPilot, fly_race, race_room

    env = no_camera(race_room())
    pilot = RacerPilot(env, **pilot_settings)
    leans, act = [], pilot.act

    def watched(observation, env):
        motors = act(observation, env)
        leans.append(pilot.racer.controller.gains.max_tilt)
        return motors

    pilot.act = watched
    if charge is not None:
        reset = env.reset
        env.reset = lambda seed=None, options=None: reset(seed=seed, options={**(options or {}), "charge": charge})
    flown = fly_race(env, pilot, course)
    env.close()
    return {**flown, "leans": leans, "name": pilot.name}


@pytest.fixture(scope="module")
def races():
    """Course 3, from the pad: the racing pilot as a teacher, the pilot in a hurry, and that one again on a low battery."""
    return {
        "teacher": race({"gains": shown_gains()}, 3),
        "hurried": race({"hurry": True}, 3),
        "low": race({"hurry": True}, 3, charge=0.3),
    }


def test_in_a_hurry_it_gets_round_sooner_and_as_safely(races):
    teacher, hurried = races["teacher"], races["hurried"]
    assert teacher["name"] == "racer" and hurried["name"] == "hurried"
    for flown in (teacher, hurried):
        assert flown["finished"] and not flown["crashed"] and flown["missed"] == 0 and flown["laps"] == 3
    # A sixth off the race, and more: on thirty courses it was not tuned on, 33.3 s where the teacher takes 41.8.
    assert hurried["time"] < 0.85 * teacher["time"]
    assert hurried["top_speed"] > teacher["top_speed"] + 2.0  # m/s
    assert hurried["closest"] > 0.9 and hurried["off_line"] < 3.0  # m: no nearer a gate's frame than the teacher gets
    assert teacher["closest"] > 0.9
    # It leaned further than the racing pilot does all the way round, and never further than its battery could hold.
    leans = np.degrees(hurried["leans"])
    assert leans.min() > 60.0 and leans.max() <= 70.0 + 1e-9
    assert np.degrees(teacher["leans"]).max() == pytest.approx(55.0)


def test_on_a_battery_that_is_running_down_it_takes_its_time(races):
    hurried, low = races["hurried"], races["low"]
    assert low["finished"] and not low["crashed"] and low["missed"] == 0
    assert low["time"] > hurried["time"] + 3.0  # s: less thrust to lean with, so less speed asked for
    assert np.degrees(low["leans"]).max() < 66.0 and np.degrees(low["leans"]).min() >= 55.0 - 1e-9
    assert low["closest"] > 0.9  # m: and it is no nearer the gates for it


def test_the_race_table_has_the_pilot_in_a_hurry_in_it(capsys, monkeypatch):
    import evaluate

    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--race", "--episodes", "1", "--seed", "3"])
    evaluate.main()
    said = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in said.splitlines() if line.split() and line.split()[0] in ("racer", "hurried", "PID")}
    assert set(rows) == {"racer", "hurried", "PID"}
    assert rows["racer"][1] == "1" and rows["hurried"][1] == "1" and rows["hurried"][2] == "0"  # finished, and not crashed
    assert float(rows["hurried"][5]) < float(rows["racer"][5])  # s: the typical race


# ---------------------------------------------------------------- the lesson from the command line
def test_the_faster_lesson_is_called_faster():
    assert teach.default_run_name("faster") == "faster" and teach.default_run_name("fast") == "fast"
    assert ShownHow(make_race_env(), hurry=True).racer.hurry and not ShownHow(make_race_env()).racer.hurry


@needs_lesson_9
def test_the_faster_lesson_runs_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(teach, "CHECKPOINTS", tmp_path)
    arguments = [
        "teach.py", "--lesson", "faster", "--student", LESSON_9, "--run-name", "faster_test",
        "--rounds", "2", "--steps", "300", "--n-envs", "3", "--epochs", "1", "--keep", "500",
    ]  # fmt: skip
    monkeypatch.setattr("sys.argv", arguments)
    teach.main()
    said = capsys.readouterr().out
    assert "widening" not in said  # (lesson 9's network already has every input: the student is told nothing new)
    assert "round 1: the teacher flew 300 steps" in said and "round 2: the student flew 300 steps" in said
    taught = PPO.load(str(tmp_path / "faster_test_latest.zip"), device="cpu")
    assert set(taught.observation_space.spaces) == {"camera", "telemetry"}
    assert taught.observation_space["telemetry"].shape == (INPUTS,)
    assert reward_stats_file(str(tmp_path / "faster_test_latest.zip")).exists()
    assert (tmp_path / "faster_test_rounds" / "round_2.zip").exists()


@needs_lesson_9
@pytest.mark.parametrize("lesson, name", [("faster", "hurried"), ("fast", "racer")])
def test_trying_a_racing_lessons_teacher_races_it(lesson, name, monkeypatch, capsys):
    """(It used to score the battery lesson's teacher, hovering: nothing to do with the racing lessons.)"""
    monkeypatch.setattr("sys.argv", ["teach.py", "--lesson", lesson, "--student", LESSON_9, "--try-teacher", "1"])
    teach.main()
    said = capsys.readouterr().out
    assert "1 races of 3 laps" in said and "hovering" not in said
    row = next(line.split() for line in said.splitlines() if line.startswith("teacher"))
    assert row[1] == "1" and row[2] == "0"  # finished, and not crashed


# ---------------------------------------------------------------- what the lesson made of the network
@needs_lesson_10
def test_the_faster_lesson_took_a_sixth_off_the_race():
    """Three laps of two courses neither network was trained on: lesson 10's gets round in five sixths of the time."""
    from evaluate import NetworkPilot, fly_race, race_room

    env = race_room()
    times, fastest = {}, {}
    for network in (LESSON_9, LESSON_10):
        races = [fly_race(env, NetworkPilot(network, env), course) for course in (1, 4)]
        assert all(run["finished"] and not run["crashed"] and run["missed"] == 0 for run in races), network
        assert min(run["closest"] for run in races) > 0.8, network  # m from a gate's frame, at the nearest
        times[network] = sum(run["time"] for run in races)
        fastest[network] = max(run["top_speed"] for run in races)
    env.close()
    # (Over thirty courses, 1 to 30: a typical race of 33.1 s where lesson 9's network takes 39.9 s.)
    assert times[LESSON_10] < 0.88 * times[LESSON_9]
    assert fastest[LESSON_10] > fastest[LESSON_9] + 1.5  # m/s


@needs_lesson_10
def test_the_network_leans_as_its_teacher_does_and_no_further_on_a_low_battery():
    """It was shown a pilot that leans by what its battery can hold up. Nobody told it why: it has the voltage to go by."""
    from evaluate import NetworkPilot, race_room

    furthest = {}
    for charge in (1.0, 0.3):
        env = race_room()
        pilot = NetworkPilot(LESSON_10, env)
        observation, _ = env.reset(seed=3, options={"start": "pad", "charge": charge})
        pilot.reset()
        leans = []
        for _ in range(25 * 60):  # the first 25 seconds of course 3, from the pad
            pilot.look(env.heading)
            observation, _, crashed, _, _ = env.step(pilot.act(observation, env))
            assert not crashed, (charge, env.crash)
            if env.race.clock is not None:
                leans.append(math.degrees(env.dyn.tilt))
        furthest[charge] = float(np.quantile(leans, 0.98))
        assert env.race.passed >= (12 if charge == 1.0 else 9)
        env.close()
    assert 58.0 < furthest[1.0] < 80.0  # (lesson 9's network, taught by a pilot that leans 55 degrees: under 60)
    assert furthest[0.3] < furthest[1.0] - 3.0

