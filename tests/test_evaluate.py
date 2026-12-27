"""The scoring and watching tools: do they measure what they say, and do they run?"""

import glob
import math
import os

import numpy as np
import pytest

from controllers import new_mission
from env import DroneEnv, EnvConfig
from env.sensors import SensorNoise
import evaluate
from evaluate import MISSION_SECONDS, NetworkPilot, PidPilot, clearance, drop_obstacle, fly_episode, fly_mission, mission_room, score, score_missions, watch  # fmt: skip
from evaluate import fly_landing, fly_rounds, landing_room, rounds_room, score_landings, score_rounds, start_landing, start_rounds  # fmt: skip

STILL = dict(euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))
SUPPLIED = "checkpoints/hover_latest.zip"
LESSON_6 = "checkpoints/lessons/6_taught.zip"  # the last network that was never taught to land


def quiet_env(**options):
    env = DroneEnv(EnvConfig(noise=SensorNoise.none()))
    env.reset(seed=0, options={**STILL, "position": (4.0, 3.0, 2.0), "target": (4.0, 3.0, 2.0), "obstacles": [], **options})
    return env


# ---------------------------------------------------------------- measuring
def test_clearance_is_the_gap_between_the_drone_and_the_nearest_thing():
    env = quiet_env()
    reach = max(np.linalg.norm(env.hull_points()[:, :2] - np.array(env.dyn.position[:2]), axis=1))  # centre to prop tip
    assert 0.2 < reach < 0.3
    assert clearance(env) == pytest.approx(2.0, abs=0.1)  # the floor and the ceiling, 2 m away
    env.world.add_obstacle(4.6, 2.5, 1.5, 5.0, 3.5, 2.5)  # its near face is 60 cm ahead of the drone's centre
    assert 0.6 - reach - 0.01 <= clearance(env) < 0.6
    env.dyn.x = 0.5  # now half a metre from the side wall
    assert clearance(env) == pytest.approx(0.5 - reach, abs=0.06)


def test_an_episode_report_adds_up():
    env = DroneEnv()
    run = fly_episode(env, PidPilot(env), seed=5000)
    assert not run["crashed"] and run["seconds"] == pytest.approx(20.0, abs=0.02)
    assert 0.0 < run["settle"] < 3.0 and run["error"] < 0.03 and run["tilt"] < 1.0
    assert 1500 < run["reward"] < 2400
    again = fly_episode(env, PidPilot(env), seed=5000)
    assert again == run  # the same seed is the same episode, to the last digit


def test_an_episode_can_start_on_a_part_used_battery(capsys):
    env = DroneEnv()
    full = fly_episode(env, PidPilot(env), seed=5000)
    half = fly_episode(env, PidPilot(env), seed=5000, charge=0.5)
    assert 0.45 < env.dyn.charge < 0.5  # it started half full, and used a little
    assert not half["crashed"] and half["error"] < 0.03  # the PID controller does not mind
    assert half != full  # but it is not the same flight
    score([PidPilot(env)], episodes=1, seed=5000, charge=0.5)
    assert "the battery starts 50% full" in capsys.readouterr().out


def test_a_mission_report_adds_up():
    env = DroneEnv(EnvConfig(episode_seconds=45.0))
    run = fly_mission(env, PidPilot(env), seed=3, style="pillars")
    assert run["arrived"] and not run["crashed"] and not run["gave_up"]
    assert run["style"] == "pillars" and run["plans"] == 1
    assert run["planned"] <= run["flown"] < run["planned"] + 1.0  # it flew the path, and little more
    assert run["flown"] / run["seconds"] < 2.5 and run["closest"] > 0.2
    assert run["error"] < 0.1 and -0.05 < run["past"] < 0.3


def test_a_mission_in_a_strong_wind_is_flown_without_being_blown_into_things():
    """Mission 10 threads a doorway. In a 4 m/s wind, a controller that could not feel the wind hit the wall."""
    from controllers import FlightController
    from controllers.flight_controller import Gains

    env = DroneEnv(EnvConfig(episode_seconds=MISSION_SECONDS))
    env.set_wind_strength(4.0)
    pilot = PidPilot(env)
    run = fly_mission(env, pilot, seed=10, style="any")
    assert env.wind.config.steady != (0.0, 0.0, 0.0)  # there was a wind
    assert run["arrived"] and not run["crashed"] and run["closest"] > 0.15
    pilot.controller = FlightController.for_drone(env.dyn, Gains(wind_feel=0.0))
    numb = fly_mission(env, pilot, seed=10, style="any")
    assert numb["crashed"] or numb["closest"] < run["closest"]


def test_an_exploring_mission_report_says_how_often_it_planned():
    env = DroneEnv(EnvConfig(episode_seconds=45.0))
    run = fly_mission(env, PidPilot(env), seed=4, style="walls", explore=True)
    assert run["arrived"] and not run["crashed"] and not run["gave_up"]
    assert run["plans"] >= 2 and run["closest"] > 0.12


# ---------------------------------------------------------------- the pilots
def test_the_supplied_network_loads_and_flies():
    if not os.path.exists(SUPPLIED):
        pytest.skip("no trained network in checkpoints/")
    env = DroneEnv()
    pilot = NetworkPilot(SUPPLIED, env)
    observation, _ = env.reset(seed=5001)
    assert pilot.inputs in (20, 23, 27, len(observation["telemetry"]))  # an older network simply is not shown the newer inputs
    action = pilot.act(observation, env)
    assert action.shape == (4,) and ((action >= 0.0) & (action <= 1.0)).all()
    run = fly_episode(env, pilot, seed=5001)
    assert not run["crashed"] and run["error"] < 0.15
    # A network can explore only if it was taught to point its camera where it is told (lesson 4).
    assert pilot.can_look == (pilot.inputs >= 25) and pilot.can_land == (pilot.inputs >= 27)
    assert pilot.can_race == (pilot.inputs == len(observation["telemetry"]) == 31)  # (the racing lesson's four come last)
    pilot.look(1.0)  # asking is always allowed; an older network just is not shown the request
    assert pilot.act(observation, env).shape == (4,)


def looking_network(env):
    """The supplied network, if there is one and it was taught to turn where it is told (lesson 4 on)."""
    if not os.path.exists(SUPPLIED):
        pytest.skip("no trained network in checkpoints/")
    pilot = NetworkPilot(SUPPLIED, env)
    if not pilot.can_look:
        pytest.skip("the supplied network was not taught to turn")
    return pilot


def test_the_supplied_network_turns_to_face_where_it_is_told():
    from evaluate import fly_turns

    env = DroneEnv()
    pilot = looking_network(env)
    runs = [fly_turns(env, pilot, seed) for seed in (5000, 5001, 5002)]
    assert not any(run["crashed"] for run in runs)
    assert np.mean([run["off"] for run in runs]) < 20.0  # degrees off the heading asked for, at the end
    assert min(run["round_rate"] for run in runs) > 0.3  # rad/s: asked to keep turning, it kept turning
    assert max(run["wander_facing"] for run in runs) < 0.3  # m: and it stayed roughly where it was


@pytest.mark.parametrize("style,seed", [("pillars", 1), ("walls", 2), ("hills", 3)])
def test_the_supplied_network_explores_a_course_it_was_told_nothing_about(style, seed):
    env = DroneEnv(EnvConfig(episode_seconds=40.0))
    run = fly_mission(env, looking_network(env), seed, style, explore=True)
    assert run["arrived"] and not run["crashed"]
    assert run["plans"] >= 1 and run["error"] < 0.2


@pytest.mark.parametrize("seed", [0, 6, 9])
def test_the_supplied_network_crosses_a_known_course(seed):
    """Missions 6 and 9 are the two the lesson-3 network crashed on, by leaning over and sinking into the hills."""
    env = DroneEnv(EnvConfig(episode_seconds=MISSION_SECONDS))
    if not os.path.exists(SUPPLIED):
        pytest.skip("no trained network in checkpoints/")
    run = fly_mission(env, NetworkPilot(SUPPLIED, env), seed, "any")
    assert run["arrived"] and not run["crashed"] and run["error"] < 0.2


@pytest.mark.parametrize("charge", [0.6, 0.2, 0.05])
def test_the_supplied_network_holds_its_place_on_a_part_used_battery(charge):
    """Lesson 6. Before it, the network hung 30 cm below its target at 60% charge and more than a metre at 20%."""
    if not os.path.exists(SUPPLIED):
        pytest.skip("no trained network in checkpoints/")
    env = DroneEnv()
    run = fly_episode(env, NetworkPilot(SUPPLIED, env), seed=5000, charge=charge)
    assert not run["crashed"] and run["error"] < 0.05


def test_a_whole_battery_is_one_hover_until_it_is_flat(capsys):
    from evaluate import BATTERY_MARKS, fly_battery, score_battery

    pilot = PidPilot(DroneEnv())
    run = fly_battery(pilot, seed=5000, drain=30.0)  # 30 times as fast: half a minute instead of a quarter of an hour
    assert not run["crashed"] and 25.0 < run["seconds"] < 35.0
    assert set(run["noted"]) == set(BATTERY_MARKS)  # it was still flying at every mark
    assert all(run["noted"][mark] < 0.03 for mark in BATTERY_MARKS if mark <= 0.6)  # once it had arrived, it stayed
    assert run["furthest"] < 0.05
    assert fly_battery(pilot, seed=5000, drain=30.0) == run  # the same seed is the same flight
    assert fly_battery(pilot, seed=5000, drain=60.0)["seconds"] < 0.6 * run["seconds"]

    score_battery([pilot], seed=5000, drain=60.0)
    table = capsys.readouterr().out
    assert "until it is flat" in table and "PID" in table and "20%" in table and "in the air for" in table


def test_the_supplied_network_holds_its_place_for_a_whole_battery():
    """Lesson 6 again: the network before it ends this flight more than a metre below its target."""
    from evaluate import fly_battery

    if not os.path.exists(SUPPLIED):
        pytest.skip("no trained network in checkpoints/")
    env = DroneEnv()
    run = fly_battery(NetworkPilot(SUPPLIED, env), seed=5000, drain=30.0)
    assert not run["crashed"] and run["furthest"] < 0.08
    assert all(run["noted"][mark] < 0.04 for mark in (0.6, 0.4, 0.2, 0.1, 0.05, 0.02))
    before = "checkpoints/lessons/5_steady.zip"
    if os.path.exists(before):
        assert fly_battery(NetworkPilot(before, env), seed=5000, drain=30.0)["noted"][0.2] > 0.5


def test_the_whole_battery_test_runs_from_the_command_line(capsys, monkeypatch):
    import evaluate

    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--whole-battery", "--drain", "100", "--seed", "3"])
    evaluate.main()
    shown = capsys.readouterr().out
    assert "used up 100 times as fast" in shown and "furthest away" in shown and "crashed" in shown


LESSONS = sorted(glob.glob("checkpoints/lessons/*.zip"))


@pytest.mark.parametrize("path", LESSONS or [None], ids=lambda path: os.path.basename(path) if path else "none")
def test_the_network_kept_from_each_lesson_still_flies(path):
    """The network as it was after each lesson is kept in checkpoints/lessons, with what is needed to train it on."""
    if path is None:
        pytest.skip("no lesson networks in checkpoints/lessons")
    from train import reward_stats_file

    assert reward_stats_file(path).exists()
    env = DroneEnv()
    pilot = NetworkPilot(path, env)
    run = fly_episode(env, pilot, seed=5002)
    assert not run["crashed"] and run["error"] < 0.15  # every one of them can at least hover


def test_the_turning_test_measures_a_pilot_that_turns_where_it_is_told():
    from evaluate import fly_turns

    env = DroneEnv()
    run = fly_turns(env, PidPilot(env), seed=5000)
    assert not run["crashed"] and run["faced"]
    assert math.radians(60.0) <= run["swing"] <= math.pi
    assert 0.3 < run["facing_after"] < 2.5 and run["off"] < 3.0  # s to get within 10 degrees; degrees off at the end
    assert run["wander_facing"] < 0.1 and run["wander_round"] < 0.1  # it turned on the spot
    assert 1.5 < run["round_rate"] < 2.1  # rad/s: asked to keep turning, it kept turning


def test_the_knock_test_knocks_the_drone_off_its_target_and_times_the_recovery(capsys):
    from evaluate import fly_knock, score_knocks

    env = DroneEnv()
    pilot = PidPilot(env)
    run = fly_knock(env, pilot, seed=2000)
    assert not run["crashed"]
    assert run["before"] < 0.05  # hovering on its target when the knock came
    assert run["pushed"] > 0.15  # the knock really did carry it off
    assert 0.3 < run["back"] < 4.0 and run["error"] < 0.05  # and it came back and stayed
    again = fly_knock(env, pilot, seed=2000)
    assert again == run  # the same seed is the same knock, so two pilots can be compared
    assert fly_knock(env, pilot, seed=2001)["pushed"] != run["pushed"]

    score_knocks([pilot], episodes=2, seed=2000)
    table = capsys.readouterr().out
    assert "knocked off by" in table and "PID" in table and " 0/2" in table


def test_the_pid_pilot_holds_its_heading_unless_told_to_look_somewhere():
    env = quiet_env()
    pilot = PidPilot(env)
    for _ in range(120):
        env.step(pilot.act(env.observe(), env))
    assert abs(env.dyn.euler[2]) < 0.02
    pilot.reset()
    assert pilot.bearing is None


def test_a_blind_pilot_is_the_same_network_with_its_camera_blacked_out():
    env = DroneEnv()
    seeing, blind = NetworkPilot(SUPPLIED, env), NetworkPilot(SUPPLIED, env, blind=True)
    assert (seeing.name, blind.name) == ("network", "blind") and blind.can_look and blind.can_land
    observation, _ = env.reset(seed=3)
    dark = {**observation, "camera": np.zeros_like(observation["camera"])}
    assert blind.act(observation, env) == pytest.approx(seeing.act(dark, env), abs=1e-7)
    assert blind.act(observation, env) == pytest.approx(blind.act(dark, env), abs=1e-7)  # the picture is nothing to it
    assert observation["camera"].any()  # (and the picture it was handed has not been wiped)


def test_the_supplied_network_hovers_more_exactly_blind_where_its_camera_pushes_it_off():
    """One hover in twenty parks to one side, and the picture is why (README: "One hover in twenty")."""
    env = DroneEnv()
    seeing = fly_episode(env, NetworkPilot(SUPPLIED, env), 5022)
    blind = fly_episode(env, NetworkPilot(SUPPLIED, env, blind=True), 5022)
    assert not seeing["crashed"] and not blind["crashed"]
    assert blind["error"] < 0.03 and seeing["error"] > 2.0 * blind["error"]


def test_blind_adds_a_row_to_the_table(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate.py", SUPPLIED, "--episodes", "1", "--seed", "5000", "--blind"])
    evaluate.main()
    shown = capsys.readouterr().out
    assert [line.split()[0] for line in shown.splitlines() if line.startswith(("network", "blind", "PID"))] == [
        "network", "blind", "PID",
    ]  # fmt: skip


# ---------------------------------------------------------------- fully aware, or only its own sensors
def test_a_fully_aware_pilot_is_given_perfect_instruments(capsys, monkeypatch):
    made = []
    real = evaluate.DroneEnv
    monkeypatch.setattr(evaluate, "DroneEnv", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--episodes", "1", "--seed", "5000", "--aware"])
    evaluate.main()
    assert "fully aware: perfect instruments" in capsys.readouterr().out
    env = made[-1]
    assert env.config.noise == SensorNoise.none()
    env.reset(seed=1)
    way = np.subtract(env.waypoint, env.dyn.position)
    assert env.readings.gyro == tuple(env.dyn.omega) and env.readings.to_waypoint == pytest.approx(way, abs=1e-12)

    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--episodes", "1", "--seed", "5000"])
    evaluate.main()
    assert "fully aware" not in capsys.readouterr().out and made[-1].config.noise == SensorNoise()


def test_fully_aware_missions_and_missions_on_its_own_map(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--mission", "--episodes", "1", "--seed", "3", "--aware"])
    evaluate.main()
    shown = capsys.readouterr().out
    assert "the whole course known in advance" in shown and "NOT known" not in shown and "1/1" in shown

    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--mission", "--episodes", "1", "--seed", "3", "--explore"])
    evaluate.main()
    shown = capsys.readouterr().out
    assert "the course is NOT known in advance" in shown and "fully aware" not in shown and "1/1" in shown


def test_nothing_that_plans_on_a_map_is_called_sensors_only(monkeypatch, capsys):
    """Mapping the course and planning on that map is --explore. "Sensors only" means no map and no planner: the game's."""
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--mission", "--episodes", "1", "--sensors"])
    with pytest.raises(SystemExit):
        evaluate.main()
    assert "--sensors" in capsys.readouterr().err
    assert "--knows sensors" in evaluate.__doc__ and "wayfinder" in evaluate.__doc__


@pytest.mark.parametrize(
    "arguments",
    [["--mission", "--aware", "--explore"], ["--aware", "--land"], ["--room", "big"], ["--anywhere"], ["--mission", "--room", "huge"]],
)
def test_evaluate_refuses_ways_of_knowing_that_make_no_sense(arguments, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--episodes", "1", *arguments])
    with pytest.raises(SystemExit):
        evaluate.main()
    capsys.readouterr()


# ---------------------------------------------------------------- landing on the charging station
def test_a_landing_test_has_a_station_on_clear_floor_within_a_metre_of_the_target():
    env = landing_room()
    stations = set()
    for seed in range(3000, 3010):
        target, station = start_landing(env, seed)
        assert env.target == pytest.approx(target) and env.charger == pytest.approx(station)
        assert math.hypot(station[0] - target[0], station[1] - target[1]) <= 1.0
        assert env.dyn.charge == pytest.approx(0.3) and env.landing_spot is None  # a low battery, and nothing said yet
        for x0, y0, z0, x1, y1, _ in env.world.obstacles.tolist():
            gap = math.hypot(max(x0 - station[0], 0.0, station[0] - x1), max(y0 - station[1], 0.0, station[1] - y1))
            assert gap > 0.6 or z0 > 1.0, f"seed {seed}"
        assert start_landing(env, seed) == (target, station)  # the seed decides: the same for every pilot
        stations.add(station)
    assert len(stations) == 10


@pytest.mark.parametrize("seed", [3000, 3001, 3002])
def test_the_pid_pilot_lands_on_the_station_charges_and_flies_back_up(seed):
    env = landing_room()
    run = fly_landing(env, PidPilot(env), seed)
    assert not run["crashed"] and run["standing"] and run["on_station"]
    assert run["down_after"] < 6.0 and 0.0 < run["touchdown"] < 1.0 and run["off"] < 0.1
    assert run["battery"] == pytest.approx(1.0, abs=0.01)  # it started at 30%: five seconds on the station filled it
    assert run["back"] < 0.05


@pytest.mark.parametrize("seed", [3003, 3010, 3014])
def test_the_pid_pilot_lands_in_a_wind(seed):
    """Leaning into the wind it touches with two feet first, so it lets go at the first foot and not when all are down."""
    env = landing_room()
    env.set_wind_strength(4.0)
    run = fly_landing(env, PidPilot(env), seed)
    assert not run["crashed"] and run["standing"] and run["on_station"]
    assert run["touchdown"] < 1.0 and run["off"] < 0.3 and run["battery"] > 0.95


@pytest.mark.skipif(not os.path.exists(LESSON_6), reason="no lesson networks in checkpoints/lessons")
def test_a_network_that_was_never_taught_to_land_only_hovers_on_the_floor():
    env = landing_room()
    pilot = NetworkPilot(LESSON_6, env)
    assert not pilot.can_land
    run = fly_landing(env, pilot, seed=3000)
    assert not run["crashed"] and not run["standing"] and not run["on_station"] and run["down_after"] is None
    assert run["off"] < 0.1 and run["touchdown"] < 0.5  # it went there, and touched the floor gently
    assert run["battery"] < 0.99  # but only what it took on while its feet happened to be still


@pytest.mark.parametrize("seed", [3000, 3003, 3007, 3011])
def test_the_supplied_network_lands_on_the_station_charges_and_flies_back_up(seed):
    env = landing_room()
    pilot = NetworkPilot(SUPPLIED, env)
    assert pilot.can_land
    run = fly_landing(env, pilot, seed)
    assert not run["crashed"] and run["standing"] and run["on_station"]
    assert run["down_after"] < 8.0 and run["touchdown"] < 0.6 and run["off"] < 0.25
    assert run["battery"] == pytest.approx(1.0, abs=0.01)
    assert run["back"] < 0.15


def test_the_supplied_network_lands_in_a_wind():
    env = landing_room()
    env.set_wind_strength(4.0)
    pilot = NetworkPilot(SUPPLIED, env)
    runs = [fly_landing(env, pilot, seed) for seed in (3000, 3001, 3002, 3003)]
    assert not any(run["crashed"] for run in runs)
    assert sum(run["on_station"] for run in runs) >= 3 and max(run["touchdown"] for run in runs) < 1.0


def test_the_landing_table_has_a_row_for_every_pilot(capsys):
    score_landings([PidPilot(DroneEnv())], 2, seed=3000)
    shown = capsys.readouterr().out
    assert "2 landings" in shown and "seeds 3000 to 3001" in shown
    row = next(line for line in shown.splitlines() if line.startswith("PID")).split()
    assert row[1:3] == ["0/2", "2/2"] and "100%" in row  # no crashes, both landed, and the battery is full


def test_the_landing_test_runs_from_the_command_line(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--land", "--episodes", "1", "--seed", "3000", "--wind", "2"])
    evaluate.main()
    shown = capsys.readouterr().out
    assert "1 landings" in shown and "wind up to 2 m/s" in shown and "off the middle" in shown


# ---------------------------------------------------------------- working days, with trips to the charging station
def test_a_working_day_starts_on_the_charging_station_with_somewhere_to_go():
    env = rounds_room()
    rounds = start_rounds(env, 7, "pillars")
    assert env.config.battery.drain_scale == 10.0 and env.dyn.charge == 1.0
    assert env.charger == rounds.station and env.landed
    assert env.dyn.position == pytest.approx((*rounds.station, env.dyn.rest_height))
    assert rounds.state == "working" and rounds.visits == 0 and rounds.stops == [] and rounds.charges == 0
    goal = rounds.navigator.goal
    assert math.dist(goal, env.dyn.position) > 2.0 and len(rounds.navigator.path) >= 2  # and a way to get there
    again = start_rounds(rounds_room(), 7, "pillars")  # the seed decides everything
    assert again.station == rounds.station and again.navigator.goal == goal


def test_the_places_of_a_working_day_have_room_to_stop_in():
    """A drone that arrives at speed runs on a little: a place hard against a wall is a crash waiting to happen."""
    for seed in (7, 8, 11):
        rounds = start_rounds(rounds_room(), seed, "walls")
        free, places = rounds.navigator.course.is_free, set()
        for _ in range(8):
            x, y, z = rounds.navigator.goal
            for dx, dy, dz in ((0.4, 0, 0), (-0.4, 0, 0), (0, 0.4, 0), (0, -0.4, 0), (0, 0, 0.4), (0, 0, -0.4)):
                assert free((x + dx, y + dy, z + dz)), f"seed {seed}: no room beside {(x, y, z)}"
            places.add((x, y, z))
            rounds._next_place()
        assert len(places) == 8


def test_the_pid_pilot_works_a_day_and_charges_whenever_its_battery_is_low():
    run = fly_rounds(PidPilot(DroneEnv()), seed=7, minutes=2.5)
    assert not run["crashed"] and not run["flat"] and run["seconds"] == pytest.approx(150.0, abs=0.1)
    assert run["visits"] >= 10
    assert run["stops"] >= 1 and run["charges"] >= run["stops"] - 1 and run["again"] == 0
    assert 0.1 < run["lowest"] < 0.3  # it left for the station at 30%, and got there with some to spare
    assert all(5.0 < seconds < 25.0 for seconds in run["stop_seconds"])
    assert all(speed < 1.0 for speed in run["touchdowns"]) and all(off < 0.4 for off in run["offs"])
    assert run["closest"] > 0.1


def test_a_drone_that_never_goes_to_charge_falls_out_of_the_air(monkeypatch):
    """The battery is real: without the trips to the station the same day ends on the floor."""
    real = evaluate.start_rounds

    def never_charges(env, seed, style="any"):
        rounds = real(env, seed, style)
        rounds.low = -1.0
        return rounds

    monkeypatch.setattr(evaluate, "start_rounds", never_charges)
    run = fly_rounds(PidPilot(DroneEnv()), seed=7, minutes=2.5)
    assert run["crashed"] and run["flat"] and run["stops"] == 0
    assert 60.0 < run["seconds"] < 120.0  # ten times as fast as a real battery: a minute and a half or so


def test_the_supplied_network_works_a_day_and_charges_itself():
    run = fly_rounds(NetworkPilot(SUPPLIED, DroneEnv()), seed=7, minutes=2.5)
    assert not run["crashed"] and not run["flat"]
    assert run["visits"] >= 8 and run["charges"] >= 1 and run["charges"] >= run["stops"] - 1
    assert run["lowest"] > 0.05 and all(speed < 1.0 for speed in run["touchdowns"])
    assert run["closest"] > 0.05


def test_the_working_day_table_has_a_row_for_every_pilot(capsys):
    score_rounds([PidPilot(DroneEnv())], 1, seed=7, minutes=1.5, style="pillars")
    shown = capsys.readouterr().out
    assert "1 working days of 1.5 minutes" in shown and "(pillars)" in shown and "10 times as fast" in shown
    row = next(line for line in shown.splitlines() if line.startswith("PID")).split()
    assert row[1] == "0/1" and row[2:4] == ["1.5", "min"] and "1/1" in row  # one trip to the station, and it charged


def test_a_working_day_runs_from_the_command_line(capsys, monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["evaluate.py", "--pid", "--charging", "--episodes", "1", "--minutes", "0.5", "--seed", "7", "--drain", "20"]
    )
    evaluate.main()
    shown = capsys.readouterr().out
    assert "1 working days of 0.5 minutes" in shown and "20 times as fast" in shown


# ---------------------------------------------------------------- the tables
def test_the_hover_table_has_a_row_for_every_pilot(capsys):
    env = DroneEnv()
    score([PidPilot(env)], episodes=2, seed=5000, spawn_radius=1.5, spawn_speed=2.0, wind=3.0)
    out = capsys.readouterr().out
    assert "thrown in from up to 1.5 m away at up to 2.0 m/s, wind up to 3 m/s" in out
    row = next(line for line in out.splitlines() if line.startswith("PID"))
    assert "0/2" in row and row.count("cm") == 3 and "deg" in row


def test_the_mission_table_lists_what_went_wrong(capsys):
    env = DroneEnv()
    score_missions([PidPilot(env)], episodes=2, seed=3, style="pillars")
    out = capsys.readouterr().out
    assert "seeds 3 to 4" in out and "gave up" not in out and "wind" not in out
    row = next(line for line in out.splitlines() if line.startswith("PID"))
    assert "2/2" in row and "0/2" in row
    score_missions([PidPilot(env)], episodes=1, seed=4, style="walls", explore=True)
    out = capsys.readouterr().out
    assert "NOT known in advance" in out and "gave up" in out
    assert next(line for line in out.splitlines() if line.startswith("PID")).rstrip().endswith("0/1")
    score_missions([PidPilot(env)], episodes=1, seed=3, style="pillars", wind=2.0)
    assert "steady wind of up to 2 m/s" in capsys.readouterr().out


# ---------------------------------------------------------------- the big room, and goals anywhere in it
def test_the_big_room_is_twice_as_far_across_and_its_missions_are_given_twice_as_long():
    small, big = mission_room(), mission_room(room="big")
    assert small.world.size == (8.0, 6.0, 4.0) and big.world.size == (16.0, 12.0, 5.0)
    assert small.config.episode_seconds == MISSION_SECONDS and big.config.episode_seconds == 2 * MISSION_SECONDS
    assert mission_room(explore=True, room="big").config.episode_seconds == 2 * mission_room(explore=True).config.episode_seconds
    assert mission_room(aware=True, room="big").config.noise == SensorNoise.none()
    assert big.config.noise == SensorNoise()


@pytest.mark.parametrize("room", ["small", "big"])
def test_anywhere_puts_the_start_and_the_goal_all_over_the_room_and_a_good_way_apart(room):
    env = mission_room(room=room)
    width, depth, height = env.world.size
    ends, goals = 0, []
    for seed in range(10):
        navigator = new_mission(env, seed, "any", anywhere=True)
        start, goal = np.array(env.dyn.position), np.array(navigator.goal)
        for x, y, z in (start, goal):
            assert 0.8 <= x <= width - 0.8 and 0.8 <= y <= depth - 0.8 and 0.8 <= z <= height - 0.8
        assert math.dist(start[:2], goal[:2]) >= 0.45 * math.hypot(width, depth) - 1e-9
        assert navigator.follower.path[-1] == pytest.approx(tuple(goal))  # and there is a way from one to the other
        ends += goal[0] < 1.4 or goal[0] > width - 1.4
        goals.append(goal[0] / width)
    assert ends < 5  # an ordinary mission's goal is always within 1.4 m of an end wall: these mostly are not
    assert min(goals) < 0.25 and max(goals) > 0.75 and any(0.3 < x < 0.7 for x in goals)
    # The same number is still the same mission...
    again = new_mission(env, 3, "any", anywhere=True)
    once_more = new_mission(env, 3, "any", anywhere=True)
    assert again.goal == once_more.goal and again.follower.path == once_more.follower.path
    # ...and it is not the mission that number gives from end to end.
    assert new_mission(env, 3, "any").goal != again.goal


def test_a_mission_across_the_big_room_with_the_goal_anywhere_is_flown_and_reported(capsys):
    env = mission_room(room="big")
    pilot = PidPilot(env)
    run = fly_mission(env, pilot, seed=501, style="any", anywhere=True)
    assert run["arrived"] and not run["crashed"] and run["plans"] == 1
    assert run["planned"] > 0.45 * math.hypot(16.0, 12.0) and run["flown"] < run["planned"] + 1.0
    assert run["closest"] > 0.2 and run["error"] < 0.1
    score_missions([pilot], episodes=1, seed=501, style="any", room="big", anywhere=True)
    out = capsys.readouterr().out
    assert "in the big room (16 x 12 x 5 m), start and goal anywhere in it" in out
    assert "1/1" in next(line for line in out.splitlines() if line.startswith("PID"))
    score_missions([pilot], episodes=1, seed=3, style="pillars")  # (the ordinary kind says nothing about rooms)
    assert "room" not in capsys.readouterr().out


def test_the_command_line_flies_big_room_missions_on_any_of_the_ten_kinds_of_course(monkeypatch, capsys):
    line = ["evaluate.py", "--pid", "--mission", "--episodes", "1", "--seed", "500", "--room", "big", "--anywhere"]
    monkeypatch.setattr("sys.argv", line + ["--terrain", "platforms"])
    evaluate.main()
    out = capsys.readouterr().out
    assert "(platforms)" in out and "in the big room" in out and "anywhere" in out
    assert "1/1" in next(line for line in out.splitlines() if line.startswith("PID"))


def test_the_viewer_shows_a_big_room_mission_without_a_window(tmp_path, capsys):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    shot = tmp_path / "big.png"
    watch([PidPilot(DroneEnv())], seed=500, max_frames=30, screenshot=str(shot), mission="any", room="big", anywhere=True)
    assert shot.stat().st_size > 5000 and "30 frames" in capsys.readouterr().out


# ---------------------------------------------------------------- the viewer
def test_a_dropped_pillar_misses_the_drone_and_its_target():
    env = quiet_env()
    rng = np.random.default_rng(0)
    for _ in range(20):
        box = drop_obstacle(env, rng)
        assert box is not None and tuple(env.world.obstacles[-1]) == pytest.approx(box)
        for centre in (env.dyn.position, env.waypoint):
            gap = np.linalg.norm(np.array(centre) - np.clip(centre, box[:3], box[3:]))
            assert gap >= 0.7
    assert len(env.world.obstacles) == 20


def test_the_viewer_shows_a_landing_and_a_working_day_without_a_window(tmp_path, capsys):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pilots = [PidPilot(DroneEnv())]
    shot = tmp_path / "landing.png"
    watch(pilots, seed=3000, max_frames=420, screenshot=str(shot), land=True)  # 7 s: sent to land at 5 s
    assert shot.stat().st_size > 5000 and "420 frames" in capsys.readouterr().out
    shot = tmp_path / "working.png"
    watch(pilots, seed=7, max_frames=150, screenshot=str(shot), charging=True, style="pillars")
    assert shot.stat().st_size > 5000 and "150 frames" in capsys.readouterr().out


@pytest.mark.parametrize("mission,explore", [("", False), ("walls", False), ("walls", True)])
def test_the_viewer_runs_without_a_window(mission, explore, tmp_path, capsys):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    probe = DroneEnv()
    shot = tmp_path / "view.png"
    watch([PidPilot(probe)], seed=4, max_frames=45, screenshot=str(shot), mission=mission, explore=explore)
    assert shot.stat().st_size > 5000
    assert "45 frames" in capsys.readouterr().out


# ---------------------------------------------------------------- found by the audit
def test_an_episode_that_never_settles_counts_as_never_and_is_not_left_out(capsys, monkeypatch):
    """The settling time was the middle one of only the episodes that did settle: with 11 of 20 settling in a
    wind, a pilot looked six times quicker than one that settled in 17 of 20."""
    flights = {
        "mostly": [1.0, 2.0, 19.9, 19.5, 3.0],  # s: three of five settle. The middle episode of all five: 3.0 s
        "rarely": [1.0, 2.0, 19.9, 19.5, 19.7],  # two of five: the middle one never does
        "always": [1.0, 2.0, 4.0, 5.0, 3.0],
    }

    class Pilot:
        def __init__(self, name):
            self.name = name

    def flown(env, pilot, seed, charge=1.0):
        settle = flights[pilot.name][seed - 100]
        return dict(crashed=False, reward=1.0, settle=settle, seconds=20.0, past=0.01, error=0.02, tilt=0.5)

    monkeypatch.setattr(evaluate, "fly_episode", flown)
    score([Pilot(name) for name in flights], episodes=5, seed=100)
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.split() and line.split()[0] in flights}
    assert rows["mostly"][3:6] == ["3.0", "s", "3/5"]
    assert rows["rarely"][3:5] == ["never", "2/5"]
    assert rows["always"][3:6] == ["3.0", "s", "5/5"]
    assert "settled" in out and "half of them never do" in out


def test_a_whole_battery_flight_too_short_to_measure_says_so(capsys):
    """With the battery used up 100 times as fast the flight is over in under 10 s: "furthest away" used to read 0.0 cm."""
    from evaluate import fly_battery, score_battery

    pilot = PidPilot(DroneEnv())
    run = fly_battery(pilot, 1000, drain=100.0)
    assert run["seconds"] < 10.0 and run["furthest"] is None
    score_battery([pilot], 1000, 100.0)
    furthest = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("furthest away"))
    assert furthest.split()[-1] == "-" and "0.0 cm" not in furthest


@pytest.mark.parametrize(
    "arguments, says",
    [
        (["--pid", "--charging", "--land"], "choose one of --charging, --land"),
        (["--pid", "--mission", "--turn", "--knock", "--episodes", "1"], "choose one of"),
        (["--pid", "--knock", "--wind", "4", "--episodes", "1"], "still air"),
        (["--pid", "--whole-battery", "--wind", "4"], "still air"),
        (["--pid", "--land", "--episodes", "1", "--spawn-radius", "1"], "are for scoring a hover, not for --land"),
        (["--pid", "--mission", "--episodes", "1", "--spawn-speed", "2"], "are for scoring a hover, not for --mission"),
        (["--pid", "--spawn-speed", "2"], "add --episodes"),
        (["--pid", "--scale", "50"], "4 or less"),
        (["--pid", "--screenshot", "no/such/folder/shot.png"], "no folder called"),
        (["--pid", "--turn"], "--episodes"),
        (["--pid", "--episodes", "-1"], "0 or more"),
        (["--pid", "--episodes", "1", "--seed", "-1"], "0 or more"),
        (["--pid", "--episodes", "1", "--spawn-speed", "-2"], "0 or more"),
        (["--pid", "--episodes", "1", "--spawn-radius", "-2"], "0 or more"),
        (["--pid", "--episodes", "1", "--wind", "-4"], "0 or more"),
        (["--pid", "--episodes", "1", "--charge", "2"], "1 or less"),
        (["--pid", "--episodes", "1", "--charge", "-1"], "more than 0"),
        (["--pid", "--whole-battery", "--drain", "0"], "more than 0"),
        (["--pid", "--whole-battery", "--drain", "-3"], "more than 0"),
        (["--pid", "--charging", "--episodes", "1", "--minutes", "0"], "more than 0"),
        (["--pid", "--blind", "--episodes", "1"], "--blind"),
        # (found by the third round of reviewers: each of these flew a plain hover as if the option were not there)
        (["--pid", "--explore", "--episodes", "1"], "--explore is for --mission"),
        (["--pid", "--terrain", "walls", "--episodes", "1"], "--terrain is for --mission and --charging"),
        (["--pid", "--drain", "5", "--episodes", "1"], "--drain is for --whole-battery and --charging"),
        (["--pid", "--minutes", "2", "--episodes", "1"], "--minutes is how long a scored working day is"),
        (["--pid", "--charging", "--minutes", "2"], "--minutes is how long a scored working day is"),
        (["--pid", "--episodes", "1", "--wind", "1e9"], "30 or less"),
        (["--pid", "--mission", "--charge", "0.5", "--episodes", "1"], "--charge is for"),
        (["no_such_network.zip", "--episodes", "1"], "no file called no_such_network.zip"),
        (["README.md", "--episodes", "1"], "is not a network saved by"),
    ],
)  # fmt: skip
def test_evaluate_turns_down_options_that_make_no_sense(arguments, says, monkeypatch, capsys):
    """These used to end in an error from deep inside, a table of nonsense, a test that never ended,
    or one test silently run in place of another."""
    monkeypatch.setattr("sys.argv", ["evaluate.py", *arguments])
    with pytest.raises(SystemExit) as stopped:
        evaluate.main()
    assert stopped.value.code == 2 and says in capsys.readouterr().err


def test_a_landing_test_on_a_full_battery_can_be_asked_for(capsys, monkeypatch):
    """--land --charge 1.0 used to be flown at 30%: a full battery was taken for "nothing was said"."""
    asked = []
    monkeypatch.setattr(evaluate, "score_landings", lambda pilots, episodes, seed, wind, charge: asked.append(charge))
    for extra, charge in (([], 0.3), (["--charge", "1.0"], 1.0), (["--charge", "0.05"], 0.05)):
        monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--land", "--episodes", "1", *extra])
        evaluate.main()
        assert asked[-1] == charge


def _press(monkeypatch, keys_at):
    """Have the viewer find keys pressed: ``keys_at(frame)`` gives the keys that go down in that frame."""
    import pygame

    real, frame = pygame.event.get, [0]

    def get(*args, **kwargs):
        events = list(real(*args, **kwargs))
        frame[0] += 1
        return events + [pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys_at(frame[0])]

    monkeypatch.setattr(pygame.event, "get", get)


def test_l_in_a_working_day_does_nothing_and_filling_the_room_with_pillars_does_not_stop_the_viewer(monkeypatch, capsys):
    """L (land / take off) is for the landing test: on a working day there is no station of that test's, and it
    stopped the viewer with an error. So did O pressed often enough that the drone had nowhere left to go."""
    import pygame

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    _press(monkeypatch, lambda frame: [pygame.K_l] if frame in (5, 9) else [pygame.K_o] * 4 if frame < 60 else [])
    watch([PidPilot(DroneEnv())], seed=7, max_frames=150, screenshot="", charging=True, land=True, style="pillars")
    assert "150 frames" in capsys.readouterr().out


def test_a_working_day_with_nowhere_left_to_go_waits_and_the_station_is_kept_clear():
    env = rounds_room()
    rounds = start_rounds(env, 1, "pillars")
    pilot = PidPilot(env)
    pilot.reset()
    rng = np.random.default_rng(1)
    dropped = 0
    for step in range(1500):
        if step % 5 == 0 and step < 600:  # 120 pillars: far more than the room has room for
            box = drop_obstacle(env, rng)
            if box:
                rounds.navigator.course.block_box(*box)
                dropped += 1
                gap = np.linalg.norm(np.array((*env.charger, 0.0)) - np.clip((*env.charger, 0.0), box[:3], box[3:]))
                assert gap >= 0.7  # never on the charging station
        rounds.update()  # (used to stop with "found nowhere in this room to fly to")
        if pilot.can_look:
            pilot.look(rounds.heading())
        _, _, terminated, _, _ = env.step(pilot.act(env.observe(), env))
        if terminated:
            break
    assert dropped > 40
    # With nowhere left to go it waits where it is, and looks again in a while. (This used to assert something
    # that could not be false.) Nowhere at all: no place in the room has room to stop in.
    rounds._roomy = lambda place: False
    rounds.state = "working"
    rounds._set_off()
    now = env.steps * env.dt
    assert rounds._waiting_since == now and not rounds._next_place()
    visits = rounds.visits
    assert rounds.update() == "working" and rounds._waiting_since == now and rounds.visits == visits  # still waiting
    del rounds._roomy  # room again (the real test of a place is back)
    rounds._waiting_since = now - rounds.LOOK_AGAIN - 0.1  # ...and it has waited long enough to look again
    rounds.update()
    assert rounds._waiting_since is None or rounds._waiting_since == now  # it looked: somewhere to go, or nowhere still


def test_n_while_it_says_arrived_is_the_next_course_and_not_the_one_after(monkeypatch, capsys):
    import pygame

    from env.rendering import Renderer

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    flown, banners, pressed = [], [], []
    real_mission, real_draw = evaluate.new_mission, Renderer.draw

    def mission(env, course, *args, **kwargs):
        flown.append(course)
        return real_mission(env, course, *args, **kwargs)

    def draw(self, *args, **kwargs):
        banners.append(kwargs.get("banner"))
        return real_draw(self, *args, **kwargs)

    def keys(frame):
        if banners and banners[-1] == "ARRIVED" and not pressed:
            pressed.append(frame)
            return [pygame.K_n]
        return [pygame.K_ESCAPE] if pressed and frame > pressed[0] + 3 else []

    monkeypatch.setattr(evaluate, "new_mission", mission)
    monkeypatch.setattr(Renderer, "draw", draw)
    _press(monkeypatch, keys)
    watch([PidPilot(DroneEnv())], seed=7, max_frames=1500, screenshot="", mission="any")
    capsys.readouterr()
    assert pressed and flown == [7, 8]  # (it used to go from 7 to 9)


def test_a_watched_landing_and_a_watched_hover_start_with_the_charge_that_was_asked_for(monkeypatch):
    """--charge used to be dropped unless --episodes was given: asked for 90%, a watched landing started at 30%."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    rooms = []

    class Kept(DroneEnv):  # (every simulator that is made, so that the one that was flown can be looked at afterwards)
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            rooms.append(self)

    monkeypatch.setattr(evaluate, "DroneEnv", Kept)
    for arguments, charge in (
        (["--land", "--charge", "0.9"], 0.9), (["--land"], 0.3), (["--charge", "0.5"], 0.5), ([], 1.0),
    ):  # fmt: skip
        del rooms[:]
        monkeypatch.setattr("sys.argv", ["evaluate.py", "--pid", "--seed", "3", "--max-frames", "2", *arguments])
        evaluate.main()
        flown = max(rooms, key=lambda env: env.dyn.time)
        assert flown.dyn.time > 0.0 and flown.dyn.charge == pytest.approx(charge, abs=0.005), arguments
