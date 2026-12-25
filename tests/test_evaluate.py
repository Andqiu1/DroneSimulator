"""The scoring and watching tools: do they measure what they say, and do they run?"""

import glob
import math
import os

import numpy as np
import pytest

from env import DroneEnv, EnvConfig
from env.sensors import SensorNoise
from evaluate import MISSION_SECONDS, NetworkPilot, PidPilot, clearance, drop_obstacle, fly_episode, fly_mission, score, score_missions, watch  # fmt: skip

STILL = dict(euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))
SUPPLIED = "checkpoints/hover_latest.zip"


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
    assert pilot.inputs in (20, 23, len(observation["telemetry"]))  # an older network simply is not shown the newer inputs
    action = pilot.act(observation, env)
    assert action.shape == (4,) and ((action >= 0.0) & (action <= 1.0)).all()
    run = fly_episode(env, pilot, seed=5001)
    assert not run["crashed"] and run["error"] < 0.15
    # A network can explore only if it was taught to point its camera where it is told (lesson 4).
    assert pilot.can_look == (pilot.inputs == len(observation["telemetry"]))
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


@pytest.mark.parametrize("mission,explore", [("", False), ("walls", False), ("walls", True)])
def test_the_viewer_runs_without_a_window(mission, explore, tmp_path, capsys):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    probe = DroneEnv()
    shot = tmp_path / "view.png"
    watch([PidPilot(probe)], seed=4, max_frames=45, screenshot=str(shot), mission=mission, explore=explore)
    assert shot.stat().st_size > 5000
    assert "45 frames" in capsys.readouterr().out
