"""The racing lesson: is the network shown what the racing pilot would do, and does it keep what it could already do?"""

import math
import os

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import teach
from controllers.racer import Racer, racing_gains, shown_gains
from env import TELEMETRY_FIELDS, RaceEnv
from env.factory import hover_throttle, make_env, make_race_env, to_action
from teach import Coach, Itself, ShownHow, collect, earlier_env_factory, hold_back, how_far, join, learn, outputs, racing_env_factory
from train import landing_env_factory, load_to_resume, reward_stats_file

LESSON_7 = "checkpoints/lessons/7_land.zip"  # the network before it was taught to race: 27 telemetry numbers
needs_lesson_7 = pytest.mark.skipif(not os.path.exists(LESSON_7), reason="no lesson networks in checkpoints/lessons")
LESSON_8 = "checkpoints/lessons/8_fast.zip"  # ...and the one the racing lesson made of it
needs_lesson_8 = pytest.mark.skipif(not os.path.exists(LESSON_8), reason="no lesson 8 network in checkpoints/lessons")
LESSON_9 = "checkpoints/lessons/9_practice.zip"  # ...and what practising the race made of that
LESSON_10 = "checkpoints/lessons/10_faster.zip"  # ...and that one taught again, by the racing pilot in a hurry
RACERS = [
    pytest.param(path, id=name, marks=pytest.mark.skipif(not os.path.exists(path), reason=f"no {name} network in checkpoints/lessons"))
    for name, path in (("lesson 8", LESSON_8), ("lesson 9", LESSON_9), ("lesson 10", LESSON_10))
]
INPUTS = len(TELEMETRY_FIELDS)


def no_camera(env):
    env.unwrapped.use_camera(False)
    return env


@pytest.fixture(scope="module")
def before():
    """The network as it was before the lesson, with today's inputs (the new ones connected to nothing yet)."""
    plain = DummyVecEnv([landing_env_factory])
    policy = load_to_resume(LESSON_7, plain, 1e-4, 0).policy
    plain.close()
    return policy


# ---------------------------------------------------------------- what the racing pilot would do, handed over
def test_a_racing_simulator_hands_over_what_the_racing_pilot_would_do():
    shown = no_camera(racing_env_factory())
    twin = no_camera(make_race_env())  # the same race, with a racing pilot of its own alongside
    assert isinstance(shown.unwrapped, RaceEnv) and shown.observation_space["shown"].shape == (4,)
    assert set(shown.observation_space.spaces) == {"camera", "telemetry", "shown"}
    observation, _ = shown.reset(seed=5, options={"start": "air"})
    twin.reset(seed=5, options={"start": "air"})
    pilot, hover = Racer(twin.unwrapped.dyn, shown_gains()), hover_throttle(twin.unwrapped.dyn)
    rng = np.random.default_rng(0)
    for step in range(200):
        base = twin.unwrapped
        answer = to_action(pilot.act(base.readings, base.pace, base.dt), hover)
        assert observation["shown"] == pytest.approx(answer, abs=1e-6), step
        assert np.abs(observation["shown"]).max() <= 1.0
        # Whoever flies (here: the pilot's answer with a wobble on it), the answer handed over is the pilot's own.
        flown = np.clip(answer + 0.05 * rng.standard_normal(4), -1.0, 1.0).astype(np.float32)
        observation, _, crashed, _, _ = shown.step(flown)
        twin.step(flown)
        assert not crashed


def test_the_teacher_keeps_nothing_in_its_head():
    """What it says follows from what the drone senses at that moment, whoever has been flying, and however.

    (The racing pilot of the game keeps running totals of how far its rolling and pitching have been off. They
    are worth 3% of a lap to it. Asked what it would do while a student flies, they fill up with the student's
    mistakes: its answers then depend on a past that the student, which remembers nothing, cannot see.)"""
    assert shown_gains().rate_i == 0.0 and shown_gains().yaw_rate_i == 0.0 and racing_gains().yaw_rate_i == 0.0
    assert shown_gains().max_tilt == racing_gains().max_tilt and racing_gains().rate_i > 0.0  # (otherwise the same pilot)
    env = no_camera(make_race_env())
    env.reset(seed=6, options={"start": "air"})
    base = env.unwrapped
    hover = hover_throttle(base.dyn)
    answers = {}
    for name, gains in (("teacher", shown_gains()), ("game", racing_gains())):
        flier, watched = Racer(base.dyn, gains), Racer(base.dyn, gains)
        env.reset(seed=6, options={"start": "air"})
        rng = np.random.default_rng(1)
        for _ in range(240):  # four seconds, flown clumsily, with `watched` asked at every step what it would do
            watched.act(base.readings, base.pace, base.dt)
            flown = to_action(flier.act(base.readings, base.pace, base.dt), hover) + 0.15 * rng.standard_normal(4)
            env.step(np.clip(flown, -1.0, 1.0).astype(np.float32))
        fresh = Racer(base.dyn, gains)  # one that has seen none of it
        answers[name] = (np.array(watched.act(base.readings, base.pace, base.dt)), np.array(fresh.act(base.readings, base.pace, base.dt)))
    watched, fresh = answers["teacher"]
    assert np.array_equal(watched, fresh)  # the teacher: the same answer, with that past or with none
    watched, fresh = answers["game"]
    assert np.abs(watched - fresh).max() > 1e-4  # (the game's pilot: not the same, and further apart the worse it is flown)


def test_following_what_is_shown_flies_the_race():
    env = no_camera(racing_env_factory())
    observation, _ = env.reset(seed=4, options={"start": "pad"})
    for _ in range(1500):
        observation, _, crashed, cut, info = env.step(observation["shown"])
        assert not crashed
        if cut:
            break
    assert info["race"]["passed"] >= 10


def test_the_racing_pilot_starts_afresh_with_every_race():
    env = no_camera(racing_env_factory())
    first, _ = env.reset(seed=4, options={"start": "pad"})
    for _ in range(300):
        observation, *_ = env.step(first["shown"])
    again, _ = env.reset(seed=4, options={"start": "pad"})
    assert again["shown"] == pytest.approx(first["shown"], abs=1e-6)  # (nothing carried over from the last race)


def test_a_simulator_that_is_not_a_race_has_nothing_to_show():
    env = no_camera(earlier_env_factory())
    assert not isinstance(env.unwrapped, RaceEnv) and env.unwrapped.config.landing
    observation, _ = env.reset(seed=3)
    for _ in range(30):
        assert not observation["shown"].any()
        observation, *_ = env.step(np.zeros(4, dtype=np.float32))
    assert observation["telemetry"].shape == (INPUTS,)
    assert env.hover == pytest.approx(hover_throttle(env.unwrapped.dyn))


# ---------------------------------------------------------------- the two teachers
def looks(count: int = 6, racing: int = 4) -> tuple[DummyVecEnv, dict]:
    venv = DummyVecEnv([racing_env_factory] * racing + [earlier_env_factory] * (count - racing))
    venv.seed(0)
    return venv, venv.reset()


@needs_lesson_7
def test_a_network_is_not_shown_the_teachers_answers(before):
    venv, look = looks()
    said, _ = outputs(before, look)
    blank = {**look, "shown": np.zeros_like(look["shown"])}
    assert torch.equal(said, outputs(before, blank)[0])
    assert torch.equal(said, outputs(before, {"camera": look["camera"], "telemetry": look["telemetry"]})[0])
    venv.close()


@needs_lesson_7
def test_the_network_as_it_was_teaches_what_it_could_already_do(before):
    venv, look = looks()
    itself = Itself(before, 0.6)
    action, value = itself.answers(look)
    with torch.no_grad():
        own, guess = outputs(before, look)
    assert action == pytest.approx(np.clip(own.numpy(), -1.0, 1.0), abs=1e-6) and value == pytest.approx(guess.numpy(), abs=1e-6)
    # It is a copy: teaching the student does not move the teacher.
    assert itself.policy is not before
    saved = PPO.load(LESSON_7, device="cpu").policy  # (and one that was saved with fewer inputs is shown only those)
    narrow = Itself(saved, 0.6)
    assert narrow.inputs == 27 < INPUTS
    assert narrow.answers(look)[0] == pytest.approx(action, abs=1e-5)
    venv.close()


@needs_lesson_7
def test_the_coach_is_the_racing_pilot_where_there_is_a_race_and_the_old_network_elsewhere(before):
    venv, look = looks(6, 4)
    coach = Coach(before, 0.6, racing=4)
    action, value = coach.answers(look)
    own, guess = Itself(before, 0.6).answers(look)
    assert action[:4] == pytest.approx(look["shown"][:4]) and np.abs(action[:4]).max() > 0.0
    assert np.isnan(value[:4]).all()  # the racing pilot has no critic: no guess at how well things will go
    assert action[4:] == pytest.approx(own[4:]) and value[4:] == pytest.approx(guess[4:]) and np.isfinite(value[4:]).all()
    assert not np.allclose(action[:4], own[:4], atol=0.05)  # (the old network would not have raced)
    venv.close()


# ---------------------------------------------------------------- learning from them
@pytest.fixture(scope="module")
def some_lessons(before):
    venv, _ = looks(4, 3)
    venv.env_method("use_camera", False)
    lessons = collect(venv, Coach(before, venv.get_attr("hover")[0], racing=3), None, steps=1600)
    venv.close()
    return lessons


@needs_lesson_7
def test_lessons_from_the_coach_are_what_was_seen_and_what_each_teacher_said(some_lessons):
    assert set(some_lessons) == {"camera", "telemetry", "action", "value"}  # (what was shown is the answer, not an input)
    count = len(some_lessons["action"])
    assert count == 1600 and some_lessons["telemetry"].shape == (count, INPUTS)
    racing = np.isnan(some_lessons["value"])
    assert racing.reshape(-1, 4)[:, :3].all() and not racing.reshape(-1, 4)[:, 3].any()  # three in four simulators raced
    pace = some_lessons["telemetry"][:, TELEMETRY_FIELDS.index("pace")]
    assert (pace[racing] > 0.0).all() and (pace[~racing] == 0.0).all()  # a pace is asked for in a race and nowhere else


@needs_lesson_7
def test_a_student_learns_to_race_from_lessons_with_no_guess_in_them(before, some_lessons):
    import copy

    student = copy.deepcopy(before)
    lessons, checks = hold_back(some_lessons, 0.1)
    racing = np.isnan(checks["value"])
    assert racing.any() and not racing.all()
    start = how_far(student, checks)
    assert np.isfinite(start).all() and start[0] > 5.0  # a long way from the racing pilot's throttles, to begin with
    learn(student, lessons, epochs=6, lr=3e-4)
    after = how_far(student, checks)
    assert np.isfinite(after).all() and after[0] < 0.6 * start[0]
    assert all(torch.isfinite(weights).all() for weights in student.parameters())  # (a not-a-number learned from spoils everything)
    # It uses what it was not using before: how fast to fly.
    first = next(name for name, w in student.state_dict().items() if w.ndim == 2 and w.shape[1] == INPUTS)
    new = student.state_dict()[first][:, TELEMETRY_FIELDS.index("fast_x") :]
    assert before.state_dict()[first][:, TELEMETRY_FIELDS.index("fast_x") :].abs().max() == 0.0 and new.abs().max() > 0.0


@needs_lesson_7
def test_a_guess_that_is_not_a_number_would_spoil_the_student_if_it_were_learned_from(before, some_lessons):
    """(Reversing the fix: the same lessons, learned from the way the earlier lessons were.)"""
    import copy

    student = copy.deepcopy(before)
    rows = slice(0, 64)
    said, guessed = outputs(student, {"camera": some_lessons["camera"][rows], "telemetry": some_lessons["telemetry"][rows]})
    value = torch.as_tensor(some_lessons["value"][rows])
    assert torch.isnan(((guessed - value) ** 2).mean())  # as it was: the whole loss is not a number
    assert torch.isfinite((torch.nan_to_num(guessed - value, nan=0.0) ** 2).mean())  # as it is


@needs_lesson_7
def test_what_the_racing_pilot_says_about_turning_can_be_learned_from_what_the_student_sees(before):
    """The student flies (a network that has never raced, and does not turn its nose to the next gate); the
    racing pilot is only asked. Its answer for which way to turn has to follow from what the student is shown:
    which side of its nose the way to go is on. (It did not: it answered for a heading of its own, that the
    drone was never on. The network that was taught so raced with its nose pointing anywhere.)"""
    venv, _ = looks(4, 3)
    venv.env_method("use_camera", False)
    spin = np.array([rotor.spin for rotor in venv.envs[0].unwrapped.dyn.airframe.rotors])
    lessons = collect(venv, Coach(before, venv.get_attr("hover")[0], racing=3), before, steps=4800, noise=0.0)
    venv.close()
    racing = np.isnan(lessons["value"])
    side = lessons["telemetry"][:, TELEMETRY_FIELDS.index("face_y")]  # the way to go is to the left of the nose: positive
    turning = lessons["telemetry"][:, TELEMETRY_FIELDS.index("gyro_z")]
    left = -(lessons["action"] @ spin)  # (the rotors that turn one way, speeded up, turn the drone the other)
    clear = racing & (np.abs(side) > 0.5) & (np.abs(turning) < 0.05)  # well off to one side, and not already turning
    assert clear.sum() > 300
    assert np.mean(np.sign(left[clear]) == np.sign(side[clear])) > 0.97


def test_only_the_newest_lessons_are_kept_when_there_are_too_many():
    first = {"action": np.arange(10.0).reshape(5, 2), "value": np.arange(5.0)}
    second = {"action": 100.0 + np.arange(6.0).reshape(3, 2), "value": 100.0 + np.arange(3.0)}
    assert join(None, second) is second
    both = join(first, second)
    assert both["value"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 100.0, 101.0, 102.0]
    newest = join(first, second, most=4)
    assert newest["value"].tolist() == [4.0, 100.0, 101.0, 102.0] and newest["action"][0].tolist() == [8.0, 9.0]
    assert join(first, second, most=50)["value"].tolist() == both["value"].tolist()


# ---------------------------------------------------------------- what the lesson made of the network
@pytest.mark.parametrize("network", RACERS)
def test_a_network_taught_to_race_races_nose_first(network):
    from evaluate import NetworkPilot, race_room

    env = race_room()
    pilot = NetworkPilot(network, env)
    assert pilot.inputs == INPUTS == 31 and pilot.can_race and pilot.can_land and pilot.can_look
    observation, _ = env.reset(seed=3, options={"start": "pad"})
    pilot.reset()
    nose, fastest = [], 0.0
    for _ in range(25 * 60):  # the first 25 seconds of course 3, from the pad: getting on for two laps
        pilot.look(env.heading)
        observation, _, crashed, _, _ = env.step(pilot.act(observation, env))
        assert not crashed, env.crash
        dyn = env.dyn
        if env.race.clock is not None:
            nose.append(abs(math.atan2(math.sin(env.heading - dyn.euler[2]), math.cos(env.heading - dyn.euler[2]))))
            fastest = max(fastest, math.sqrt(dyn.vx**2 + dyn.vy**2 + dyn.vz**2))
    race = env.race
    # (The racing pilot: about 13.5 s a lap. In a hurry, which is what lesson 10 was shown: about 11 s.)
    assert race.passed >= 12 and race.lap >= 1 and 9.0 < race.lap_times[0] < 17.0
    assert fastest > 11.0  # m/s: before the lesson it flew these courses at 3
    # Its nose is where it is going. (After the first, flawed lesson it was typically 108 degrees off.)
    assert math.degrees(np.median(nose)) < 20.0 and math.degrees(np.quantile(nose, 0.9)) < 35.0
    env.close()


@pytest.mark.parametrize("network", RACERS)
def test_a_network_taught_to_race_still_hovers_and_lands(network):
    from env import DroneEnv
    from evaluate import NetworkPilot, fly_episode, fly_landing, landing_room

    env = DroneEnv()
    pilot = NetworkPilot(network, env)
    flown = fly_episode(env, pilot, seed=5000)
    assert not flown["crashed"] and flown["error"] < 0.04  # m from the target over the last five seconds
    env.close()
    env = landing_room()
    landed = fly_landing(env, NetworkPilot(network, env), seed=3000)
    assert not landed["crashed"] and landed["on_station"] and landed["touchdown"] < 0.5 and landed["off"] < 0.25
    assert landed["back"] is not None and landed["back"] < 0.15  # and it took off again, back to where it was hovering
    env.close()


@pytest.mark.skipif(not (os.path.exists(LESSON_8) and os.path.exists(LESSON_9)), reason="no lesson 8 and 9 networks in checkpoints/lessons")
def test_practice_made_the_network_faster_round_the_same_courses():
    """Three laps of two courses neither was trained on: what practice made of lesson 8's network gets round sooner."""
    from evaluate import NetworkPilot, fly_race, race_room

    env = race_room()
    times = {}
    for network in (LESSON_8, LESSON_9):
        races = [fly_race(env, NetworkPilot(network, env), course) for course in (1, 4)]
        assert all(race["finished"] and not race["crashed"] and race["missed"] == 0 for race in races), network
        times[network] = sum(race["time"] for race in races)
    env.close()
    # Over the two races lesson 8's network takes 84.3 s. Practice took more than four seconds off that. (Not as much
    # everywhere: on thirty courses it was not chosen on, 101 to 130, it is 1.4 s a race faster on average, faster on
    # twenty-six of them and slower on four, by 1.3 s on course 106.)
    assert times[LESSON_8] == pytest.approx(84.3, abs=1.0) and times[LESSON_9] < times[LESSON_8] - 2.0


# ---------------------------------------------------------------- the lesson from the command line
@needs_lesson_7
def test_the_racing_lesson_runs_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(teach, "CHECKPOINTS", tmp_path)
    arguments = [
        "teach.py", "--lesson", "fast", "--student", LESSON_7, "--run-name", "racing_test",
        "--rounds", "2", "--steps", "300", "--n-envs", "3", "--epochs", "1", "--keep", "500",
    ]  # fmt: skip
    monkeypatch.setattr("sys.argv", arguments)
    teach.main()
    said = capsys.readouterr().out
    assert "widening its first layer" in said  # the student was given the four new inputs
    assert "round 1: the teacher flew 300 steps" in said and "round 2: the student flew 300 steps" in said
    taught = PPO.load(str(tmp_path / "racing_test_latest.zip"), device="cpu")
    # The saved network is one any simulator can fly: today's inputs, and no "shown" among them.
    assert set(taught.observation_space.spaces) == {"camera", "telemetry"}
    assert taught.observation_space["telemetry"].shape == (INPUTS,)
    assert reward_stats_file(str(tmp_path / "racing_test_latest.zip")).exists()
    assert (tmp_path / "racing_test_rounds" / "round_2.zip").exists()


def test_the_racing_lesson_is_called_fast_and_has_its_own_options():
    assert teach.default_run_name("fast") == "fast" and teach.default_run_name("landing") == "land"
    assert teach.RACING == pytest.approx(2 / 3)
    plain = make_env()
    assert set(ShownHow(plain).observation_space.spaces) == {"camera", "telemetry", "shown"}
