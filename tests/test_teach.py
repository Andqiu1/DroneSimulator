"""Do the teachers fly on any battery and land, and does a student learn to give their answers?"""

import os
import zipfile

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import teach
from env import TELEMETRY_FIELDS, DroneEnv, EnvConfig
from env.dynamics import GRAVITY, DroneDynamics
from env.factory import battery_boost, hover_throttle, make_env, to_action, to_throttle
from evaluate import NetworkPilot, fly_episode, fly_landing, landing_room
from teach import BATTERY, FEET, LAND, MOTORS, UP, WAYPOINT, LandingTeacher, Teacher, TeacherPilot, collect, hold_back, how_far, learn, outputs  # fmt: skip
from train import landing_env_factory, load_to_resume, reward_stats_file

LESSON_5 = "checkpoints/lessons/5_steady.zip"  # a network that has only ever flown on a full battery
LESSON_6 = "checkpoints/lessons/6_taught.zip"  # one that flies on any battery, and has never been told to land
needs_lesson_5 = pytest.mark.skipif(not os.path.exists(LESSON_5), reason="no lesson networks in checkpoints/lessons")
needs_lesson_6 = pytest.mark.skipif(not os.path.exists(LESSON_6), reason="no lesson networks in checkpoints/lessons")
INPUTS = len(TELEMETRY_FIELDS)


def widened(path: str):
    """A network from an earlier lesson, given today's inputs (the newer ones not yet connected to anything)."""
    return load_to_resume(path, DummyVecEnv([make_env]), 1e-4).policy


def as_it_sees(policy, look: dict) -> dict:
    """An observation cut down to the inputs this network had when it was saved."""
    return {"camera": look["camera"], "telemetry": look["telemetry"][:, : policy.observation_space["telemetry"].shape[0]]}


# ---------------------------------------------------------------- the throttle top-up
def test_a_full_battery_needs_no_top_up_and_an_emptier_one_needs_more():
    assert battery_boost(1.0) == pytest.approx(1.0)
    levels = np.linspace(1.0, 0.0, 30)
    boosts = battery_boost(levels)
    assert boosts.shape == levels.shape and np.all(np.diff(boosts) > 0)  # steadily more as it empties
    assert battery_boost(0.6) == pytest.approx(1.10, abs=0.01)
    assert battery_boost(0.2) == pytest.approx(1.22, abs=0.01)
    assert battery_boost(0.05) == pytest.approx(1.27, abs=0.01)


@pytest.mark.parametrize("charge", [1.0, 0.7, 0.4, 0.15, 0.05])
def test_the_top_up_gives_the_lift_a_full_battery_would(charge):
    """Hover throttle for a full battery, topped up, carries the drone's weight on this battery."""
    full = DroneDynamics()
    full.reset(position=(0.0, 0.0, 1.0))
    throttle = tuple(float(battery_boost(charge)) * t for t in full.hover_trim())
    dyn = DroneDynamics()
    dyn.reset(position=(0.0, 0.0, 1.0), charge=charge)
    for _ in range(60):  # half a second, held where it is
        dyn.step(throttle, 1 / 120)
        dyn.x, dyn.y, dyn.z, dyn.vx, dyn.vy, dyn.vz = 0.0, 0.0, 1.0, 0.0, 0.0, 0.0
    assert sum(dyn.thrust) == pytest.approx(dyn.mass * GRAVITY, rel=0.01)


def test_a_throttle_can_be_put_back_into_the_networks_own_words():
    hover = 0.607
    said = np.array([0.3, -0.2, 0.0, 0.7], dtype=np.float32)
    assert to_action(to_throttle(said, hover), hover) == pytest.approx(said, abs=1e-6)
    assert to_action([2.0, -1.0, hover, 1.0], hover) == pytest.approx([1.0, -1.0, 0.0, 0.786], abs=1e-3)  # never outside -1..1


# ---------------------------------------------------------------- the teacher
@pytest.fixture(scope="module")
def lesson_5():
    return PPO.load(LESSON_5, device="cpu")


def a_look(charge: float, seed: int = 0) -> dict:
    """One observation, as a batch of one, on a battery this full."""
    observation, _ = DroneEnv().reset(seed=seed, options={"charge": charge})
    return {key: value[None] for key, value in observation.items()}


@needs_lesson_5
def test_on_a_full_battery_the_teacher_is_the_network_as_it_is(lesson_5):
    teacher = Teacher(lesson_5.policy, hover=0.607)
    look = a_look(1.0)
    assert look["telemetry"][0, BATTERY] == 1.0
    answer, value = teacher.answers(look)
    said, guessed = outputs(lesson_5.policy, as_it_sees(lesson_5.policy, look))
    assert answer == pytest.approx(np.clip(said.detach().numpy(), -1.0, 1.0), abs=1e-5)
    assert value == pytest.approx(guessed.detach().numpy(), abs=1e-5)
    assert answer.shape == (1, 4) and value.shape == (1,)


@needs_lesson_5
def test_on_a_low_battery_the_teacher_gives_the_full_battery_answer_topped_up(lesson_5):
    hover = 0.607
    teacher = Teacher(lesson_5.policy, hover)
    look = a_look(0.3)
    kept = {key: value.copy() for key, value in look.items()}
    answer, _ = teacher.answers(look)
    assert all(np.array_equal(look[key], kept[key]) for key in look)  # the real readings are left as they were
    boost = float(battery_boost(0.3))
    as_if_full = {key: value.copy() for key, value in as_it_sees(lesson_5.policy, look).items()}
    as_if_full["telemetry"][0, BATTERY] = 1.0
    as_if_full["telemetry"][0, MOTORS] /= boost
    said, _ = outputs(lesson_5.policy, as_if_full)
    on_a_full_battery = to_throttle(np.clip(said.detach().numpy(), -1.0, 1.0), hover)
    assert to_throttle(answer, hover) == pytest.approx(np.clip(on_a_full_battery * boost, 0.0, 1.0), abs=1e-5)
    assert to_throttle(answer, hover).mean() > 1.15 * on_a_full_battery.mean()  # a good deal more throttle


@needs_lesson_5
def test_the_teacher_holds_its_place_on_a_low_battery_where_the_network_alone_sags():
    env = DroneEnv()
    alone = fly_episode(env, NetworkPilot(LESSON_5, env), seed=5000, charge=0.3)
    assert not alone["crashed"] and alone["error"] > 0.5  # hanging more than half a metre from its target
    for charge in (0.3, 0.05, 1.0):  # low, nearly flat, and full: the teacher flies as well as ever
        helped = fly_episode(env, TeacherPilot(LESSON_5, env), seed=5000, charge=charge)
        assert not helped["crashed"] and helped["error"] < 0.04, charge


# ---------------------------------------------------------------- the lessons
def practice_rooms(count: int = 2):
    venv = DummyVecEnv([make_env] * count)
    venv.seed(0)
    venv.env_method("set_battery_practice", 0.05)
    return venv


@pytest.fixture(scope="module")
def some_lessons(lesson_5):
    venv = practice_rooms()
    teacher = Teacher(lesson_5.policy, venv.get_attr("hover")[0])
    return teacher, collect(venv, teacher, steps=1200, rng=np.random.default_rng(1))


@needs_lesson_5
def test_lessons_are_what_was_seen_and_what_the_teacher_would_have_done(some_lessons):
    teacher, lessons = some_lessons
    assert lessons["camera"].shape == (1200, 32, 32, 3) and lessons["telemetry"].shape == (1200, INPUTS)
    assert lessons["action"].shape == (1200, 4) and lessons["value"].shape == (1200,)
    rows = slice(300, 340)
    answer, value = teacher.answers({"camera": lessons["camera"][rows], "telemetry": lessons["telemetry"][rows]})
    assert np.allclose(answer, lessons["action"][rows], atol=1e-5) and np.allclose(value, lessons["value"][rows], atol=1e-4)
    batteries = lessons["telemetry"][:, BATTERY]
    assert batteries.min() < 0.9 and batteries.max() <= 1.0  # the episodes started on part-used batteries
    assert np.abs(lessons["action"]).max() <= 1.0


@needs_lesson_5
def test_some_lessons_are_held_back_for_checking(some_lessons):
    _, lessons = some_lessons
    to_learn, to_check = hold_back(lessons, share=0.25)
    assert len(to_learn["action"]) == 900 and len(to_check["action"]) == 300
    assert all(len(to_learn[key]) == 900 and len(to_check[key]) == 300 for key in lessons)
    assert np.array_equal(to_check["telemetry"], lessons["telemetry"][900:])


@needs_lesson_5
def test_a_student_learns_to_give_the_teachers_answers_and_the_teacher_does_not_change(some_lessons):
    teacher, lessons = some_lessons
    student = widened(LESSON_5)
    to_learn, to_check = hold_back(lessons, share=0.25)
    before = how_far(student, to_check)
    assert before[0] > 2.0  # it starts several percent of full throttle away from the teacher
    answers_before = teacher.answers(to_check)[0].copy()
    learn(student, to_learn, epochs=6, lr=1e-4, batch=128, rng=np.random.default_rng(2))
    after = how_far(student, to_check)
    assert after[0] < 0.7 * before[0]  # closer, on observations it did not learn from
    assert np.array_equal(teacher.answers(to_check)[0], answers_before)  # the teacher is a copy, and stays as it was
    assert not student.training  # and the student is left ready to fly


@needs_lesson_5
def test_the_student_can_do_the_flying_while_the_teacher_marks(lesson_5):
    venv = practice_rooms()
    teacher, student = Teacher(lesson_5.policy, venv.get_attr("hover")[0]), widened(LESSON_5)
    lessons = collect(venv, teacher, student=student, steps=200, noise=0.05, rng=np.random.default_rng(3))
    low = lessons["telemetry"][:, BATTERY] < 0.7
    assert low.any()
    said = outputs(student, {"camera": lessons["camera"], "telemetry": lessons["telemetry"]})[0].detach().numpy()
    # On a low battery the untaught student asks for less than the teacher would have: that is the lesson.
    assert (lessons["action"][low].mean(axis=1) > said[low].mean(axis=1) + 0.05).mean() > 0.9


@needs_lesson_5
def test_a_taught_network_is_saved_ready_to_practise(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(teach, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["teach.py", "--student", LESSON_5, "--run-name", "quick", "--rounds", "2", "--steps", "160", "--epochs", "1", "--n-envs", "1"],
    )
    teach.main()
    out = capsys.readouterr().out
    assert "round 1: the teacher flew 160 steps" in out and "round 2: the student flew 160 steps" in out
    saved = tmp_path / "quick_latest.zip"
    assert saved.exists() and reward_stats_file(str(saved)).exists()  # the reward statistics went with it
    assert (tmp_path / "quick_rounds" / "round_1.zip").exists() and (tmp_path / "quick_rounds" / "round_2.zip").exists()
    assert PPO.load(str(saved), device="cpu").observation_space["telemetry"].shape == (INPUTS,)  # it has today's inputs
    venv = DummyVecEnv([make_env])
    again = load_to_resume(str(saved), venv, lambda remaining: 1e-4)
    assert again.num_timesteps == PPO.load(LESSON_5, device="cpu").num_timesteps  # teaching is not counted as practice
    again.predict(venv.reset(), deterministic=True)

    # More of the same lesson for a student that has had it: the teacher is still made from the untaught network.
    monkeypatch.setattr(
        "sys.argv",
        ["teach.py", "--student", str(saved), "--teacher", LESSON_5, "--run-name", "more", "--rounds", "1", "--steps", "160",
         "--epochs", "1", "--n-envs", "1"],
    )  # fmt: skip
    teach.main()
    out = capsys.readouterr().out
    assert "round 1: the student flew 160 steps" in out and (tmp_path / "more_latest.zip").exists()
    assert "already there" not in out
    assert reward_stats_file(str(tmp_path / "more_latest.zip")).exists()

    # A name that has been used before: the run says what it is about to replace.
    monkeypatch.setattr(
        "sys.argv",
        ["teach.py", "--student", LESSON_5, "--run-name", "more", "--rounds", "1", "--steps", "160", "--epochs", "1", "--n-envs", "1"],
    )
    teach.main()
    assert "more_latest.zip is already there. This run will replace it" in capsys.readouterr().out


def test_the_hover_throttle_the_teacher_works_from_is_the_networks_own():
    venv = DummyVecEnv([make_env])
    assert venv.get_attr("hover")[0] == pytest.approx(hover_throttle(DroneDynamics()))


# ---------------------------------------------------------------- the landing teacher
@pytest.fixture(scope="module")
def lesson_6():
    return PPO.load(LESSON_6, device="cpu")


STILL = dict(euler=(0.0, 0.0, 0.3), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))
SPOT = (4.0, 3.0)


def a_landing_look(**options) -> dict:
    """One observation, as a batch of one, in a room where the drone can stand on the floor."""
    observation, _ = DroneEnv(EnvConfig(landing=True, num_obstacles=0)).reset(seed=0, options=options)
    return {key: value[None] for key, value in observation.items()}


def own_answer(policy, look: dict) -> np.ndarray:
    return np.clip(outputs(policy, as_it_sees(policy, look))[0].detach().numpy(), -1.0, 1.0)


@needs_lesson_6
def test_until_it_is_told_to_land_the_landing_teacher_is_the_network_as_it_is(lesson_6):
    teacher = LandingTeacher(lesson_6.policy, hover=0.607)
    flying = a_landing_look(**STILL, position=(*SPOT, 1.0), target=(*SPOT, 1.0))
    standing = a_landing_look(on_ground=SPOT, target=(*SPOT, 1.0))  # on the floor, and free to take off
    for look in (flying, standing):
        assert look["telemetry"][0, LAND] == 0.0
        answer, value = teacher.answers(look)
        assert answer == pytest.approx(own_answer(lesson_6.policy, look), abs=1e-5)
        assert value == pytest.approx(outputs(lesson_6.policy, as_it_sees(lesson_6.policy, look))[1].detach().numpy(), abs=1e-5)
    assert standing["telemetry"][0, FEET] == 1.0 and flying["telemetry"][0, FEET] == 0.0
    assert teacher.answers(standing)[0].mean() > -0.5  # standing with nothing said about landing, it does not sit idle


@needs_lesson_6
def test_told_to_land_in_the_air_the_teacher_aims_just_under_the_floor(lesson_6):
    teacher = LandingTeacher(lesson_6.policy, hover=0.607)
    look = a_landing_look(**STILL, position=(*SPOT, 0.5), target=(*SPOT, 0.5), land=SPOT)
    kept = {key: value.copy() for key, value in look.items()}
    assert look["telemetry"][0, LAND] == 1.0 and look["telemetry"][0, FEET] == 0.0
    answer, _ = teacher.answers(look)
    assert all(np.array_equal(look[key], kept[key]) for key in look)  # the real readings are left as they were
    lower = {key: value.copy() for key, value in look.items()}
    lower["telemetry"][0, WAYPOINT] -= 0.04 / 2.0 * look["telemetry"][0, UP]  # 4 cm further down (the waypoint is in units of 2 m)
    assert answer == pytest.approx(own_answer(lesson_6.policy, lower), abs=1e-5)
    assert np.abs(answer - own_answer(lesson_6.policy, look)).max() > 1e-4  # not what it would say of the real waypoint
    assert answer.min() > -1.0  # and it is still flying: nothing is let go in the air


@needs_lesson_6
@pytest.mark.parametrize("feet", [0.25, 0.5, 1.0])
def test_told_to_land_with_a_foot_on_the_floor_the_teacher_lets_go(lesson_6, feet):
    hover = 0.607
    teacher = LandingTeacher(lesson_6.policy, hover)
    look = a_landing_look(on_ground=SPOT, land=SPOT)
    assert look["telemetry"][0, LAND] == 1.0 and look["telemetry"][0, FEET] == 1.0
    look["telemetry"][0, FEET] = feet  # one foot down is enough
    answer, _ = teacher.answers(look)
    assert np.array_equal(answer, -np.ones((1, 4), dtype=np.float32))
    assert to_throttle(answer, hover) == pytest.approx(0.107, abs=1e-3)  # as little as the network can ask for
    look["telemetry"][0, LAND] = 0.0  # the same moment, with the order taken back: it flies
    assert teacher.answers(look)[0].mean() > -0.5


@needs_lesson_6
def test_the_landing_teacher_stands_on_the_station_where_the_network_alone_hovers_on_it():
    env = landing_room()
    alone = fly_landing(env, NetworkPilot(LESSON_6, env), seed=3000)
    assert not alone["crashed"] and not alone["standing"] and alone["off"] < 0.1  # it is there, but it has not let go
    helped = fly_landing(env, TeacherPilot(LESSON_6, env, "landing"), seed=3000)
    assert not helped["crashed"] and helped["standing"] and helped["on_station"]
    assert helped["touchdown"] < 0.5 and helped["off"] < 0.2
    assert helped["battery"] == pytest.approx(1.0, abs=0.01)  # five seconds on the station filled it
    assert helped["back"] < 0.1  # and it flew back up to where it was


# ---------------------------------------------------------------- the landing lessons
def landing_rooms(count: int = 2):
    venv = DummyVecEnv([landing_env_factory] * count)
    venv.seed(0)
    venv.env_method("set_landing_practice", 1.0)
    return venv


@pytest.fixture(scope="module")
def landing_lessons(lesson_6):
    venv = landing_rooms()
    teacher = LandingTeacher(lesson_6.policy, venv.get_attr("hover")[0])
    return teacher, collect(venv, teacher, steps=3000, rng=np.random.default_rng(1))


@needs_lesson_6
def test_landing_lessons_show_the_drone_coming_down_letting_go_and_taking_off(landing_lessons):
    _, lessons = landing_lessons
    telemetry, action = lessons["telemetry"], lessons["action"]
    assert telemetry.shape == (3000, INPUTS)
    told, down = telemetry[:, LAND] > 0.5, telemetry[:, FEET] > 0.0
    assert 0.2 < told.mean() < 0.9  # told to land for a good part of the time, and to fly for the rest
    assert (told & down).mean() > 0.1 and (told & ~down).mean() > 0.05  # standing; and on the way down
    assert (~told & down).any()  # taking off
    assert np.all(action[told & down] == -1.0)  # down, and told to be: let go
    assert action[told & ~down].mean() > -0.6 and action[~told].mean() > -0.3  # otherwise it is flying


@needs_lesson_6
def test_a_student_learns_to_let_go_when_its_feet_are_down(landing_lessons):
    teacher, lessons = landing_lessons
    student = widened(LESSON_6)
    to_learn, to_check = hold_back(lessons, share=0.25)
    standing = (to_check["telemetry"][:, LAND] > 0.5) & (to_check["telemetry"][:, FEET] > 0.0)
    assert standing.sum() > 50

    def says(rows) -> float:
        look = {"camera": to_check["camera"][rows], "telemetry": to_check["telemetry"][rows]}
        return float(outputs(student, look)[0].detach().numpy().mean())

    before, asked_before = how_far(student, to_check), says(standing)
    assert asked_before > -0.6  # untaught, it keeps its rotors turning on the floor
    learn(student, to_learn, epochs=8, lr=1e-4, batch=128, rng=np.random.default_rng(2))
    after, asked_after = how_far(student, to_check), says(standing)
    assert after[0] < 0.7 * before[0]  # closer to the teacher, on observations it did not learn from
    assert asked_after < asked_before - 0.2  # and asking for a good deal less throttle when it stands
    flying = to_check["telemetry"][:, LAND] < 0.5
    assert says(flying) > -0.3  # while it has not forgotten how to fly


@needs_lesson_6
def test_the_landing_lesson_runs_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(teach, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["teach.py", "--lesson", "landing", "--student", LESSON_6, "--run-name", "down", "--rounds", "2", "--steps", "160",
         "--epochs", "1", "--n-envs", "1", "--landing", "1.0"],
    )  # fmt: skip
    teach.main()
    out = capsys.readouterr().out
    assert "widening its first layer" in out  # the student was given the two new inputs
    assert "round 1: the teacher flew 160 steps" in out and "round 2: the student flew 160 steps" in out
    saved = PPO.load(str(tmp_path / "down_latest.zip"), device="cpu")
    assert saved.observation_space["telemetry"].shape == (INPUTS,)
    assert reward_stats_file(str(tmp_path / "down_latest.zip")).exists()
    env = DroneEnv(EnvConfig(landing=True))
    assert NetworkPilot(str(tmp_path / "down_latest.zip"), env).can_land and not NetworkPilot(LESSON_6, env).can_land


@needs_lesson_6
def test_the_landing_teacher_can_be_scored_without_teaching_anything(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["teach.py", "--lesson", "landing", "--student", LESSON_6, "--try-teacher", "1"])
    teach.main()
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("teacher")]
    assert len(rows) == 2 and "wind up to 4 m/s" in out  # once in still air, once in wind
    assert rows[0].split()[1:3] == ["0/1", "1/1"]  # no crash, and it landed


def test_each_lesson_saves_under_a_name_of_its_own_unless_told_otherwise():
    """Both used to be saved as "taught": teaching landing without a --run-name wrote over lesson 6's network."""
    assert teach.default_run_name("battery") == "taught" and teach.default_run_name("landing") == "land"


@pytest.mark.parametrize(
    "arguments, says",
    [
        (["--rounds", "-1"], "1 or more"), (["--rounds", "0"], "1 or more"), (["--steps", "0"], "1 or more"),
        (["--epochs", "0"], "1 or more"), (["--n-envs", "0"], "1 or more"), (["--lr", "-1"], "more than 0"),
        (["--seed", "-1"], "0 or more"), (["--try-teacher", "-1"], "0 or more"), (["--turning", "7"], "1 or less"),
        (["--landing", "1.5"], "1 or less"), (["--low-battery", "0"], "more than 0"), (["--max-wind", "1e9"], "30 or less"),
        (["--teacher", "no_such_teacher.zip"], "no file called"), (["--run-name", "a/b"], "will not do as a name"),
        (["--run-name", "v1.5"], "will not do as a name"), (["--teacher", "README.md"], "is not a network saved by"),
    ],
)  # fmt: skip
def test_teaching_turns_down_options_that_make_no_sense(arguments, says, tmp_path, monkeypatch, capsys):
    """--rounds -1 used to save the student untaught, as if it had been taught; --steps 0 and --n-envs 0 ended in
    errors from deep inside; --try-teacher -1 printed the headings of a table and nothing under them."""
    student = tmp_path / "student.zip"
    zipfile.ZipFile(student, "w").close()  # (it only has to be there, and a zip file: nothing gets as far as opening it)
    monkeypatch.setattr(teach, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr("sys.argv", ["teach.py", "--student", str(student), *arguments])
    with pytest.raises(SystemExit) as stopped:
        teach.main()
    assert stopped.value.code == 2 and says in capsys.readouterr().err
    assert not (tmp_path / "checkpoints").exists()


def test_teaching_needs_a_student_that_is_there(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["teach.py", "--student", "checkpoints/no_such_student"])
    with pytest.raises(SystemExit) as stopped:
        teach.main()
    assert stopped.value.code == 2 and "there is no file called checkpoints/no_such_student" in capsys.readouterr().err


@pytest.mark.parametrize("count", [1, 2, 3, 9, 10, 11, 19, 20, 21, 200])
def test_however_short_the_round_something_is_kept_back_to_check_with(count):
    """A round of ten steps or fewer kept nothing back, and "how far from the teacher" then divided by nought:
    ``teach.py --steps 1 --n-envs 1`` ended in a ZeroDivisionError."""
    lessons = {"action": np.zeros((count, 4), dtype=np.float32), "value": np.arange(count, dtype=np.float32)}
    to_learn, to_check = hold_back(lessons)
    assert len(to_check["action"]) >= 1 and len(to_learn["action"]) + len(to_check["action"]) == count
    assert len(to_learn["action"]) >= min(count - 1, 1)  # (and, of two steps or more, something to learn from)
    assert to_check["value"][-1] == count - 1  # the last of the round, as before
