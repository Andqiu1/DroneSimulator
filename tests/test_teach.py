"""Does the teacher fly on any battery, and does a student learn to give its answers?"""

import os

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import teach
from env import DroneEnv
from env.dynamics import GRAVITY, DroneDynamics
from env.factory import battery_boost, hover_throttle, make_env, to_action, to_throttle
from evaluate import NetworkPilot, fly_episode
from teach import BATTERY, MOTORS, Teacher, TeacherPilot, collect, hold_back, how_far, learn, outputs
from train import load_to_resume, reward_stats_file

LESSON_5 = "checkpoints/lessons/5_steady.zip"  # a network that has only ever flown on a full battery
needs_lesson_5 = pytest.mark.skipif(not os.path.exists(LESSON_5), reason="no lesson networks in checkpoints/lessons")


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
    said, guessed = outputs(lesson_5.policy, look)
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
    as_if_full = {"camera": look["camera"], "telemetry": look["telemetry"].copy()}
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
    assert lessons["camera"].shape == (1200, 32, 32, 3) and lessons["telemetry"].shape == (1200, 25)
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
    student = PPO.load(LESSON_5, device="cpu").policy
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
    teacher = Teacher(lesson_5.policy, venv.get_attr("hover")[0])
    lessons = collect(venv, teacher, student=lesson_5.policy, steps=200, noise=0.05, rng=np.random.default_rng(3))
    low = lessons["telemetry"][:, BATTERY] < 0.7
    assert low.any()
    said = outputs(lesson_5.policy, {"camera": lessons["camera"], "telemetry": lessons["telemetry"]})[0].detach().numpy()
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
    assert "round 1: the student flew 160 steps" in capsys.readouterr().out and (tmp_path / "more_latest.zip").exists()
    assert reward_stats_file(str(tmp_path / "more_latest.zip")).exists()


def test_the_hover_throttle_the_teacher_works_from_is_the_networks_own():
    venv = DummyVecEnv([make_env])
    assert venv.get_attr("hover")[0] == pytest.approx(hover_throttle(DroneDynamics()))
