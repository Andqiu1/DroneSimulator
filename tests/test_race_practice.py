"""Practising the race (train.py --racing): do some simulators race, does the critic learn first, is each kind logged apart?"""

import csv
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import train
from env import TELEMETRY_FIELDS, RaceEnv
from env.factory import make_env
from evaluate import NetworkPilot, PidPilot, RacerPilot, race_room
from models import DroneFeatureExtractor
from train import CriticFirst, EpisodeStats, Reminder, SpawnCurriculum, WindCurriculum, race_env_factory, racing_simulators, steady, throttles  # fmt: skip

LESSON_7 = "checkpoints/lessons/7_land.zip"
needs_lesson_7 = pytest.mark.skipif(not os.path.exists(LESSON_7), reason="no lesson networks in checkpoints/lessons")
LESSON_8 = "checkpoints/lessons/8_fast.zip"
needs_lesson_8 = pytest.mark.skipif(not (os.path.exists(LESSON_7) and os.path.exists(LESSON_8)), reason="no lesson networks in checkpoints/lessons")


# ---------------------------------------------------------------- which simulators race
@pytest.mark.parametrize(
    "share, n_envs, racing",
    [
        (0.0, 12, 0), (0.67, 12, 8), (0.5, 12, 6), (1.0, 12, 12), (0.01, 12, 1), (0.99, 12, 11),
        (0.67, 3, 2), (0.5, 2, 1), (0.9, 2, 1), (0.5, 1, 1), (1.0, 1, 1), (0.0, 1, 0),
    ],
)  # fmt: skip
def test_a_share_of_the_simulators_race_and_the_rest_do_not(share, n_envs, racing):
    assert racing_simulators(share, n_envs) == racing


def test_a_racing_simulator_is_a_race_the_network_can_fly():
    env = race_env_factory()
    assert isinstance(env.unwrapped, RaceEnv)
    plain = make_env()
    assert env.observation_space == plain.observation_space and env.action_space == plain.action_space  # one network flies both
    observation, _ = env.reset(seed=2)
    assert observation["telemetry"][TELEMETRY_FIELDS.index("pace")] > 0.0


# ---------------------------------------------------------------- the critic first
def tiny_network():
    venv = DummyVecEnv([make_env])
    venv.env_method("use_camera", False)
    return PPO(
        "MultiInputPolicy", venv, n_steps=16, batch_size=16, n_epochs=2, device="cpu", seed=3, learning_rate=1e-3,
        policy_kwargs=dict(features_extractor_class=DroneFeatureExtractor, net_arch=dict(pi=[64, 64], vf=[64, 64])),
    )  # fmt: skip


def parts(policy) -> tuple[dict, dict]:
    """The network's numbers, in two heaps: the critic's own, and everything else (what it sees with, and what it does)."""
    critic, rest = {}, {}
    for name, weights in policy.state_dict().items():
        (critic if name.startswith(("mlp_extractor.value_net", "value_net")) else rest)[name] = weights.clone()
    return critic, rest


def moved(before: dict, after: dict) -> bool:
    return any(not torch.equal(before[name], after[name]) for name in before)


def test_at_first_only_the_critic_learns():
    model = tiny_network()
    critic, rest = parts(model.policy)
    assert critic and rest and "log_std" in rest
    wait = CriticFirst(steps=1000)
    model.learn(total_timesteps=48, callback=wait)  # three rounds of flying and learning, all inside the wait
    now_critic, now_rest = parts(model.policy)
    assert moved(critic, now_critic) and not moved(rest, now_rest)  # its flying is exactly what it was
    # ...and it is left able to learn, however the run ended.
    assert not wait.waiting and all(p.requires_grad for p in model.policy.parameters())


def test_after_the_wait_the_whole_network_learns():
    model = tiny_network()
    _, rest = parts(model.policy)
    seen = []

    class Watch(CriticFirst):
        def _on_rollout_start(self):
            super()._on_rollout_start()
            seen.append((self.num_timesteps, self.waiting, moved(rest, parts(self.model.policy)[1])))

    model.learn(total_timesteps=64, callback=Watch(steps=32))
    # Rounds start at steps 0, 16, 32 and 48. The critic alone learns from the first two.
    assert [(steps, waiting) for steps, waiting, _ in seen] == [(0, True), (16, True), (32, False), (48, False)]
    assert [changed for _, _, changed in seen] == [False, False, False, True]  # (the third round's learning is the first to touch it)
    assert moved(rest, parts(model.policy)[1])


def test_with_no_wait_nothing_is_held_back():
    model = tiny_network()
    _, rest = parts(model.policy)
    wait = CriticFirst(steps=0)
    model.learn(total_timesteps=16, callback=wait)
    assert not wait.waiting and moved(rest, parts(model.policy)[1])


def test_the_wait_is_counted_from_where_this_run_started():
    """A network that has practised before carries its step count on: the wait is this run's, not all of them."""
    model = tiny_network()
    model.learn(total_timesteps=32)
    _, rest = parts(model.policy)
    model.learn(total_timesteps=32, callback=CriticFirst(steps=1000), reset_num_timesteps=False)
    assert model.num_timesteps == 64 and not moved(rest, parts(model.policy)[1])


# ---------------------------------------------------------------- what is logged
class Written:
    """A logger that keeps what it is told."""

    def __init__(self):
        self.said = {}

    def record(self, name, value, *args, **kwargs):
        self.said[name] = value


def a_callback(callback, **model):
    logger = Written()
    callback.model = SimpleNamespace(logger=logger, **model)
    return callback, logger.said


def test_races_and_earlier_lessons_are_logged_apart():
    stats, said = a_callback(EpisodeStats(), ep_info_buffer=[{"crash": None, "distance": 0.1}, {"crash": "gate", "distance": 30.0}])
    race = lambda crash, passed, steps, reward: {"crash": crash, "distance": 9.0, "race": {"passed": passed}, "episode": {"l": steps, "r": reward}}  # noqa: E731
    other = lambda crash, distance: {"crash": crash, "distance": distance, "episode": {"l": 1200, "r": 900.0}}  # noqa: E731
    flying = {"crash": None, "distance": 5.0, "race": {"passed": 3}}  # (a race still being flown: not counted yet)
    stats.locals = {"dones": [True, True, False, True], "infos": [race(None, 24, 1800, 1200.0), other(None, 0.02), flying, other("wall", 1.0)]}
    stats._on_step()
    stats.locals = {"dones": [True, False, False, False], "infos": [race("gate", 6, 600, -40.0), {}, {}, {}]}
    stats._on_step()
    stats._on_rollout_end()
    assert said["rollout/crash_rate"] == 0.5  # (both kinds together, as ever)
    assert said["race/crash_rate"] == 0.5 and said["race/reward"] == pytest.approx(580.0)
    assert said["race/gates_a_minute"] == pytest.approx(60.0 * 30 / 40.0)  # 30 gates in 40 seconds of racing
    assert said["earlier/crash_rate"] == 0.5 and said["earlier/final_distance"] == pytest.approx(0.51)


def test_with_no_race_the_log_is_what_it_always_was():
    stats, said = a_callback(EpisodeStats(), ep_info_buffer=[{"crash": None, "distance": 0.1}])
    stats.locals = {"dones": [True], "infos": [{"crash": None, "distance": 0.1, "episode": {"l": 1200, "r": 900.0}}]}
    stats._on_step()
    stats._on_rollout_end()
    assert set(said) == {"rollout/crash_rate", "rollout/final_distance"}


def test_only_the_last_hundred_races_are_averaged():
    stats, said = a_callback(EpisodeStats(), ep_info_buffer=[])
    for k in range(150):
        crash = "gate" if k < 50 else None  # (the first fifty all crashed: long ago by the end)
        stats.locals = {"dones": [True], "infos": [{"crash": crash, "distance": 1.0, "race": {"passed": 1}, "episode": {"l": 60, "r": 1.0}}]}
        stats._on_step()
    stats._on_rollout_end()
    assert said["race/crash_rate"] == 0.0 and "earlier/crash_rate" not in said


class Told:
    """Simulators that keep what they are told to do."""

    def __init__(self):
        self.calls = []

    def env_method(self, name, *args, indices=None):
        self.calls.append((name, args, indices))


@pytest.mark.parametrize("where", [None, [8, 9, 10, 11]])
def test_the_throw_and_the_wind_are_for_the_earlier_lessons_only(where):
    """A race starts from its pad, or on its line, in still air: those simulators are left alone."""
    for callback in (
        SpawnCurriculum(1.5, 2.0, 1000, 0.0, 0.25, where=where),
        WindCurriculum(4.0, 1000, 0.0, 0.5, where=where),
    ):
        told = Told()
        callback, said = a_callback(callback, get_env=lambda: told)
        callback.num_timesteps = 0
        callback._on_rollout_start()
        callback.num_timesteps = 1000
        callback._on_rollout_start()
        calls = told.calls
        assert len(calls) == 2 and all(indices == where for _, _, indices in calls)
        assert calls[-1][1] in ((1.5, 2.0), (4.0,))  # by the end: all the way out, and the full wind


# ---------------------------------------------------------------- reminded of the earlier lessons
def two_simulators():
    venv = DummyVecEnv([make_env, make_env])
    venv.env_method("use_camera", False)
    return PPO(
        "MultiInputPolicy", venv, n_steps=16, batch_size=16, n_epochs=2, device="cpu", seed=3, learning_rate=1e-3,
        policy_kwargs=dict(features_extractor_class=DroneFeatureExtractor, net_arch=dict(pi=[64, 64], vf=[64, 64])),
    )  # fmt: skip


class Watched(Reminder):
    """A reminder that writes down what it was given and what it did. ``hold=False``: it is not shown the racing."""

    def __init__(self, *args, hold: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.hold = hold
        self.rounds = []  # one dict for every time it had something to go over
        self.flown = []  # the telemetry every simulator saw, round by round

    def _on_rollout_end(self):
        self.flown.append(self.model.rollout_buffer.observations["telemetry"].copy())
        super()._on_rollout_end()

    def _on_rollout_start(self):
        if self.seen is None:
            return super()._on_rollout_start()
        seen, raced = self.seen["telemetry"].copy(), self.raced
        was = None if raced is None else steady(self.model.policy, raced)
        if not self.hold:
            self.raced = None
        critic, rest = parts(self.model.policy)
        super()._on_rollout_start()
        now_critic, now_rest = parts(self.model.policy)
        values = self.logger.name_to_value
        self.rounds.append(
            dict(
                rows=len(seen), seen=seen, raced=None if raced is None else raced["telemetry"],
                before=values["remind/away_before"], after=values["remind/away_after"],
                critic_moved=moved(critic, now_critic),
                changed=sorted(name for name in rest if not torch.equal(rest[name], now_rest[name])),
                race_moved=None if raced is None else self.apart(steady(self.model.policy, raced), was),
                logged=dict(values),
            )
        )


def test_throttles_are_what_the_network_would_do_with_a_steady_hand():
    model = two_simulators()
    observation = model.env.reset()
    said = throttles(model.policy, observation).detach().numpy()
    flown, _ = model.predict(observation, deterministic=True)
    assert said.shape == (2, 4) and np.allclose(np.clip(said, -1.0, 1.0), flown, atol=1e-6)
    # ...and the same a few at a time, for reading only.
    many = {key: np.concatenate([values] * 5) for key, values in observation.items()}
    read = steady(model.policy, many, batch=3)
    assert read.shape == (10, 4) and not read.requires_grad and np.allclose(read.numpy(), np.concatenate([said] * 5), atol=1e-6)


def test_after_each_round_of_learning_it_is_put_back_towards_what_it_did():
    model = two_simulators()
    watch = Watched(passes=3, where=[1], tolerance=0.0)
    model.learn(total_timesteps=160, callback=watch)  # five rounds: it is reminded after the first four
    assert len(watch.rounds) == 4
    for round_, flown in zip(watch.rounds, watch.flown):
        # It is reminded on what the second simulator saw, sixteen steps of it; the first one's round is the racing.
        assert round_["rows"] == 16 and np.array_equal(round_["seen"], flown[:, 1])
        assert np.array_equal(round_["raced"], flown[:, 0])
        # Learning took it away from what it did, and the reminder brought it back some of the way.
        assert 0.0 < round_["after"] < round_["before"]
        # Being reminded changes what it does, not what it thinks its flying is worth, nor how much it experiments.
        assert not round_["critic_moved"] and round_["changed"] and "log_std" not in round_["changed"]
        assert round_["logged"]["remind/race_moved"] == pytest.approx(round_["race_moved"])  # (how far the racing was carried along)


def test_what_it_has_just_learned_in_the_race_is_held_while_the_rest_is_put_back():
    """The same round, gone over with and without the racing shown: shown, the racing stays where practice left it.

    (Not shown, it is carried along. Reminded like that, a network that had practised the race lost what
    practice had gained it and more, inside half a million steps.)
    """

    def reminded(hold: bool) -> dict:
        model = two_simulators()
        watch = Watched(passes=8, where=[1], tolerance=0.0, hold=hold)
        model.learn(total_timesteps=64, callback=watch)  # two rounds: it is reminded once, between them
        assert len(watch.rounds) == 1
        return watch.rounds[0]

    held, carried = reminded(True), reminded(False)
    assert held["before"] == pytest.approx(carried["before"])  # (the same network, the same round)
    assert held["after"] < held["before"] and carried["after"] < carried["before"]  # both are put back...
    assert held["race_moved"] < 0.5 * carried["race_moved"]  # ...and only one keeps the race


def test_within_the_tolerance_it_is_left_alone():
    plain = two_simulators()
    plain.learn(total_timesteps=128)
    reminded = two_simulators()  # (made after the first has learned: making a network seeds the dice both of them throw)
    watch = Watched(passes=4, where=[1], tolerance=1000.0)
    reminded.learn(total_timesteps=128, callback=watch)  # four rounds
    assert len(watch.rounds) == 3 and all(r["before"] > 0.0 and r["after"] == r["before"] and not r["changed"] for r in watch.rounds)
    assert not moved(plain.policy.state_dict(), reminded.policy.state_dict())


def test_it_is_reminded_of_the_network_it_was_when_the_run_began():
    model = two_simulators()
    began = {name: weights.clone() for name, weights in model.policy.state_dict().items()}
    watch = Watched(passes=2, tolerance=0.0)
    model.learn(total_timesteps=64, callback=watch)
    kept = watch.before.state_dict()
    assert all(torch.equal(began[name], kept[name]) for name in began)  # the copy never learns...
    assert not any(p.requires_grad for p in watch.before.parameters())
    assert moved(began, model.policy.state_dict())  # ...and the network itself has
    # With nobody racing, every simulator's round is gone over, and there is no racing to hold.
    assert all(r["rows"] == 32 and r["raced"] is None for r in watch.rounds)


def test_without_being_reminded_it_drifts_further():
    """The same practice, with and without: reminded, it ends nearer to what it did at the start."""

    def away_at_the_end(passes):
        model = two_simulators()
        began = {name: weights.clone() for name, weights in model.policy.state_dict().items()}
        observation = model.env.reset()
        first = throttles(model.policy, observation).detach().clone()
        model.learn(total_timesteps=320, callback=Reminder(passes=passes, tolerance=0.0))
        assert moved(began, model.policy.state_dict())
        return float(((throttles(model.policy, observation).detach() - first) ** 2).mean()) ** 0.5

    assert away_at_the_end(4) < 0.5 * away_at_the_end(0)


def test_it_can_be_reminded_of_another_network():
    model, other = two_simulators(), two_simulators()
    with torch.no_grad():
        for parameter in other.policy.action_net.parameters():
            parameter.add_(0.05)
    watch = Watched(passes=8, before=other.policy, tolerance=0.0)
    model.learn(total_timesteps=160, callback=watch)
    assert watch.before is other.policy
    assert watch.rounds[-1]["after"] < 0.5 * watch.rounds[0]["before"]  # round by round it comes to fly as the other one does


def test_a_reminder_of_no_passes_does_nothing_at_all():
    plain = two_simulators()
    plain.learn(total_timesteps=64)
    reminded = two_simulators()  # (made after the first has learned: making a network seeds the dice both of them throw)
    watch = Watched(passes=0)
    reminded.learn(total_timesteps=64, callback=watch)
    assert watch.before is None and watch.seen is None and not watch.rounds
    assert not moved(plain.policy.state_dict(), reminded.policy.state_dict())


def test_while_only_the_critic_learns_there_is_nothing_to_put_back():
    from stable_baselines3.common.callbacks import CallbackList

    model = two_simulators()
    _, rest = parts(model.policy)
    watch = Watched(passes=2, where=[1], tolerance=0.0)
    model.learn(total_timesteps=96, callback=CallbackList([CriticFirst(steps=1000), watch]))
    assert len(watch.rounds) == 2 and not moved(rest, parts(model.policy)[1])
    assert all(r["before"] == 0.0 and r["after"] == 0.0 and not r["changed"] for r in watch.rounds)


# ---------------------------------------------------------------- from the command line
def test_racing_practice_is_for_a_network_that_was_taught_to_race(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs")
    monkeypatch.setattr("sys.argv", ["train.py", "--timesteps", "1", "--n-envs", "1", "--racing", "0.5"])
    with pytest.raises(SystemExit) as stopped:
        train.main()
    assert stopped.value.code == 2 and "--resume one" in capsys.readouterr().err
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize(
    "arguments, says",
    [
        (["--racing", "1.5"], "1 or less"), (["--racing", "-1"], "0 or more"), (["--critic-first", "-5"], "0 or more"),
        (["--clip", "0"], "more than 0"), (["--remind", "-1"], "0 or more"), (["--remind", "2"], "goes with --racing"),
    ],
)  # fmt: skip
def test_racing_practice_turns_down_options_that_make_no_sense(arguments, says, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs")
    monkeypatch.setattr("sys.argv", ["train.py", "--timesteps", "1", "--n-envs", "1", *arguments])
    with pytest.raises(SystemExit) as stopped:
        train.main()
    assert stopped.value.code == 2 and says in capsys.readouterr().err


@needs_lesson_7
def test_a_run_of_racing_practice_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs")
    arguments = [
        "train.py", "--run-name", "lap", "--resume", LESSON_7, "--racing", "0.5", "--critic-first", "100000", "--clip", "0.1",
        "--timesteps", "1", "--n-envs", "2", "--landing", "0.5", "--low-battery", "0.3", "--battery-ramp", "0", "--seed", "3",
    ]  # fmt: skip
    monkeypatch.setattr("sys.argv", arguments)
    before = PPO.load(LESSON_7, device="cpu")
    train.main()
    out = capsys.readouterr().out
    assert "1 of the 2 simulators race; the rest (1) go on with the earlier lessons." in out
    saved = tmp_path / "checkpoints" / "lap_latest.zip"
    after = PPO.load(str(saved), device="cpu")
    assert after.observation_space["telemetry"].shape == (len(TELEMETRY_FIELDS),)  # (it was given the racing lesson's inputs)
    assert after.num_timesteps == before.num_timesteps + 2 * before.n_steps  # one round of flying, in two simulators
    assert after.clip_range(1.0) == pytest.approx(0.1)
    # Inside the wait: what it does is what it did (the first layer, widened, apart). Its critic has moved.
    old, new = before.policy.state_dict(), after.policy.state_dict()
    for name in old:
        if old[name].shape != new[name].shape:
            continue
        same = torch.equal(old[name], new[name])
        assert same is not name.startswith(("mlp_extractor.value_net", "value_net")), name
    with open(tmp_path / "logs" / "lap" / "progress.csv", newline="") as written:
        rows = list(csv.DictReader(written))
    assert rows and float(rows[0]["curriculum/only_the_critic_learns"]) == 1.0


@needs_lesson_7
def test_what_to_be_reminded_of_goes_with_being_reminded(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs")
    monkeypatch.setattr("sys.argv", ["train.py", "--timesteps", "1", "--n-envs", "2", "--resume", LESSON_7, "--racing", "0.5", "--remind-of", LESSON_7])
    with pytest.raises(SystemExit) as stopped:
        train.main()
    assert stopped.value.code == 2 and "goes with --remind" in capsys.readouterr().err


@needs_lesson_8
def test_a_run_of_racing_practice_that_is_reminded_of_the_earlier_lessons(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs")
    arguments = [
        "train.py", "--run-name", "lap", "--resume", LESSON_8, "--racing", "0.5", "--remind", "2", "--remind-of", LESSON_8,
        "--timesteps", "2049", "--n-envs", "2", "--landing", "0.5", "--low-battery", "0.3", "--battery-ramp", "0", "--seed", "3",
    ]  # fmt: skip
    monkeypatch.setattr("sys.argv", arguments)
    train.main()  # two rounds of flying: it is reminded once, between them
    with open(tmp_path / "logs" / "lap" / "progress.csv", newline="") as written:
        rows = list(csv.DictReader(written))
    assert len(rows) == 2 and "remind/away_before" in rows[1]
    before, after = float(rows[1]["remind/away_before"]), float(rows[1]["remind/away_after"])
    # One round of practice moved what it does in the earlier lessons by a fraction of a percent of full throttle.
    # Further than a quarter of a percent, and it was reminded of lesson 8: it is nearer to it again, and what it
    # does in the race was held where that round of practice left it.
    assert 0.0 < before < 2.0
    if before > 0.25:
        assert after < before and 0.0 <= float(rows[1]["remind/race_moved"]) < before
    else:
        assert after == before and not rows[1].get("remind/race_moved")


@needs_lesson_8
def test_it_cannot_be_reminded_of_a_network_that_sees_something_else(tmp_path, monkeypatch, capsys):
    """Lesson 7's network was made before the racing lesson's four inputs: it cannot say what to do with them."""
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs")
    arguments = ["train.py", "--timesteps", "1", "--n-envs", "2", "--resume", LESSON_8, "--racing", "0.5", "--remind", "1", "--remind-of", LESSON_7]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit) as stopped:
        train.main()
    assert stopped.value.code == 2 and "does not see what the network being practised sees" in capsys.readouterr().err


# ---------------------------------------------------------------- who can race
def test_a_pilot_says_whether_it_was_taught_to_race():
    env = race_room()
    assert RacerPilot(env).can_race and not PidPilot(env).can_race
    if os.path.exists(LESSON_7):
        old = NetworkPilot(LESSON_7, env)
        assert old.inputs == 27 and old.can_land and not old.can_race
    env.close()
