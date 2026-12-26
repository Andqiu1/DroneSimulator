"""Does a lesson carry on properly from the lesson before it?"""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import TELEMETRY_FIELDS
from env.factory import make_env
from models import DroneFeatureExtractor
import plot_training
import train
from train import env_factory, landing_env_factory, load_reward_stats, load_to_resume, lowest_charge, reward_stats_file, sliding_rate  # fmt: skip

OLD = 23  # telemetry numbers before "which way to face" was added


class WithoutTheNewInputs(gym.ObservationWrapper):
    """The simulator as an older network knew it: only the first 23 telemetry numbers."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Dict(
            {"camera": env.observation_space["camera"], "telemetry": spaces.Box(-1.0, 1.0, shape=(OLD,), dtype=np.float32)}
        )

    def observation(self, observation):
        return {"camera": observation["camera"], "telemetry": observation["telemetry"][:OLD]}


def tiny_network(venv):
    return PPO(
        "MultiInputPolicy", venv, n_steps=16, batch_size=16, n_epochs=1, device="cpu", seed=3,
        policy_kwargs=dict(features_extractor_class=DroneFeatureExtractor, net_arch=dict(pi=[64, 64], vf=[64, 64])),
    )  # fmt: skip


@pytest.fixture(scope="module")
def old_network(tmp_path_factory):
    """A (hardly trained) network saved when the telemetry had 23 numbers."""
    path = tmp_path_factory.mktemp("lesson") / "old_latest.zip"
    model = tiny_network(DummyVecEnv([lambda: WithoutTheNewInputs(make_env())]))
    model.learn(total_timesteps=32)
    model.save(str(path))
    return str(path), model


def test_an_older_network_is_widened_and_flies_exactly_as_it_did(old_network):
    path, old = old_network
    venv = DummyVecEnv([make_env])
    assert venv.observation_space["telemetry"].shape == (len(TELEMETRY_FIELDS),) and len(TELEMETRY_FIELDS) > OLD
    new = load_to_resume(path, venv, lambda remaining: 3e-4)
    assert new.observation_space["telemetry"].shape == (len(TELEMETRY_FIELDS),)
    assert new.num_timesteps == old.num_timesteps  # the step count carries on from where it was
    observation = venv.reset()
    venv.env_method("set_heading", 2.0)  # so that the new inputs are not just zeros
    faces = []
    for _ in range(40):
        before, _ = old.predict({"camera": observation["camera"], "telemetry": observation["telemetry"][:, :OLD]}, deterministic=True)
        after, _ = new.predict(observation, deterministic=True)
        assert np.allclose(before, after, atol=1e-5)  # whatever the new inputs say: their weights start at zero
        faces.append(observation["telemetry"][0, OLD:].copy())
        observation, *_ = venv.step(after)
    assert np.abs(faces).max() > 0.5
    new.learn(total_timesteps=32)  # and it can be trained on from there
    first_layer = new.policy.features_extractor.mlp[0].weight
    assert first_layer.shape[1] == len(TELEMETRY_FIELDS)


def test_a_network_that_already_fits_is_loaded_as_it_is(tmp_path):
    venv = DummyVecEnv([make_env])
    model = tiny_network(venv)
    model.learn(total_timesteps=32)
    model.save(str(tmp_path / "now_latest.zip"))
    again = load_to_resume(str(tmp_path / "now_latest.zip"), venv, lambda remaining: 3e-4)
    observation = venv.reset()
    assert np.allclose(model.predict(observation, deterministic=True)[0], again.predict(observation, deterministic=True)[0])
    assert again.num_timesteps == model.num_timesteps


def test_reward_statistics_carry_over_even_when_the_telemetry_has_grown(tmp_path):
    old = VecNormalize(DummyVecEnv([lambda: WithoutTheNewInputs(make_env())]), norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
    old.reset()
    for _ in range(50):
        old.step(np.array([old.action_space.sample()]))
    old.save(str(tmp_path / "old_vecnormalize.pkl"))
    venv = DummyVecEnv([make_env])
    with pytest.raises(AssertionError):  # what Stable-Baselines3 itself makes of it
        VecNormalize.load(str(tmp_path / "old_vecnormalize.pkl"), DummyVecEnv([make_env]))
    new = load_reward_stats(tmp_path / "old_vecnormalize.pkl", venv)
    assert new.norm_reward and not new.norm_obs and new.clip_reward == 10.0 and new.gamma == 0.99
    assert new.ret_rms.var == pytest.approx(old.ret_rms.var) and new.ret_rms.count == pytest.approx(old.ret_rms.count)
    assert new.reset()["telemetry"].shape == (1, len(TELEMETRY_FIELDS))
    new.step(np.array([new.action_space.sample()]))  # and it runs


def test_the_learning_rate_slides_over_each_run_not_over_all_of_them():
    # A first run: Stable-Baselines3's "remaining" goes from 1 to 0.
    first = sliding_rate(3e-4, 3e-5, [0], 3_000_000)
    assert first(1.0) == pytest.approx(3e-4) and first(0.5) == pytest.approx(1.65e-4) and first(0.0) == pytest.approx(3e-5)
    # A run of 4 million steps that carries on after 6 million: "remaining" goes from 0.4 to 0.
    later = sliding_rate(2e-4, 3e-5, [6_000_000], 4_000_000)
    assert later(0.4) == pytest.approx(2e-4)  # this run's own start
    assert later(0.2) == pytest.approx((2e-4 + 3e-5) / 2)  # half way through it
    assert later(0.0) == pytest.approx(3e-5)
    assert later(0.9) == pytest.approx(2e-4)  # (before its start cannot happen; it would not go above the start)


def test_the_documented_lesson_commands_give_the_rates_the_lessons_were_run_with():
    """Lessons 2 and 3 were run when a resumed run's rate was the tail of one long slide from 3e-4."""

    def as_run(remaining):
        return 3e-4 * (0.1 + 0.9 * remaining)

    for already, timesteps, lr in [(3_000_000, 3_000_000, 0.000165), (6_000_000, 4_000_000, 0.000138)]:
        documented = sliding_rate(lr, 3e-5, [already], timesteps)
        for steps in np.linspace(already, already + timesteps, 9):
            remaining = 1.0 - steps / (already + timesteps)
            assert documented(remaining) == pytest.approx(as_run(remaining), rel=1e-3)


def test_reward_statistics_are_looked_for_next_to_the_network():
    assert reward_stats_file("checkpoints/brake_latest.zip").name == "brake_latest_vecnormalize.pkl"
    assert reward_stats_file("checkpoints/brake_250000_steps.zip").name == "brake_vecnormalize_250000_steps.pkl"


def test_the_battery_curriculum_starts_full_and_reaches_the_lowest_charge_halfway():
    assert lowest_charge(0.05, 0.0) == 1.0  # the lesson starts with what the network knows: a full battery
    assert lowest_charge(0.05, 0.25) == pytest.approx(0.525)  # sliding steadily
    assert lowest_charge(0.05, 0.5) == pytest.approx(0.05)
    assert lowest_charge(0.05, 0.9) == pytest.approx(0.05)  # and the second half practises every level
    assert all(lowest_charge(1.0, p) == 1.0 for p in (0.0, 0.3, 1.0))  # unless told, the battery is always full
    steps = [lowest_charge(0.05, p / 20) for p in range(21)]
    assert steps == sorted(steps, reverse=True)  # it never gets easier again
    # A network that has been taught to fly on any battery (teach.py) skips the slide: --battery-ramp 0.
    assert all(lowest_charge(0.05, p, end=0.0) == 0.05 for p in (0.0, 0.01, 0.5, 1.0))
    assert lowest_charge(1.0, 0.0, end=0.0) == 1.0


def test_landing_practice_gets_a_room_with_a_floor_to_stand_on():
    flying, landing = env_factory(), landing_env_factory()
    assert not flying.unwrapped.config.landing and landing.unwrapped.config.landing
    assert flying.observation_space == landing.observation_space and flying.action_space == landing.action_space
    landing.unwrapped.set_landing_practice(1.0)
    landing.reset(seed=0)
    assert landing.unwrapped._landing_now  # and there the practice happens
    flying.unwrapped.set_landing_practice(1.0)
    flying.reset(seed=0)
    assert not flying.unwrapped._landing_now  # where the floor is a crash, it does not


def test_the_seed_of_this_run_is_used_and_not_the_one_the_network_was_saved_with(tmp_path, old_network):
    """Loading a saved network seeds everything with the seed it was made with: --seed then did nothing."""
    venv = DummyVecEnv([make_env])
    model = tiny_network(venv)  # (made with seed 3)
    model.save(str(tmp_path / "now_latest.zip"))
    for path in (str(tmp_path / "now_latest.zip"), old_network[0]):  # one that fits, and one that has to be widened
        starts = {}
        for seed in (11, 11, 12, None):
            venv = DummyVecEnv([make_env])
            venv.seed(99)
            again = load_to_resume(path, venv, lambda remaining: 3e-4, seed)
            assert again.seed == (3 if seed is None else seed)
            starts.setdefault(seed, []).append(venv.reset()["telemetry"].copy())
        assert np.array_equal(*starts[11])  # the same seed: the same first episode
        assert not np.array_equal(starts[11][0], starts[12][0])  # another seed: another
        assert not np.array_equal(starts[11][0], starts[None][0])


@pytest.mark.parametrize(
    "arguments, says",
    [
        (["--timesteps", "0"], "1 or more"), (["--timesteps", "-100", "--run-name", "neg"], "1 or more"),
        (["--n-envs", "0"], "1 or more"), (["--checkpoint-every", "0"], "1 or more"),
        (["--lr", "-1"], "more than 0"), (["--final-lr", "0"], "more than 0"), (["--seed", "-1"], "0 or more"),
        (["--turning", "7"], "1 or less"), (["--landing", "-0.5"], "0 or more"), (["--battery-ramp", "2"], "1 or less"),
        (["--low-battery", "0"], "more than 0"), (["--max-wind", "nan"], "not a number"), (["--max-wind", "1e9"], "30 or less"), (["--spawn-speed", "-1"], "0 or more"),
        (["--resume", "checkpoints/no_such_network.zip"], "no file called"),
        (["--run-name", "../elsewhere"], "will not do as a name"), (["--run-name", "v1.5"], "will not do as a name"),
        (["--resume", "README.md"], "is not a network saved by"),
    ],
)  # fmt: skip
def test_training_turns_down_options_that_make_no_sense(arguments, says, tmp_path, monkeypatch, capsys):
    """--timesteps 0 used to save a network that had learned nothing over the one called hover, and say "Saved".
    The others ended in errors from deep inside."""
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs", raising=False)
    # (The shortest run there is, in case an option is let through one day: the check then fails in
    # seconds. It used to start a whole training run, and "fail" by never ending.)
    monkeypatch.setattr("sys.argv", ["train.py", "--timesteps", "1", "--n-envs", "1", *arguments])
    with pytest.raises(SystemExit) as stopped:
        train.main()
    assert stopped.value.code == 2 and says in capsys.readouterr().err
    assert not (tmp_path / "checkpoints").exists()  # nothing was made, let alone saved over


def test_a_run_saves_its_network_and_says_so_before_it_replaces_one(tmp_path, monkeypatch, capsys):
    """The shortest run there is, from the command line, and then the same name again, carrying on from the first."""
    monkeypatch.setattr(train, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "LOGS", tmp_path / "logs")
    saved = tmp_path / "checkpoints" / "tiny_latest.zip"
    monkeypatch.setattr("sys.argv", ["train.py", "--run-name", "tiny", "--timesteps", "1", "--n-envs", "1", "--seed", "3"])
    train.main()
    out = capsys.readouterr().out
    assert saved.exists() and reward_stats_file(str(saved)).exists()
    assert f"Saved {saved}" in out and "already there" not in out
    first = PPO.load(str(saved), device="cpu").num_timesteps
    assert first == 1024  # (one round of flying: PPO never stops half way through one)

    monkeypatch.setattr("sys.argv", ["train.py", "--run-name", "tiny", "--timesteps", "1", "--n-envs", "1", "--resume", str(saved)])
    train.main()
    out = capsys.readouterr().out
    assert "tiny_latest.zip is already there. This run will replace it" in out and f"Saved {saved}" in out
    assert PPO.load(str(saved), device="cpu").num_timesteps == 2 * first  # it carried on, and was not started again
    assert (tmp_path / "logs" / "tiny" / "progress.csv").exists()

    # ...and the graphs of it can be drawn (two rounds: two points on each).
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["plot_training.py", "--run-name", "tiny"])
    plot_training.main()
    assert (tmp_path / "logs" / "tiny" / "training.png").stat().st_size > 5000


def test_plotting_says_what_is_missing_when_there_is_nothing_to_plot(tmp_path, monkeypatch, capsys):
    """A run that does not exist, or one that has only just started, used to end in an error from deep inside."""
    monkeypatch.chdir(tmp_path)
    for name, text in (("started", ""), ("headed", "time/total_timesteps,rollout/ep_rew_mean\n")):
        (tmp_path / "logs" / name).mkdir(parents=True)
        (tmp_path / "logs" / name / "progress.csv").write_text(text)
    for name, says in (("nosuch", "there is no run called nosuch"), ("started", "nothing in it yet"), ("headed", "nothing in it yet")):
        monkeypatch.setattr("sys.argv", ["plot_training.py", "--run-name", name])
        with pytest.raises(SystemExit) as stopped:
            plot_training.main()
        assert stopped.value.code == 2 and says in capsys.readouterr().err
