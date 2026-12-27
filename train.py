"""Train the drone's neural network with PPO (reinforcement learning).

    python train.py --run-name mine          # 2 million steps of hover practice
    python train.py --run-name mine --timesteps 500000       # a shorter run
    python train.py --run-name more --resume checkpoints/mine_latest.zip --timesteps 1000000

    # The practice lessons, each carrying on from the one before (lessons 6 and 7 are taught, not practised: teach.py):
    python train.py --run-name exact --timesteps 3000000
    python train.py --run-name brake --resume checkpoints/exact_latest.zip --start-noise 0.08 --lr 0.000165 \
                    --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --timesteps 3000000
    python train.py --run-name windy --resume checkpoints/brake_latest.zip --start-noise 0.08 --lr 0.000138 \
                    --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --timesteps 4000000
    python train.py --run-name look --resume checkpoints/windy_latest.zip --start-noise 0.08 --lr 0.0002 --turning \
                    --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --timesteps 4000000
    python train.py --run-name steady --resume checkpoints/look_latest.zip --start-noise 0.05 --lr 0.0001 --turning 0.5 \
                    --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --timesteps 2500000
    python teach.py --student checkpoints/steady_latest.zip --run-name taught
    python teach.py --lesson landing --student checkpoints/taught2_latest.zip --run-name land --rounds 6
    (each of those two was followed by more runs of teach.py: the README's section "Training the neural
     network" has every command)

    # Racing is taught as well (teach.py --lesson fast), and can then be practised: two simulators in three race,
    # the rest go on with the earlier lessons, and for the first half million steps only the critic learns
    # (the racing pilot that taught it has no critic, so the network's own has never seen a race). --remind 2
    # holds the earlier lessons where they are meanwhile: without it, practising the race wears them away.
    python train.py --run-name race --resume checkpoints/fast_latest.zip --racing 0.67 --critic-first 500000 \
                    --remind 2 --landing 0.5 --turning 0.5 --spawn-radius 1.5 --spawn-speed 2.0 --terrain any \
                    --max-wind 4 --low-battery 0.3 --battery-ramp 0 --lr 0.00003 --final-lr 0.00001 --clip 0.1 \
                    --timesteps 8000000

Without --run-name the run is called "hover", and overwrites checkpoints/hover_latest.zip, the supplied network
(a copy of that one is kept as checkpoints/lessons/7_land.zip). A run always replaces an earlier run of the
same name: it says so before it starts.

The network starts out knowing nothing: it sends random throttles and crashes
within a second. Every crash and every good moment nudges it, and over a few
million tries it works out how to stay level, then how to stay put.

While it runs:
    * progress is printed, and written to logs/<run-name>/progress.csv
    * checkpoints are saved to checkpoints/ every so often
    * `tensorboard --logdir logs` shows live graphs

What to watch: `ep_len_mean` climbing to 1200 means it survives the whole
20-second episode; `ep_rew_mean` climbing means it is holding closer and
steadier; `crash_rate` should fall to zero.
"""

from __future__ import annotations

import argparse
import copy
import pickle
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from env import EnvConfig
from env.factory import make_env, make_race_env
from models import DroneFeatureExtractor
from options import SEED, number, run_name, saved_network, whole

TERRAINS = ("scatter", "pillars", "walls", "hills", "mixed", "any")
CHECKPOINTS = Path("checkpoints")
LOGS = Path("logs")


def env_factory():
    """Each worker process calls this to build its own copy of the simulator."""
    return make_env()


def landing_env_factory():
    """The same, with the landing legs switched on: the drone can stand on the floor (the landing lesson)."""
    return make_env(EnvConfig(landing=True))


def race_env_factory():
    """A race (env/race_env.py): gates to fly through, a line to follow, and a pace to keep."""
    return make_race_env()


def racing_simulators(share: float, n_envs: int) -> int:
    """How many of ``n_envs`` simulators race, for ``--racing share``.

    The nearest whole number. But with any racing asked for at all, at least
    one races; and short of all of them racing, at least one does not (when
    there is more than one), so that the earlier lessons are still practised.
    """
    if share <= 0.0:
        return 0
    count = min(n_envs, max(1, round(share * n_envs)))
    if share < 1.0 and n_envs > 1:
        count = min(count, n_envs - 1)
    return count


class EpisodeStats(BaseCallback):
    """Adds crash rate and final distance-from-target to the training log.

    When some of the simulators race, the races and the earlier lessons are
    logged apart as well (``race/...``, ``earlier/...``): a crash rate that
    mixes the two says little about either.
    """

    KEPT = 100  # episodes of each kind that the averages are taken over

    def __init__(self):
        super().__init__()
        self.races: deque = deque(maxlen=self.KEPT)  # (crashed, gates flown through, seconds flown, reward)
        self.earlier: deque = deque(maxlen=self.KEPT)  # (crashed, how far from the target at the end)

    def _on_step(self) -> bool:
        for done, info in zip(self.locals.get("dones", ()), self.locals.get("infos", ())):
            if not done:
                continue
            episode = info.get("episode", {})
            if "race" in info:
                seconds = float(episode.get("l", 0)) / 60.0
                self.races.append((info["crash"] is not None, info["race"]["passed"], seconds, float(episode.get("r", 0.0))))
            else:
                self.earlier.append((info["crash"] is not None, info["distance"]))
        return True

    def _on_rollout_end(self) -> None:
        episodes = list(self.model.ep_info_buffer)
        if episodes:
            self.logger.record("rollout/crash_rate", float(np.mean([ep["crash"] is not None for ep in episodes])))
            self.logger.record("rollout/final_distance", float(np.mean([ep["distance"] for ep in episodes])))
        if self.races:
            crashed, gates, seconds, reward = (np.array(column, dtype=float) for column in zip(*self.races))
            self.logger.record("race/crash_rate", float(crashed.mean()))
            self.logger.record("race/gates_a_minute", float(60.0 * gates.sum() / max(1e-9, seconds.sum())))
            self.logger.record("race/reward", float(reward.mean()))
            if self.earlier:
                crashed, distance = (np.array(column, dtype=float) for column in zip(*self.earlier))
                self.logger.record("earlier/crash_rate", float(crashed.mean()))
                self.logger.record("earlier/final_distance", float(distance.mean()))


class CriticFirst(BaseCallback):
    """For the first ``steps`` steps only the critic learns: the rest of the network is left exactly as it is.

    A network that was shown how to do something (teach.py) can do it, and
    has no idea how well it is doing: its critic was taught nothing about it
    (the racing pilot that showed it how to race has no critic to copy). PPO
    changes the actor by what the critic says, so with a critic that is
    guessing, the first thing practice does is spoil what was taught. So the
    critic is given a while to watch the network fly, and learn what its
    flying is worth, before anything else is allowed to change.
    """

    def __init__(self, steps: int):
        super().__init__()
        self.steps = steps
        self.waiting = False
        self._first = None

    def _only_the_critic(self, on: bool) -> None:
        policy = self.model.policy
        critic = {id(p) for part in (policy.mlp_extractor.value_net, policy.value_net) for p in part.parameters()}
        for parameter in policy.parameters():
            parameter.requires_grad_(not on or id(parameter) in critic)
        self.waiting = on

    def _on_training_start(self) -> None:
        self._first = self.num_timesteps
        if self.steps > 0:
            self._only_the_critic(True)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.waiting and self.num_timesteps - self._first >= self.steps:
            self._only_the_critic(False)
        self.logger.record("curriculum/only_the_critic_learns", float(self.waiting))

    def _on_training_end(self) -> None:
        if self.waiting:  # (a run shorter than the wait: the network is saved able to learn, as ever)
            self._only_the_critic(False)


def throttles(policy, observation: dict) -> torch.Tensor:
    """The four throttle corrections a network gives for a batch of observations, before any exploration noise."""
    tensors, _ = policy.obs_to_tensor(observation)
    for_actor, _ = policy.mlp_extractor(policy.extract_features(tensors))
    return policy.action_net(for_actor)


def steady(policy, observation: dict, batch: int = 2048) -> torch.Tensor:
    """The same for any number of observations, a batch at a time, and only to be read (nothing learns from it)."""
    count = len(next(iter(observation.values())))
    with torch.no_grad():
        parts = [throttles(policy, {key: values[at : at + batch] for key, values in observation.items()}) for at in range(0, count, batch)]
    return torch.cat(parts)


class Reminder(BaseCallback):
    """After a round of practice, the network is reminded how it flew the earlier lessons before.

    Practising a race changes the whole network, and with it what the network
    does when it is not racing. Three million steps of it took 1.7 seconds off
    the race and left the drone hovering 4 cm from its target instead of 1
    (the README has the numbers): nothing in the practice held the old flying
    where it was. This does. A copy of the network is kept as it was when the
    run began. After a round of learning, the network is shown what the
    earlier lessons' simulators saw in that round, and nudged back towards
    what the copy does there, ``passes`` times through all of it.

    That nudge moves the whole network too, the racing with it, and it is a
    much steadier push than practice is: left at that, the racing was worn
    away instead (down from 34 gates a minute to under 32 in half a million
    steps). So in the same passes the network is shown what the racing
    simulators saw, and held to what it has itself just learned to do there.
    What practice made of the race stays; what it did to the rest is undone.

    ``where``: the simulators that go on with the earlier lessons (None: all
    of them, and then there is no racing to hold). ``before``: a network to
    be reminded of instead of the one the run began with. ``tolerance``: as
    long as the network is no further than this from the copy (the typical
    difference in throttle, as a percentage of full throttle), it is left
    alone. ``wobble``: a throttle that is off by this much counts as 1
    (teach.py's NOISE; it only sets how big a nudge is).
    """

    BATCH = 512

    def __init__(self, passes: int, where=None, before=None, tolerance: float = 0.25, wobble: float = 0.05):
        super().__init__()
        self.passes = passes
        self.where = None if where is None else list(where)
        self.before = before
        self.tolerance = tolerance
        self.wobble = wobble
        self.seen = None  # what the earlier lessons' simulators saw in the round just flown
        self.raced = None  # ...and what the racing ones did
        self._optimiser = None
        self._rng = np.random.default_rng(0)

    def _on_training_start(self) -> None:
        if self.passes <= 0:
            return
        policy = self.model.policy
        if self.before is None:
            self.before = copy.deepcopy(policy)
        self.before.set_training_mode(False)
        for parameter in self.before.parameters():  # (the copy never learns)
            parameter.requires_grad_(False)
        # What the network does: everything but the critic's own layers and the size of its exploration noise.
        does = [p for name, p in policy.named_parameters() if name != "log_std" and not name.startswith(("mlp_extractor.value_net", "value_net"))]
        self._optimiser = torch.optim.Adam(does, lr=1e-4)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if self.passes <= 0:
            return
        seen = self.model.rollout_buffer.observations  # (steps, simulators, ...) until the learning that follows flattens it

        def rows(simulators) -> dict:
            return {key: values[:, simulators].reshape(-1, *values.shape[2:]).copy() for key, values in seen.items()}

        simulators = next(iter(seen.values())).shape[1]
        earlier = list(range(simulators)) if self.where is None else self.where
        racing = [k for k in range(simulators) if k not in earlier]
        self.seen = rows(earlier)
        self.raced = rows(racing) if racing else None

    @staticmethod
    def apart(said: torch.Tensor, wanted: torch.Tensor) -> float:
        """How far two sets of throttles are apart: typically, as a percentage of full throttle."""
        return 100.0 * 0.5 * float(((said - wanted) ** 2).mean()) ** 0.5

    def _on_rollout_start(self) -> None:  # (the learning from the round before has just been done)
        if self.passes <= 0 or self.seen is None:
            return
        policy = self.model.policy
        wanted = steady(self.before, self.seen)
        away = self.apart(steady(policy, self.seen), wanted)
        self.logger.record("remind/away_before", away)
        learning = any(p.requires_grad for group in self._optimiser.param_groups for p in group["params"])
        if away > self.tolerance and learning:  # (while only the critic learns, CriticFirst, there is nothing to put back)
            shown, answers = self.seen, wanted
            if self.raced is not None:
                held = steady(policy, self.raced)  # what practice has just made of the race: that is to stay
                shown = {key: np.concatenate([values, self.raced[key]]) for key, values in self.seen.items()}
                answers = torch.cat([wanted, held])
            for group in self._optimiser.param_groups:  # as careful as the practice is, at this point in the run
                group["lr"] = float(self.model.lr_schedule(self.model._current_progress_remaining))
            count = len(answers)
            policy.set_training_mode(True)
            for _ in range(self.passes):
                order = self._rng.permutation(count)
                for start in range(0, count, self.BATCH):
                    rows = np.sort(order[start : start + self.BATCH])
                    said = throttles(policy, {key: values[rows] for key, values in shown.items()})
                    loss = (((said - answers[rows]) / self.wobble) ** 2).mean()
                    self._optimiser.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    self._optimiser.step()
            policy.set_training_mode(False)
            if self.raced is not None:
                self.logger.record("remind/race_moved", self.apart(steady(policy, self.raced), held))
            away = self.apart(steady(policy, self.seen), wanted)
        self.logger.record("remind/away_after", away)
        self.seen = self.raced = None


class CalmDown(BaseCallback):
    """Turns the exploration noise down toward the end of training.

    PPO explores by adding random noise to every throttle command. Early on,
    that is how it discovers what works. But the noise has a side effect on
    this drone: the motors speed up faster than they slow down, so a jittery
    throttle gives slightly *more* lift than a steady one. A network that
    learned to hover with the jitter sinks about 5 cm when the jitter is
    switched off for real flying.

    So from 40% of the way through training the noise is shrunk steadily,
    reaching ``final_std`` at 90%, and the network gets to re-learn the exact
    hover throttle with (almost) the steady hand it will fly with.
    """

    def __init__(self, final_std: float, total_timesteps: int, start: float = 0.4, end: float = 0.9):
        super().__init__()
        self.final_log_std = math.log(final_std)
        self.total, self.start, self.end = total_timesteps, start, end
        self._first = None
        self._initial = None

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self._first is None:
            self._first = self.num_timesteps
        progress = (self.num_timesteps - self._first) / max(1, self.total)
        fraction = float(np.clip((progress - self.start) / (self.end - self.start), 0.0, 1.0))
        log_std = self.model.policy.log_std  # PPO's noise level (it also adjusts this itself)
        if fraction > 0.0:
            if self._initial is None:
                self._initial = log_std.detach().clone()
            ceiling = (1.0 - fraction) * self._initial + fraction * self.final_log_std
            with torch.no_grad():
                log_std.copy_(torch.minimum(log_std, ceiling))  # never noisier than the schedule allows
        self.logger.record("curriculum/noise", float(log_std.detach().exp().mean()))


class SpawnCurriculum(BaseCallback):
    """Throws the drone in from farther away, and faster, as it gets better.

    Hovering is learned with the drone dropped in close to the target. To
    learn to *arrive*, flying in at speed and stopping dead on the spot without
    sailing past and creeping back, it has to start farther away and faster.
    The throw widens steadily between ``start`` and ``end`` of training.
    """

    def __init__(self, radius: float | None, speed: float | None, total_timesteps: int, start: float, end: float, where=None):
        """``where``: which of the simulators (their numbers). Left out: all of them."""
        super().__init__()
        easy = EnvConfig()
        self.radius = (easy.spawn_radius, easy.spawn_radius if radius is None else radius)
        self.speed = (easy.spawn_speed, easy.spawn_speed if speed is None else speed)
        self.total, self.start, self.end = total_timesteps, start, end
        self.where = where
        self._first = None

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self._first is None:
            self._first = self.num_timesteps
        progress = (self.num_timesteps - self._first) / max(1, self.total)
        fraction = float(np.clip((progress - self.start) / max(1e-9, self.end - self.start), 0.0, 1.0))
        radius = self.radius[0] + fraction * (self.radius[1] - self.radius[0])
        speed = self.speed[0] + fraction * (self.speed[1] - self.speed[0])
        self.training_env.env_method("set_spawn", radius, speed, indices=self.where)
        self.logger.record("curriculum/spawn_radius", radius)
        self.logger.record("curriculum/spawn_speed", speed)


class WindCurriculum(BaseCallback):
    """Starts in still air and turns the wind up gradually as the drone gets better.

    Wind stays at zero for the first 30% of training, rises steadily, and
    reaches ``max_wind`` at 80%. With ``max_wind = 0`` (the default) the air
    stays still throughout.
    """

    def __init__(self, max_wind: float, total_timesteps: int, start: float = 0.3, end: float = 0.8, where=None):
        """``where``: which of the simulators (their numbers). Left out: all of them. (A race is flown in still air.)"""
        super().__init__()
        self.max_wind, self.total, self.start, self.end = max_wind, total_timesteps, start, end
        self.where = where
        self._first = None

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self._first is None:
            self._first = self.num_timesteps
        progress = (self.num_timesteps - self._first) / max(1, self.total)
        wind = self.max_wind * float(np.clip((progress - self.start) / max(1e-9, self.end - self.start), 0.0, 1.0))
        self.training_env.env_method("set_wind_strength", wind, indices=self.where)
        self.logger.record("curriculum/wind", wind)


def lowest_charge(lowest: float, progress: float, start: float = 0.0, end: float = 0.5) -> float:
    """The battery curriculum: how empty a battery an episode may start on, this far through the run.

    Full (1.0) at ``start``, sliding steadily down to ``lowest`` at ``end``,
    and staying there. With ``end`` no later than ``start`` there is no
    slide: every level from the first step.
    """
    if end <= start:
        return lowest
    fraction = float(np.clip((progress - start) / max(1e-9, end - start), 0.0, 1.0))
    return 1.0 + fraction * (lowest - 1.0)


class BatteryCurriculum(BaseCallback):
    """Starts every episode on a full battery, then lets it start on emptier and emptier ones.

    A part-used battery has a lower voltage, so the same throttle lifts less.
    Thrown in at the deep end (any charge from the first step), the network
    spends most of its time hanging a metre below its target, where the
    reward is almost flat and there is little to learn from. So the lowest
    charge an episode may start on slides down from full, reaching
    ``lowest`` halfway through the run: the drone is always practising just
    beyond what it can already do, close to its target, where every
    centimetre counts. With ``lowest = 1`` (the default) the battery is
    always full.

    (For a network that has never flown on a part-used battery, even this was
    far too slow: see teach.py, which shows it what to do instead. A network
    that has had that lesson can practise on every level from the first step:
    ``end = 0``.)
    """

    def __init__(self, lowest: float, total_timesteps: int, start: float = 0.0, end: float = 0.5):
        super().__init__()
        self.lowest, self.total, self.start, self.end = lowest, total_timesteps, start, end
        self._first = None

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self._first is None:
            self._first = self.num_timesteps
        progress = (self.num_timesteps - self._first) / max(1, self.total)
        lowest = lowest_charge(self.lowest, progress, self.start, self.end)
        self.training_env.env_method("set_battery_practice", lowest)
        self.logger.record("curriculum/lowest_charge", lowest)


def sliding_rate(start: float, end: float, already: list[int], timesteps: int):
    """The learning rate for a run of ``timesteps`` steps: ``start`` at its beginning, sliding to ``end``.

    Stable-Baselines3 tells this function how much of the training is left,
    but for a network that is carrying on from an earlier run it counts that
    run's steps too (``already[0]`` of them; a list, so that it can be filled
    in once the saved network has been opened). Undo that, so that every run
    slides from its own start to its own end.
    """

    def learning_rate(remaining: float) -> float:
        total = already[0] + timesteps
        done = ((1.0 - remaining) * total - already[0]) / max(1, timesteps)  # how far through THIS run
        return end + (start - end) * (1.0 - min(1.0, max(0.0, done)))

    return learning_rate


def load_to_resume(path: str, venv, learning_rate, seed: int | None = None) -> PPO:
    """Load a saved network to carry on training it.

    ``seed``: the seed for this run. (A saved network remembers the seed it was
    first made with, and loading it seeds everything with that one again,
    simulators included. So without this, ``--seed`` would do nothing to a run
    that carries on from a saved network.)

    A network saved before an input was added to the telemetry (the "which way
    to face" pair, say) has too few inputs for today's simulator. It is given
    the missing ones with all their weights at zero. So it starts out flying
    exactly as it did, ignoring the new inputs, and can now learn to use them.
    """
    saved = PPO.load(path, device="cpu")
    had, has = saved.observation_space["telemetry"].shape[0], venv.observation_space["telemetry"].shape[0]
    if had == has:
        model = PPO.load(path, env=venv, device="cpu", custom_objects=dict(learning_rate=learning_rate))
        return _seeded(model, seed)
    print(f"{path} takes {had} telemetry numbers and the simulator now gives {has}: widening its first layer.")
    model = PPO(
        "MultiInputPolicy", venv, policy_kwargs=saved.policy_kwargs, learning_rate=learning_rate,
        n_steps=saved.n_steps, batch_size=saved.batch_size, n_epochs=saved.n_epochs, gamma=saved.gamma,
        gae_lambda=saved.gae_lambda, clip_range=0.2, ent_coef=saved.ent_coef, seed=saved.seed, device="cpu", verbose=1,
    )  # fmt: skip
    weights = model.policy.state_dict()
    for name, old in saved.policy.state_dict().items():
        if old.shape == weights[name].shape:
            weights[name] = old
        else:  # the first layer of the telemetry branch: one column of weights per input
            wider = torch.zeros_like(weights[name])
            wider[:, :had] = old
            weights[name] = wider
    model.policy.load_state_dict(weights)
    model.num_timesteps = saved.num_timesteps
    return _seeded(model, seed)


def _seeded(model: PPO, seed: int | None) -> PPO:
    """Seed a loaded network, and the simulators it will fly in, for this run."""
    if seed is not None:
        model.seed = seed
        model.set_random_seed(seed)
    return model


def load_reward_stats(path: Path, venv) -> VecNormalize:
    """The reward-rescaling statistics saved with a network, put onto today's simulators.

    (``VecNormalize.load`` would refuse them if the telemetry has grown since
    they were saved, although they are about rewards and nothing else.)
    """
    with open(path, "rb") as file:
        saved = pickle.load(file)
    fresh = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=saved.clip_reward, gamma=saved.gamma)
    fresh.ret_rms = saved.ret_rms
    return fresh


def reward_stats_file(model_path: str) -> Path:
    """Where the reward-rescaling statistics that belong to a saved model live."""
    model = Path(model_path)
    if model.stem.endswith("_steps"):  # a mid-run checkpoint: hover_250000_steps.zip
        prefix, steps = model.stem[: -len("_steps")].rsplit("_", 1)
        return model.with_name(f"{prefix}_vecnormalize_{steps}_steps.pkl")
    return model.with_name(model.stem + "_vecnormalize.pkl")  # hover_latest.zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    share = number(least=0.0, most=1.0)
    parser.add_argument("--timesteps", type=whole(1), default=2_000_000)
    parser.add_argument("--n-envs", type=whole(1), default=12, help="simulators running in parallel")
    parser.add_argument("--run-name", type=run_name, default="hover")
    parser.add_argument("--seed", type=SEED, default=0)
    parser.add_argument("--lr", type=number(above=0.0), default=3e-4, help="learning rate at the start of the run")
    parser.add_argument("--final-lr", type=number(above=0.0), default=3e-5, help="learning rate at the end of the run")
    parser.add_argument(
        "--max-wind", type=number(least=0.0, most=30.0), default=0.0, help="m/s reached by the end of the wind curriculum (30 at most)"
    )  # fmt: skip
    parser.add_argument("--spawn-radius", type=number(least=0.0), default=None, help="m; throw the drone in from this far by the end")
    parser.add_argument("--spawn-speed", type=number(least=0.0), default=None, help="m/s; throw it in this fast by the end")
    parser.add_argument("--start-noise", type=number(least=0.0), default=0.0, help="exploration noise to start with (see below)")
    parser.add_argument(
        "--turning", type=share, nargs="?", const=1.0, default=0.0, metavar="SHARE",
        help="practise pointing the nose where it is told to; --turning 0.5 = in half of the episodes only",
    )  # fmt: skip
    parser.add_argument(
        "--low-battery", type=number(above=0.0, most=1.0), default=1.0, metavar="LOWEST",
        help="practise on a part-used battery: episodes start anywhere between this charge and full (0.05 = from 5%%)",
    )  # fmt: skip
    parser.add_argument(
        "--battery-ramp", type=share, default=0.5, metavar="SHARE",
        help="with --low-battery: the share of the run over which the lowest charge slides down from full "
        "(0.5 = it gets there halfway through; 0 = every level from the first step)",
    )  # fmt: skip
    parser.add_argument(
        "--landing", type=share, nargs="?", const=0.5, default=0.0, metavar="SHARE",
        help="practise landing and taking off in this share of the episodes (--landing alone = half of them). "
        "The room then has a floor the drone can stand on.",
    )  # fmt: skip
    parser.add_argument(
        "--terrain", default="scatter", choices=TERRAINS,
        help="what the practice courses are made of (see env/terrain.py); any = a different kind every episode",
    )  # fmt: skip
    parser.add_argument(
        "--racing", type=share, default=0.0, metavar="SHARE",
        help="the share of the simulators that race (env/race_env.py). The rest go on with the earlier lessons, "
        "as the other options set them up, so that those are not forgotten. For a network that has been taught "
        "to race (teach.py --lesson fast)",
    )  # fmt: skip
    parser.add_argument(
        "--critic-first", type=whole(0), default=0, metavar="STEPS",
        help="for this many steps at the start only the critic learns, and the network's flying is left as it is. "
        "For a network that was taught something by a teacher with no critic (the racing pilot)",
    )  # fmt: skip
    parser.add_argument(
        "--clip", type=number(above=0.0, most=1.0), default=None,
        help="how far one round of learning may move the network's answers (PPO's clip range; as it comes: 0.2)",
    )  # fmt: skip
    parser.add_argument(
        "--remind", type=whole(0), default=0, metavar="PASSES",
        help="with --racing: after a round of practice that has moved what the network does in the earlier lessons, "
        "go this many times over what the simulators saw in that round, nudging it back to what it did in the earlier "
        "lessons when the run began, and holding what it has just learned to do in a race. So that practising the "
        "race does not wear away the earlier lessons (0, as it comes: not at all)",
    )  # fmt: skip
    parser.add_argument(
        "--remind-of", type=saved_network, default=None, metavar="ZIP",
        help="with --remind: be reminded of what this network does, instead of the one the run began with "
        "(to carry on a run from one of its own checkpoints)",
    )  # fmt: skip
    parser.add_argument("--final-noise", type=number(above=0.0), default=0.03, help="exploration noise left at the end of training")
    parser.add_argument("--checkpoint-every", type=whole(1), default=250_000, help="timesteps between checkpoints")
    parser.add_argument("--resume", type=saved_network, default=None, help="continue training from this .zip")
    args = parser.parse_args()
    if args.racing > 0.0 and not args.resume:
        parser.error("--racing is practice for a network that has been taught to race: --resume one (teach.py --lesson fast)")
    if args.remind > 0 and args.racing <= 0.0:
        parser.error("--remind holds the earlier lessons where they are while a race is practised: it goes with --racing")
    if args.remind_of and args.remind <= 0:
        parser.error("--remind-of says what to be reminded of: it goes with --remind")

    CHECKPOINTS.mkdir(exist_ok=True)
    if (CHECKPOINTS / f"{args.run_name}_latest.zip").exists():
        print(f"Note: {CHECKPOINTS / args.run_name}_latest.zip is already there. This run will replace it when it ends.\n")
    torch.set_num_threads(4)  # the simulators need the other CPU cores

    make_vec = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    rooms = landing_env_factory if args.landing > 0.0 else env_factory
    racing = racing_simulators(args.racing, args.n_envs)  # the simulators that race come first
    earlier = list(range(racing, args.n_envs)) if racing else None  # (None: all of them, as ever)
    venv = VecMonitor(make_vec([race_env_factory] * racing + [rooms] * (args.n_envs - racing)), info_keywords=("crash", "distance"))
    if racing:
        print(f"{racing} of the {args.n_envs} simulators race; the rest ({args.n_envs - racing}) go on with the earlier lessons.")
    # Rewards range from about +1 a step to -100 for a crash. Rescaling them
    # to a steady size makes learning much more stable. (Observations are
    # already scaled by the environment, so they are left alone.)
    venv.env_method("set_terrain", args.terrain)  # (a race has its own course, and takes no notice of these three)
    venv.env_method("set_turning_practice", args.turning > 0.0, args.turning)
    venv.env_method("set_landing_practice", args.landing)
    stats_path = reward_stats_file(args.resume) if args.resume else None
    if stats_path and stats_path.exists():
        venv = load_reward_stats(stats_path, venv)
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    # Big steps at first, careful ones at the end: the learning rate slides
    # from --lr down to --final-lr over the run.
    already = [0]  # steps taken in earlier runs
    learning_rate = sliding_rate(args.lr, args.final_lr, already, args.timesteps)

    if args.resume:
        model = load_to_resume(args.resume, venv, learning_rate, args.seed)
        already[0] = model.num_timesteps
        if args.clip is not None:
            model.clip_range = lambda _: args.clip
    else:
        model = PPO(
            "MultiInputPolicy",
            venv,
            policy_kwargs=dict(
                features_extractor_class=DroneFeatureExtractor,  # our CNN + MLP fusion network
                net_arch=dict(pi=[64, 64], vf=[64, 64]),  # actor and critic heads on top of it
                log_std_init=-1.6,  # start with gentle random exploration, not wild flailing
            ),
            learning_rate=learning_rate,
            n_steps=1024,  # steps collected per simulator before each round of learning
            batch_size=512,
            n_epochs=4,  # times each batch of experience is reused
            gamma=0.99,  # how far ahead it cares: about 100 steps (1.7 s)
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            seed=args.seed,
            device="cpu",
            verbose=1,
        )
        if args.clip is not None:
            model.clip_range = lambda _: args.clip
    model.set_logger(configure(str(LOGS / args.run_name), ["stdout", "csv", "tensorboard"]))

    # A network that has finished a lesson flies with a very steady hand. To
    # learn something *new* (braking from speed, wind) it has to start
    # experimenting again: --start-noise turns its exploration noise back up.
    if args.start_noise > 0.0:
        with torch.no_grad():
            model.policy.log_std.fill_(math.log(args.start_noise))
    # A resumed network that is only being polished has done its exploring
    # already, so it calms down from the start.
    polishing = bool(args.resume) and args.start_noise <= 0.0
    calm = (0.0, 0.6) if polishing else (0.4, 0.9)
    widen = (0.0, 0.25) if args.resume else (0.2, 0.6)

    reminded_of = None
    if args.remind_of:
        reminded_of = PPO.load(args.remind_of, device="cpu").policy
        if reminded_of.observation_space != model.policy.observation_space:
            venv.close()
            parser.error(f"--remind-of: {args.remind_of} does not see what the network being practised sees")

    callbacks = CallbackList(
        [
            EpisodeStats(),
            CriticFirst(args.critic_first),
            Reminder(args.remind, where=earlier, before=reminded_of),
            SpawnCurriculum(args.spawn_radius, args.spawn_speed, args.timesteps, *widen, where=earlier),
            WindCurriculum(args.max_wind, args.timesteps, where=earlier),
            BatteryCurriculum(args.low_battery, args.timesteps, end=args.battery_ramp),
            CalmDown(args.final_noise, args.timesteps, *calm),
            CheckpointCallback(
                save_freq=max(1, args.checkpoint_every // args.n_envs),
                save_path=str(CHECKPOINTS),
                name_prefix=args.run_name,
                save_vecnormalize=True,
            ),
        ]
    )
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print("\nStopped early; saving what has been learned so far.")
    latest = CHECKPOINTS / f"{args.run_name}_latest"
    model.save(str(latest))
    venv.save(str(latest) + "_vecnormalize.pkl")
    print(f"Saved {latest}.zip")
    venv.close()


if __name__ == "__main__":  # required on Windows, where each simulator is a separate process
    main()
