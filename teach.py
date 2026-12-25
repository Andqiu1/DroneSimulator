"""Teach the network to fly on any battery, by showing it what a teacher does.

    python teach.py --student checkpoints/lessons/5_steady.zip --run-name taught
    python teach.py --student checkpoints/lessons/5_steady.zip --try-teacher 20     # only watch the teacher's scores
    python teach.py --student checkpoints/taught_latest.zip --teacher checkpoints/lessons/5_steady.zip    # more of it

Every other lesson is *practice*: the network tries things, and whatever earns
reward is kept (reinforcement learning, train.py). Practice turned out to be a
very slow way to learn one particular thing: pushing the throttles up as the
battery runs down. The README tells that story under "How it learned".

So this one lesson is taught the way a flying instructor would teach it. A
*teacher* shows what to do, and the *student* learns to give the teacher's
answers (supervised learning; used like this it is called imitation learning).

The teacher is the student's own network as it was before the lesson, which
flies well on a full battery and on nothing else, with two bits of help:

    * it is shown a full battery whatever the real one says, and its rotors
      turning as fast as they would have to on a full battery;
    * its throttles are then topped up by exactly as much as the real battery
      calls for (env/factory.py, battery_boost).

So the teacher flies on any battery just as the network flies on a full one.
The student is shown the real readings, and has to come up with the teacher's
throttles by itself. Nothing else about its flying is touched.

It goes in rounds. In the first the teacher flies. In the later ones the
student flies, a little clumsily on purpose, and the teacher only says what it
would have done at each moment. So the student also learns what to do in
places the teacher would never have got itself into.

Afterwards the network goes back to practice, now on every battery level:

    python train.py --run-name battery --resume checkpoints/taught_latest.zip --low-battery 0.05 --battery-ramp 0 ...
"""

from __future__ import annotations

import argparse
import copy
import shutil

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env import TELEMETRY_FIELDS
from env.factory import battery_boost, to_action, to_throttle
from evaluate import FACE, NetworkPilot, score
from train import CHECKPOINTS, TERRAINS, env_factory, reward_stats_file

BATTERY = TELEMETRY_FIELDS.index("battery")
MOTORS = slice(TELEMETRY_FIELDS.index("motor_1"), TELEMETRY_FIELDS.index("motor_4") + 1)
NOISE = 0.05  # how clumsily the student flies in its own rounds: the size of the random wobble on its throttles
HELD_BACK = 0.05  # the share of each round that is not learned from, only used to check how well the copying is going


def outputs(policy, observation: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """What a network says about a batch of observations.

    Returns its four throttle corrections (before any exploration noise) and
    its guess at how well the rest of the episode will go (the critic).
    """
    tensors, _ = policy.obs_to_tensor(observation)
    features = policy.extract_features(tensors)
    for_actor, for_critic = policy.mlp_extractor(features)
    return policy.action_net(for_actor), policy.value_net(for_critic).squeeze(-1)


class Teacher:
    """A network that only knows a full battery, helped to fly on any battery.

    ``policy`` is copied, so the teacher stays as it is while the student it
    was made from learns.
    """

    def __init__(self, policy, hover: float):
        self.policy = copy.deepcopy(policy)
        self.policy.set_training_mode(False)
        self.hover = hover

    @torch.no_grad()
    def answers(self, observation: dict) -> tuple[np.ndarray, np.ndarray]:
        """For a batch of observations: what the teacher would do, and how good it thinks things are.

        The first is in the network's own language (four numbers in -1..1,
        0 = hover throttle on a full battery), so that it can be compared
        with what the student says.
        """
        telemetry = np.array(observation["telemetry"], dtype=np.float32)  # a copy: the real readings are not changed
        boost = battery_boost(telemetry[:, BATTERY]).astype(np.float32)[:, None]
        telemetry[:, BATTERY] = 1.0  # shown a full battery...
        telemetry[:, MOTORS] /= boost  # ...and its rotors as they would be turning on one
        said, value = outputs(self.policy, {"camera": observation["camera"], "telemetry": telemetry})
        throttle = to_throttle(np.clip(said.numpy(), -1.0, 1.0), self.hover) * boost  # then topped up for the real battery
        return to_action(throttle, self.hover), value.numpy()


class TeacherPilot(NetworkPilot):
    """The teacher as a pilot that evaluate.py can score."""

    name = "teacher"

    def __init__(self, path: str, env):
        super().__init__(path, env)
        self.teacher = Teacher(self.model.policy, self.hover)

    def act(self, observation: dict, env) -> np.ndarray:
        telemetry = observation["telemetry"].copy()
        if self.can_look:
            env.set_heading(self.bearing)
            telemetry[FACE : FACE + 2] = env.facing(env.readings.euler[2])
        answer, _ = self.teacher.answers({"camera": observation["camera"][None], "telemetry": telemetry[None]})
        return to_throttle(answer[0], self.hover)


def collect(venv, teacher: Teacher, student=None, steps: int = 100_000, noise: float = NOISE, rng=None) -> dict:
    """Fly for ``steps`` steps and write down, for everything that was seen, what the teacher would have done.

    With no ``student`` the teacher does the flying. Otherwise the student
    (a network) flies, with a little random wobble on its throttles, and the
    teacher only marks.
    """
    rng = rng or np.random.default_rng(0)
    observation = venv.reset()
    seen: dict[str, list] = {"camera": [], "telemetry": [], "action": [], "value": []}
    for _ in range(max(1, steps // venv.num_envs)):
        answer, value = teacher.answers(observation)
        seen["camera"].append(observation["camera"].copy())
        seen["telemetry"].append(observation["telemetry"].copy())
        seen["action"].append(answer)
        seen["value"].append(value)
        if student is None:
            flown = answer
        else:
            with torch.no_grad():
                flown = outputs(student, observation)[0].numpy()
            flown = flown + noise * rng.standard_normal(flown.shape)
        observation, _, _, _ = venv.step(np.clip(flown, -1.0, 1.0).astype(np.float32))
    return {key: np.concatenate(parts) for key, parts in seen.items()}


def how_far(policy, lessons: dict, batch: int = 4096) -> tuple[float, float]:
    """How far the student's answers are from the teacher's, on these observations.

    Returns the typical throttle difference, as a percentage of full
    throttle, and the typical difference between the two critics' guesses.
    """
    policy.set_training_mode(False)
    throttle, guess, count = 0.0, 0.0, len(lessons["action"])
    with torch.no_grad():
        for start in range(0, count, batch):
            rows = slice(start, start + batch)
            said, guessed = outputs(policy, {"camera": lessons["camera"][rows], "telemetry": lessons["telemetry"][rows]})
            throttle += float(((said - torch.as_tensor(lessons["action"][rows])) ** 2).mean(dim=1).sum())
            guess += float(((guessed - torch.as_tensor(lessons["value"][rows])) ** 2).sum())
    return 100.0 * 0.5 * (throttle / count) ** 0.5, (guess / count) ** 0.5


def learn(policy, lessons: dict, epochs: int = 4, lr: float = 1e-4, batch: int = 512, rng=None) -> None:
    """Nudge the student's network towards the teacher's answers.

    ``epochs`` is how many times it goes through all the lessons. Both halves
    of the network learn: the actor to give the teacher's throttles, the
    critic to make the teacher's guesses (practice afterwards needs a critic
    that still makes sense).
    """
    rng = rng or np.random.default_rng(0)
    optimiser = torch.optim.Adam(policy.parameters(), lr=lr)
    action, value = torch.as_tensor(lessons["action"]), torch.as_tensor(lessons["value"])
    policy.set_training_mode(True)
    for _ in range(epochs):
        order = rng.permutation(len(action))
        for start in range(0, len(order), batch):
            rows = np.sort(order[start : start + batch])
            said, guessed = outputs(policy, {"camera": lessons["camera"][rows], "telemetry": lessons["telemetry"][rows]})
            # A throttle that is wrong by as much as the practice noise counts as much as a guess that is wrong by 1.
            loss = (((said - action[rows]) / NOISE) ** 2).mean() + 0.5 * ((guessed - value[rows]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimiser.step()
    policy.set_training_mode(False)


def hold_back(lessons: dict, share: float = HELD_BACK) -> tuple[dict, dict]:
    """Split a round's lessons into those to learn from and a last part to check with."""
    cut = int(round(len(lessons["action"]) * (1.0 - share)))
    return {key: rows[:cut] for key, rows in lessons.items()}, {key: rows[cut:] for key, rows in lessons.items()}


def join(first: dict | None, second: dict) -> dict:
    return second if first is None else {key: np.concatenate([first[key], second[key]]) for key in second}


def teach(
    student, venv, hover: float, rounds: int = 3, steps: int = 120_000, epochs: int = 4, lr: float = 1e-4, seed: int = 0,
    teacher_from=None,
):  # fmt: skip
    """The whole lesson: ``rounds`` rounds of flying and learning. ``student`` (a network) is changed in place.

    The teacher is made from the student as it is now, unless another
    network is given in ``teacher_from``. Then the student has been taught
    before, and does the flying from the first round.
    """
    rng = np.random.default_rng(seed)
    teacher = Teacher(student if teacher_from is None else teacher_from, hover)
    lessons = checks = None
    for number in range(1, rounds + 1):
        flier = None if number == 1 and teacher_from is None else student
        fresh, check = hold_back(collect(venv, teacher, flier, steps, rng=rng))
        lessons, checks = join(lessons, fresh), join(checks, check)
        before = how_far(student, checks)
        learn(student, lessons, epochs, lr, rng=rng)
        after = how_far(student, checks)
        print(
            f"round {number}: the {'teacher' if flier is None else 'student'} flew {len(fresh['action']) + len(check['action']):,} steps. "
            f"Throttles away from the teacher's by {before[0]:.2f}% of full throttle before learning, {after[0]:.2f}% after "
            f"(the critic's guesses: {before[1]:.2f} before, {after[1]:.2f} after)",
            flush=True,
        )
    return teacher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student", required=True, help="the network to teach (.zip); the teacher is made from it too")
    parser.add_argument(
        "--teacher", default="",
        help="the network the teacher is made from (.zip), when that is not the student: "
        "to carry on teaching a student that has had this lesson before",
    )  # fmt: skip
    parser.add_argument("--run-name", default="taught", help="the taught network is saved as checkpoints/<run-name>_latest.zip")
    parser.add_argument("--rounds", type=int, default=3, help="rounds of flying and learning; the teacher flies the first")
    parser.add_argument("--steps", type=int, default=120_000, help="steps flown in each round")
    parser.add_argument("--epochs", type=int, default=4, help="times all the lessons so far are gone through in each round")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--n-envs", type=int, default=12, help="simulators running in parallel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--low-battery", type=float, default=0.05, metavar="LOWEST", help="episodes start between this charge and full")
    parser.add_argument("--turning", type=float, default=0.5, metavar="SHARE", help="the share of episodes with turning practice")
    parser.add_argument("--spawn-radius", type=float, default=1.5, help="m; the drone is thrown in from up to this far")
    parser.add_argument("--spawn-speed", type=float, default=2.0, help="m/s; and up to this fast")
    parser.add_argument("--max-wind", type=float, default=4.0, help="m/s; wind of up to this strength")
    parser.add_argument("--terrain", default="any", choices=TERRAINS, help="what the courses are made of")
    parser.add_argument(
        "--try-teacher", type=int, default=0, metavar="EPISODES",
        help="teach nothing: score the teacher's hovering at four battery levels over this many episodes each",
    )  # fmt: skip
    args = parser.parse_args()
    torch.set_num_threads(4)  # the simulators need the other CPU cores

    if args.try_teacher:
        from env import DroneEnv

        for charge in (1.0, 0.6, 0.2, 0.05):
            score([TeacherPilot(args.teacher or args.student, DroneEnv())], args.try_teacher, seed=5000, charge=charge)
            print()
        return

    student = PPO.load(args.student, device="cpu")
    make_vec = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    venv = make_vec([env_factory] * args.n_envs)
    venv.seed(args.seed)
    if student.observation_space["telemetry"].shape != venv.observation_space["telemetry"].shape:
        raise SystemExit(f"{args.student} is from before the telemetry grew. Carry it on with train.py --resume first.")
    # The conditions of the latest lessons, at full strength from the first step.
    venv.env_method("set_terrain", args.terrain)
    venv.env_method("set_turning_practice", args.turning > 0.0, args.turning)
    venv.env_method("set_spawn", args.spawn_radius, args.spawn_speed)
    venv.env_method("set_wind_strength", args.max_wind)
    venv.env_method("set_battery_practice", args.low_battery)

    teacher_from = PPO.load(args.teacher, device="cpu").policy if args.teacher else None
    teach(student.policy, venv, venv.get_attr("hover")[0], args.rounds, args.steps, args.epochs, args.lr, args.seed, teacher_from)
    venv.close()

    CHECKPOINTS.mkdir(exist_ok=True)
    latest = CHECKPOINTS / f"{args.run_name}_latest"
    student.save(str(latest))
    stats = reward_stats_file(args.student)  # the reward statistics that practice (train.py --resume) will ask for
    if stats.exists():
        shutil.copyfile(stats, f"{latest}_vecnormalize.pkl")
    print(f"Saved {latest}.zip")


if __name__ == "__main__":  # required on Windows, where each simulator is a separate process
    main()
