"""Teach the network something by showing it what a teacher does: to fly on any battery, to land, or to race.

    python teach.py --student checkpoints/lessons/5_steady.zip --run-name taught
    python teach.py --student checkpoints/lessons/5_steady.zip --try-teacher 20     # only watch the teacher's scores
    python teach.py --student checkpoints/taught_latest.zip --teacher checkpoints/lessons/5_steady.zip    # more of it

    python teach.py --lesson landing --student checkpoints/lessons/6_taught.zip --run-name land
    python teach.py --lesson landing --student checkpoints/lessons/6_taught.zip --try-teacher 20

    python teach.py --lesson fast --student checkpoints/lessons/7_land.zip --run-name fast --rounds 12
    python teach.py --lesson faster --student checkpoints/lessons/9_practice.zip --run-name faster --rounds 12
    python teach.py --lesson faster --student checkpoints/lessons/9_practice.zip --try-teacher 20     # the teacher's races

Most lessons are *practice*: the network tries things, and whatever earns
reward is kept (reinforcement learning, train.py). Practice turned out to be a
very slow way to learn one particular thing: pushing the throttles up as the
battery runs down. The README tells that story under "How it learned".

So that lesson is taught the way a flying instructor would teach it. A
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
places the teacher would never have got itself into. (A run that is given a
``--teacher`` carries on a lesson already begun, so there the student flies
every round, the first included.)

The landing lesson (``--lesson landing``) works the same way with another
teacher. The network can already fly down to a spot on the floor and touch it
gently. What it will not do is let go: it hovers there with its feet brushing
the floor. Its teacher is itself with two bits of help (``LandingTeacher``):
told to land, it is shown the waypoint 4 cm lower than it is, so that it keeps
coming down until its feet meet the floor; and told to land with a foot on the
floor, its throttles are let go to idle. The student gets two new inputs to do
it with: the order to land, and the touch switches in its feet.

The racing lesson (``--lesson fast``) has a teacher of another kind: not a
network but the racing pilot (controllers/racer.py), the flight controller
allowed to lean 55 degrees and told to chase a point round a racing line at
the line's speed. Each racing simulator works out, at every step, what that
pilot would do with the motors, and hands it over next to the observation
(``ShownHow``). The student is given what the pilot is given, through two new
inputs: its own speed on a scale that does not run out at 5 m/s, and the pace
to fly at. Two simulators in three race. The rest fly the earlier lessons,
and there the teacher is the student as it was before this lesson
(``Itself``): what it could already do is kept by going on doing it.

The faster racing lesson (``--lesson faster``) is the same lesson with the
racing pilot in a hurry for a teacher (controllers/racer.py, ``hurry``): on
a full battery it leans up to 70 degrees and flies the line 1.4 times as
fast as the line says, and on a battery that is running down it does as
much of that as the battery has thrust for. The student is told nothing
new. It is shown the same point and the same pace as in the first racing
lesson, and learns that the pace is to be beaten, by as much as its
battery allows. That it can see for itself: the charge is one of its
inputs, and so is how fast its rotors are turning.
"""

from __future__ import annotations

import argparse
import copy
import shutil

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from controllers.racer import Racer, shown_gains
from env import TELEMETRY_FIELDS, EnvConfig, RaceEnv
from env.drone_env import DISTANCE_SCALE
from env.factory import battery_boost, hover_throttle, make_env, make_race_env, to_action, to_throttle
from evaluate import FACE, LAND, NetworkPilot, RacerPilot, score, score_landings, score_races
from options import SEED, number, run_name, saved_network, whole
from train import CHECKPOINTS, TERRAINS, env_factory, landing_env_factory, load_to_resume, reward_stats_file

BATTERY = TELEMETRY_FIELDS.index("battery")
MOTORS = slice(TELEMETRY_FIELDS.index("motor_1"), TELEMETRY_FIELDS.index("motor_4") + 1)
LAND, FEET = TELEMETRY_FIELDS.index("land"), TELEMETRY_FIELDS.index("feet")
UP = slice(TELEMETRY_FIELDS.index("up_x"), TELEMETRY_FIELDS.index("up_z") + 1)
WAYPOINT = slice(TELEMETRY_FIELDS.index("waypoint_x"), TELEMETRY_FIELDS.index("waypoint_z") + 1)
NOISE = 0.05  # how clumsily the student flies in its own rounds: the size of the random wobble on its throttles
HELD_BACK = 0.05  # the share of each round that is not learned from, only used to check how well the copying is going
RACING = 2 / 3  # --lesson fast: the share of the simulators that race (the rest fly the earlier lessons)
SEEN = ("camera", "telemetry")  # what a network is shown of an observation (a simulator may hand over more: ShownHow)


def outputs(policy, observation: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """What a network says about a batch of observations.

    Returns its four throttle corrections (before any exploration noise) and
    its guess at how well the rest of the episode will go (the critic).
    """
    tensors, _ = policy.obs_to_tensor({key: observation[key] for key in SEEN})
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
        self.inputs = policy.observation_space["telemetry"].shape[0]  # it is not shown inputs added since it was trained

    @torch.no_grad()
    def answers(self, observation: dict) -> tuple[np.ndarray, np.ndarray]:
        """For a batch of observations: what the teacher would do, and how good it thinks things are.

        The first is in the network's own language (four numbers in -1..1,
        0 = hover throttle on a full battery), so that it can be compared
        with what the student says.
        """
        # (a copy: the real readings are not changed)
        telemetry = np.array(observation["telemetry"][:, : self.inputs], dtype=np.float32)
        boost = battery_boost(telemetry[:, BATTERY]).astype(np.float32)[:, None]
        telemetry[:, BATTERY] = 1.0  # shown a full battery...
        telemetry[:, MOTORS] /= boost  # ...and its rotors as they would be turning on one
        said, value = outputs(self.policy, {"camera": observation["camera"], "telemetry": telemetry})
        throttle = to_throttle(np.clip(said.numpy(), -1.0, 1.0), self.hover) * boost  # then topped up for the real battery
        return to_action(throttle, self.hover), value.numpy()


class LandingTeacher:
    """A network that can fly down to the floor but will not let go of it, helped to land.

    Told to fly to a spot on the floor, the network as it was before this
    lesson comes down and touches the floor very gently, and then it hovers
    there, at full hover throttle, with its feet brushing the floor. Nothing
    had ever told it that it may stand. The teacher is that network with two
    bits of help:

        * told to land, it is shown the waypoint 4 cm lower than it really
          is: just under the floor. So it keeps coming down until its feet
          meet the floor, even when a wind is holding it a few centimetres
          off where it means to be. (Shown it any lower, it comes down
          faster and lands harder: 15 cm made it 0.5 m/s.)
        * told to land, and a foot is on the floor: its throttles are let go
          to idle, and stay there for as long as it is told to stay down.

    In everything else (flying, taking off again) the teacher is the network
    as it is, so the student is shown nothing new about those.
    """

    SINK = 0.04  # m: how far under the floor the waypoint is shown to be

    def __init__(self, policy, hover: float):
        self.policy = copy.deepcopy(policy)
        self.policy.set_training_mode(False)
        self.hover = hover
        self.inputs = policy.observation_space["telemetry"].shape[0]  # it is not shown inputs added since it was trained

    @torch.no_grad()
    def answers(self, observation: dict) -> tuple[np.ndarray, np.ndarray]:
        """For a batch of observations: what the teacher would do, and how good it thinks things are."""
        telemetry = np.asarray(observation["telemetry"], dtype=np.float32)
        told = telemetry[:, LAND] > 0.5
        shown = telemetry[:, : self.inputs].copy()
        # "Down" as the drone sees it is the opposite of its reading of "up"; the waypoint is given in units of 2 m.
        shown[told, WAYPOINT] = np.clip(shown[told, WAYPOINT] - self.SINK / DISTANCE_SCALE * telemetry[told, UP], -1.0, 1.0)
        said, value = outputs(self.policy, {"camera": observation["camera"], "telemetry": shown})
        answer = np.clip(said.numpy(), -1.0, 1.0)
        let_go = told & (telemetry[:, FEET] > 0.0)
        answer[let_go] = -1.0  # as little throttle as the network can ask for: the rotors idle
        return answer, value.numpy()


class ShownHow(gym.Wrapper):
    """A simulator that hands over, with every observation, what the racing pilot would do at that moment.

    The racing pilot is a flight controller, not a network: it works from the
    drone's instruments, so it has to live in the simulator, where a
    network's teacher lives outside. Its answer is ``shown``: four numbers in
    the network's own language (-1..1, 0 = hover throttle). In a simulator
    that is not a race there is nothing to show (zeros), and the teacher is
    somebody else.

    As a teacher it keeps nothing from one step to the next
    (``controllers.racer.shown_gains``): what it says follows from what the
    drone senses at that moment, whoever has been flying. A student that
    remembers nothing either can learn exactly that, and nothing else.
    That goes for the pilot in a hurry too (``hurried_gains``).
    """

    def __init__(self, env: gym.Env, hurry: bool = False):
        super().__init__(env)
        base = env.unwrapped
        # ``hurry``: the pilot that is asked is the racing pilot in a hurry (--lesson faster).
        self.racer = Racer(base.dyn, None if hurry else shown_gains(), hurry=hurry) if isinstance(base, RaceEnv) else None
        self.hover = hover_throttle(base.dyn)
        self.observation_space = spaces.Dict(
            {**env.observation_space.spaces, "shown": spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)}
        )

    def _shown(self) -> np.ndarray:
        if self.racer is None:
            return np.zeros(4, dtype=np.float32)
        base = self.env.unwrapped
        return to_action(self.racer.act(base.readings, base.pace, base.dt), self.hover)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        if self.racer is not None:
            self.racer.reset()
        return {**observation, "shown": self._shown()}, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return {**observation, "shown": self._shown()}, reward, terminated, truncated, info


def racing_env_factory():
    """A racing simulator that shows what the racing pilot would do (--lesson fast)."""
    return ShownHow(make_race_env())


def hurried_env_factory():
    """A racing simulator that shows what the racing pilot in a hurry would do (--lesson faster)."""
    return ShownHow(make_race_env(), hurry=True)


def earlier_env_factory():
    """A simulator for the earlier lessons (legs that can stand), in the same wrapping as the racing ones."""
    return ShownHow(make_env(EnvConfig(landing=True)))


class Itself:
    """The network as it was before the lesson: what it would do, and its critic's guess.

    The teacher for what the student can already do. It is a copy, and is not
    shown any input that was added after it was trained.
    """

    def __init__(self, policy, hover: float):
        self.policy = copy.deepcopy(policy)
        self.policy.set_training_mode(False)
        self.hover = hover
        self.inputs = policy.observation_space["telemetry"].shape[0]

    @torch.no_grad()
    def answers(self, observation: dict) -> tuple[np.ndarray, np.ndarray]:
        telemetry = np.array(observation["telemetry"][:, : self.inputs], dtype=np.float32)
        said, value = outputs(self.policy, {"camera": observation["camera"], "telemetry": telemetry})
        return np.clip(said.numpy(), -1.0, 1.0), value.numpy()


class Coach:
    """--lesson fast: the racing pilot for the simulators that race, the network as it was for the rest.

    The racing simulators are the first ``racing`` of them. There the answer
    is the one the simulator handed over (``shown``), and there is no guess at
    how well things will go (the racing pilot has no critic): not-a-number,
    which ``learn`` leaves out.
    """

    def __init__(self, policy, hover: float, racing: int):
        self.itself = Itself(policy, hover)
        self.racing = racing

    def answers(self, observation: dict) -> tuple[np.ndarray, np.ndarray]:
        action, value = self.itself.answers(observation)
        action[: self.racing] = observation["shown"][: self.racing]
        value[: self.racing] = np.nan
        return action, value


class TeacherPilot(NetworkPilot):
    """The teacher as a pilot that evaluate.py can score. ``lesson``: "battery" or "landing"."""

    name = "teacher"
    can_land = True  # (the battery teacher is told to land like any network, and like them only flies down to the floor)

    def __init__(self, path: str, env, lesson: str = "battery"):
        super().__init__(path, env)
        self.teacher = (LandingTeacher if lesson == "landing" else Teacher)(self.model.policy, self.hover)

    def act(self, observation: dict, env) -> np.ndarray:
        telemetry = observation["telemetry"].copy()
        if self.can_look:
            env.set_heading(self.bearing)
            telemetry[FACE : FACE + 2] = env.facing(env.readings.euler[2])
        telemetry[LAND] = 0.0 if env.landing_spot is None else 1.0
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
            # (where the teacher made no guess, there is nothing to be away from)
            guess += float((torch.nan_to_num(guessed - torch.as_tensor(lessons["value"][rows]), nan=0.0) ** 2).sum())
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
            # (A teacher with no critic makes no guess: not-a-number, and nothing is learned from it.)
            off = torch.nan_to_num(guessed - value[rows], nan=0.0)
            loss = (((said - action[rows]) / NOISE) ** 2).mean() + 0.5 * (off**2).mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimiser.step()
    policy.set_training_mode(False)


def hold_back(lessons: dict, share: float = HELD_BACK) -> tuple[dict, dict]:
    """Split a round's lessons into those to learn from and a last part to check with."""
    count = len(lessons["action"])
    # (The last step is always kept back. A round of a handful of steps used to keep none, and then
    # "how far from the teacher, on average" divided by nought.)
    cut = max(0, min(int(round(count * (1.0 - share))), count - 1))
    return {key: rows[:cut] for key, rows in lessons.items()}, {key: rows[cut:] for key, rows in lessons.items()}


def join(first: dict | None, second: dict, most: int | None = None) -> dict:
    """One set of lessons after another. ``most``: keep no more than this many, the newest."""
    joined = second if first is None else {key: np.concatenate([first[key], second[key]]) for key in second}
    if most is not None and len(joined["action"]) > most:
        joined = {key: rows[-most:] for key, rows in joined.items()}
    return joined


def teach(
    student, venv, hover: float, rounds: int = 3, steps: int = 120_000, epochs: int = 4, lr: float = 1e-4, seed: int = 0,
    teacher_from=None, lesson: str = "battery", student_first: bool = False, after_round=None,
    racing: int = 0, most: int | None = None,
):  # fmt: skip
    """The whole lesson: ``rounds`` rounds of flying and learning. ``student`` (a network) is changed in place.

    The teacher is made from the student as it is now, unless another
    network is given in ``teacher_from``. ``lesson`` is what is taught:
    "battery" (``Teacher``) or "landing" (``LandingTeacher``). The teacher
    flies the first round, unless ``student_first``: a student that has had
    this lesson before does the flying from the start. ``after_round`` is
    called with the round's number at the end of each round (to save the
    student as it is by then, say). ``lesson`` "fast" has two teachers
    (``Coach``): the racing pilot in the first ``racing`` simulators, and the
    network as it was in the rest. ``most``: no more than this many steps are
    kept to learn from, the newest (a long lesson's pictures would not fit in
    memory).
    """
    rng = np.random.default_rng(seed)
    before_lesson = student if teacher_from is None else teacher_from
    if lesson == "fast":
        teacher = Coach(before_lesson, hover, racing)
    else:
        teacher = (LandingTeacher if lesson == "landing" else Teacher)(before_lesson, hover)
    lessons = checks = None
    for number in range(1, rounds + 1):
        flier = None if number == 1 and not student_first else student
        fresh, check = hold_back(collect(venv, teacher, flier, steps, rng=rng))
        lessons, checks = join(lessons, fresh, most), join(checks, check, most)
        before = how_far(student, checks)
        learn(student, lessons, epochs, lr, rng=rng)
        after = how_far(student, checks)
        print(
            f"round {number}: the {'teacher' if flier is None else 'student'} flew {len(fresh['action']) + len(check['action']):,} steps. "
            f"Throttles away from the teacher's by {before[0]:.2f}% of full throttle before learning, {after[0]:.2f}% after "
            f"(the critic's guesses: {before[1]:.2f} before, {after[1]:.2f} after)",
            flush=True,
        )
        if after_round:
            after_round(number)
    return teacher


def default_run_name(lesson: str) -> str:
    """What a lesson's network is called when no --run-name is given."""
    return {"landing": "land", "fast": "fast", "faster": "faster"}.get(lesson, "taught")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    share = number(least=0.0, most=1.0)
    parser.add_argument(
        "--student", type=saved_network, required=True, help="the network to teach (.zip); the teacher is made from it too"
    )
    parser.add_argument(
        "--teacher", type=saved_network, default=None,
        help="the network the teacher is made from (.zip), when that is not the student: "
        "to carry on teaching a student that has had this lesson before",
    )  # fmt: skip
    parser.add_argument(
        "--lesson", default="battery", choices=["battery", "landing", "fast", "faster"],
        help="what the teacher shows (faster: the race again, from the racing pilot in a hurry)",
    )  # fmt: skip
    parser.add_argument(
        "--racing", type=share, default=RACING, metavar="SHARE",
        help="--lesson fast and faster: the share of the simulators that race (the rest fly the earlier lessons, to keep them)",
    )  # fmt: skip
    parser.add_argument(
        "--keep", type=whole(1), default=1_200_000, metavar="STEPS",
        help="--lesson fast and faster: learn from no more than this many steps, the newest (each is a picture: a million is 3 GB)",
    )  # fmt: skip
    parser.add_argument(
        "--landing", type=share, default=0.5, metavar="SHARE",
        help="--lesson landing: the share of episodes that practise landing and taking off (the rest fly as before)",
    )  # fmt: skip
    parser.add_argument(
        "--run-name", type=run_name, default=None,
        help="the taught network is saved as checkpoints/<run-name>_latest.zip (default: taught; land for --lesson landing)",
    )  # fmt: skip
    parser.add_argument(
        "--rounds", type=whole(1), default=3,
        help="rounds of flying and learning; the teacher flies the first (with --teacher, the student flies them all)",
    )  # fmt: skip
    parser.add_argument("--steps", type=whole(1), default=120_000, help="steps flown in each round")
    parser.add_argument("--epochs", type=whole(1), default=4, help="times all the lessons so far are gone through in each round")
    parser.add_argument("--lr", type=number(above=0.0), default=1e-4, help="learning rate")
    parser.add_argument("--n-envs", type=whole(1), default=12, help="simulators running in parallel")
    parser.add_argument("--seed", type=SEED, default=0)
    parser.add_argument(
        "--low-battery", type=number(above=0.0, most=1.0), default=0.05, metavar="LOWEST",
        help="episodes start between this charge and full",
    )  # fmt: skip
    parser.add_argument("--turning", type=share, default=0.5, metavar="SHARE", help="the share of episodes with turning practice")
    parser.add_argument("--spawn-radius", type=number(least=0.0), default=1.5, help="m; the drone is thrown in from up to this far")
    parser.add_argument("--spawn-speed", type=number(least=0.0), default=2.0, help="m/s; and up to this fast")
    parser.add_argument("--max-wind", type=number(least=0.0, most=30.0), default=4.0, help="m/s; wind of up to this strength (30 at most)")
    parser.add_argument("--terrain", default="any", choices=TERRAINS, help="what the courses are made of")
    parser.add_argument(
        "--try-teacher", type=whole(0), default=0, metavar="EPISODES",
        help="teach nothing: score the teacher over this many episodes "
        "(battery: hovering at four battery levels; landing: the landing test, in still air and in wind; "
        "fast and faster: races, each on a course of its own)",
    )  # fmt: skip
    args = parser.parse_args()
    torch.set_num_threads(4)  # the simulators need the other CPU cores
    landing = args.lesson == "landing"
    fast = args.lesson in ("fast", "faster")  # the two racing lessons: they differ in the pilot that is asked
    if args.run_name is None:  # (each lesson has a name of its own, so that one never overwrites the other's network)
        args.run_name = default_run_name(args.lesson)

    if args.try_teacher:
        from env import DroneEnv

        if fast:  # (the racing lessons' teacher is a pilot, not a network: the student is not asked)
            hurry = args.lesson == "faster"
            pilot = RacerPilot(DroneEnv(), hurry=hurry, gains=None if hurry else shown_gains())
            pilot.name = "teacher"
            score_races([pilot], args.try_teacher, seed=1)
            return
        pilot = TeacherPilot(args.teacher or args.student, DroneEnv(), args.lesson)
        if landing:
            for wind in (0.0, args.max_wind):
                score_landings([pilot], args.try_teacher, seed=3000, wind=wind)
                print()
            return
        for charge in (1.0, 0.6, 0.2, 0.05):
            score([pilot], args.try_teacher, seed=5000, charge=charge)
            print()
        return

    make_vec = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    racing = min(args.n_envs, max(1, round(args.racing * args.n_envs))) if fast else 0
    if fast:
        races = hurried_env_factory if args.lesson == "faster" else racing_env_factory
        venv = make_vec([races] * racing + [earlier_env_factory] * (args.n_envs - racing))
        venv.seed(args.seed)
        # (The student is built for what a plain simulator hands over: not for the teacher's answers.)
        plain = DummyVecEnv([landing_env_factory])
        student = load_to_resume(args.student, plain, args.lr, args.seed)
        plain.close()
    else:
        venv = make_vec([landing_env_factory if landing else env_factory] * args.n_envs)
        venv.seed(args.seed)
        # A student from before the telemetry grew is given the new inputs, with nothing connected to them yet.
        student = load_to_resume(args.student, venv, args.lr, args.seed)
    # The conditions of the latest lessons, at full strength from the first step. (A race has its own.)
    earlier = list(range(racing, args.n_envs))
    if earlier:
        venv.env_method("set_terrain", args.terrain, indices=earlier)
        venv.env_method("set_turning_practice", args.turning > 0.0, args.turning, indices=earlier)
        venv.env_method("set_spawn", args.spawn_radius, args.spawn_speed, indices=earlier)
        venv.env_method("set_wind_strength", args.max_wind, indices=earlier)
        if landing or fast:
            venv.env_method("set_landing_practice", args.landing, indices=earlier)
    venv.env_method("set_battery_practice", args.low_battery)

    CHECKPOINTS.mkdir(exist_ok=True)
    latest = CHECKPOINTS / f"{args.run_name}_latest"
    rounds = CHECKPOINTS / f"{args.run_name}_rounds"  # the student after each round, to look at while it carries on
    if latest.with_suffix(".zip").exists():
        print(f"Note: {latest}.zip is already there. This run will replace it when it ends.\n")

    def save_round(number: int) -> None:
        rounds.mkdir(exist_ok=True)
        student.save(str(rounds / f"round_{number}"))

    # The teacher is made from the network as it was saved (which is not shown any input added since).
    teacher_from = PPO.load(args.teacher or args.student, device="cpu").policy
    teach(
        student.policy, venv, venv.get_attr("hover")[0], args.rounds, args.steps, args.epochs, args.lr, args.seed,
        teacher_from, "fast" if fast else args.lesson, student_first=bool(args.teacher), after_round=save_round,
        racing=racing, most=args.keep if fast else None,
    )  # fmt: skip
    venv.close()

    student.save(str(latest))
    stats = reward_stats_file(args.student)  # the reward statistics that practice (train.py --resume) will ask for
    if stats.exists():
        shutil.copyfile(stats, f"{latest}_vecnormalize.pkl")
    print(f"Saved {latest}.zip")


if __name__ == "__main__":  # required on Windows, where each simulator is a separate process
    main()
