"""The race, as a simulator to fly in: for the game's race mode, and for the network to practise in.

    env = RaceEnv()                                  # the huge room, with a course of gates
    observation, info = env.reset(seed=7)            # course 7; the drone somewhere on the racing line, at speed
    observation, info = env.reset(seed=7, options={"start": "pad"})     # ...or standing on the pad

It is the ordinary simulator (env/drone_env.py) with three things added.

**A course.** Every reset builds a course of gates (env/race.py). The same
seed builds the same course.

**A guide.** In every step the waypoint is moved to a point on the racing
line a little way ahead of the drone, and ``pace`` is set to the speed the
line is flown at there (env/race.py, ``Guide``). The nose is asked to point
at the waypoint. So what the pilot is told, through the same telemetry as
ever, is "fly at that point, at this speed, looking where you are going". It
is not told where the gates are. (Its camera can see them.)

**Its own reward.** Getting round is what pays:

    progress   +5 for every metre it gets further round the line
    gate       +10 for every gate flown through, in order
    off        -0.5 for every metre it is away from the line, per step
    face       -0.5 for every radian its nose is off the way it is going (the way to the waypoint), per step
    spin, jerk as ever: a little off for spinning, and for throttles that jump about
    crash      -100

**Obstacles, if they are asked for** (``env.obstacles = True``, before a
reset). Things stand between the gates, and some of them move
(env/hurdles.py). The racing line is led round them, so whoever is given the
guide's point and speed is told no more than before. Without being asked for
there are none: the networks were taught, and all the measurements were made,
on the clear track.

Nothing is taken off for leaning or for speed, and going right over is not a
crash here (``EnvConfig.flips``): only hitting something is.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import hurdles
from . import race as rc
from .camera import CameraParams
from .drone_env import MAGNIFY, ROOMS, DroneEnv, EnvConfig

PROGRESS = 5.0  # per metre round the line
GATE = 10.0  # per gate
OFF = 0.5  # per metre off the line, per step...
OFF_MOST = 4.0  # ...up to this many metres
FACE = 0.5  # per radian the nose is off the way to the waypoint, per step
IN_THE_AIR = 0.75  # training: the share of episodes that begin on the line, at speed (the rest begin on the pad)


def race_config(**changes) -> EnvConfig:
    """The simulator's settings for a race: the huge room, legs that can stand, any angle allowed, 30-second episodes."""
    far = MAGNIFY["huge"]
    config = EnvConfig(
        arena=ROOMS["huge"],
        num_obstacles=0,
        landing=True,
        flips=True,
        episode_seconds=30.0,
        camera=CameraParams(max_range=CameraParams().max_range * far),
    )
    return replace(config, **changes)


class RaceEnv(DroneEnv):
    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None, laps: int = rc.LAPS):
        super().__init__(config or race_config(), render_mode)
        self.laps = laps
        self.course: list[rc.Gate] = []
        self.line: rc.RaceLine | None = None
        self.race: rc.Race | None = None
        self.guide: rc.Guide | None = None
        self.course_number: int | None = None
        self.obstacles = False  # things to fly round between the gates? (from the next reset on)
        self.strewn = hurdles.Strewn()  # ...what there is of them
        self._built: tuple | None = None  # which course that all is, and whether with obstacles
        self._was = (0.0, 0.0, 0.0)  # where the drone was a step ago
        self._along = 0.0  # m: how far round the line it had got a step ago
        self.in_the_air = IN_THE_AIR

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """As the ordinary simulator's, with a course built first.

        ``options["course"]`` is the course's number (left out: the seed, or
        with no seed either, one drawn at random). ``options["start"]`` is
        "pad" (standing on the floor under the line, before the first gate),
        "air" (somewhere on the line, flying along it at something like the
        speed it is flown at there) or left out: "air" three times in four.
        ``options["gates"]`` is how many gates (left out: seven to ten).
        """
        opt = dict(options or {})
        if seed is not None:
            super(DroneEnv, self).reset(seed=seed)  # (seeds the dice the next lines use; the full reset follows)
        rng = self.np_random
        number = opt.pop("course", None)
        if number is None:
            number = seed if seed is not None else int(rng.integers(0, 1_000_000))
        gates = opt.pop("gates", None)
        if self._built != (number, gates, self.obstacles):
            self.course = rc.build(self.config.arena, number, gates)
            self.strewn = hurdles.strew(self.config.arena, self.course, number) if self.obstacles else hurdles.Strewn()
            self.line = rc.RaceLine(self.course, via=self.strewn.via)
            self.course_number = number
            self._built = (number, gates, self.obstacles)
        line = self.line
        self.race = rc.Race(self.course, self.laps)
        self.guide = rc.Guide(line, self.race)
        start = opt.pop("start", None) or ("air" if rng.uniform() < self.in_the_air else "pad")
        opt["obstacles"] = rc.frames(self.course) + self.strewn.boxes
        if start == "pad":
            x, y, bearing = rc.start_spot(self.course, line)
            opt.update(on_ground=(x, y), euler=(0.0, 0.0, bearing))
        else:
            along = float(rng.uniform(0.0, line.length))
            here, ahead = np.array(line.point(along)), np.array(line.point(along + 1.0))
            way = (ahead - here) / np.linalg.norm(ahead - here)
            speed = float(rng.uniform(0.3, 1.0)) * line.speed(along)
            opt.setdefault("position", tuple(float(c) for c in here + rng.uniform(-0.4, 0.4, 3)))
            opt.setdefault("velocity", tuple(float(c) for c in speed * way + rng.uniform(-0.5, 0.5, 3)))
            opt.setdefault("euler", (0.0, 0.0, math.atan2(way[1], way[0])))
            opt.setdefault("omega", (0.0, 0.0, 0.0))
            # The gate to fly through next is the one at the end of the stretch it is on, and the clock is running.
            marks = line.marks
            self.race.next = next((k for k, mark in enumerate(marks) if mark > along), 0)
            self.race.clock = self.race.lap_clock = 0.0
            self.guide.joined = True
        opt.setdefault("target", line.point(0.0))
        super().reset(seed=None, options=opt)
        for mover in self.strewn.movers:
            self.world.add_mover(mover)
        self._was = self.dyn.position
        self._lead(first=True)
        self.readings = self.sensors.read(self.dyn, self.world, self.waypoint, self.dt, rng)
        self._prev_distance = self.distance_to_waypoint()
        return self._observation(self.readings), self._info({})

    def step(self, action):
        if self.world.movers:
            self.world.move((self.steps + 1) * self.dt)
        return super().step(action)

    # ------------------------------------------------------------------ nothing of the other lessons' practice here
    def set_turning_practice(self, on: bool = True, share: float = 1.0) -> None:
        """Not in a race: the guide says where to look."""

    def set_landing_practice(self, share: float = 0.0) -> None:
        """Not in a race."""

    def set_terrain(self, style: str) -> None:
        """Not in a race: the course is the gates."""

    def set_spawn(self, radius: float | None = None, speed: float | None = None) -> None:
        """Not in a race: it begins on the line, or on the pad."""

    # ------------------------------------------------------------------ the guide
    def _lead(self, first: bool = False) -> None:
        now = self.dyn.position
        self._passed = False if first else self.race.update(self._was, now, self.dt)
        self._was = now
        before = self.guide.along
        carrot, pace = self.guide.update(now, math.sqrt(self.dyn.vx**2 + self.dyn.vy**2 + self.dyn.vz**2))
        # How much further round the line it has got in this step. (Round the end of the line, and from one
        # stretch to the next, the number jumps by a whole lap: take that out.)
        gained = (self.guide.along - before + 0.5 * self.line.length) % self.line.length - 0.5 * self.line.length
        self._gained = 0.0 if first or self.guide.missed else gained
        self.waypoint = carrot
        self.pace = pace
        if math.hypot(carrot[0] - now[0], carrot[1] - now[1]) > 0.5:
            self.heading = math.atan2(carrot[1] - now[1], carrot[0] - now[0])

    def _reward(self, throttle: np.ndarray) -> tuple[float, dict]:
        rw, dyn = self.config.reward, self.dyn
        # A racing drone flies nose first: its camera looks where it is going. Nothing about getting round
        # needs that (a quadcopter flies sideways as well as forwards), so it has to be paid for.
        yaw = dyn.euler[2]
        nose_off = 0.0 if self.heading is None else abs(math.atan2(math.sin(self.heading - yaw), math.cos(self.heading - yaw)))
        terms = {
            "progress": PROGRESS * self._gained,
            "gate": GATE if self._passed else 0.0,
            "off": -OFF * min(self.guide.off, OFF_MOST),
            "face": -FACE * nose_off,
            "spin": -rw.spin * math.sqrt(dyn.wx**2 + dyn.wy**2 + dyn.wz**2),
            "jerk": -rw.jerk * float(np.abs(throttle - self._prev_action).sum()),
            "crash": rw.crash if self.crash is not None else 0.0,
        }
        self._prev_distance = self.distance_to_waypoint()
        self._prev_yaw = dyn.euler[2]
        return float(sum(terms.values())), terms

    def _info(self, reward_terms: dict) -> dict:
        info = super()._info(reward_terms)
        race = self.race
        info["race"] = {
            "course": self.course_number,
            "next": race.next,
            "passed": race.passed,
            "lap": race.lap,
            "lap_times": list(race.lap_times),
            "clock": race.clock,
            "finished": race.finished,
            "off": self.guide.off,
            "missed": self.guide.missed,
        }
        return info
