"""The race: fly through the gates in order, three laps, against the clock.

    python play_manual.py --race                 # fly it yourself
    python play_manual.py --race --demo          # watch the racing pilot fly it
    python play_manual.py --race --demo --faster  # ...in a hurry: leaning up to 70 degrees, a fifth off the race
    python play_manual.py --race --demo --network    # watch the neural network fly it (checkpoints/lessons/10_faster.zip)

It is the delivery game's drone and the delivery game's keys (game.py), in the
huge room, with a course of gates instead of pads to land on (env/race.py).
The gate to fly through next is lit green and the one after it yellow. The
clock starts the first time the first gate is flown through, so there is no
hurry over the take-off. A lap is every gate in order; a gate missed has to
be gone back for. Three laps are a race.

Between the gates there are things to fly round, over, under and through, and
some of them move (env/hurdles.py): the O key takes them away and puts them
back, and ``--clear-track`` starts without. The racing pilot's line leads round
them.

Hitting anything ends the race: R puts the drone back on its pad to start
again, as often as you like. N is the next course.

F hands the controls to the racing pilot (controllers/racer.py): the flight
controller, leaning up to 55 degrees, chasing a point round the racing line
at the line's speed (P shows the line). It is there to be watched, and to be
beaten. In the faster mode (the T key, or ``--faster`` to start in it) it is
the racing pilot in a hurry: it leans as far
as its battery lets it, up to 70 degrees, and flies the line up to 1.4 times
as fast as the line says. With ``--network`` F hands them to a trained network instead
(``RaceGame.fly_with``): it is told what the racing pilot is told, a point to
fly at and a speed, and what it does with the four motors is its own.

The battery is a real one here (about a quarter of an hour of hovering, a
good deal less flat out): a race is over long before it is.
"""

from __future__ import annotations

import numpy as np

from controllers.racer import Racer
from env import EnvConfig, RaceEnv
from env.palette import TARGET, TEXT
from env.race import LAPS
from game import ACRO, AWARE, CRASH_REASONS, CRASHED, HOME_PAD, LANDED, PAD_RADIUS, RED, AutoPilot, Controls, Game

RACER = "RACER"  # how the drone is being flown while the racing pilot has it
RACING_NETWORK = "checkpoints/lessons/10_faster.zip"  # the trained network that races best: what --network alone means
NEXT_GATE, GATE_AFTER = TARGET, (235, 200, 70)  # the colours the next gate, and the one after it, are lit in
RACE_DRAIN = 1.0  # the battery runs down as a real one does
FLASH = 1.5  # s: how long "GATE 3" or a lap time stays on the screen


def clock(seconds: float | None) -> str:
    """A time for the screen: 12.34 s, or 1:02.34 past the minute. None: dashes."""
    if seconds is None:
        return "--.--"
    minutes, rest = divmod(seconds, 60.0)
    return f"{int(minutes)}:{rest:05.2f}" if minutes else f"{rest:.2f}"


class RaceGame(Game):
    def __init__(
        self,
        seed: int | None = None,
        noise: bool = True,
        mode: str = ACRO,
        laps: int = LAPS,
        drain: float | None = None,
        faster: bool = False,
        obstacles: bool = False,
    ):
        self.laps = laps
        self.with_obstacles = bool(obstacles)  # things to fly round between the gates (the O key)
        self.racer: Racer | None = None  # the racing pilot at the F key. In the faster mode: the one in a hurry
        self.flier = None  # another pilot for the F key (`fly_with`); None: the racing pilot
        self.best_lap: float | None = None  # the best lap flown on this course, by anyone, since the game began
        self.best_race: float | None = None  # ...and the best whole race
        super().__init__(
            seed, obstacles=0, noise=noise, mode=mode, drones=1,
            drain=RACE_DRAIN if drain is None else drain, knows=AWARE, room="huge", faster=faster,
        )  # fmt: skip

    def _simulator(self, config: EnvConfig) -> RaceEnv:
        return RaceEnv(config, laps=self.laps)

    def _new_autopilot(self) -> "RaceAutoPilot":
        self.racer = Racer(self.env.dyn, hurry=self.faster)
        return RaceAutoPilot(self)

    def set_faster(self, on: bool) -> None:
        """The faster mode (T) in a race: the racing pilot at the F key is the one in a hurry (controllers/racer.py).

        (And the EASY keys are twice as fast, as in the delivery game. A network at the F key flies as it
        was taught to, whatever the mode.) Switched while the racing pilot is flying, the other one takes
        over from where the drone is: it begins with nothing in its head, as it does at the F key.
        """
        super().set_faster(on)
        if self.racer is not None and self.racer.hurry != self.faster:
            self.racer = Racer(self.env.dyn, hurry=self.faster)
            if self._flying_as == RACER:
                self._flying_as = None  # (the new pilot starts afresh, on the next tick)

    def set_obstacles(self, on: bool) -> None:
        """The obstacles between the gates, on or off (O). It is another track then: back to the pad, and the best times start again."""
        if bool(on) != self.with_obstacles:
            self.with_obstacles = bool(on)
            self.best_lap = self.best_race = None
            self._line_up()

    def fly_with(self, pilot, name: str = "the neural network") -> None:
        """Give the F key to another pilot. ``None`` gives it back to the racing pilot.

        ``pilot`` is anything with ``reset()`` and ``act(observation, env)`` that answers with four
        throttles: ``evaluate.NetworkPilot``, for a trained network. It is shown what the network is shown
        in training (the simulator's own observation: the drone's picture and its telemetry), and what it
        answers goes to the motors as it is. Nothing of the flight controller is in between: this is the
        network flying, not a pilot being helped.
        """
        self.flier = pilot
        self.flier_name = name
        self._flying_as = None  # (whoever had the controls: the new one starts afresh)

    @property
    def wants_pictures(self) -> bool:
        """Does whoever flies at the F key look through the drone's camera? (A network does. The racing pilot does not.)"""
        return self.flier is not None

    # ------------------------------------------------------------------ starting and restarting
    def new_game(self, seed: int | None = None) -> None:
        """A new course, and the drone on its pad. With no number given: the next course (the first time, one at random)."""
        if seed is None:
            seed = int(np.random.default_rng().integers(100000)) if self.course is None else self.course + 1
        if seed != self.course:
            self.best_lap = self.best_race = None  # (those were another course's)
        self.course = seed
        self._line_up()

    def respawn(self) -> None:
        """Back on the pad, with a full battery, and the race starts again from nothing."""
        self._line_up()

    def _line_up(self) -> None:
        self.rng = np.random.default_rng(self.course)
        self.env.obstacles = self.with_obstacles
        self.env.reset(seed=self.course, options={"start": "pad", "charge": 1.0})
        self.home = (self.env.dyn.x, self.env.dyn.y)
        self.home_height = 0.0
        self.pad, self.pad_height = self.home, 0.0  # (there is nowhere to deliver to: the game's "pad" is its own)
        self.charger = None
        self.score = self.deliveries = 0
        self.drones = self.drones_per_game
        self.pad_time = 0.0
        self._stand()
        self.flights += 1
        self.say("", "", TEXT, 0.0)

    # ------------------------------------------------------------------ one tick
    def update(self, c: Controls) -> None:
        race = self.race
        laps, gates, stopped = race.lap, race.passed, self.state == CRASHED
        super().update(c)
        if stopped or race.passed == gates:
            return  # (nothing moved, or no gate was flown through on this tick)
        if race.lap > laps:  # round again: a lap done
            lap = race.lap_times[-1]
            self.best_lap = lap if self.best_lap is None else min(self.best_lap, lap)
            if race.finished is None:
                self.say(f"LAP {race.lap}   {clock(lap)}", f"{self.laps - race.lap} to go", TARGET, 2.0 * FLASH)
            else:
                self.best_race = race.finished if self.best_race is None else min(self.best_race, race.finished)
        elif race.passed == 1:
            self.say("GO", "the clock is running", TARGET, FLASH)
        elif race.finished is None:
            self.say("", f"gate {race.just_passed + 1} of {len(race.course)}", TARGET, FLASH)

    def _pilot(self, c: Controls):
        if not c.auto:
            return super()._pilot(c)
        # The racing pilot flies: straight to the motors, on the drone's own instruments.
        env = self.env
        if self._flying_as != RACER:
            self._flying_as = RACER
            self.racer.reset()
            if self.flier is not None:
                self.flier.reset()
        self._auto = True
        self._reckoned = [p + v * env.dt for p, v in zip(self._reckoned, env.readings.velocity)]
        if self.flier is not None:
            env.use_camera(True)  # (from the next tick on, if it was off: whoever draws the game is asked to keep it on)
            if hasattr(self.flier, "look"):
                self.flier.look(env.heading)  # nose the way it is going, as the racing pilot keeps its own
            return self.flier.act(env._observation(env.readings), env)
        return self.racer.act(env.readings, env.pace, env.dt)

    def _touch_down(self) -> None:
        self._stand()  # (nothing is scored for landing in a race, and the clock does not stop for it)

    def _crashed(self, lost_to: str | None = None) -> None:
        self.lost_to = lost_to
        self.state = CRASHED  # never "game over": a race can be started again as often as you like

    # ------------------------------------------------------------------ what the screen shows
    @property
    def race(self):
        return self.env.race

    def banner(self):
        race = self.race
        if self.state == CRASHED:
            reason = self.lost_to or self.env.crash
            return f"CRASHED: {CRASH_REASONS.get(reason, reason)}", "press R to start the race again", RED
        if race.finished is not None:
            best = f"best lap {clock(race.best_lap)}"
            return f"FINISHED   {clock(race.finished)}", f"{best}   -   R to race again, N for the next course", TARGET
        if self._message_left > 0.0:
            return self.message
        if self.state == LANDED:
            if race.clock is None:
                return None, "hold SPACE to take off. The clock starts at the first gate (the green one)", TEXT
            return None, "LANDED: the clock is still running", TEXT
        if race.clock is None:
            return None, "fly through the green gate to start the clock", TEXT
        return None, None, TEXT

    @property
    def pads_drawn(self) -> list[tuple]:
        return [(*self.home, PAD_RADIUS, HOME_PAD, self.home_height)]

    @property
    def beacon(self) -> None:
        return None  # (the gate to fly through is lit up instead)

    @property
    def aim(self) -> tuple[float, float, float]:
        return self.race.gate.centre

    aim_name = "NEXT GATE"

    @property
    def status(self) -> tuple[str, str, str, str]:
        race = self.race
        lap = min(race.lap + 1, self.laps)
        return (
            f"TIME {clock(race.finished if race.finished is not None else race.clock)}",
            f"LAP {lap}/{self.laps}   {clock(race.lap_clock if race.running else None)}",
            f"GATE {race.next + 1}/{len(race.course)}",
            f"BEST LAP {clock(self.best_lap)}",
        )

    @property
    def course_note(self) -> str:
        count = len(self.env.strewn.kinds)
        between = f", {count} obstacle{'' if count == 1 else 's'} (O)" if self.with_obstacles else ", a clear track (O: obstacles)"
        return f"race course {self.course}: {len(self.race.course)} gates, {self.laps} laps{between}"

    @property
    def gates_drawn(self) -> list[tuple]:
        race = self.race
        if race.finished is not None:
            return []
        course = race.course
        gate, after = course[race.next], course[(race.next + 1) % len(course)]
        return [
            (*gate.centre, gate.facing, gate.width, gate.height, NEXT_GATE),
            (*after.centre, after.facing, after.width, after.height, GATE_AFTER),
        ]

    @property
    def auto_note(self) -> str:
        if self.flier is not None:
            return f"AUTOPILOT: {self.flier_name}"
        return "AUTOPILOT: the racing pilot, in a hurry" if self.faster else "AUTOPILOT: the racing pilot"

    @property
    def faster_note(self) -> str | None:
        if not self.faster:
            return None
        if self.flier is not None:
            return f"FASTER MODE (T): the easy keys, not {self.flier_name}"  # (which flies as it was taught to)
        return "FASTER MODE (T): the easy keys and the racing pilot"


class RaceAutoPilot(AutoPilot):
    """The racing pilot, where the delivery game has its planner: it has no keys to press.

    What it "presses" is only that the computer is flying (and SPACE, which
    is what takes off). The game then hands the motors to the racing pilot
    itself (``RaceGame._pilot``).
    """

    def __init__(self, game: "RaceGame"):
        super().__init__(game)
        self._drawn_of, self._drawn = None, []  # the racing line as it is drawn, and the line that is of

    def controls(self) -> Controls:
        return Controls(auto=True, up=1.0)

    def refresh(self, flying: bool = False) -> None:
        """(Nothing to plan: the racing line is the course's own.)"""

    @property
    def path(self) -> list:
        """The racing line, for drawing: once round, and back to where it began. (The same list until the course changes.)"""
        line = self.game.env.line
        if line is None:
            return []
        if self._drawn_of is not line:
            step = max(1, int(round(2.0 / line.spacing)))
            points = [tuple(float(c) for c in p) for p in line.points[::step]]
            self._drawn_of, self._drawn = line, points + points[:1]
        return self._drawn

    @property
    def mapper(self):
        return None

    @property
    def feeling(self) -> bool:
        return False

    @property
    def lost(self) -> bool:
        return False

    @property
    def set_down(self) -> bool:
        return False
