"""The delivery game's rules: taking off, landing, scoring, crashing, charging, and the autopilot.

Nothing in here knows about the keyboard, the mouse or the screen, and nothing in here needs pygame. The same
rules are driven by the game's window (play_manual.py), by the tests, and by the version of the game that plays
in a web browser (web_game.py).

``Game`` is one game: a room, a drone, the pads, the score. Each tick it is handed a ``Controls`` (what the pilot
is asking for) and flies the drone through the flight controller. ``AutoPilot`` is the computer's own pilot: it
produces a ``Controls`` each tick from what it is allowed to know.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from controllers import FlightController, Navigator, PathFollower
from controllers.wayfinder import Memory, Senses, Wayfinder
from env import DroneEnv, EnvConfig, terrain
from env.camera import CameraParams
from env.drone_env import CHARGER_RADIUS, MAGNIFY, ROOMS
from env.dynamics import BatteryParams
from env.palette import CHARGER, TARGET, TEXT
from env.pathfinder import Map
from env.perception_mapper import Mapper
from env.rotations import rotate
from env.sensors import SensorNoise
from env.terrain import PLACES, STYLES
from missions import BLUE, DELIVERY, LOAD, MISSIONS, MissionControl, Searcher

EASY, SPORT, ACRO, MANUAL = "EASY", "SPORT", "ACRO", "MANUAL"
MODE_NOTES = {
    EASY: "EASY: levels itself, holds",  # kept short: the compass is just to the right
    SPORT: "SPORT: levels itself",
    ACRO: "FPV: any angle, no levelling",
    MANUAL: "MANUAL: NO STABILISATION",
}
LANDED, FLYING, CRASHED, GAME_OVER = "LANDED", "FLYING", "CRASHED", "GAME OVER"
# What the autopilot is allowed to know (the I key).
AWARE, OWN_MAP, SENSORS = "AWARE", "OWN MAP", "SENSORS"
KNOWS = (AWARE, OWN_MAP, SENSORS)  # the order the I key goes round them in
TOLD_FOR = 4.0  # s: how long the line saying what the autopilot may know stays up after I is pressed
KNOWS_NOTES = {
    AWARE: "FULLY AWARE: has the whole map, and the exact state",
    OWN_MAP: "OWN MAP: maps the room with its camera, and plans on that",
    SENSORS: "SENSORS ONLY: no map, no planner, just which way the pad is",
}
KNOWS_WORDS = {"everything": AWARE, "map": OWN_MAP, "sensors": SENSORS}  # what --knows calls them

EASY_SPEED = 2.5  # m/s at a held key
FAR_SPEED = 6.0  # m/s at a held key in a room whose course is built larger than life (the huge one)
FAR_CLIMB = 3.0  # m/s: and how fast it climbs and comes down there
EASY_ACCEL = 8.0  # m/s^2: how quickly the speed you ask for builds up, so the drone does not lurch
CLIMB_RATE = 1.5  # m/s, up and down
GENTLE_DESCENT = 0.35  # m/s: in easy mode the descent slows to this as the legs reach the floor
STILL = 0.06  # m/s: slower than this (once the jitter is averaged out) counts as stopped...
SETTLED = 0.4  # m/s^2: ...as long as it is also speeding up or slowing down by less than this...
CALM = 0.2  # s: ...and has been like that for this long
STEADY = 0.1  # s: the measured speed and position are averaged over about this long
COAST = 0.35  # s: a drone still moving at v when it is told to stay rolls on about v * COAST
GIVE_UP = 1.5  # s: if it has not stopped this long after the keys were let go, stay where it is anyway
SPORT_LEAN = math.radians(25.0)  # sport mode: lean angle at a held key
FAR_LEAN = math.radians(50.0)  # ...and in the huge room, where there is the space to use it
TURN_RATE = math.radians(110.0)  # rad/s, with Q or E held
TURN_ACCEL = math.radians(500.0)  # rad/s^2: how quickly a turn from the keys starts and stops
MOUSE_TURN = 0.15  # degrees of turn per pixel the mouse moves
MAX_LEAD = math.radians(150.0)  # the heading you ask for can be at most this far ahead of where the drone points
MANUAL_IDLE = 0.35  # manual mode: below this throttle a drone on the floor counts as landed
# FPV (acro): the keys and the mouse ask for a spin about the drone's own axes, and nothing levels it.
ACRO_RATE = math.radians(400.0)  # rad/s: roll (A/D) and pitch (W/S) at a held key: a full flip in under a second
ACRO_TURN = math.radians(220.0)  # rad/s: turning, with Q or E held
ACRO_ACCEL = math.radians(3000.0)  # rad/s^2: how quickly a key's spin builds up and dies away (a tap is a nudge)
ACRO_THROTTLE = 6.0  # per second: how quickly SPACE and SHIFT take hold, and let go
ACRO_IDLE = 0.08  # the least the rotors push, as a share of the drone's weight (SHIFT held, or upside down)
ACRO_LOOK_UP = math.radians(25.0)  # FPV: first person looks this far up from the nose (a racing drone's camera is tilted so)
# The faster mode (T). Flown the EASY way, by the pilot or by the autopilot, the drone may go this many times as fast...
FASTER = 2.0
FASTER_LEAN = math.radians(55.0)  # ...leaning this far for it (as far as the racing pilot leans) and not the usual 30 degrees...
FASTER_SPARE = 1.1  # ...but no further than its battery can hold it up at, with this much thrust in hand
FASTER_BRAKE = 4.0  # m/s^2: the autopilot is back at its usual speed for every corner of its path, braking this hard at most
FASTER_LAG = 0.5  # s: ...reckoned from where it will be this much later (its speed runs that far behind what is asked)
FASTER_ON_PATH = 0.25  # m (in a room built life size): the autopilot only hurries while it is this near its path...
FASTER_STRAYED = 0.6  # m: ...and in no room further off than this (0.8 m off, it plans again from where it is)...
FASTER_SLOWED = 1.12  # ...which it does not do in a hurry: only once it is back at this much of its usual cruising speed
FASTER_ACROSS = 0.25  # ...and moving across it no faster than this much of its usual cruising speed...
FASTER_NOSE = math.radians(20.0)  # ...and with its nose no further than this from the way the path goes
FASTER_AHEAD = 1.0  # s: in a hurry it flies at a point this far ahead on its path (at least as far as the carrot is)
FASTER_GAIN = 1.5  # m/s: ...and asks for no more than this much above the speed it has: it gathers speed, it does not lurch
FASTER_CLIMB = 0.8  # up and down it goes as it always does: it flies no faster than lets it keep up with its path at this much of that
MOUSE_PITCH = 0.15  # degrees of pitch per pixel the mouse moves forward or back (FPV only)

PAD_RADIUS = 0.5  # m
ROOF_SHARE = 0.4  # this share of the pads is put up on a roof, in a room that has a roof big enough
HEADROOM = 1.6  # m of clear air a pad needs above it
ON_LEVEL = 0.15  # m: standing within this of a pad's own height counts as standing on it
DRAIN = 6.0  # the game's battery runs down this many times faster than a real one: about 2.5 minutes of flying
FAR_DRAIN = 3.0  # ...and in the huge room this many: about five minutes. Everything is four times as far away there
LOW_BATTERY = 0.25  # below this the pilot is told to go and charge
HOME_PAD = (110, 124, 150)
RED = (255, 96, 96)
MOTORS_OFF = np.zeros(4, dtype=np.float32)
CRASH_REASONS = {
    "boundary": "hit a wall",
    "obstacle": "hit an obstacle",
    "flip": "flipped over",
    "ground": "a propeller hit the floor",
    "hard landing": "landed too hard",
    "battery": "the battery ran out",
}


@dataclass
class Controls:
    """What the pilot is asking for. Each number runs from -1 to 1; 0 means "key not pressed"."""

    forward: float = 0.0  # +1 forward (W), -1 back (S)
    right: float = 0.0  # +1 right (D), -1 left (A)
    up: float = 0.0  # +1 climb (SPACE), -1 descend (SHIFT)
    turn: float = 0.0  # +1 turn left (Q), -1 turn right (E)
    turn_by: float = 0.0  # an extra turn this tick, in radians (+ = left). This is what moving the mouse gives
    pitch_by: float = 0.0  # FPV only: an extra pitch this tick, in radians (+ = nose down). The mouse, pushed forward
    auto: bool = False  # these come from the autopilot: fly them the EASY way, whatever mode the pilot has chosen
    speed: float | None = None  # the autopilot in a hurry: fly this fast (m/s) the way the sticks point, however far they are pushed


class Game:
    SHUT_IN = 12  # levelled sites of one kind that may turn out to have no way to them, before another kind is tried

    def __init__(
        self,
        seed: int | None = None,
        obstacles: int = 4,
        noise: bool = True,
        mode: str = EASY,
        drones: int = 3,
        terrain: str = "scatter",
        drain: float | None = None,
        knows: str = AWARE,
        room: str = "small",
        kinds: tuple[str, ...] = STYLES,
        faster: bool = False,
        mission: str | None = None,
    ):
        """``mission``: what there is to do, by name (missions.py: MISSIONS). Left out: the plain delivery game."""
        self.faster = bool(faster)  # the faster mode (T, set_faster): the EASY way flies twice as fast, leaning further
        # A room whose course is built larger than life (the huge one: four times) is flown faster, and
        # planned in bigger cubes that keep further from everything: there is the room for it, and at
        # that speed the need. The camera sees that much further too. Everything else is life size:
        # the drone, the pads, how gently it has to land.
        self.scale = scale = MAGNIFY.get(room, 1.0)
        self.cell = 0.25 * scale  # m: the planner's cubes
        self.margin = 0.5 if scale == 1.0 else 0.375 * scale  # m: how far the planner keeps from everything
        self.easy_speed = EASY_SPEED if scale == 1.0 else FAR_SPEED  # m/s at a held key, flown the EASY way
        # Where a pad may go. The pad is life size in every room, but the room round it is not: the huge room's
        # course is four times larger than life, and the autopilots that feel or map their way keep four times
        # as far from things there. A pad as close to a wall as the small rooms allow would be closer than they
        # will go (they hung about beside it, or came down on the edge of whatever stood next to it). So these
        # lengths grow with the room.
        self.pad_clear = scale * (PAD_RADIUS + 0.45)  # m from a pad's middle to anything on, or low over, its floor
        self.pad_edge = scale * (PAD_RADIUS + 0.4)  # ...to a wall of the room
        self.pad_inset = scale * (PAD_RADIUS + 0.1)  # ...to the edge of the roof it is on (the whole pad, and a little)
        self.pad_apart = scale * (2 * PAD_RADIUS + 0.5)  # ...to the middle of the charging station
        self.headroom = scale * HEADROOM  # m of clear air a pad needs above it
        self.low_over = scale * 1.6  # m: something whose underside is lower than this is "low over" the floor
        self.short_hop = scale * 1.2  # m: the least a new pad is from the old one, in a room too full for better
        self.climb_rate = CLIMB_RATE if scale == 1.0 else FAR_CLIMB  # m/s, up and down
        self.sport_lean = SPORT_LEAN if scale == 1.0 else FAR_LEAN  # rad: the lean at a held key, flown the SPORT way
        if drain is None:  # how many times faster than a real battery this one runs down
            drain = DRAIN if scale == 1.0 else FAR_DRAIN
        config = EnvConfig(
            arena=ROOMS[room],  # "small": 8 x 6 x 4 m, where the networks practise; "big": 16 x 12 x 5 m; "huge": 80 x 60 x 20 m
            terrain_magnify=scale,
            camera=CameraParams(max_range=CameraParams().max_range * scale),
            num_obstacles=obstacles,
            terrain=terrain,  # what the course is made of (see env/terrain.py)
            terrain_kinds=kinds,  # what "any" picks from
            noise=SensorNoise() if noise else SensorNoise.none(),
            episode_seconds=1e9,  # no time limit when a human is flying
            landing=True,  # the legs can stand on the floor
            flips=True,  # upside down is not a crash until something is hit (FPV flying goes right over)
            battery=BatteryParams(drain_scale=drain),  # a small battery, so that charging matters
        )
        self.env = self._simulator(config)
        self.controller = FlightController.for_drone(self.env.dyn)
        self._usual_lean = self.controller.gains.max_tilt  # rad: how far the EASY way leans when it is not in a hurry
        self._forget()
        self.mode = mode  # how the pilot has chosen to fly
        self.knows = knows  # what the autopilot is allowed to know: AWARE, OWN_MAP or SENSORS
        self.flights = 0  # how many times a drone has been stood on a pad (a new game, or R)
        self._reckoned = [0.0, 0.0, 0.0]  # m: where the drone is by dead reckoning (its own speed, added up)
        self._fix = True  # is the position fix being used to stay in place? (not when kept to SENSORS)
        self._flying_as: str | None = None  # how the drone is being flown right now: EASY whenever the autopilot has it
        self._auto = False  # did the autopilot fly the last tick?
        self.drones_per_game = drones
        self.best = 0
        self.course: int | None = None  # the number that names the room being flown
        self.charger: tuple[float, float] | None = None  # where the charging station is (always on the floor)
        self.pad_height = self.home_height = 0.0  # m: how high each pad is. 0 = on the floor, otherwise up on a roof
        self.lost_to: str | None = None  # why the last drone was lost, when it was not a crash into something
        self._ways = None  # the planner's map of the room, and everywhere that can be flown to from the pads
        self._ways_for = None  # ...and the room those are of
        self._sites: list[tuple[float, float]] = []  # where on the floor of this room pads have been
        self._building = False  # is the room still being built? (only then may things be cleared away for a pad)
        self.tasks: MissionControl | None = None  # the referee of the missions. None: from pad to pad, the plain game
        if mission not in (None, DELIVERY):
            self.tasks = MissionControl(self, mission)
        self.autopilot = self._new_autopilot()
        self.new_game(seed)

    def _simulator(self, config: EnvConfig) -> DroneEnv:
        """The simulator the game is played in. (A race has one of its own: race_game.py.)"""
        return DroneEnv(config)

    def _new_autopilot(self) -> "AutoPilot":
        return AutoPilot(self)

    # ------------------------------------------------------------------ what the screen shows of the game
    @property
    def pads_drawn(self) -> list[tuple]:
        """The pads to draw: ``(x, y, radius, colour, height)`` each. The drone's own, and the one to land on."""
        home = (*self.home, PAD_RADIUS, HOME_PAD, self.home_height)
        if self.tasks is not None and not self.tasks.landing:
            return [home]  # (there is nothing to land on just now, or it has yet to be found)
        shade = BLUE if self.tasks is not None and self.tasks.step.kind == LOAD else TARGET
        return [home, (*self.pad, PAD_RADIUS, shade, self.pad_height)]

    @property
    def beacon(self) -> tuple[float, float, float] | None:
        """Where the column of light stands: on the pad to land on. None: there is none to land on just now."""
        return None if self.tasks is not None and not self.tasks.landing else (*self.pad, self.pad_height)

    @property
    def aim(self) -> tuple[float, float, float] | None:
        """What the compass marker and the panel's "TO ..." point at. None: the simulator's own waypoint (the pad)."""
        return None

    @property
    def aim_name(self) -> str:
        """What that is called on the panel."""
        return "LANDING PAD" if self.tasks is None else self.tasks.aim_name

    @property
    def signal(self) -> float | None:
        """How strong a lost beacon's radio is, 0 to 1. None: there is none to look for (and the instruments point at something)."""
        return None if self.tasks is None else self.tasks.signal

    @property
    def mission(self) -> str:
        """What there is to do, by name (missions.py: MISSIONS)."""
        return DELIVERY if self.tasks is None else self.tasks.asked

    @property
    def mission_note(self) -> str | None:
        """A line for the screen: how the mission stands, and what to do now. None: the plain game."""
        return None if self.tasks is None else self.tasks.note

    @property
    def parcels(self) -> int:
        """How many parcels are slung under the drone."""
        return 0 if self.tasks is None else len(self.tasks.loads)

    @property
    def status(self) -> tuple[str, str, str, str]:
        """The four lines at the top right."""
        battery = f"BATTERY {round(100 * max(0.0, self.env.dyn.charge))}%"
        return f"SCORE {self.score}", f"DRONES {self.drones}", battery, f"BEST {self.best}"

    @property
    def course_note(self) -> str:
        """One line about the room being flown."""
        return f"course {self.course} ({self.env.terrain_built})"

    @property
    def gates_drawn(self) -> list[tuple]:
        """Openings to light up: ``(x, y, z, facing, width, height, colour)`` each. A race has gates, and a mission may have rings."""
        return [] if self.tasks is None else self.tasks.lit

    @property
    def auto_note(self) -> str:
        """The screen's first line while the autopilot has the controls."""
        if self.faster and self.knows == AWARE:
            return "AUTOPILOT: flies the easy way, in a hurry"
        return "AUTOPILOT: flies the easy way"

    @property
    def faster_note(self) -> str | None:
        """A line for the screen while the faster mode is on. None: it is off."""
        if not self.faster:
            return None
        if self.knows != AWARE:
            return "FASTER MODE (T): the easy keys, not this autopilot"  # (it hurries only when it knows the whole room)
        return "FASTER MODE (T): the easy keys and the autopilot"

    wants_pictures = False  # does whoever flies at the F key look through the camera, whatever it knows? (race_game.py)

    # ------------------------------------------------------------------ starting and restarting
    def new_game(self, seed: int | None = None) -> None:
        """A new room, a full set of drones, and the score back to zero.

        Every room has a number, ``course``. The same number always builds the
        same room, with its pads and its charging station in the same places.
        With no number given, the next game is the next course (or, the first
        time, one picked at random).
        """
        if seed is None:
            seed = int(np.random.default_rng().integers(100000)) if self.course is None else self.course + 1
        self.course = seed
        if self.tasks is not None:
            self.tasks.unload()
        self.rng = np.random.default_rng(seed)
        self.score = 0
        self.deliveries = 0
        self.drones = self.drones_per_game
        self.charger = None
        self.env.set_charger(None)
        self.env.reset(seed=seed, options={"on_ground": True})
        self.home = (self.env.dyn.x, self.env.dyn.y)  # the pad the drone is standing on
        self.home_height = 0.0
        self._sites = [self.home]
        # Which pads go up on a roof is decided by dice of their own, so the
        # pads on the floor fall where they would have fallen without any roofs.
        self._roof_dice = np.random.default_rng([int(seed), 78])
        self._building = True
        self._choose_pad()
        self._choose_charger()
        self._building = False
        self._stand()
        self.flights += 1
        self.say("", "", TEXT, 0.0)
        if self.tasks is not None:
            self.tasks.start()

    def next_mission(self) -> None:
        """The J key: the same course, with the next sort of thing to do there (missions.py: MISSIONS)."""
        asked = MISSIONS[(MISSIONS.index(self.mission) + 1) % len(MISSIONS)]
        if self.tasks is not None:
            self.tasks.unload()
        self.tasks = None if asked == DELIVERY else MissionControl(self, asked)
        self.new_game(self.course)

    @property
    def place(self) -> str:
        """What kind of course was asked for: "any", or one kind by name (env/terrain.py)."""
        return self.env.terrain

    def next_place(self) -> None:
        """The G key: the same course number built as the next of the six places (env/terrain.py: PLACES), and then "any" again."""
        round_and_round = ("any",) + PLACES
        at = round_and_round.index(self.place) if self.place in round_and_round else 0
        self.env.set_terrain(round_and_round[(at + 1) % len(round_and_round)])
        self.new_game(self.course)

    def respawn(self) -> None:
        """Put the drone back on its home pad, in the same room. After the last crash this starts a new game."""
        if self.state == GAME_OVER:
            self.new_game()
            return
        room, built = self.env.world.boxes(), self.env.terrain_built
        # The next drone comes with a full battery. The same drone, put back on its pad, has the battery it had:
        # R is not a charging station (and a drone falling with a flat battery is not saved by it).
        charge = 1.0 if self.state == CRASHED else self.env.dyn.charge
        self.env.reset(
            options={
                "on_ground": (*self.home, self.home_height), "obstacles": room, "target": (*self.pad, self.pad_height),
                "charge": charge,
            }  # fmt: skip
        )
        self.env.terrain_built = built  # (the room is the one that was built, not a new one of no kind)
        self.pad_time = 0.0  # the clock for a quick delivery starts again from the pad
        self._stand()
        self.flights += 1
        self.say("", "", TEXT, 0.0)
        if self.tasks is not None:
            self.tasks.again()

    def set_mode(self, mode: str) -> None:
        """Choose how the pilot flies. While the autopilot is flying, the change waits until the pilot takes over."""
        if mode == self.mode:
            return
        self.mode = mode
        if not self._auto:
            self._fly_as(mode)

    def set_faster(self, on: bool) -> None:
        """The faster mode, on or off (the T key).

        Flown the EASY way, a held key is then twice the usual speed, and the drone may lean as far as the
        racing pilot does to get there and to stop again (``lean_in_a_hurry``). The autopilot, which flies
        the EASY way, hurries along the straight stretches of its path and is back at its usual speed for
        every corner and for the end (``AutoPilot.hurried``): only when it knows the whole room. Flown the
        SPORT or the FPV way nothing changes: those are already as fast as they are leant.
        """
        self.faster = bool(on)

    def lean_in_a_hurry(self, volts: float) -> float:
        """How far the EASY way may lean in the faster mode (rad), on a battery at ``volts``.

        As far as the racing pilot leans, 55 degrees, on a battery that can hold the drone up at that lean
        with a tenth of its thrust in hand. Leaning 55 degrees takes 1.74 times the drone's weight to hold
        its height, and a battery that is running down cannot push that hard for long (working hard, the
        rotors push 2.3 times the drone's weight on a full battery and 1.6 times on one a fifth full):
        leant further than its thrust allows, the drone sinks. So the lean comes down with the voltage,
        to 47 degrees on a battery a fifth full, and never below the usual 30 degrees.
        """
        c = self.controller
        thrust = 4.0 * c.max_thrust * (volts / c.full_voltage) ** 2
        holds = math.acos(min(1.0, FASTER_SPARE * c.mass * c.gravity / max(1e-9, thrust)))
        return min(FASTER_LEAN, max(self._usual_lean, holds))

    def _fly_as(self, mode: str) -> None:
        """Change the way the drone is being flown, in mid-air if need be: nothing is carried over from the old way."""
        self._flying_as = mode
        self.controller.reset()
        self.throttle = sum(self.env.dyn.n) / 4  # manual mode carries on from the power the motors have now
        self._forget(self.env.readings.velocity)

    def _forget(self, speed=(0.0, 0.0, 0.0)) -> None:
        """Clear everything the pilot remembers from one moment to the next."""
        self._speed = list(speed)  # m/s: the speed being asked for, after smoothing
        self._key_turn = 0.0  # rad/s: the turn the keys are asking for, after smoothing
        self._spin = [0.0, 0.0, 0.0]  # rad/s: FPV: the roll, pitch and turn the keys are asking for, after smoothing
        self._lift = 0.0  # FPV: how far SPACE (+) or SHIFT (-) has taken hold, -1 to 1
        self._hurried = False  # the faster mode: the autopilot has hurried, and is not back at a usual speed yet
        self._stay_xy: tuple[float, float] | None = None  # the spot on the map to stay over, once stopped
        self._stay_z: float | None = None  # the height to stay at, once stopped
        self._free_xy = self._free_z = 0.0  # s: how long ago the keys were let go
        self._calm_xy = self._calm_z = 0.0  # s: how long the drone has been still since then
        self._seen_v: list[float] | None = None  # measured speed, with the jitter averaged out
        self._seen_p: list[float] | None = None  # measured position, likewise
        self._seen_a: list[float] | None = None  # measured acceleration, likewise

    def say(self, banner: str, note: str, colour, seconds: float) -> None:
        self.message = (banner, note, colour)
        self._message_left = seconds

    # ------------------------------------------------------------------ one tick of the game (1/60 s)
    def update(self, c: Controls) -> None:
        env, dt = self.env, self.env.dt
        self._message_left -= dt
        if self.state in (CRASHED, GAME_OVER):
            return  # nothing moves until the pilot presses R

        if self.state == LANDED:
            if c.up > 0.0 and env.dyn.charge > 0.0:
                self._take_off()
            else:
                was_charging = env.charging
                env.step(MOTORS_OFF)  # the world carries on, with the drone standing in it
                if env.crash is not None:
                    # Standing is not being safe: a drone that topples, or is knocked into something, is lost.
                    # (This used not to be looked at. One that tipped off the edge of a wall hung inside
                    # the wall, upside down, and the screen went on saying LANDED.)
                    self._crashed()
                    return
                if was_charging and not env.charging and env.on_charger:
                    self.say("FULLY CHARGED", "hold SPACE to take off", CHARGER, 3.0)
                    self.autopilot.to_charger = False  # (whoever flew it here: the autopilot has nothing to charge for now)
                elif env.dyn.charge <= 0.0 and not env.on_charger:
                    self._crashed("battery")  # stranded: it cannot take off again
                return

        env.step(np.array(self._pilot(c), dtype=np.float32))
        self.pad_time += dt
        flat = env.dyn.charge <= 0.0  # the motors have stopped
        if env.crash is not None:
            self._crashed("battery" if flat else None)
            return
        if env.dyn.feet_on_ground == 0:
            self._flown = True
        if env.touchdown_speed is not None:
            self._touchdown = max(self._touchdown, env.touchdown_speed)
        if self.tasks is not None:
            self.tasks.tick(dt)

        # Landing: the legs are on the floor, the drone has stopped, and the
        # pilot is not asking to climb. After a moment the motors are cut.
        settling = self.throttle < MANUAL_IDLE if self._flying_as == MANUAL else c.up <= 0.0
        # All four feet have to be over the same ground. With one past the edge of a roof the motors are not
        # cut: the drone would tip over the edge. (With a flat battery there are no motors left to cut.)
        if env.landed and ((settling and self.standing_square) or flat):
            self._on_floor += dt
            if self._on_floor >= 0.2:
                self._touch_down()
        else:
            self._on_floor = 0.0

    @property
    def standing_square(self) -> bool:
        """Is the ground under all four feet the same height: the floor, or one roof (not half on, half off)?"""
        return len(set(self.env.dyn.support)) == 1

    def knock(self) -> None:
        """A shove and a spin, to see the flight controller recover."""
        if self.state == FLYING:
            rng = self.rng
            self.env.dyn.apply_impulse(dv=rng.uniform(-1.5, 1.5, 3) * (1, 1, 0.4), domega=rng.uniform(-4.0, 4.0, 3))

    def banner(self) -> tuple[str | None, str | None, tuple[int, int, int]]:
        """The big message for the middle of the screen: (headline, smaller line under it, colour)."""
        reason = self.lost_to or self.env.crash
        reason = CRASH_REASONS.get(reason, reason)
        battery = round(100 * max(0.0, self.env.dyn.charge))
        if self.state == CRASHED:
            left = "1 drone left" if self.drones == 1 else f"{self.drones} drones left"
            return f"CRASHED: {reason}", f"press R for the next drone  ({left})", RED
        if self.state == GAME_OVER:
            return f"GAME OVER   score {self.score}", f"{reason}  -  press R or N for a new game", RED
        if self._message_left > 0.0:
            return self.message
        if self.state == LANDED:
            if self.env.charging:
                return f"CHARGING  {battery}%", "stay on the pad until it is full", CHARGER
            roof = ", up on the roof" if self.pad_height > 0.0 else ""
            if self.tasks is not None:
                return None, f"hold SPACE to take off: {self.tasks.instruction}{roof if self.tasks.landing else ''}", TEXT
            return None, f"hold SPACE to take off, then land on the green pad{roof}", TEXT
        if self.env.dyn.feet_on_ground > 0 and not self.standing_square:
            return None, "a foot is past the edge: it cannot stand here", RED
        if self.charger is not None and self.env.dyn.charge < LOW_BATTERY:
            return None, f"BATTERY LOW ({battery}%): land on the yellow charging station", RED
        return None, None, TEXT

    @property
    def reckoned(self) -> tuple[float, float, float]:
        """Where the drone is by dead reckoning: the flow sensor's speed, added up since the game began."""
        return tuple(self._reckoned)

    def measured_position(self) -> tuple[float, float, float]:
        """Where the drone's own position sensor says it is."""
        way = self.env.readings.to_waypoint
        return tuple(w - t for w, t in zip(self.env.waypoint, way))

    def set_knows(self, knows: str) -> None:
        """Choose what the autopilot is allowed to know: AWARE, OWN_MAP or SENSORS. It starts afresh at its next tick."""
        self.knows = knows

    def position(self, aware: bool) -> tuple[float, float, float]:
        """Where the drone is: exactly (``aware``), or as far as its own position sensor can tell."""
        return tuple(self.env.dyn.position) if aware else self.measured_position()

    # ------------------------------------------------------------------ flying
    def _pilot(self, c: Controls):
        """Turn what the pilot is asking for into four motor throttles."""
        env, dt = self.env, self.env.dt
        # The autopilot steers by saying how fast to go, so what it "presses" is
        # always flown the EASY way. Flown the SPORT way, a held key means "lean
        # this far", nothing brakes when the key is eased off, and the autopilot
        # sails into the first wall. The pilot's own mode comes back when they
        # take over.
        self._auto = c.auto
        mode = EASY if c.auto else self.mode
        if self._flying_as is None:  # the first tick after a take-off: nothing to carry over yet
            self._flying_as = mode
        elif mode != self._flying_as:
            self._fly_as(mode)
        # A fully aware autopilot is handed the simulator's own numbers. A pilot at
        # the keys, and an autopilot kept to its sensors, fly on what the instruments say.
        aware = c.auto and self.knows == AWARE
        s = env.exact_readings() if aware else env.readings
        # Kept to SENSORS the autopilot has no position fix either: staying in
        # place is done by dead reckoning, adding up the speed the optical flow
        # reports. (That is kept going all the time, so it is there when wanted.)
        self._reckoned = [p + v * dt for p, v in zip(self._reckoned, env.readings.velocity)]
        fix = not (c.auto and self.knows == SENSORS)
        if fix != self._fix:  # the two do not agree about where "here" is: let go of the place being held
            self._fix, self._stay_xy, self._stay_z, self._seen_p = fix, None, None, None
        turn = self._turn_rate(c, s.euler[2], dt)
        if mode != EASY:  # (the faster mode's further lean is the EASY way's alone: nothing of it is left behind)
            self.controller.gains.max_tilt, self._hurried = self._usual_lean, False
        if mode == MANUAL:
            # No flight controller at all. SPACE and SHIFT move the throttle
            # (it stays where you leave it); the other keys speed up some motors
            # and slow down others.
            self.throttle = min(1.0, max(0.0, self.throttle + 0.5 * c.up * dt))
            return [
                self.throttle
                - 0.035 * c.forward * math.copysign(1, rotor.x)  # nose down: front motors slow, rear speed up
                + 0.035 * c.right * math.copysign(1, rotor.y)  # roll right: left motors speed up
                - 0.060 * max(-1.5, min(1.5, turn / TURN_RATE)) * rotor.spin  # turn left: speed up the clockwise pair
                for rotor in env.dyn.airframe.rotors
            ]
        if mode == ACRO:
            return self._fly_acro(c, s, dt)
        if mode == SPORT:
            climb = self.climb_rate * c.up
            lean = self.sport_lean
            return self.controller.fly_tilt(s, lean * c.right, lean * c.forward, climb, turn, dt, most=lean)

        # EASY: the keys ask for a speed, measured from where the nose points.
        push = max(1.0, math.hypot(c.forward, c.right))  # two keys at once must not be faster than one
        # The faster mode: a held key is twice the speed, and the drone may lean further for it. The autopilot
        # says for itself how fast it wants to go (``speed``: only on the straight stretches of its path).
        # Once it has hurried, the autopilot keeps the further lean until it is back at a speed the usual way
        # flies at: it is what it brakes with, when the hurry ends with the drone still going fast.
        if c.auto:
            hurrying = self.faster and c.speed is not None
            self._hurried = hurrying or (self._hurried and math.hypot(s.velocity[0], s.velocity[1]) > self.easy_speed)
        else:
            hurrying, self._hurried = False, False
        leans_far = self._hurried if c.auto else self.faster
        self.controller.gains.max_tilt = self.lean_in_a_hurry(s.voltage) if leans_far else self._usual_lean
        top = self.easy_speed * (FASTER if self.faster and not c.auto else 1.0)
        ahead, leftward = top * c.forward / push, -top * c.right / push
        if hurrying:
            pointing = math.hypot(c.forward, c.right)
            if pointing > 1e-6:
                ahead, leftward = c.speed * c.forward / pointing, -c.speed * c.right / pointing
        yaw = s.euler[2]
        if self.faster and not c.auto:
            # "Forward" is the way the nose points on the map. Leaning forward and to one side at once, a
            # nose swings round on the map without the drone having turned at all: by 8 degrees at the
            # usual 30, and by 27 at the 55 this mode leans. Steered by that, a drone held on a diagonal at
            # 10 m/s flew a wavy line with its nose swinging 25 degrees each way. So here "forward" is the
            # heading the flight controller is holding, which a lean does not move.
            yaw = _heading(s.quat, yaw)
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

        # Where the drone is and how fast it is going, by its own sensors. Both
        # readings jitter, so they are averaged over a tenth of a second. An
        # average runs that much behind, which the last line puts back.
        position = self.position(aware) if fix else tuple(self._reckoned)
        felt = rotate(s.quat, s.accel)  # what the accelerometer feels, in world axes...
        gaining = (felt[0], felt[1], felt[2] - env.dyn.gravity)  # ...is the acceleration, once gravity is taken off
        if self._seen_v is None:
            self._seen_v, self._seen_a = list(s.velocity), list(gaining)
        if self._seen_p is None:
            self._seen_p = list(position)
        blend = dt / STEADY
        self._seen_v = [old + blend * (new - old) for old, new in zip(self._seen_v, s.velocity)]
        self._seen_p = [old + blend * (new - old) for old, new in zip(self._seen_p, position)]
        self._seen_a = [old + blend * (new - old) for old, new in zip(self._seen_a, gaining)]
        speed, gaining = self._seen_v, self._seen_a
        here = [p + STEADY * v for p, v in zip(self._seen_p, speed)]

        if c.up >= 0.0:
            vertical = self.climb_rate * c.up
        else:  # slow down near the ground (the floor, or a roof: the rangefinder says how far down it is)
            vertical = c.up * min(self.climb_rate, GENTLE_DESCENT + 1.2 * s.below)
        wanted = (cos_yaw * ahead - sin_yaw * leftward, sin_yaw * ahead + cos_yaw * leftward, vertical)
        # Speed builds up gradually, so the drone does not lurch when a key goes
        # down. Slowing down is passed on at once: when you let go, it brakes now.
        step = EASY_ACCEL * dt
        self._speed = [w if abs(w) < abs(v) or w * v < 0.0 else v + max(-step, min(step, w - v))
                       for v, w in zip(self._speed, wanted)]  # fmt: skip
        command = list(self._speed)

        # Letting go of the keys means "stop, and stay exactly there". That takes
        # two steps. First the drone brakes, steering only by its speed. Only
        # when it has all but stopped is the place to stay chosen: the place it
        # is about to come to rest. (Choosing the place any earlier, while the
        # drone is still rolling on, would mean flying back to it afterwards.)
        # From then on any drift away from that place is flown back.
        # Going along and going up are handled separately, so the drone keeps
        # its height while it flies and brakes, and climbs straight up.
        gain = self.controller.gains.pos_p
        if c.forward or c.right:
            self._stay_xy, self._free_xy, self._calm_xy = None, 0.0, 0.0
        else:
            still = math.hypot(speed[0], speed[1]) < STILL and math.hypot(gaining[0], gaining[1]) < SETTLED
            self._free_xy += dt
            self._calm_xy = self._calm_xy + dt if still else 0.0
            if self._stay_xy is None and (self._calm_xy >= CALM or self._free_xy > GIVE_UP):
                self._stay_xy = (here[0] + COAST * speed[0], here[1] + COAST * speed[1])
        if self._stay_xy is not None:
            command[0] = gain * (self._stay_xy[0] - here[0])
            command[1] = gain * (self._stay_xy[1] - here[1])
        if c.up:
            self._stay_z, self._free_z, self._calm_z = None, 0.0, 0.0
        else:
            still = abs(speed[2]) < STILL and abs(gaining[2]) < SETTLED
            self._free_z += dt
            self._calm_z = self._calm_z + dt if still else 0.0
            if self._stay_z is None and (self._calm_z >= CALM or self._free_z > GIVE_UP):
                self._stay_z = here[2] + COAST * speed[2]
        if self._stay_z is not None:
            command[2] = gain * (self._stay_z - here[2])
        # The controller's slow corrections only learn while the drone is staying
        # put: the speed left over while it brakes is not something to "correct".
        settled = (self._stay_xy is not None, self._stay_z is not None)
        return self.controller.fly_velocity(s, command, dt, turn, learn=settled)

    def _fly_acro(self, c: Controls, s, dt: float):
        """FPV: the way a racing drone is flown. The keys and the mouse turn the drone about its own axes;
        nothing levels it and nothing stops it leaning, so it can be rolled and flipped right over.

        W/S pitch it and A/D roll it, for as long as they are held: let go and it stays as it is. Q/E and
        the mouse turn it, and the mouse pushed forward or pulled back pitches it too.

        SPACE and SHIFT are the throttle, and what it does is push along the drone's own "up", wherever
        that points. Two things are done for a pilot who has keys and not a throttle stick. With neither
        key held the rotors push just hard enough to carry the drone's weight at the lean it has (up to
        60 degrees: past that it sinks), so that flying level does not take a finger on SPACE. And as it
        goes over on its back the push fades to almost nothing, since upside down every newton drives it
        at the floor.
        """
        step = ACRO_ACCEL * dt
        asked = (ACRO_RATE * c.right, ACRO_RATE * c.forward, ACRO_TURN * c.turn)
        self._spin = [had + max(-step, min(step, want - had)) for had, want in zip(self._spin, asked)]
        rates = (self._spin[0], self._spin[1] + c.pitch_by / dt, self._spin[2] + c.turn_by / dt)
        step = ACRO_THROTTLE * dt
        self._lift += max(-step, min(step, c.up - self._lift))
        weight = self.controller.mass * self.controller.gravity
        idle, full = ACRO_IDLE * weight, 4.0 * self.controller.max_thrust
        upright = s.up[2]  # 1 level, 0 on its side, -1 on its back
        carry = weight / upright if upright >= 0.5 else max(idle, 2.0 * weight * (upright + 0.5))
        thrust = carry + (full - carry) * self._lift if self._lift >= 0.0 else carry + (carry - idle) * self._lift
        return self.controller.fly_acro(s, rates, thrust, dt)

    def _turn_rate(self, c: Controls, yaw: float, dt: float) -> float:
        """How fast the wanted heading should swing round (rad/s), from the turn keys and the mouse."""
        # A turn from the keys builds up and dies away over a fifth of a second,
        # because a real drone cannot start or stop spinning in an instant: if
        # the heading asked for stopped dead, the drone would swing past it.
        step = TURN_ACCEL * dt
        self._key_turn += max(-step, min(step, TURN_RATE * c.turn - self._key_turn))
        rate = self._key_turn + c.turn_by / dt
        wanted = self.controller.yaw_target
        if wanted is None or self._flying_as == MANUAL:
            return rate
        # The drone cannot spin as fast as a hand can move a mouse. Do not let
        # the wanted heading get more than MAX_LEAD ahead of the drone, or it
        # would be quicker for the drone to go round the other way.
        ahead = math.atan2(math.sin(wanted - yaw), math.cos(wanted - yaw))
        return (max(-MAX_LEAD, min(MAX_LEAD, ahead + rate * dt)) - ahead) / dt

    def _take_off(self) -> None:
        self.state = FLYING
        self.controller.reset()
        self.throttle = MANUAL_IDLE
        self._flying_as = None
        self._forget()
        self._flown = False
        self._touchdown = 0.0
        self._on_floor = 0.0
        self.env.touchdown_speed = None
        self.say("", "", TEXT, 0.0)

    def _stand(self) -> None:
        """Motors off, standing on the legs."""
        self.state = LANDED
        self.lost_to = None
        self.controller.reset()
        self.throttle = 0.0
        self._flying_as = None
        self._forget()
        self._fix = True
        self._flown = False
        self._touchdown = 0.0
        self._on_floor = 0.0

    def _touch_down(self) -> None:
        dyn = self.env.dyn
        flown, speed = self._flown, self._touchdown
        self._stand()
        if not flown:
            return  # the pilot changed their mind before leaving the floor
        if self.tasks is not None:
            self.tasks.bump(speed)
        if self.over_charger:
            return  # on the charging station: the battery fills (the screen shows it), and nothing is scored
        if self.tasks is not None and not self.tasks.landing:
            return  # (nothing to land on in this step of the mission: the screen says what there is to do)
        pad = "blue pad" if self.tasks is not None and self.tasks.step.kind == LOAD else "green pad"
        off_centre = math.hypot(dyn.x - self.pad[0], dyn.y - self.pad[1])
        if off_centre > PAD_RADIUS:
            self.say("LANDED", f"the {pad} is {off_centre:.1f} m from here", TEXT, 3.0)
            return
        above = self.pad_height - self.standing_at  # a pad on a roof is not reached by landing underneath it
        if abs(above) > ON_LEVEL:
            self.say("LANDED", f"the {pad} is {abs(above):.1f} m {'above' if above > 0 else 'below'} you", TEXT, 3.0)
            return
        soft = round(50 * _fraction((1.5 - speed) / 1.2))  # full marks at 0.3 m/s or slower
        aim = round(50 * (1.0 - off_centre / PAD_RADIUS))  # full marks dead centre
        if self.tasks is not None:
            self.tasks.landed(soft, aim)  # (what it is worth, and what comes next, is the mission's business)
            return
        quick = round(50 * _fraction((45.0 - self.pad_time) / 35.0))  # full marks within 10 s
        gained = 100 + soft + aim + quick
        self.score += gained
        self.deliveries += 1
        self.best = max(self.best, self.score)
        self.home, self.home_height = self.pad, self.pad_height
        self._choose_pad()
        self.say(f"DELIVERED  +{gained}", f"soft landing {soft}    on target {aim}    quick {quick}", TARGET, 4.0)

    def _crashed(self, lost_to: str | None = None) -> None:
        self.lost_to = lost_to
        self.drones -= 1
        self.state = CRASHED if self.drones > 0 else GAME_OVER
        self.best = max(self.best, self.score)

    # ------------------------------------------------------------------ landing pads
    @property
    def standing_at(self) -> float:
        """How high the ground under the drone's feet is, when it is standing (0 = the floor)."""
        return self.env.dyn.z - self.env.dyn.rest_height

    def _choose_pad(self) -> None:
        """Pick the next pad: on clear floor or up on a roof, and a decent flight away from the drone."""
        roof = self._roof_site()
        if roof is not None:
            self.pad, self.pad_height = roof[:2], roof[2]
        else:
            self.pad, self.pad_height = self._floor_site(), 0.0
            if self.pad not in self._sites:
                self._sites.append(self.pad)
        self.pad_time = 0.0
        # The drone's "to waypoint" sensor and its camera now point at the pad.
        self.env.set_waypoint(*self.pad, self.pad_height)

    def _roof_site(self) -> tuple[float, float, float] | None:
        """Now and then the next pad goes up on a roof: ``(x, y, height)``, or None for "on the floor this time"."""
        dice = self._roof_dice
        if dice.uniform() >= ROOF_SHARE:
            return None
        roofs = self.roofs()
        for _ in range(40 if roofs else 0):
            x0, y0, x1, y1, top = roofs[int(dice.integers(len(roofs)))]
            x, y = float(dice.uniform(x0, x1)), float(dice.uniform(y0, y1))
            if (
                math.hypot(x - self.home[0], y - self.home[1]) >= 2.5 * self.scale
                and self._off_the_charger(x, y)
                and self._open_above(x, y, top)
                and self._can_get_to(x, y, top)
            ):
                return x, y, top
        return None

    def _can_get_to(self, x: float, y: float, height: float = 0.0) -> bool:
        """Could the planner find a way from the drone's pad to just above this spot?

        Columns can stand so close together that the planner, which keeps half a
        metre from everything, has no way between them, and a pad on the far
        side could never be flown to by the path. So a pad only goes where
        there is a way. (Everywhere the planner can get to is worked out once
        for each room, from the first pad. Every later pad is one of those
        places, so it holds for them all.)
        """
        room = (self.course, len(self.env.world.obstacles))
        if self._ways_for != room:
            course = Map.of_world(self.env.world, self.cell, self.margin)
            self._ways = (course, course.reach((*self.home, self.home_height + self.env.dyn.rest_height)))
            self._ways_for = room
        course, reached = self._ways
        if reached is None:
            return True  # (the drone is shut in where it stands: no spot is better than another)
        cell = course.nearest_free((x, y, height + AutoPilot.CRUISE))
        return cell is not None and bool(reached[cell[0] + 1, cell[1] + 1, cell[2] + 1])

    def _within_reach(self, rng) -> list[tuple[float, float]]:
        """Places on the map that the planner can get to in the room as it stands, in an order the dice choose.

        Each is the middle of a square of the planner's map that is free, and reached from the drone's pad, at
        the height a path ends above a pad. Clearing the floor under one takes nothing away from that.
        """
        self._can_get_to(*self.home)  # (works out where the planner can get to, if it has not been for this room)
        course, reached = self._ways
        if reached is None:
            return []
        layer = course.cell_of((0.0, 0.0, AutoPilot.CRUISE))[2]
        cells = np.argwhere(reached[1:-1, 1:-1, layer + 1])
        return [((i + 0.5) * course.cell, (j + 0.5) * course.cell) for i, j in cells[rng.permutation(len(cells))].tolist()]

    def roofs(self) -> list[tuple[float, float, float, float, float]]:
        """The flat tops big enough for a pad: ``(xmin, ymin, xmax, ymax, height)`` of where its middle may go."""
        inset = self.pad_inset  # the whole pad on the roof, with a little to spare
        edge = self.pad_edge  # ...and as far from the walls of the room as a pad on the floor is
        width, depth, ceiling = self.env.world.size
        sites = []
        for x0, y0, _, x1, y1, z1 in self.env.world.obstacles.tolist():
            x0, x1 = max(x0 + inset, edge), min(x1 - inset, width - edge)
            y0, y1 = max(y0 + inset, edge), min(y1 - inset, depth - edge)
            if x0 <= x1 and y0 <= y1 and 0.2 <= z1 <= ceiling - self.headroom:
                sites.append((x0, y0, x1, y1, z1))
        return sites

    def _open_above(self, x: float, y: float, top: float, clear: float | None = None) -> bool:
        """Is the air over a pad at this height clear: nothing beside it or over it that stands higher?"""
        clear = self.pad_clear if clear is None else clear
        for x0, y0, z0, x1, y1, z1 in self.env.world.obstacles.tolist():
            beside = math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)) < clear
            if beside and z1 > top + 0.02 and z0 < top + self.headroom:
                return False
        return True

    def _floor_site(self) -> tuple[float, float]:
        """A place for a pad on clear floor, a decent flight away from the drone."""
        world, rng = self.env.world, self.rng
        width, depth, _ = world.size
        edge = self.pad_edge
        spot = (width / 2, depth / 2)
        for attempt in range(600):
            far_enough = self.scale * (2.5 if attempt < 300 else 1.2)  # a crowded room: settle for a shorter hop
            x, y = rng.uniform(edge, width - edge), rng.uniform(edge, depth - edge)
            if (
                math.hypot(x - self.home[0], y - self.home[1]) >= far_enough
                and not self._blocked(x, y)
                and self._off_the_charger(x, y)
                and self._can_get_to(x, y)
            ):
                spot = (float(x), float(y))
                break
        else:
            # Nowhere is clear (hills everywhere). In the middle of a game the pad goes back to where one
            # has been before, the farthest such place from here, sooner than have anything cleared away.
            # (Not to where the first drone stood, if that is closer to something than a pad may be.)
            been = [
                site for site in self._sites
                if math.hypot(site[0] - self.home[0], site[1] - self.home[1]) >= self.short_hop
                and self._off_the_charger(*site) and not self._blocked(*site)
            ]  # fmt: skip
            if been and not self._building:
                return max(been, key=lambda site: math.hypot(site[0] - self.home[0], site[1] - self.home[1]))
            # While the room is being built, or if there is no such place either (a crowded small room, a few
            # times in a thousand games, or something built in the middle of a game): level a site for the pad.
            # At first only low ground is cleared, and walls and columns are left standing. If no such
            # site has a way to it (a room built full of walls), one is cleared of whatever stands on it.
            standing = world.boxes()
            for anything in (False, True):
                # (Counted afresh for each kind of site. One count for both used to be used up on low ground,
                # and then the first site among the walls was taken without asking whether there was a way to it.)
                shut_in = 0
                for _ in range(200):
                    x, y = rng.uniform(edge, width - edge), rng.uniform(edge, depth - edge)
                    if (
                        math.hypot(x - self.home[0], y - self.home[1]) >= self.short_hop
                        and (not self._blocked(x, y, tall_only=True) or (anything and not self._holds_a_pad(x, y, False)))
                        and self._off_the_charger(x, y)
                    ):
                        spot = (float(x), float(y))
                        self._level(spot)
                        if self._can_get_to(*spot):
                            return spot
                        # Walls stand all round this one: no path could bring a drone to a pad here.
                        # What stood there goes back, and somewhere else is looked for.
                        shut_in += 1
                        self._put_back(standing)
                        if shut_in >= self.SHUT_IN:
                            break  # walled in time after time: this kind of site is not going to do
            # A room so full that the dice keep finding places with no way to them (a room in a few thousand,
            # built as full as it can be). The pad goes under somewhere the planner can already get to.
            for x, y in self._within_reach(rng):
                if (
                    math.hypot(x - self.home[0], y - self.home[1]) >= self.short_hop
                    and edge <= x <= width - edge and edge <= y <= depth - edge
                    and self._off_the_charger(x, y) and not self._holds_a_pad(x, y, False)
                ):  # fmt: skip
                    spot = (x, y)
                    break
            self._level(spot)
        return spot

    def _choose_charger(self) -> None:
        """Put the charging station on clear floor, away from both pads.

        It has its own dice, seeded by the course number, so the same course
        always has it in the same place, and the pads fall where they would
        have fallen without it.
        """
        world = self.env.world
        rng = np.random.default_rng([int(self.course), 77])
        width, depth, _ = world.size
        edge = self.pad_edge
        apart = self.pad_apart  # m between the middle of the station and the middle of a pad

        def free(x: float, y: float, levelling: bool, anything: bool, with_a_way: bool) -> bool:
            return (
                math.hypot(x - self.home[0], y - self.home[1]) >= apart
                and math.hypot(x - self.pad[0], y - self.pad[1]) >= apart
                and (anything or not self._blocked(x, y, tall_only=levelling))
                and (not with_a_way or self._can_get_to(x, y))
                and (not levelling or not self._holds_a_pad(x, y))
            )

        # First on clear floor. If nowhere is clear (hills everywhere): level a site, as for a pad. And if that
        # finds nowhere either (a room built full of walls): clear a site of whatever stands on it. Somewhere
        # the planner can find a way to comes before anywhere it cannot: a station no path leads to charges
        # nobody, so walls are cleared for one that can be reached before low ground is levelled for one that cannot.
        tries = [(600, False, False, True), (200, True, False, True), (200, True, True, True), (200, True, False, False), (200, True, True, False)]
        spot, standing = None, world.boxes()
        for count, levelling, anything, with_a_way in tries:
            shut_in = 0  # (counted afresh for each kind of site, as for a pad)
            for _ in range(count):
                if shut_in >= self.SHUT_IN:
                    break  # this kind of site keeps turning out to be walled in: on to the next kind
                x, y = rng.uniform(edge, width - edge), rng.uniform(edge, depth - edge)
                if not free(x, y, levelling, anything, with_a_way):
                    continue
                spot = (float(x), float(y))
                if levelling:
                    self._level(spot)
                    # (Whether there is a way was asked of the room as it stood. Asked again of the room as it is now.)
                    if with_a_way and not self._can_get_to(*spot):
                        shut_in += 1
                        self._put_back(standing)
                        spot = None
                        continue
                break
            if spot is not None:
                break
        if spot is not None and levelling and not self._can_get_to(*spot):
            # The station ended up with no way to it (only a room built as full as it can be does this).
            # It goes under somewhere the planner can already get to, if there is such a place.
            self._put_back(standing)
            for x, y in self._within_reach(rng):
                if edge <= x <= width - edge and edge <= y <= depth - edge and free(x, y, True, True, False):
                    spot = (x, y)
                    break
            self._level(spot)
        self.charger = spot  # None only in a room with no floor to spare at all
        self.env.set_charger(spot)

    @property
    def over_charger(self) -> bool:
        """Is the drone standing on the charging station?"""
        dyn, spot = self.env.dyn, self.charger
        return (
            spot is not None
            and math.hypot(dyn.x - spot[0], dyn.y - spot[1]) <= CHARGER_RADIUS
            and abs(self.standing_at) <= ON_LEVEL  # (the station is on the floor: a roof over it is not it)
        )

    def _off_the_charger(self, x: float, y: float) -> bool:
        """Is this spot far enough from the charging station for a pad?"""
        spot = self.charger
        return spot is None or math.hypot(x - spot[0], y - spot[1]) >= self.pad_apart

    def _level(self, spot: tuple[float, float]) -> None:
        """Clear away whatever stands on, or low over, this bit of floor."""
        clear, low = self.pad_clear, self.low_over
        self._put_back([box for box in self.env.world.boxes() if not self._over(spot[0], spot[1], box[:6], clear, low)])

    def _put_back(self, boxes: list) -> None:
        """Make the room's obstacles these ones (the ones that stood before a site was levelled, say)."""
        world = self.env.world
        world.clear()
        for box in boxes:
            world.add_obstacle(*box)
        self._ways_for = None  # where the planner can get to has to be worked out again

    def _holds_a_pad(self, x: float, y: float, next_pad: bool = True) -> bool:
        """Would levelling this bit of floor take away something that a pad is standing on?

        ``next_pad``: the green pad counts too, not only the one the drone is on. (Not while a new place for it is being chosen.)
        """
        pads = [(self.home, self.home_height)] + ([(self.pad, self.pad_height)] if next_pad else [])
        for box in self.env.world.obstacles.tolist():
            if self._over(x, y, box, self.pad_clear, self.low_over):
                for (px, py), height in pads:
                    if height > 0.0 and box[0] <= px <= box[3] and box[1] <= py <= box[4] and abs(box[5] - height) < 0.05:
                        return True
        return False

    def _blocked(self, x: float, y: float, clear: float | None = None, tall_only: bool = False) -> bool:
        """Is there an obstacle on, or low over, this bit of floor? (``tall_only``: ignore low ground.)

        ``clear``: how far (m) from the spot counts. Left out: as far as a pad has to keep, in this room.
        """
        clear = self.pad_clear if clear is None else clear
        boxes = self.env.world.obstacles
        if len(boxes) == 0:
            return False
        # Only the boxes whose sides come within reach of the spot are looked at one by one. (All of them used
        # to be, in Python, a few hundred times for each new pad: in a room built as full as it can be, with
        # over four hundred boxes, the game stood still for half a second at every delivery.)
        reach = clear + 1e-9
        near = (
            (boxes[:, 0] - x < reach) & (x - boxes[:, 3] < reach) & (boxes[:, 1] - y < reach) & (y - boxes[:, 4] < reach)
        )  # fmt: skip
        for box in boxes[near].tolist():
            if self._over(x, y, box, clear, self.low_over) and not (tall_only and box[5] <= 0.5 * self.env.world.size[2]):
                return True
        return False

    @staticmethod
    def _over(x: float, y: float, box, clear: float = PAD_RADIUS + 0.45, low: float = 1.6) -> bool:
        """Is this box on, or low over, the floor within ``clear`` of a spot? (The lengths are a life-size room's unless given.)"""
        x0, y0, z0, x1, y1, _ = box
        return math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)) < clear and z0 < low


def _heading(quat, otherwise: float) -> float:
    """The heading (rad) the drone has, whatever its lean: the one its flight controller would call its heading.

    The flight controller leans the drone by pointing its "up" where the push is wanted, and keeps the nose
    as near the wanted heading as that allows (``fly_velocity``). So the heading is the level direction that
    the nose lies under, in the upright plane through "up". Level, that is where the nose points. Leaning
    forward and sideways at once, the nose is somewhere else on the map and the heading has not moved.
    ``otherwise``: what to say when the drone is nearly on its side or over, where there is no such thing.
    """
    nose, up = rotate(quat, (1.0, 0.0, 0.0)), rotate(quat, (0.0, 0.0, 1.0))
    if up[2] < 0.25:
        return otherwise
    back = nose[2] / up[2]
    return math.atan2(nose[1] - back * up[1], nose[0] - back * up[0])


def _fraction(value: float) -> float:
    return min(1.0, max(0.0, value))


class _OwnWaypoint:
    """Lends a Navigator the drone's instruments, without letting it move the game's waypoint.

    A Navigator leads its pilot by moving the waypoint: the "carrot". In the
    game the waypoint stays on the landing pad (it is the pad's beacon, and it
    is what the panel shows), so the carrot is kept here instead.
    """

    def __init__(self, env: DroneEnv):
        self._env = env
        self.carrot: tuple[float, float, float] | None = None

    def __getattr__(self, name: str):  # everything else is the drone's own
        return getattr(self._env, name)

    def set_waypoint(self, x: float, y: float, z: float) -> None:
        self.carrot = (float(x), float(y), float(z))


class AutoPilot:
    """The computer flies: it plans a path to the pad, follows it, and lands.

    The path comes from the planner (env/pathfinder.py): the shortest route
    that keeps half a metre from everything. (A pad may be up on a roof: the
    path then ends above the roof.) A "carrot" then runs along the
    path ahead of the drone (controllers/navigator.py) and the autopilot
    simply steers at the carrot, by pressing the same "keys" a person would:
    forward, sideways, up, turn. So it flies through the game's own flight
    controller, exactly as you do in EASY mode. (Its controls are marked
    ``auto``, and the game flies those the EASY way whatever mode the pilot
    has chosen: in SPORT mode a key is a lean, not a speed, and nothing brakes.)

    What it is allowed to know is the game's ``knows``:

    AWARE     Everything. The planner is given the whole room before take-off,
              and the drone's place, speed and attitude are the simulator's
              own numbers, with no sensor in between.
    OWN_MAP   Only what its instruments report. Where it is comes from the
              position fix, its attitude from the AHRS, its speed from the
              optical flow: all a little noisy. The map starts empty and is
              filled in from the camera's pictures as it flies
              (env/perception_mapper.py), so it has to look before it goes,
              and plans again whenever something turns up in the way. It keeps
              the map for as long as it stays in the same room.
    SENSORS   No planner and no map to plan on, and no position fix. It is
              told which way the pad is and nothing more: not how far, and
              not where it is itself. A Wayfinder (controllers/wayfinder.py)
              feels its way there with the camera and the two rangefinders,
              and none of what is described above applies: no path, no carrot.

    The first two know where the pad and the charging station are (each has a
    radio beacon); the third knows only their direction. All three read the
    battery from the drone's own gauge.

    It minds the battery. When the charge drops below ``LOW`` it leaves
    whatever it was doing, flies to the charging station, lands on it and
    waits there until the battery is full. Then it carries on to the pad.
    """

    LOW = 0.3  # go and charge when the battery is below this
    LOW_FEELING = 0.5  # ...and sooner than that when it has to feel its way there: that takes longer
    CRUISE = 0.9  # m: the path ends this high above the middle of the pad
    CLEAR = 0.25  # m: its feet this far above whatever it took off from, it sets off along the path (more in a larger room)
    ARRIVE = 0.15  # m: this near the end of the path it is over the pad, and comes down (more where it is flown faster)
    REACH = 1.5  # m: carrot this far away (or more) = stick fully forward
    LOOKAHEAD = 1.2  # m: how far ahead of the drone the carrot runs
    OVERHEAD = 0.25  # m: a carrot nearer than this on the map is straight above or below, and is climbed to at the full rate
    # Kept to its sensors it flies more carefully: it has to see things before it reaches them.
    CAREFUL_LOOKAHEAD = 1.0  # m
    CAREFUL_CORNER = 0.35  # m: and tighter round corners, where there may be more than it knows
    TRY_AGAIN = 4.0  # s: how long it hovers after finding no way, before it looks for one again
    TIGHT = 0.35  # m: with no way that keeps half a metre from everything, it takes one that keeps this far, slowly
    TIGHT_SPEED = 0.5  # of the stick: how hard it flies along such a way
    TURN_AT = 0.25  # of its cruising speed: sent somewhere else in mid-air it first slows down to this, and only then turns
    SEARCH_HEIGHT = 1.6  # m (four times that in the huge room): how high it flies while it looks for somebody
    SET_DOWN = 12.0  # s: with no way at all for this long, it comes down where it is and waits there

    def __init__(self, game: "Game"):
        self.game = game
        self.follower: PathFollower | None = None
        self.navigator: Navigator | None = None  # OWN_MAP: plans on the map the camera has built, and looks after it
        self.landing = False  # over the pad and coming down
        self._lifting = False  # taking off: straight up until it is clear of what it stood on
        self.to_charger = False  # on its way to the charging station (or standing on it)
        self._minded_for = None  # the flight that was decided on
        self._planned_for = None  # the pad (and room, and knowledge) the present path leads to
        self._on_floor = False  # a fresh path has been planned since the last landing
        self._since_plan = 0.0
        self._lead: _OwnWaypoint | None = None  # where the Navigator keeps its carrot
        self._mapped = None  # the room the camera's map is of
        self._lost_for = 0.0  # s: how long it has been hovering with no way to go, since it last looked for one
        self._stuck_for = 0.0  # s: ...and since it last had one
        self.tight = False  # the path it has keeps less than half a metre from things: there was no other
        self.stopping = False  # sent somewhere else in mid-air: it has let go of the keys, to turn when it has all but stopped
        self.slowing = False  # the faster mode: it has strayed, and gets back to a usual speed before it plans again
        self.unhurried: str | None = None  # the faster mode: why it is not hurrying just now (None: it is)
        self.finder: Wayfinder | None = None  # SENSORS: feels its way, with no path at all
        self._finder_for = None  # the flight and the goal that Wayfinder is on
        self._anchor = (0.0, 0.0, 0.0)  # where in the room its dead reckoning starts from (only for drawing it)
        self._sketch: _Sketch | None = None  # what it remembers, laid over the room for the map panel
        self._felt_at: int | None = None  # the tick it last felt its way on
        self._ahead_by = np.zeros(3)  # how far the game's own dead reckoning was ahead of the Wayfinder's, that tick
        self.searcher: Searcher | None = None  # a rescue: where it thinks the lost beacon is
        self._searching_for = None  # ...the beacon (and the flight, and what it may know) that is about
        self._look_at: tuple | None = None  # ...and where in the air it goes to look for it

    @property
    def path(self) -> list:
        """The planned path, for drawing. Feeling its way there is none: only the stretch it has just chosen."""
        if self.feeling:
            return self._next_stretch()
        return self.follower.path if self.follower else []

    @property
    def aware(self) -> bool:
        return self.game.knows == AWARE

    @property
    def feeling(self) -> bool:
        """Kept to its sensors alone: no map, no planner."""
        return self.game.knows == SENSORS

    @property
    def mapper(self):
        """What the camera has shown it so far, for the map panel. None when the autopilot was simply given the map."""
        if self.feeling:
            return self._sketch if self._on_this_flight() else None  # (not what it remembers of another room)
        return None if self.aware or self.navigator is None else self.navigator.mapper

    def _on_this_flight(self) -> bool:
        """Is the Wayfinder it has the one for the drone that is on the pad now?"""
        return self.finder is not None and self._finder_for is not None and self._finder_for[0] == self.game.flights

    @property
    def lost(self) -> bool:
        """It has found no way to go.

        Mapping the room for itself: it has looked everywhere it safely can.
        Knowing the whole room: the planner, which keeps half a metre from
        everything, has no route from where the drone is (flown by hand through
        a gap too narrow for it, say).
        """
        if self.game.state in (CRASHED, GAME_OVER):
            return False  # (nobody is looking for a way now, whatever was true when the drone went down)
        if self.game.knows == OWN_MAP:
            return self.navigator is not None and self.navigator.gave_up
        # (A path asked for before the pad moved, or before it was told the whole room, says nothing about now.)
        return self.aware and self.follower is None and self._planned_for == self._wanted()

    @property
    def set_down(self) -> bool:
        """With no way at all for a while, it has come down (or is coming down) to wait without using the battery up."""
        return self.lost and self.aware and self._stuck_for > self.SET_DOWN

    @property
    def goal(self) -> tuple[float, float]:
        """Where it is going to land next: the green pad, or the charging station when the battery is low.

        In a mission, where it is going next, which may be a place in the air (``aloft``).
        """
        air = self.aloft
        return self.game.charger if self.to_charger else self.game.pad if air is None else air[:2]

    @property
    def goal_height(self) -> float:
        """How high that is: 0 on the floor, more for a pad up on a roof. (Of a place in the air: ``CRUISE`` below it.)"""
        air = self.aloft
        return 0.0 if self.to_charger else self.game.pad_height if air is None else air[2] - self.CRUISE

    @property
    def aloft(self) -> tuple[float, float, float] | None:
        """The place in the air that this step of a mission wants it to fly to. None: it is going somewhere to land."""
        tasks = self.game.tasks
        if tasks is None or self.to_charger:
            return None
        if not tasks.searching:
            return tasks.in_the_air
        if self.searcher is None or self.searcher.guess is None:
            return (*self.game.home, self.game.home_height + self.CRUISE)  # (it has not listened yet)
        return self._look_at

    def _search(self) -> None:
        """A rescue: listen to how strong the lost beacon is here, and work out where it must be (missions.py: Searcher).

        The whole map says nothing about where somebody is lost, so all three ways of flying do this the same way.
        They differ in how well they know where they are themselves: exactly, by the position fix, or (kept to
        its senses) only by how far it has come since it began.
        """
        game, tasks = self.game, self.game.tasks
        if tasks is None or not tasks.searching:
            self.searcher = None
            return
        # (Which beacon it is: one more mission done, or one more step, and it is another.)
        about = (game.course, game.flights, game.knows, tasks.done, tasks.at)
        here = tuple(game.reckoned) if self.feeling else game.position(self.aware)
        if self.searcher is None or self._searching_for != about:
            room, edge = (None, 0.0) if self.feeling else (game.env.world.size, game.pad_edge)
            self.searcher, self._searching_for = Searcher(here, game.scale, room, edge), about
            self._look_at = None
        self.searcher.listen(here, tasks.signal)
        if math.dist(here[:2], self.searcher.guess) < 0.6 * game.scale:
            self.searcher.nobody_here(here)  # (had there been anybody, the referee would have said so by now)
        elif self._look_at is not None and self._look_at[:2] == self.searcher.guess and self._lost_for > 1.0:
            # No way there. It may have found out since that something stands there: over the top of that, then. And if
            # it knew that already, it looks somewhere else.
            if self._over(self.searcher.guess) == self._look_at:
                self.searcher.nobody_here(self.searcher.guess)
            self._look_at = None
        if self._look_at is None or self._look_at[:2] != self.searcher.guess:
            self._look_at = self._over(self.searcher.guess)

    def _over(self, spot: tuple[float, float]) -> tuple[float, float, float]:
        """Where to fly to, to look for somebody at this spot: over it, and over whatever it knows to be standing there."""
        game = self.game
        z, most = self.SEARCH_HEIGHT * game.scale, game.env.world.size[2] - game.margin - 0.5 * game.cell
        if self.aware:
            z = max(z, game.env.world.top_under(*spot) + game.margin + 0.5 * game.cell)
        elif not self.feeling and self.navigator is not None:
            course = self.navigator.mapper.course
            while z < most and not course.is_free((*spot, z)):
                z += course.cell
        return (*spot, min(z, most))

    def _mind_the_battery(self) -> None:
        """Decide whether to go and charge. Once on its way it stays with that until the battery is full."""
        game = self.game
        battery = game.env.readings.battery  # what the drone's own gauge says
        if self._minded_for != game.flights:
            # Another drone, or this one stood back on its pad: what was decided on the last flight is over.
            # (It used to be kept. Taken over on its way to charge, then N or a crash and R, and the autopilot's
            # first act with a full battery was to fly to the charging station.)
            self.to_charger, self._minded_for = False, game.flights
        if game.charger is None:
            self.to_charger = False
        elif self.to_charger:
            self.to_charger = battery < 0.995
        else:
            self.to_charger = battery < (self.LOW_FEELING if self.feeling else self.LOW)

    def _wanted(self) -> tuple:
        game = self.game
        # (``flights``: stood back on its pad with R, the drone is somewhere else, and so the path starts somewhere else.)
        return (self.goal, self.goal_height, game.course, len(game.env.world.obstacles), game.knows, game.flights)

    def plan(self, from_a_stop: bool = False) -> bool:
        """Plan a path from where the drone is to just above where it will land. False if there is no way (yet).

        ``from_a_stop``: it hangs still in the air. A drone that flies up to a corner is carried on toward it by
        its own speed as it turns, and so may turn half a metre early (more in a larger room). One that hangs
        still that near to the first corner would fly straight across it: from there it goes half the way first.
        """
        game = self.game
        goal = (*self.goal, self.goal_height + self.CRUISE)
        self.landing = False
        self._planned_for = self._wanted()
        self._since_plan = self._lost_for = 0.0
        self.tight = False
        if not self.aware:
            return self._plan_by_camera(goal)
        here, world = game.position(aware=True), game.env.world
        path = Map.of_world(world, game.cell, game.margin).find_path(here, goal)
        if path is None:
            # No way that keeps half a metre from everything (flown by hand into a narrow place, say).
            # One that keeps less is better than hovering there until the battery is flat: it is flown slowly.
            path = Map.of_world(world, game.cell, self.TIGHT * game.margin / 0.5).find_path(here, goal)
            self.tight = path is not None
        if path is None:
            self.follower = None
        else:
            ahead, corner = (self.CAREFUL_LOOKAHEAD, self.CAREFUL_CORNER) if self.tight else (self.LOOKAHEAD, 0.5)
            corner *= game.scale
            first = min(corner, 0.5 * math.dist(path[0], path[1])) if from_a_stop and len(path) > 2 else corner
            self.follower = PathFollower(path, lookahead=ahead * game.scale, corner=corner, arrive=self.arrive, first_corner=first)
        return path is not None

    @property
    def arrive(self) -> float:
        """How near the end of its path counts as over the pad: 15 cm, and more by as much as the room is flown faster.

        The stick eases off over a longer reach in a larger room, so the same
        push sideways (wind, or a lean the flight controller has not yet
        trimmed out) holds the drone further from where it is going. In the
        huge room a drone hung 25 cm from the end of its path over the
        charging station, never "there", until its battery was flat.
        """
        return self.ARRIVE * self.game.easy_speed / EASY_SPEED

    def _plan_again(self) -> None:
        """The same place to go, planned from where the drone is now."""
        if self.aware:
            self.plan()
        else:
            self.navigator.replan()
            self.follower = self.navigator.follower
            self._since_plan = 0.0

    def _plan_by_camera(self, goal) -> bool:
        """Plan on what the camera has seen of this room so far. In a room it has not flown in: nothing yet."""
        game = self.game
        room = (game.course, len(game.env.world.obstacles))
        if self.navigator is None or self._mapped != room:
            self._lead = _OwnWaypoint(game.env)
            self.navigator = Navigator(
                self._lead,
                mapper=Mapper(self._lead, game.cell, game.margin, max_range=5.0 * game.scale),
                lookahead=self.CAREFUL_LOOKAHEAD * game.scale,
                corner=self.CAREFUL_CORNER * game.scale,
                arrive=self.arrive,
            )
            self._mapped = room
        whole = self.navigator.go_to(goal)  # (it looks before it plans)
        self.follower = self.navigator.follower
        return whole

    def refresh(self, flying: bool = False) -> None:
        """Keep the path up to date: plan again for a new pad, after landing, or when knocked far off it.

        ``flying``: the autopilot has the controls. (When it has not, this
        only keeps the yellow line leading from the drone to the pad.)
        """
        game = self.game
        self._mind_the_battery()
        self._search()
        if self.feeling:
            # No path to keep: it decides as it goes. (And the path it had is forgotten with what it was for.
            # Told the whole room again, it would otherwise seem to have asked for that way and been given none.)
            self.follower = self._planned_for = None
            self.stopping = False
            return
        if not flying:
            self.landing = False  # the pilot took over on the way down: nobody is leaving the path on purpose now
        self._since_plan += game.env.dt
        landed = game.state == LANDED
        strayed = (  # (coming down on the pad is leaving the path on purpose)
            self.follower is not None and not self.landing and self.follower.off_path > 0.8 and self._since_plan > 1.0
        )
        # (Knowing the whole room it asks again on the ground too: it is not waiting to see more, only for a way.)
        self._lost_for = self._lost_for + game.env.dt if self.lost and (self.aware or not landed) else 0.0
        # A path is planned from where the drone is, and a drone that is moving is somewhere else by the time it has
        # turned onto it. Sent back to charge at its usual 4.8 m/s, it used to swing two to three metres wide of a
        # path that keeps a metre and a half from things, and about once in 500 times into one of them. So sent
        # somewhere else in mid-air it first lets go of the keys (``controls``), which is the quickest way to stop,
        # and plans when it has all but stopped: three quarters of a second later, a second and a half in a hurry.
        elsewhere = self._wanted() != self._planned_for
        under_way = flying and game.state == FLYING and self.follower is not None and not self._lifting
        moving = (0.0, 0.0, 0.0)
        if under_way and (elsewhere or strayed):
            moving = (game.env.exact_readings() if self.aware else game.env.readings).velocity
        self.stopping = under_way and elsewhere and math.hypot(*moving) > self.TURN_AT * self.cruise(self.follower)
        if self.stopping:
            return
        # Strayed from its path in a hurry it plans the same way again, from where it is, but not at 10 m/s either.
        # It first gets back to a usual speed, along the path it has.
        self.slowing = (
            under_way and strayed and self.aware and not elsewhere
            and (game.faster or game._hurried)
            and math.hypot(moving[0], moving[1]) > FASTER_SLOWED * self.cruise(self.follower)
        )  # fmt: skip
        if self.slowing:
            pass
        elif elsewhere or (landed and not self._on_floor) or self._lost_for > self.TRY_AGAIN:
            self.plan(from_a_stop=elsewhere and under_way)
        elif (strayed and self.aware) or (self.tight and self._since_plan > self.TRY_AGAIN):
            self.plan()  # (on a tight path it keeps asking: as soon as there is a way with room to spare, it takes that)
        elif strayed:
            self.navigator.replan()  # the same goal, on the same map
            self._since_plan = 0.0
        self._on_floor = landed
        self._stuck_for = self._stuck_for + game.env.dt if self.lost and self.aware else 0.0
        if landed:
            return
        if self.aware:
            if self.follower is not None:
                self.follower.update(game.position(aware=True))
        elif self.navigator is not None:
            # Add what the camera sees now to the map, plan again if the way has
            # turned out to be blocked, and move the carrot along.
            self.navigator.update()
            self.follower = self.navigator.follower

    def controls(self) -> Controls:
        """What the autopilot "presses" this tick."""
        game, c = self.game, Controls(auto=True)
        self.unhurried = "not on its way"
        if game.state in (CRASHED, GAME_OVER):
            return c
        self.refresh(flying=True)
        if game.state == FLYING and not self.to_charger and game.tasks is not None and game.tasks.near_mark:
            self.unhurried = "taking a picture"
            return self._photograph(c)
        if self.feeling:
            return self._feel_the_way(c)
        if self.stopping:
            self.unhurried = "wants another path"
            return c  # no key at all: the drone brakes, and holds where it stops
        f = self.follower
        if f is None:
            if self.set_down and game.state == FLYING:
                c.up = -1.0  # no way for a good while: down where it is. Standing there uses no battery, and it keeps asking.
            return c  # no way to the pad: stay where it is
        aware = self.aware
        x, y, z = game.position(aware)
        if game.state == LANDED and self.to_charger and game.env.on_charger:
            return c  # standing on the charging station: wait for a full battery
        s = game.env.exact_readings() if aware else game.env.readings
        if game.state == LANDED:
            self._lifting = True
        if self._lifting:
            # Taking off: straight up until it is clear of what it stood on (the floor, or a roof), by as much
            # more as the room is larger than life. Then the way is planned again, from up there. A way planned
            # standing on a roof starts inside the planner's margin round that roof, and so with a hop to the
            # nearest free cube. In the huge room, with its metre cubes, that can be the cube under the roof:
            # the drone pushed down at the roof it stood on, was sent up again for being too near it, and bobbed
            # there for two and a half minutes until its battery sent it away.
            if game.state == LANDED or s.below < self.CLEAR * game.scale:
                c.up = 1.0
                return c
            self._lifting = False
            self._plan_again()
            f = self.follower
            if f is None:
                return c
        if s.below < self.CLEAR and not self.landing:
            c.up = 1.0  # too near the ground (the floor, or a roof) to go anywhere: up first
            return c

        yaw = s.euler[2]
        cos, sin = math.cos(yaw), math.sin(yaw)

        def toward(px: float, py: float, reach: float) -> tuple[float, float]:
            """Stick positions (forward, right) that fly at a point, easing off as it gets close."""
            dx, dy = px - x, py - y
            ahead, leftward = cos * dx + sin * dy, -sin * dx + cos * dy
            return max(-1.0, min(1.0, ahead / reach)), max(-1.0, min(1.0, -leftward / reach))

        goal = self.goal
        off_pad = math.hypot(goal[0] - x, goal[1] - y)
        if self.aloft is not None:
            self.landing = False  # there is nothing to land on there: it flies to the place itself, and waits at it
        elif f.arrived if aware else self.navigator.arrived:
            self.landing = True
        elif off_pad > 0.5:
            self.landing = False  # blown away from the pad on the way down: fly back first
        if self.landing:
            c.up = -1.0
            # (Easing off over the last 0.8 m at the small rooms' speed, and over as much more as the room is
            # flown faster: the pull toward the middle of the pad is the same in every room. At the huge room's
            # 6 m/s the same 0.8 m swung it over the pad at 2 m/s, leaning 33 degrees.)
            c.forward, c.right = toward(*goal, 0.8 * game.easy_speed / EASY_SPEED)
            return c

        if aware:
            cx, cy, cz = f.carrot
            # Point the nose where it is going.
            facing = math.atan2(cy - y, cx - x) if math.hypot(cx - x, cy - y) > 0.6 else None
        else:
            # The Navigator's carrot waits at the edge of what the camera has seen,
            # and its heading points the camera at what comes next (or, with
            # nowhere to go, turns it right round to look at everything).
            cx, cy, cz = self._lead.carrot or (x, y, z)
            facing = self.navigator.heading()
        c.forward, c.right = toward(cx, cy, self.REACH * game.scale)
        if self.tight:
            c.forward, c.right = self.TIGHT_SPEED * c.forward, self.TIGHT_SPEED * c.right
        elif game.faster and aware and self.slowing:
            self.unhurried = "wants another path"
        elif game.faster and aware:
            hurry = self.hurried(f, game.easy_speed * min(1.0, math.hypot(c.forward, c.right)), s)
            if hurry is not None:
                c.speed, aim = hurry
                # (Only which way: how fast is `speed`. The point is further off than full stick reaches. A stick cut
                # off at full forward, but not sideways, points further to the side than the point is: more than 20
                # degrees off the nose for 10. That pushed it up to half a metre off its path as it gathered speed.)
                c.forward, c.right = toward(*aim, max(self.REACH * game.scale, math.dist(aim, (x, y))))
        c.up = max(-1.0, min(1.0, (cz - z) / 0.5))
        self._in_step(c, (cx, cy, cz), (x, y, z), s.velocity)
        if facing is not None:
            bearing = math.atan2(math.sin(facing - yaw), math.cos(facing - yaw))  # + = to the left
            c.turn = max(-1.0, min(1.0, bearing / 0.5))
        return c

    def _photograph(self, c: Controls) -> Controls:
        """Near enough to the lit square, with nothing in between: let go of the keys, which stops it, and turn to look at it."""
        game = self.game
        here = game.position(self.aware)
        yaw = (game.env.exact_readings() if self.aware else game.env.readings).euler[2]
        off = math.atan2(game.tasks.step.at[1] - here[1], game.tasks.step.at[0] - here[0]) - yaw
        c.turn = max(-1.0, min(1.0, math.atan2(math.sin(off), math.cos(off)) / 0.5))
        if (game.env.exact_readings() if self.aware else game.env.readings).below < self.CLEAR * game.scale:
            c.up = 1.0  # (it has only just taken off: down here the least wobble would have it standing on the floor again)
        return c

    def _in_step(self, c: Controls, carrot, here, velocity) -> None:
        """Climb and come down in step with getting along, so that the drone flies straight at its carrot.

        The climb key changes the drone's height at one rate, however fast or slowly it is getting along. It used
        to be held until the drone was as high as its carrot, which it was long before it got there: up to 1.3 m
        below a path that comes down in the huge room, and as far above one that climbs. More than 0.8 m off, the
        path was planned again from where the drone was, still sinking, and it went a metre below the new one
        too: once to 0.30 m from an obstacle, on a path that keeps a metre and a half from them.
        """
        game = self.game
        level = math.dist(carrot[:2], here[:2])
        if level < self.OVERHEAD * game.scale:
            return  # straight above or below: there is no getting along to keep in step with
        slope = abs(carrot[2] - here[2]) / level  # metres up or down for every metre along
        closing = sum((carrot[k] - here[k]) * velocity[k] for k in (0, 1)) / level
        most = slope * max(0.0, closing) / game.climb_rate
        c.up = max(-most, min(most, c.up))
        # Where that is more than the climb key gives, it gets along slower. (In a hurry it has seen to that: FASTER_CLIMB.)
        if c.speed is None:
            steep = slope * game.easy_speed * min(1.0, math.hypot(c.forward, c.right)) / game.climb_rate
            if steep > 1.0:
                c.forward, c.right = c.forward / steep, c.right / steep

    def cruise(self, f: PathFollower) -> float:
        """The speed the usual way flies a path at (m/s): the carrot is this far ahead, and the stick is pushed by how far."""
        return self.game.easy_speed * min(1.0, f.lookahead / (self.REACH * self.game.scale))

    def hurried(self, f: PathFollower, usual: float, s) -> tuple[float, tuple[float, float]] | None:
        """The faster mode: how fast to fly the path just here (m/s), and the point to fly at. None: as usual.

        The usual way to fly a path needs no thought about speed. The carrot runs a fixed way ahead of the
        drone and stops at every corner until the drone is nearly there, and the stick is pushed by how far
        off the carrot is: so the drone cruises at one speed (``usual``) and slows for each corner by itself.

        In a hurry it goes faster where there is room to. The room is how much path there is before the
        carrot will stop at the next corner (or at the end): from there on, the usual way takes over, at
        the usual cruising speed. So the speed here is the speed that can still be braked off, at
        ``FASTER_BRAKE``, in the room there is (less what it flies in half a second: its speed runs that
        far behind what it is asked for); and never more than twice what a held key gives, or than
        the drone can reach at the lean its battery allows (the air stops it: its top speed goes with the
        square root of the tangent of the lean). Up and down it goes exactly as it always does, at a
        held key's rate and no more, so where the path climbs or comes down it flies no faster than
        needs four fifths of that rate to keep up with it (``FASTER_CLIMB``): on a stretch that rises
        more than one in two it does not hurry at all. (It was once let climb twice as fast in a
        hurry. Its path is planned again from where it is whenever it strays, and a drone going up at
        4.6 m/s when its new path turned out level went 2 m past it, to 0.36 m from an obstacle.)

        Going faster, it has to look further ahead. Flown at 10 m/s at a carrot 4.8 m in front, the drone is
        steering at a point half a second away, which is about as long as it takes to change its speed: it
        weaves, and wanders metres off its line. So in a hurry it flies at a point a whole second ahead on
        the stretch it is on (``FASTER_AHEAD``), which at the usual speed is where the carrot is anyway.

        And it does not hurry until it is flying the stretch it is on: not while it is off its path
        (``FASTER_ON_PATH``), and not while it is still moving across it (``FASTER_ACROSS``), as it is for
        a moment after every corner.
        """
        self.unhurried = self._unhurried(f, usual, s)
        if self.unhurried is not None:
            return None
        return self._hurry

    def _unhurried(self, f: PathFollower, usual: float, s) -> str | None:
        """Why it does not hurry just here. None: it does, and ``_hurry`` is how fast and at what point."""
        game = self.game
        leg = next((k for k in range(len(f.path) - 1) if f.marks[k + 1] > f.along + 1e-9), None)
        if leg is None:
            return "at the end"
        a, b = f.path[leg], f.path[leg + 1]
        corner = f.marks[leg + 1]  # (the end of the path is a corner too: the carrot stops there)
        level, rise = math.hypot(b[0] - a[0], b[1] - a[1]), abs(b[2] - a[2])
        if level < 1e-6:
            return "straight up or down"
        # How far off the stretch it is: to one side on the map, and in height. In height it may be anywhere
        # between the stretch and its carrot (further up the slope, or down it): taking off, it is still going
        # straight up when it sets off along a path that climbs, and is carried on above it. Behind it, it may not be.
        x, y, z = game.position(aware=True)
        ux, uy = (b[0] - a[0]) / level, (b[1] - a[1]) / level
        near = min(FASTER_ON_PATH * game.scale, FASTER_STRAYED)
        beside = -uy * (x - a[0]) + ux * (y - a[1])
        gone = max(0.0, min(1.0, (ux * (x - a[0]) + uy * (y - a[1])) / level))
        above = z - (a[2] + gone * (b[2] - a[2]))  # (the stretch, straight above or below the drone)
        lead = f.lookahead * (b[2] - a[2]) / math.hypot(level, rise)
        if abs(beside) > near or not min(0.0, lead) - near <= above <= max(0.0, lead) + near:
            return "off its path"
        along = ux * s.velocity[0] + uy * s.velocity[1]
        across = -uy * s.velocity[0] + ux * s.velocity[1]
        cruise = self.cruise(f)
        yaw = s.euler[2]
        nose = math.atan2(uy * math.cos(yaw) - ux * math.sin(yaw), ux * math.cos(yaw) + uy * math.sin(yaw))
        if abs(across) > FASTER_ACROSS * cruise or abs(nose) > FASTER_NOSE:
            return "coming round"
        room = corner - f.along - f.lookahead - FASTER_LAG * max(0.0, along)
        if room <= 0.0:
            return "a corner"
        fast = min(FASTER * game.easy_speed, math.sqrt(cruise * cruise + 2.0 * FASTER_BRAKE * room))
        fast *= math.sqrt(math.tan(game.lean_in_a_hurry(s.voltage)) / math.tan(FASTER_LEAN))
        if rise > 1e-6:
            fast = min(fast, FASTER_CLIMB * game.climb_rate * level / rise)
        fast = min(fast, max(usual, along) + FASTER_GAIN)
        if fast <= usual:
            return "no faster"
        ahead = min(corner - f.along, max(f.lookahead, FASTER_AHEAD * fast))
        aim = f.point_at(f.along + ahead)
        self._hurry = (fast, (aim[0], aim[1]))
        return None

    # ------------------------------------------------------------------ SENSORS: no map, no planner
    def _feel_the_way(self, c: Controls) -> Controls:
        """Kept to its sensors: ask the Wayfinder which way to go next, and press the keys for that."""
        game, air = self.game, self.aloft
        goal = (*self.goal, self.goal_height)
        if air is not None:
            # A place in the air. It only knows how to fly to things that stand on something, so it is given the
            # way to what is straight below. It comes in over that and starts down on it, and passes the place.
            goal = (*air[:2], game.env.world.top_under(*air))
        # In a room built larger than life the Wayfinder is shown everything that many times smaller, and
        # what it asks for is made bigger again (Wayfinder.for_drone). Speeds are made bigger by less than
        # lengths are (the drone flies 2.4 times faster in the huge room, which is 4 times larger than
        # life), so its clock runs slower by the difference.
        far, quick = game.scale, game.easy_speed / EASY_SPEED
        reckoned = np.array(game.reckoned) / far  # the game's own dead reckoning, at the Wayfinder's size
        if not self._on_this_flight():
            # A new drone, or a new room: it knows nothing about where it is standing.
            self.finder = Wayfinder.for_drone(game.env, shrink=far)
            self._anchor = tuple(game.env.dyn.position)
            self._sketch = _Sketch(self.finder.memory, self._anchor, game.env.world.size, far)
            self._finder_for = None
        elif self._felt_at is not None and game.env.steps - self._felt_at > 1:
            # Somebody else has been flying (the pilot took the controls, or it was allowed to know more for a
            # while), and the Wayfinder was not keeping track of where it went. The game's own dead reckoning
            # goes on all the time, from the same flow sensor: the Wayfinder moves on by as much as that has.
            # Then it begins again from here. Whatever it was in the middle of is over.
            self.finder.position = self.finder.position + (reckoned - self.finder.position - self._ahead_by)
            self._finder_for = None
        self._felt_at = game.env.steps
        self._ahead_by = reckoned - self.finder.position
        if self._finder_for != (game.flights, goal):
            # (Going back to the charging station, it may follow its own trail from the last time it stood there.)
            self.finder.new_goal(back=self.to_charger)
            self._finder_for = (game.flights, goal)
        if game.state == LANDED and self.to_charger and game.env.on_charger:
            self.finder.mark_home()  # it will want to get back here: from now on it remembers the way it goes
            self._ahead_by = reckoned - self.finder.position  # (its height may just have been put right)
            return c  # standing on the charging station: wait for a full battery
        s = game.env.readings
        # The beacon's direction-finder: which way the pad is from here. The
        # Wayfinder is handed the direction and nothing else (Senses.of throws
        # the length away), and never sees where the drone is.
        toward = tuple(g - p for g, p in zip(goal, game.measured_position()))
        if air is not None and game.tasks.searching:  # (nobody can tell it the way: it goes by its own reckoning of where they are)
            toward = (goal[0] - game.reckoned[0], goal[1] - game.reckoned[1], -s.below)
        steer = self.finder.step(Senses.of(s, toward).shrunk(far, quick), game.env.dt * quick / far)
        self.landing = self.finder.landing
        yaw = s.euler[2]
        vx, vy, vz = (quick * v for v in steer.velocity)
        ahead, leftward = math.cos(yaw) * vx + math.sin(yaw) * vy, -math.sin(yaw) * vx + math.cos(yaw) * vy
        c.forward, c.right = ahead / game.easy_speed, -leftward / game.easy_speed
        rise = 0.0 if air is None or game.tasks.searching else air[2] - game.measured_position()[2]
        if self.landing and rise > math.hypot(toward[0], toward[1]):
            # It has come down past the place itself, which is now right over its head: back up to it. (Coming down is
            # left to the Wayfinder altogether: it knows what is under the drone, and how near the edge of that.)
            c.up = 1.0 if s.above > 0.6 * far else 0.0
        elif steer.land:
            c.up = -1.0  # all the way down: the flight controller slows the last of it
        elif vz >= 0.0:
            c.up = min(1.0, vz / game.climb_rate)
        else:
            c.up = max(-1.0, vz / min(game.climb_rate, GENTLE_DESCENT + 1.2 * s.below))
        if steer.face is not None:
            bearing = math.atan2(math.sin(steer.face - yaw), math.cos(steer.face - yaw))  # + = to the left
            c.turn = max(-1.0, min(1.0, bearing / 0.5))
        return c

    def _next_stretch(self) -> list:
        """Where the Wayfinder has just decided to go: a short line from the drone, for drawing."""
        finder = self.finder
        if not self._on_this_flight() or finder.choice is None or self.game.state != FLYING:
            return []
        if self._felt_at is None or self.game.env.steps - self._felt_at > 1:
            return []  # the pilot has the controls: what it chose before it was taken off them is not being flown
        way, height, _ = finder.choice
        x, y, z = self.game.env.dyn.position
        far = self.game.scale  # (the Wayfinder's lengths are the room's, made smaller by this much)
        level, reach = self._anchor[2] + far * height, 1.5 * far
        return [(x, y, z), (x, y, level), (x + reach * math.cos(way), y + reach * math.sin(way), level)]


class _Sketch:
    """A Wayfinder's memory, laid over the room it is really in, so the map panel can show it.

    The Wayfinder does not know where in the room it started; the game does,
    and uses that here and nowhere else. It has the three things the panel
    asks of a map: ``plan_view()``, ``seen`` and ``course.cell``.
    """

    COARSE = 2  # the panel's squares are this many of the memory's cubes across

    def __init__(self, memory: Memory, anchor, size, far: float = 1.0):
        """``far``: how many times smaller than the room the Wayfinder was shown everything (Wayfinder.for_drone)."""
        self.memory = memory
        self.course = self  # (the panel asks for ``course.cell``)
        self._cube = memory.CELL * far  # m: how big one of the memory's cubes is in the room
        self.cell = self._cube * self.COARSE
        self._n = self.COARSE
        self._count = [int(math.ceil(side / self.cell)) for side in size[:2]]
        # The first of the memory's cubes that lies over the room's floor, along x and along y.
        self._low = [int(math.floor((-anchor[k] / far - memory.corner[k]) / memory.CELL)) for k in range(2)]
        self._lift = anchor[2]
        self._ceiling = size[2]
        self._far = far

    def _block(self, grid: np.ndarray) -> np.ndarray:
        """The part of one of the memory's grids that is over the room, padded where the memory does not reach."""
        n, (nx, ny) = self._n, self._count
        out = np.zeros((nx * n, ny * n, grid.shape[2]), dtype=grid.dtype)
        x0, y0 = self._low
        ax, bx = max(0, x0), min(grid.shape[0], x0 + nx * n)
        ay, by = max(0, y0), min(grid.shape[1], y0 + ny * n)
        if ax < bx and ay < by:
            out[ax - x0 : bx - x0, ay - y0 : by - y0] = grid[ax:bx, ay:by]
        return out

    def _coarse(self, flat: np.ndarray, how) -> np.ndarray:
        n, (nx, ny) = self._n, self._count
        return how(how(flat.reshape(nx, n, ny, n), axis=3), axis=1)

    @property
    def seen(self) -> np.ndarray:
        """Has each square of the floor been looked at, at any height? Shape ``(nx, ny, 1)``."""
        memory = self.memory
        looked = self._block(memory.empty).any(axis=2) | (self._block(memory.hits) >= memory.BELIEVE).any(axis=2)
        return self._coarse(looked, np.any)[:, :, None]

    def plan_view(self) -> np.ndarray:
        """For each square of floor, the height (m above the room's floor) of the tallest thing seen there."""
        memory = self.memory
        solid = self._block(memory.hits) >= memory.BELIEVE
        tops = ((np.arange(solid.shape[2]) + 1) * memory.CELL + memory.corner[2]) * self._far + self._lift
        tops = np.where(tops > self._ceiling - 0.05, 0.0, tops)  # (the ceiling is not a thing standing in the room)
        tallest = (solid * np.maximum(tops, 0.0)).max(axis=2)
        return self._coarse(tallest, np.max)


def demo_pilot(game: Game) -> Controls:
    """The computer plays: the game's autopilot, which plans its way round the obstacles."""
    return game.autopilot.controls()
