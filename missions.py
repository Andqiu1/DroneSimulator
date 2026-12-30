"""What there is to do besides flying from pad to pad: the missions (the J key, ``--mission``, ``?mission=``).

The game as it always was is "delivery": land on the green pad, and the next one lights up. A *mission* is a list
of steps to be done in order, each of a different sort:

    courier   land on the blue pad to pick up a parcel (or two, or three), and set each one down on its green pad.
              A parcel weighs something: the drone has to push harder to carry it, and stops and climbs worse
              for it. And it is fragile: a landing faster than 1.2 m/s breaks what is on board
    rings     fly through a chain of lit rings, then land. Against the clock
    inspect   photograph marked spots on the walls of things: stop within reach of one, with nothing in between
              and the nose towards it, and hold still for a second and a half. Then land
    rescue    somebody is lost, with a radio beacon that says neither where it is nor which way: only how strong
              the signal is, and it gets stronger as you get nearer. Find them, land beside them, and bring
              them home
    campaign  all four, one after another, and harder each time round

Finishing a mission pays a bonus, more for a quick one, and starts the next: one level up, with more to do in it.

``MissionControl`` is the referee. It decides what the steps are (with dice of its own, seeded by the course
number, so a course has the same missions for everyone), notices when one is done, and says what comes next. It
knows nothing about who is flying: a pilot at the keys and the autopilot are judged by the same rules. ``Searcher``
is on the pilot's side: it is how the autopilot works out where a lost beacon must be from how strong the signal
has been here and there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from env.palette import CCW, TARGET, TRAIL

DELIVERY, COURIER, RINGS, INSPECT, RESCUE, CAMPAIGN = "delivery", "courier", "rings", "inspect", "rescue", "campaign"
MISSIONS = (DELIVERY, COURIER, RINGS, INSPECT, RESCUE, CAMPAIGN)  # the order the J key goes round them in
TOUR = (COURIER, RINGS, INSPECT, RESCUE)  # ...and the order a campaign does

LOAD, DROP, LAND, RING, LOOK, FIND = "load", "drop", "land", "ring", "look", "find"  # the sorts of step
ON_A_PAD = (LOAD, DROP, LAND)  # the steps that are done by landing

BLUE = (96, 170, 255)  # the pad a parcel is waiting on
RING_COLOUR = TRAIL
MARK_COLOUR = CCW

# Lengths marked (x) are for a life-size room. In the huge one, built four times larger than life, they are four times as long.
RING_SIZE = 1.2  # m (x): how wide and how high a ring's opening is
RING_DEEP = 0.2  # m (x): being this near the middle of the light, before it or behind it, is being in it
RING_HEIGHT = (0.8, 1.9)  # m (x): how high rings hang over whatever is under them
RING_APART = (2.0, 6.5)  # m (x): from one ring to the next, on the map
MARK_SIZE = 0.3  # m (x): the lit square on a wall that is to be photographed
MARK_OUT = 0.9  # m (x): how far out from the wall the spot is that the autopilot photographs it from
MARK_REACH = 1.6  # m (x): how near the drone has to be to photograph it
MARK_ANGLE = math.radians(35.0)  # ...and how far from the nose it may be
MARK_STEEP = math.radians(30.0)  # ...and how far above or below the drone
MARK_STILL = 0.6  # m/s: ...and how fast the drone may be moving
MARK_TIME = 1.5  # s: how long all that has to last
FOUND = 2.5  # m (x): a lost beacon is found from this near, on the map, once nothing stands between
FOUND_ANYWAY = 1.0  # m (x): ...and from this near whatever stands between
FADES = 2.5  # m (x): how far from the beacon the signal is at half its strength
FRAGILE = 1.2  # m/s: landing faster than this breaks a parcel (landing faster than 2 breaks the drone)
PARCEL_SHARE = {1: 0.20, 2: 0.14, 3: 0.10}  # what one parcel weighs, as a share of the drone, by how many there are


@dataclass
class Step:
    kind: str
    at: tuple | None = None  # a ring's middle, or the marked spot on the wall (x, y, z). A pad is the game's own ``pad``
    facing: int = 0  # which way a ring is drawn, or a mark is looked at: 0 east, 1 north, 2 west, 3 south
    stand: tuple | None = None  # where to photograph a mark from (x, y, z). Anywhere near will do: this is for the autopilot
    load: float = 0.0  # kg: the parcel picked up or set down
    home: tuple | None = None  # land on this very pad (x, y, height), not on a new one


class MissionControl:
    """The referee of one game's missions."""

    def __init__(self, game, asked: str):
        if asked not in MISSIONS or asked == DELIVERY:
            raise ValueError(f"no such mission: {asked!r}")
        self.game = game
        self.asked = asked  # what was chosen: one sort, or CAMPAIGN
        self.done = 0  # missions finished on this course
        self.steps: list[Step] = []
        self.at = 0
        self.loads: list[float] = []  # kg: what is on board
        self._fresh = False  # is there a pad that has been chosen and not been landed on yet?

    # ------------------------------------------------------------------ what is to be done now
    @property
    def kind(self) -> str:
        return TOUR[self.done % len(TOUR)] if self.asked == CAMPAIGN else self.asked

    @property
    def level(self) -> int:
        return 1 + (self.done // len(TOUR) if self.asked == CAMPAIGN else self.done)

    @property
    def step(self) -> Step:
        return self.steps[self.at]

    @property
    def searching(self) -> bool:
        return self.step.kind == FIND

    @property
    def landing(self) -> bool:
        """Is this step done by landing on the game's pad?"""
        return self.step.kind in ON_A_PAD

    @property
    def in_the_air(self) -> tuple | None:
        """Where in the air the autopilot should take the drone for this step. None: it is done on a pad, or nobody knows where."""
        step = self.step
        return step.at if step.kind == RING else step.stand if step.kind == LOOK else None

    @property
    def signal(self) -> float | None:
        """How strong the lost beacon's radio is, 0 to 1. None: nobody is lost just now."""
        if not self.searching:
            return None
        return strength(self._away(), self.game.scale)

    def _away(self) -> float:
        dyn, pad = self.game.env.dyn, self.game.pad
        return math.hypot(pad[0] - dyn.x, pad[1] - dyn.y)

    # ------------------------------------------------------------------ making a mission up
    def start(self) -> None:
        """A new course: from the first mission. (The game has just chosen a pad: that is the first one to land on.)"""
        self.done, self._fresh = 0, True
        self._begin()

    def _begin(self) -> None:
        game, level = self.game, self.level
        self._dice = np.random.default_rng([int(game.course), 79, self.done])
        self.at, self.clock, self.held, self.broken = 0, 0.0, 0.0, 0
        self.loads = []
        if self.kind == COURIER:
            count = min(3, 1 + level // 2)
            weight = round(PARCEL_SHARE[count] * game.env.dyn.airframe.mass, 2)
            self.steps = [Step(LOAD, load=weight * count)] + [Step(DROP, load=weight) for _ in range(count)]
        elif self.kind == RINGS:
            self.steps = self._rings(min(10, 3 + level)) + [Step(LAND)]
        elif self.kind == INSPECT:
            self.steps = self._marks(min(6, 1 + level)) + [Step(LAND)]
        else:
            home = (*game.home, game.home_height)
            self.steps = [Step(kind) for _ in range(min(3, (level + 1) // 2)) for kind in (FIND, LAND)] + [Step(LAND, home=home)]
        self._carry()
        # s: finished within this there is something extra for it. (A smaller room is crossed sooner.)
        self.par = 15.0 + sum({FIND: 40.0, LOOK: 20.0, RING: 11.0}.get(step.kind, 16.0) for step in self.steps)
        self.par *= 1.0 if game.scale > 1.0 else 0.6
        self._ready()

    def _ready(self) -> None:
        """This step is the one to do now: choose its pad, if it needs one, and point the drone's instruments at it."""
        game, step = self.game, self.step
        self.held = 0.0
        if step.home is not None:
            game.pad, game.pad_height, game.pad_time = step.home[:2], step.home[2], 0.0
            self._fresh = True
        elif (step.kind in ON_A_PAD or step.kind == FIND) and not self._fresh:
            game._choose_pad()
            self._fresh = True
        self._point()

    def _point(self) -> None:
        """What "to waypoint" means to the drone's instruments. (Of somebody who is lost, nothing: they point back at the pad it left.)"""
        game, step = self.game, self.step
        if step.kind in ON_A_PAD:
            game.env.set_waypoint(*game.pad, game.pad_height)
        elif step.at is not None:
            game.env.set_waypoint(*step.at)
        else:
            game.env.set_waypoint(*game.home, game.home_height)

    def unload(self) -> None:
        """Nothing on board: the room is about to be built again."""
        self.loads = []
        self._carry()

    def again(self) -> None:
        """The drone is back on its pad (R, or the next drone): the same step, with the same things on board."""
        self.held = 0.0
        self._point()
        self._carry()

    def _carry(self) -> None:
        """The drone weighs what it weighs and what is on board, and the flight controller is told so."""
        game = self.game
        game.env.dyn.mass = game.controller.mass = game.env.dyn.airframe.mass + sum(self.loads)

    def _open_cells(self):
        """The middles of all the planner's cubes that can be flown to from the pad, and a test for one of them."""
        game = self.game
        game._can_get_to(*game.home)  # (works out where the planner can get to, if it has not been for this room)
        course, reached = game._ways
        return course, (reached if reached is not None else ~course.blocked)[1:-1, 1:-1, 1:-1]

    def _rings(self, count: int) -> list[Step]:
        """A chain of rings, each a decent flight from the one before, in the open and not far over what is under it."""
        game, dice = self.game, self._dice
        far, world = game.scale, game.env.world
        course, free = self._open_cells()
        cells = np.argwhere(free)
        steps, last = [], (*game.home, game.home_height)
        for _ in range(count):
            spot, best = None, None
            for k in dice.integers(len(cells), size=500) if len(cells) else ():
                x, y, z = ((c + 0.5) * course.cell for c in cells[k].tolist())
                over = z - world.top_under(x, y, z)
                away = math.hypot(x - last[0], y - last[1])
                if not RING_HEIGHT[0] * far <= over <= RING_HEIGHT[1] * far:
                    continue
                if RING_APART[0] * far <= away <= RING_APART[1] * far:
                    best = best or (x, y, z)
                    if not world.anything_within(x, y, z, 0.62 * RING_SIZE * far):
                        spot = (x, y, z)
                        break
            spot = spot or best or (*game.pad, game.pad_height + far * 1.2)
            dx, dy = spot[0] - last[0], spot[1] - last[1]
            facing = (0 if dx > 0 else 2) if abs(dx) >= abs(dy) else (1 if dy > 0 else 3)
            steps.append(Step(RING, at=spot, facing=facing))
            last = spot
        return steps

    def _marks(self, count: int) -> list[Step]:
        """Spots on the sides of things, each with somewhere in front of it that can be flown to, to look at it from."""
        game, dice = self.game, self._dice
        far, world = game.scale, game.env.world
        course, free = self._open_cells()
        boxes = world.obstacles.tolist()
        steps, last = [], [game.home]
        half = 0.5 * MARK_SIZE * far
        for apart in (2.5, 1.0):  # (far from one another if there are enough of them, and nearer if there are not)
            for _ in range(600 if boxes else 0):
                if len(steps) == count:
                    break
                x0, y0, z0, x1, y1, z1 = boxes[int(dice.integers(len(boxes)))]
                facing, share, rise = int(dice.integers(4)), dice.uniform(0.25, 0.75), dice.uniform(0.0, 1.0)
                low, high = max(z0 + half, 0.45 * far), min(z1 - half, 2.2 * far)
                wide = (y1 - y0) if facing % 2 == 0 else (x1 - x0)
                if low > high or wide < 2.0 * half:
                    continue
                # ``facing``: the way you look at it, so the side of the box is the one you come to first that way.
                out = 0.02 * far
                x = x0 - out if facing == 0 else x1 + out if facing == 2 else x0 + half + share * (x1 - x0 - 2 * half)
                y = y0 - out if facing == 1 else y1 + out if facing == 3 else y0 + half + share * (y1 - y0 - 2 * half)
                z = low + rise * (high - low)
                back = ((-1, 0), (0, -1), (1, 0), (0, 1))[facing]
                stand = (x + MARK_OUT * far * back[0], y + MARK_OUT * far * back[1], z)
                cell = course.cell_of(stand)
                if any(not 0 <= c < n for c, n in zip(cell, free.shape)) or not free[tuple(cell)]:
                    continue
                if any(math.hypot(x - p[0], y - p[1]) < apart * far for p in last):
                    continue
                if stand[2] - world.top_under(*stand) > 2.0 * far or not self._sees(stand, (x, y, z)):
                    continue
                steps.append(Step(LOOK, at=(x, y, z), facing=facing, stand=stand))
                last.append((x, y))
        if steps:
            return steps
        # A room with no wall in it that can be looked at: rings to fly through instead.
        return self._rings(count)

    def _sees(self, eye, point) -> bool:
        """Is there nothing between these two points?"""
        way = np.array(point, dtype=float) - np.array(eye, dtype=float)
        far = float(np.linalg.norm(way))
        if far < 1e-6:
            return True
        reach, _ = self.game.env.world.raycast(np.array(eye, dtype=float), (way / far)[None, :])
        return float(reach[0]) >= far - 0.01

    # ------------------------------------------------------------------ while it flies
    @property
    def near_mark(self) -> bool:
        """Is the drone somewhere the mark can be photographed from, if it stops and turns to it?"""
        step, dyn = self.step, self.game.env.dyn
        if step.kind != LOOK:
            return False
        dx, dy, dz = (a - b for a, b in zip(step.at, dyn.position))
        level = math.hypot(dx, dy)
        if math.hypot(level, dz) > MARK_REACH * self.game.scale or math.atan2(abs(dz), level) > MARK_STEEP:
            return False
        return self._sees(dyn.position, step.at)

    def _nose_off(self) -> float:
        """The angle between the way the nose points and the way the mark is (rad)."""
        dyn = self.game.env.dyn
        roll, pitch, yaw = dyn.euler
        dx, dy, dz = (a - b for a, b in zip(self.step.at, dyn.position))
        ahead = (math.cos(yaw), math.sin(yaw))
        # (Where the nose points on the map, and how far up or down the mark is: a drone that is holding still wobbles, and
        # that is not to spoil the picture.)
        return math.acos(max(-1.0, min(1.0, (dx * ahead[0] + dy * ahead[1]) / max(1e-9, math.hypot(dx, dy, dz)))))

    def tick(self, dt: float) -> None:
        """The game has just flown for ``dt``: is this step done?"""
        game, step, dyn = self.game, self.step, self.game.env.dyn
        self.clock += dt
        if step.kind == RING:
            along, across = (0, 1) if step.facing % 2 == 0 else (1, 0)
            off = [abs(p - q) for p, q in zip(dyn.position, step.at)]
            half = 0.5 * RING_SIZE * game.scale
            if off[along] <= max(0.25, RING_DEEP * game.scale) and off[across] <= half and off[2] <= half:
                self._next(40, "RING", "")
        elif step.kind == LOOK:
            ready = self.near_mark and self._nose_off() <= MARK_ANGLE and math.hypot(*dyn.velocity) <= MARK_STILL
            self.held = self.held + dt if ready else 0.0
            if self.held >= MARK_TIME:
                self._next(60, "PICTURE TAKEN", "")
        elif step.kind == FIND:
            away = self._away()
            if away <= FOUND_ANYWAY * game.scale or (
                away <= FOUND * game.scale and self._sees(dyn.position, (*game.pad, game.pad_height + 0.4))
            ):
                self._next(100, "FOUND", "land on the green pad beside them")

    def _next(self, points: int, headline: str, note: str) -> None:
        """This step is done: on to the next."""
        game = self.game
        game.score += points
        game.best = max(game.best, game.score)
        self.at += 1
        self._ready()
        left = sum(step.kind == self.steps[self.at - 1].kind for step in self.steps[self.at :])
        game.say(f"{headline}  +{points}", note or (f"{left} to go" if left else self.instruction), TARGET, 2.5)

    # ------------------------------------------------------------------ when it lands
    def bump(self, speed: float) -> None:
        """The drone came down at this speed, wherever it was: what is on board may be broken."""
        if self.loads and speed > FRAGILE and not self.broken:
            self.broken = len(self.loads)
            self.game.say("PARCEL BROKEN", f"down at {speed:.1f} m/s: a parcel stands no more than {FRAGILE}", (255, 96, 96), 4.0)

    def landed(self, soft: int, aim: int) -> None:
        """The drone is standing on the pad of this step. ``soft`` and ``aim``: what the landing earned, 0 to 50 each."""
        game, step = self.game, self.step
        game.home, game.home_height, self._fresh = game.pad, game.pad_height, False
        if step.kind == LOAD:
            count = len(self.steps) - 1
            self.loads = [step.load / count] * count
            gained, headline = (soft + aim) // 2, f"{'PARCEL' if count == 1 else f'{count} PARCELS'} ON BOARD"
            note = f"{1000 * step.load:.0f} g to carry: land gently, or {'it breaks' if count == 1 else 'they break'}"
        elif step.kind == DROP:
            self.loads.pop()
            whole = not self.broken
            gained, headline = (100 + soft + aim, "DELIVERED") if whole else (0, "DELIVERED BROKEN")
            note = f"soft landing {soft}    on target {aim}" if whole else "nothing for that one"
            game.deliveries += whole
        else:
            gained, headline, note = 50 + soft + aim, "LANDED", f"soft landing {soft}    on target {aim}"
            game.deliveries += 1
        self._carry()
        game.score += gained
        self.at += 1
        if self.at < len(self.steps):
            self._ready()
            game.best = max(game.best, game.score)
            game.say(f"{headline}  +{gained}", note, TARGET, 4.0)
            return
        # The last step: the mission is done.
        kind, level, took = self.kind, self.level, self.clock
        quick = round(150.0 * min(1.0, max(0.0, (self.par - took) / (0.6 * self.par))))  # full marks in two fifths of the time allowed
        bonus = 0 if self.broken else 100 * level + quick
        game.score += bonus
        game.best = max(game.best, game.score)
        self.done += 1
        self._begin()
        headline = "MISSION OVER" if not bonus else "MISSION COMPLETE"
        game.say(f"{headline}  +{gained + bonus}", f"{kind} {level} in {took:.0f} s (quick {quick})    next: {self.kind} {self.level}", TARGET, 5.0)

    # ------------------------------------------------------------------ what the screen shows
    @property
    def instruction(self) -> str:
        """What to do now, in a few words."""
        step, game = self.step, self.game
        if step.kind == LOAD:
            return "land on the blue pad to pick up the parcel" + ("" if len(self.steps) == 2 else "s")
        if step.kind == DROP:
            return f"set {'the' if len(self.loads) == 1 else 'a'} parcel down gently on the green pad"
        if step.kind == LAND:
            if step.home is not None:
                return "bring them home: land on the green pad"
            return "land on the green pad" + (" beside them" if self.kind == RESCUE else "")
        if step.kind == RING:
            return "fly through the lit ring"
        if step.kind == FIND:
            return f"somebody is lost. Signal {100 * self.signal:.0f}%: it grows as you get nearer"
        if not self.near_mark:
            return "photograph the lit square: get near it, and level with it"
        if self._nose_off() > MARK_ANGLE:
            return "turn the nose towards the lit square"
        if math.hypot(*game.env.dyn.velocity) > MARK_STILL:
            return "stop here, to photograph it"
        return f"hold still: {100 * min(1.0, self.held / MARK_TIME):.0f}%"

    @property
    def note(self) -> str:
        """The line on the screen that says how the mission stands."""
        return f"{self.kind.upper()} {self.level}  ({self.at + 1} of {len(self.steps)})  {self.instruction}"

    @property
    def aim_name(self) -> str:
        """What the instruments' "TO ..." points at."""
        return {LOAD: "PARCEL", RING: "NEXT RING", LOOK: "LIT SQUARE", FIND: "START PAD"}.get(self.step.kind, "LANDING PAD")

    @property
    def lit(self) -> list[tuple]:
        """What to light up in the air or on a wall: ``(x, y, z, facing, width, height, colour)`` each (as a race's gates)."""
        step, far = self.step, self.game.scale
        if step.kind == RING:
            following = next((s for s in self.steps[self.at + 1 :] if s.kind == RING), None)
            shown = [(*step.at, step.facing, RING_SIZE * far, RING_SIZE * far, TARGET)]
            if following is not None:  # the one after, so that a pilot can see where to turn
                shown.append((*following.at, following.facing, RING_SIZE * far, RING_SIZE * far, RING_COLOUR))
            return shown
        if step.kind == LOOK:
            return [(*step.at, step.facing, MARK_SIZE * far, MARK_SIZE * far, MARK_COLOUR)]
        return []


def strength(away: float, scale: float) -> float:
    """How strong a lost beacon's signal is from this far away on the map (m): 1 beside it, a half at ``FADES``."""
    return 1.0 / (1.0 + (away / (FADES * scale)) ** 2)


def distance(signal: float, scale: float) -> float:
    """...and the other way round: how far away a beacon is that is heard this strongly."""
    return FADES * scale * math.sqrt(max(0.0, 1.0 / max(1e-9, signal) - 1.0))


class Searcher:
    """Where must the beacon be, to have been heard this strongly here, and that strongly there?

    One reading says how far away it is and not which way: it is somewhere on a circle. A second one, from another
    place, leaves the two spots where two circles cross, and a third leaves one. So the more it has moved about, the
    better it knows. It does it the plain way: a sheet of squares over the whole floor, and for each square how badly it
    fits everything heard so far. The square that fits best is where to fly. Getting there and finding nobody, it
    crosses out the squares round about and goes to the next best.

    It is told where the drone thinks it is, which need not be where it is: a drone that has no position fix, and only
    adds up its own speed, finds the beacon as well, in a sheet laid out round the place where it began.
    """

    def __init__(self, here, scale: float, size=None, edge: float = 0.0):
        """``size``: the room, whose corner is (0, 0). None (it does not know where in what room it is): a big square round ``here``.

        ``edge``: nobody is nearer to a wall of the room than this (m).
        """
        self.scale = scale
        cell = 0.5 * scale
        if size is None:
            low, high = [v - 22.0 * scale for v in here[:2]], [v + 22.0 * scale for v in here[:2]]
        else:
            low, high = [edge, edge], [side - edge for side in size[:2]]
        xs, ys = (np.arange(a + 0.5 * cell, b, cell) for a, b in zip(low, high))
        self.x, self.y = (sheet.ravel() for sheet in np.meshgrid(xs, ys, indexing="ij"))
        self.misfit = np.zeros(len(self.x))  # m^2: the squares of how far out each square is, added up
        self.crossed = np.zeros(len(self.x), dtype=bool)
        self.heard: list[tuple[float, float, float]] = []  # (x, y, how far away it sounded)
        self.guess: tuple[float, float] | None = None
        self._square = 0  # ...which of the squares that is

    def listen(self, here, signal: float) -> None:
        """How strong the signal is here. (A reading from where it has just taken one tells it nothing new, and is left out.)"""
        x, y = here[:2]
        if self.heard and min(math.hypot(x - a, y - b) for a, b, _ in self.heard[-8:]) < self.scale:
            return
        away = distance(signal, self.scale)
        self.heard.append((x, y, away))
        self.misfit += (np.hypot(self.x - x, self.y - y) - away) ** 2
        self._think(here)

    def nobody_here(self, here) -> None:
        """It has got to where it thought they were, and found nobody."""
        self.crossed |= np.hypot(self.x - here[0], self.y - here[1]) < 1.5 * self.scale
        self.guess = None
        self._think(here)

    def _think(self, here) -> None:
        misfit = np.where(self.crossed, np.inf, self.misfit / max(1, len(self.heard)))
        best = float(misfit.min())
        if not math.isfinite(best):  # every square crossed out: begin again
            self.crossed[:] = False
            misfit, best = self.misfit / max(1, len(self.heard)), 0.0
        # Of the squares that fit about as well as the best, the nearest: it is the quickest to look at. (But it does not
        # change its mind while the one it is on its way to fits about as well. Every change of plan is a stop and a turn.)
        near = misfit <= best + (0.5 * self.scale) ** 2
        if self.guess is not None and near[self._square]:
            return
        away = np.where(near, np.hypot(self.x - here[0], self.y - here[1]), np.inf)
        k = int(np.argmin(away))
        self._square, self.guess = k, (float(self.x[k]), float(self.y[k]))
