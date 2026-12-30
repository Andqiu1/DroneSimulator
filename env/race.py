"""A race: gates to fly through in order, the line a racer flies through them, and the clock.

    course = build(room_size, seed=7)        # the gates, the same for the same number
    line = RaceLine(course)                  # the racing line, with a speed for every point of it
    race = Race(course)                      # which gate is next, the laps, the clock
    race.update(position_before, position_now, dt)

A gate is a frame standing in the room with a square opening. Every frame is
made of the room's ordinary boxes (two posts, a bar across the top and, when
the opening is off the floor, one across the bottom), so it is drawn, seen by
the camera and flown into like anything else. A box in this room is always
square to the walls, and so every gate faces east, north, west or south.

The gates stand round a ring, at different heights. A lap is every gate in
order, and it ends back at the first one. The clock starts the first time the
first gate is flown through (a flying start: the take-off is not timed).

The racing line (``RaceLine``) is a smooth curve through the middle of every
gate. Each point of it has a speed: slow enough for the bend it is in, and
slow enough to be able to brake for the bends that follow. A pilot that is
given "fly at this point, at this speed" needs to know nothing else about the
course: that is what the autopilot's flight controller is given
(controllers/racer.py), and what the network is given (env/race_env.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Point = tuple[float, float, float]

OPENING = 5.0  # m: a gate's opening is this wide and this high
POST = 0.5  # m: how thick its posts and bars are
EDGE = 7.0  # m: no gate's middle is nearer to a wall than this
LAPS = 3  # a race is this many laps
CLEAR = 2.0  # m: the racing line keeps this far from every gate's frame
GRIP = 13.0  # m/s^2: the sideways acceleration the racing line's speeds ask for in a bend
APART = 10.0  # m: and no two gates that follow one another are closer together than this
TRIES = 60  # how many rings are drawn, at most, to find one like that
COMPASS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0))  # east, north, west, south
COMPASS_NAMES = ("east", "north", "west", "south")


@dataclass(frozen=True)
class Gate:
    x: float  # the middle of the opening
    y: float
    z: float
    facing: int  # which way it is flown through: 0 east, 1 north, 2 west, 3 south
    width: float = OPENING
    height: float = OPENING

    @property
    def centre(self) -> Point:
        return self.x, self.y, self.z

    @property
    def normal(self) -> Point:
        """The way it is flown through."""
        return COMPASS[self.facing]

    @property
    def across(self) -> Point:
        """Along the opening, to the left of someone flying through."""
        return COMPASS[(self.facing + 1) % 4]

    def ahead_of(self, point) -> float:
        """How far past the gate's plane a point is, the way it is flown through (m; less than 0: not there yet)."""
        n = self.normal
        return n[0] * (point[0] - self.x) + n[1] * (point[1] - self.y)

    def crossed(self, before, now) -> bool:
        """Did something that flew straight from ``before`` to ``now`` go through the opening, the right way?"""
        a, b = self.ahead_of(before), self.ahead_of(now)
        if not a < 0.0 <= b:
            return False
        t = a / (a - b)
        x, y, z = (before[k] + t * (now[k] - before[k]) for k in range(3))
        left = self.across
        off = left[0] * (x - self.x) + left[1] * (y - self.y)
        return abs(off) <= self.width / 2 and abs(z - self.z) <= self.height / 2

    def boxes(self) -> list[tuple[float, float, float, float, float, float]]:
        """The frame, as boxes ``(xmin, ymin, zmin, xmax, ymax, zmax)``: two posts and the bars between them."""
        left, n = self.across, self.normal
        half, top, bottom = self.width / 2, self.z + self.height / 2, self.z - self.height / 2

        def box(off_low: float, off_high: float, low: float, high: float):
            """A box from ``off_low`` to ``off_high`` along the opening, as thick as a post the other way."""
            corners = [
                (self.x + off * left[0] + deep * n[0], self.y + off * left[1] + deep * n[1])
                for off in (off_low, off_high) for deep in (-POST / 2, POST / 2)
            ]  # fmt: skip
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            return (min(xs), min(ys), low, max(xs), max(ys), high)

        frame = [box(-half - POST, -half, 0.0, top + POST), box(half, half + POST, 0.0, top + POST)]
        frame.append(box(-half, half, top, top + POST))
        if bottom >= POST:  # an opening that is off the floor has a sill, held up by the posts
            frame.append(box(-half, half, bottom - POST, bottom))
        return frame


def build(size, seed: int, gates: int | None = None) -> list[Gate]:
    """The gates of course number ``seed`` in a room of this size: the same gates for the same number.

    They stand round a ring about the middle of the room, some nearer the
    walls than others, and the ring is flown one way round or the other. Their
    heights rise and fall round the ring, never by much from one gate to the
    next. Each faces whichever of east, north, west and south is nearest to
    the way the ring is running where it stands.

    Not every ring drawn that way can be raced: two gates may stand so close
    together that the line from one to the other has to double back past a
    post. So rings are drawn, from the same number, until one comes out whose
    racing line keeps ``CLEAR`` metres from every frame (going through a gate,
    it is 2.5 m from the posts) and whose gates are ``APART`` metres apart.
    """
    best, best_room = None, -math.inf
    for attempt in range(TRIES):
        course = _ring(size, np.random.default_rng([int(seed), 6021, attempt]), gates)
        apart = min(math.dist(course[k].centre, course[k - 1].centre) for k in range(len(course)))
        room = min(clearance(course, RaceLine(course)) - CLEAR, apart - APART)
        if room >= 0.0:
            return course
        if room > best_room:
            best, best_room = course, room
    return best  # (none was as good as asked: the best of them)


def gaps(boxes, points) -> np.ndarray:
    """How far each of these points is from the nearest of these boxes (m; 0: inside one)."""
    boxes, points = np.array(boxes, dtype=float), np.asarray(points, dtype=float)[:, None, :]
    out = np.maximum(np.maximum(boxes[None, :, :3] - points, 0.0), points - boxes[None, :, 3:])
    return np.linalg.norm(out, axis=2).min(axis=1)


def clearance(course: list[Gate], line: "RaceLine") -> float:
    """How close the racing line comes to any gate's frame (m)."""
    return float(gaps(frames(course), line.points).min())


def _ring(size, rng, gates: int | None = None) -> list[Gate]:
    """One ring of gates, drawn with these dice."""
    width, depth, height = (float(v) for v in size)
    count = int(gates) if gates else int(rng.integers(7, 11))
    way = 1.0 if rng.uniform() < 0.5 else -1.0  # anticlockwise seen from above, or clockwise
    turn = rng.uniform(0.0, 2.0 * math.pi)
    spots = []
    for k in range(count):
        angle = turn + way * 2.0 * math.pi * (k + rng.uniform(-0.2, 0.2)) / count
        reach = rng.uniform(0.6, 1.0)
        spots.append(
            (width / 2 + reach * (width / 2 - EDGE) * math.cos(angle), depth / 2 + reach * (depth / 2 - EDGE) * math.sin(angle))
        )
    # Heights: a wave or two round the ring, and a little of each gate's own.
    low, high = OPENING / 2, height - OPENING / 2 - POST - 1.5
    waves = int(rng.integers(1, 3))
    middle = rng.uniform(low + 2.0, (low + high) / 2 + 1.0)
    swing = rng.uniform(1.0, 5.0 if waves == 1 else 3.5)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    course = []
    for k, (x, y) in enumerate(spots):
        z = middle + swing * math.sin(phase + 2.0 * math.pi * waves * k / count) + rng.uniform(-1.0, 1.0)
        z = min(max(z, low), high)
        if z - OPENING / 2 < 2.0 * POST:  # too low for a sill worth the name: the opening stands on the floor
            z = OPENING / 2
        before, after = spots[k - 1], spots[(k + 1) % count]
        bearing = math.atan2(after[1] - before[1], after[0] - before[0])
        course.append(Gate(float(x), float(y), float(z), int(round(bearing / (math.pi / 2))) % 4))
    return course


def frames(course: list[Gate]) -> list[tuple[float, float, float, float, float, float]]:
    """Every box of every gate's frame."""
    return [box for gate in course for box in gate.boxes()]


def start_spot(course: list[Gate], line: "RaceLine | None" = None) -> tuple[float, float, float]:
    """Where the drone stands before a race: ``(x, y, bearing)``, on the floor under the line, facing along it.

    It is half-way round the stretch that leads from the last gate to the
    first, so the first gate is the first thing it comes to.
    """
    line = line or RaceLine(course)
    along = line.marks[-1] + 0.5 * ((line.marks[0] - line.marks[-1]) % line.length)
    x, y, _ = line.point(along)
    ahead = line.point(along + 2.0)
    return float(x), float(y), math.atan2(ahead[1] - y, ahead[0] - x)


class RaceLine:
    """The line a racer flies: a smooth closed curve through the middle of every gate, with a speed all the way round.

    ``fastest`` is the speed on the straights. In a bend the speed is whatever
    keeps the sideways acceleration to ``grip``; before a bend it comes down
    no faster than ``brake``, and after it goes up no faster than ``push``
    (all three in m/s^2).

    ``via`` are points it is led through on its way from one gate to the next,
    to get round whatever stands there (env/hurdles.py): ``{2: [point, point]}``
    is two of them between gate 2 and the one after it.
    """

    def __init__(
        self,
        course: list[Gate],
        fastest: float = 20.0,
        grip: float = GRIP,
        push: float = 10.0,
        brake: float = 8.0,
        spacing: float = 0.5,
        pull: float = 0.8,
        via: dict[int, list[Point]] | None = None,
    ):
        if len(course) < 3:
            raise ValueError("a race line needs at least three gates")
        self.course = list(course)
        centres = np.array([gate.centre for gate in course])
        count = len(course)
        # The way the line runs through each gate: between the way the gate faces and the way from the
        # gate before to the gate after. (Straight through would mean an S-bend on the way to a gate
        # that stands askew to the ring; straight from gate to gate would go through such a gate at a slant.)
        runs = []
        for k, gate in enumerate(course):
            chord = centres[(k + 1) % count] - centres[k - 1]
            chord = chord / np.linalg.norm(chord)
            run = np.array(gate.normal) + 0.6 * chord
            runs.append(run / np.linalg.norm(run))
        # Everything it goes through, in order: the gates, and between them the points it is led round by. (At one of
        # those it runs the way from the thing before to the thing after.)
        stops, ways, at_gate = [], [], []
        for k in range(count):
            chain = [centres[k], *(np.array(point, dtype=float) for point in (via or {}).get(k, ())), centres[(k + 1) % count]]
            at_gate.append(len(stops))
            for i in range(len(chain) - 1):
                chord = chain[i + 1] - chain[i - 1]
                stops.append(chain[i])
                ways.append(chord / np.linalg.norm(chord) if i else runs[k])
        # A curve from each of them to the next that leaves the one and arrives at the other along those ways.
        dense, starts = [], []
        for k in range(len(stops)):
            a, b = stops[k], stops[(k + 1) % len(stops)]
            reach = pull * float(np.linalg.norm(b - a))
            ma, mb = reach * ways[k], reach * ways[(k + 1) % len(stops)]
            pieces = max(8, int(4.0 * np.linalg.norm(b - a) / spacing))
            t = np.linspace(0.0, 1.0, pieces, endpoint=False)[:, None]
            curve = (
                (2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * ma
                + (-2 * t**3 + 3 * t**2) * b + (t**3 - t**2) * mb
            )  # fmt: skip
            starts.append(len(dense))
            dense.extend(curve)
        dense = np.array(dense)
        steps = np.linalg.norm(np.roll(dense, -1, axis=0) - dense, axis=1)
        travelled = np.concatenate(([0.0], np.cumsum(steps)))
        self.length = float(travelled[-1])  # m: once round
        # The same curve again, as points evenly spaced along it.
        points = max(16, int(round(self.length / spacing)))
        self.spacing = self.length / points
        at = np.arange(points) * self.spacing
        closed = np.vstack([dense, dense[:1]])
        self.points = np.stack([np.interp(at, travelled, closed[:, k]) for k in range(3)], axis=1)
        self.marks = [float(travelled[starts[i]]) for i in at_gate]  # m: how far round the line each gate is
        # How sharply it bends at each point, from the point before and the point after.
        back, on = np.roll(self.points, 1, axis=0), np.roll(self.points, -1, axis=0)
        bend = np.linalg.norm(on - 2.0 * self.points + back, axis=1) / self.spacing**2
        # (Smoothed a little: the bend at one point is the average over the metre or so around it.)
        spread = max(1, int(round(1.0 / self.spacing)))
        bend = sum(np.roll(bend, shift) for shift in range(-spread, spread + 1)) / (2 * spread + 1)
        self.bend = bend
        # Which way it bends, and how sharply, as a vector (1/m): towards the middle of the bend.
        curl = (on - 2.0 * self.points + back) / self.spacing**2
        self.curls = sum(np.roll(curl, shift, axis=0) for shift in range(-spread, spread + 1)) / (2 * spread + 1)
        speed = np.minimum(fastest, np.sqrt(grip / np.maximum(bend, 1e-9)))
        # Climbing takes thrust that is then not there for speed: slower where the line rises steeply.
        rise = (on[:, 2] - back[:, 2]) / (2.0 * self.spacing)
        speed = np.minimum(speed, fastest / (1.0 + 1.5 * np.maximum(rise, 0.0)))
        for _ in range(2):  # (twice round, because the line has no beginning: the last point brakes for the first)
            for i in range(points - 1, -1, -1):  # brake in time for what follows
                speed[i] = min(speed[i], math.sqrt(speed[(i + 1) % points] ** 2 + 2.0 * brake * self.spacing))
            for i in range(points):  # and gather speed no faster than it can
                speed[i] = min(speed[i], math.sqrt(speed[i - 1] ** 2 + 2.0 * push * self.spacing))
        self.speeds = speed

    def point(self, along: float) -> Point:
        """The point this many metres round the line (it goes on round: any number will do)."""
        at = (along % self.length) / self.spacing
        i = int(at) % len(self.points)
        a, b = self.points[i], self.points[(i + 1) % len(self.points)]
        t = at - int(at)
        return tuple(float(a[k] + t * (b[k] - a[k])) for k in range(3))

    def speed(self, along: float) -> float:
        """The speed to be flying at there (m/s)."""
        return float(self.speeds[int(round((along % self.length) / self.spacing)) % len(self.speeds)])

    def curl(self, along: float) -> Point:
        """Which way the line bends there, and how sharply: a vector towards the middle of the bend (1/m)."""
        return tuple(float(c) for c in self.curls[int(round((along % self.length) / self.spacing)) % len(self.curls)])

    def stretch(self, gate: int) -> tuple[float, float]:
        """The stretch that leads to this gate, from the gate before it: ``(from, to)`` in metres round the line."""
        start, end = self.marks[gate - 1], self.marks[gate]
        if end <= start:
            end += self.length
        return start, end

    def nearest(self, position, gate: int) -> tuple[float, float]:
        """Where on the stretch leading to this gate is nearest to a point: ``(metres round the line, how far off)``."""
        start, end = self.stretch(gate)
        first, last = int(math.ceil(start / self.spacing)), int(math.floor(end / self.spacing))
        index = np.arange(first, last + 1) % len(self.points)
        gaps = np.linalg.norm(self.points[index] - np.asarray(position, dtype=float), axis=1)
        best = int(np.argmin(gaps))
        along = (first + best) * self.spacing
        # Between two points of the line: slide along to the place level with the drone.
        a, b = self.points[index[best]], self.points[(index[best] + 1) % len(self.points)]
        t = float(np.dot(np.asarray(position, dtype=float) - a, b - a)) / self.spacing**2
        t = min(max(t, -1.0), 1.0)
        return min(max(along + t * self.spacing, start), end), float(gaps[best])


class Race:
    """The rules of a race: which gate is next, how many laps are done, and the clock."""

    def __init__(self, course: list[Gate], laps: int = LAPS):
        self.course = list(course)
        self.laps = laps
        self.restart()

    def restart(self) -> None:
        self.next = 0  # the gate to fly through next
        self.passed = 0  # how many gates have been flown through, in order, since the start
        self.lap = 0  # laps finished
        self.clock: float | None = None  # s since the first gate was first flown through (None: not yet)
        self.lap_clock = 0.0  # s into the present lap
        self.lap_times: list[float] = []
        self.finished: float | None = None  # the time the whole race took, once it is over
        self.just_passed: int | None = None  # the gate flown through on this tick, if one was

    @property
    def gate(self) -> Gate:
        """The gate to fly through next."""
        return self.course[self.next]

    @property
    def best_lap(self) -> float | None:
        return min(self.lap_times) if self.lap_times else None

    @property
    def running(self) -> bool:
        """Is the clock running?"""
        return self.clock is not None and self.finished is None

    def update(self, before, now, dt: float) -> bool:
        """The drone flew from ``before`` to ``now`` in ``dt`` seconds. True if that took it through the next gate."""
        self.just_passed = None
        if self.running:
            self.clock += dt
            self.lap_clock += dt
        if not self.gate.crossed(before, now):
            return False
        self.just_passed = self.next
        if self.next == 0:
            if self.clock is None:  # the flying start
                self.clock = self.lap_clock = 0.0
            elif self.finished is None:  # round again: a lap done
                self.lap += 1
                self.lap_times.append(self.lap_clock)
                self.lap_clock = 0.0
                if self.lap >= self.laps:
                    self.finished = self.clock
        self.passed += 1
        self.next = (self.next + 1) % len(self.course)
        return True


class Guide:
    """Leads a pilot round the racing line: at every moment, a point to fly at and a speed to fly at.

    The point (the "carrot") runs along the line ahead of the drone, further
    ahead the faster the drone is going: 0.4 s of flight, and never less than
    3 m or more than 8 m. The speed is the line's own speed a quarter of a
    second further on than the drone is, so that the pilot hears of a bend in
    time to slow for it.

    The drone's place on the line is only ever looked for on the stretch that
    leads to the next gate, so it cannot be led through the gates out of
    order. One that has gone past the next gate without going through it is
    led back round in front of it.
    """

    NEAREST, SECONDS, FURTHEST = 3.0, 0.4, 8.0  # the carrot's lead: metres at least, seconds of flight, metres at most
    HEARD = 0.25  # s: how far ahead of the drone the speed is read
    BACK = 8.0  # m: a drone that missed a gate is led back to this far in front of it...
    ROUND = 4.0  # m: ...round a point this far out beyond the post on its own side
    SLOWLY = 4.0  # m/s: and at this speed
    LEAN_IN = 1.0  # how much of the lean a bend will need is asked for ahead of time (0: none)
    SHORT = 2.0  # m/s: slower than the line's speed by more than this, it is leant in for its own speed plus this
    STIFF = 3.0  # per second: how hard the flight controller pushes for each m/s it is short of the speed asked for
    FAR, CLOSE = 4.0, 1.0  # m: further than FAR from the line it has left it, and has to get within CLOSE to be back on
    JOIN = 3.0  # m/s^2: on its way to the line, it flies no faster than it can stop at this rate...
    CREEP = 2.0  # m/s: ...but never slower than this

    def __init__(self, line: RaceLine, race: Race):
        self.line, self.race = line, race
        self.along = line.stretch(0)[0]  # m round the line: where the drone has got to
        self.off = 0.0  # m: how far from the line it is
        self.carrot: Point = line.point(self.along)
        self.pace = 0.0
        self.missed = False  # has it gone past the next gate without going through?
        self.joined = False  # is it on the line? (not at first: it starts on the floor under it)

    def update(self, position, speed: float) -> tuple[Point, float]:
        """Where the drone is and how fast it is going -> ``(carrot, pace)``."""
        line, gate = self.line, self.race.gate
        ahead = gate.ahead_of(position)
        along, off = line.nearest(position, self.race.next)
        # Past the gate's plane, with the whole stretch that leads to the gate behind it: it went by on the outside.
        # (Past the plane is not enough: the line often comes round to a gate from beyond it.)
        if ahead > 1.0 and along >= line.stretch(self.race.next)[1] - 0.5:
            self.missed = True
        elif ahead < -0.5 * self.BACK:
            self.missed = False
        if self.missed:
            n, left = gate.normal, gate.across
            off = left[0] * (position[0] - gate.x) + left[1] * (position[1] - gate.y)
            side = math.copysign(gate.width / 2 + POST + self.ROUND, off)
            if ahead > -1.0:  # still level with the gate or past it: out round the post first
                deep = -2.0
            else:  # round it: now to a point in front of the opening
                deep, side = -self.BACK, 0.0
            self.carrot = (gate.x + deep * n[0] + side * left[0], gate.y + deep * n[1] + side * left[1], gate.z)
            self.pace = self.SLOWLY
            self.along, self.off = line.stretch(self.race.next)[1] - self.BACK, math.dist(position, self.carrot)
            return self.carrot, self.pace
        self.along, self.off = along, off
        if off > self.FAR:
            self.joined = False
        elif off < self.CLOSE:
            self.joined = True
        if not self.joined:
            # A long way from the line (standing on the pad under it, say): straight to the nearest part of
            # it first, no faster than it can stop in the distance that is left, and only then along it.
            self.carrot = line.point(along + 1.0)
            self.pace = min(line.speed(along), max(self.CREEP, math.sqrt(2.0 * self.JOIN * off)))
            return self.carrot, self.pace
        lead = min(max(self.SECONDS * speed, self.NEAREST), self.FURTHEST)
        carrot = line.point(self.along + lead)
        pace = line.speed(self.along + self.HEARD * speed)
        # In a bend, a pilot that flies straight at the carrot is always a little late: it only starts to
        # turn once the carrot has moved round. So the carrot is put further into the bend, by as much as
        # the bend will need: the sideways acceleration it takes (speed squared, times how sharply the line
        # bends) as the extra speed that makes a flight controller lean that hard.
        into = line.curl(self.along + self.HEARD * speed)
        gap = math.dist(carrot, position)
        if gap > 1e-6 and self.LEAN_IN > 0.0:
            # (For the speed it is really doing, if that is well short of the line's: a slow drone leant
            # into the bend as far as a fast one needs would cut the corner, into the gate's post.)
            going = min(pace, speed + self.SHORT)
            want = [pace * (c - p) / gap + self.LEAN_IN * going * going * bend / self.STIFF for c, p, bend in zip(carrot, position, into)]
            size = math.sqrt(sum(w * w for w in want))
            carrot = tuple(p + lead * w / size for p, w in zip(position, want))
            pace = size
        self.carrot, self.pace = carrot, pace
        return self.carrot, self.pace
