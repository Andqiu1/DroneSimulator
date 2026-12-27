"""Finding the way with nothing but the drone's own senses.

    finder = Wayfinder.for_drone(env)
    steer = finder.step(Senses.of(env.readings, direction_of_the_pad), env.dt)
    # steer.velocity: which way to fly (m/s, world axes); steer.face: which way to point the nose

This is the hardest of the three ways the autopilot can be asked to fly:

    everything   it is handed the whole room, and plans its path before take-off
    own map      it maps the room with its camera, and plans its path on that map
    sensors      this file: no map to plan on, and no planner at all

What it is told about the pad is a **direction**: "the pad is that way". Not
how far, not where the drone itself is: there is no position fix here. (Think
of a radio beacon and a direction-finding aerial.) Everything else comes from
the drone's own instruments:

    camera         what is in front of it, and how far away (it looks forwards and down)
    rangefinders   how far its feet are above whatever is under it, and how much
                   air there is over its head
    AHRS           which way up it is, and which way it is facing
    optical flow   how fast it is moving

So it has to feel its way, the way you would cross a dark room towards a
ringing phone. It works like this:

1. **Remember what has been seen.** Each picture shows where there is
   something (a ray ended there) and where there is nothing (the ray passed
   through). The drone keeps a sketch of both, drawn around the place it took
   off from. It places things in the sketch by *dead reckoning*: adding up its
   own speed to keep track of how far it has moved. Nothing else tells it
   where it is.

2. **Only fly where it has looked.** A move is allowed only through air it
   has seen to be empty, and no nearer than 45 cm to anything it has seen to
   be solid (40 cm above and below it). It flies nose-first, so its camera
   sees a place before it gets there. To go up it uses the rangefinder on its back, because the camera
   cannot look up. Whatever that rangefinder touches goes into the sketch as
   well: it is the only way the drone learns what it has flown under.

3. **Pick a direction, a little at a time.** Ten times a second it considers
   flying level in every direction, at its own height and at heights above
   and below, and scores each one:

       how far from the pad's direction it points      (less is better)
       how far it could fly that way before being stopped  (more is better)
       whether it has been that way already            (breadcrumbs: avoid)
       whether the height suits the approach           (see 4)

   and takes the best. There is no path: just the next stretch.

4. **Go round things with one hand on the wall.** If it can see an opening a
   little to one side (no more than 60 degrees, and a way that gets it a metre
   further on than straight ahead does), it simply flies through. Otherwise,
   when the way to the pad is blocked, it turns aside, left or right, and from
   then on it keeps the thing that is in the way on the same hand: at every step it takes the first open
   direction it finds, starting from the side the thing is on. So it slides
   along a wall, round its corners and in and out of its dead ends, however
   far from the pad's direction that takes it. (This is how you get out of a
   maze. Without it the drone dithers in front of a long wall, because turning
   back always looks a little better than going on.)

   It lets go of the wall when a way towards the pad opens up, at its own
   height or any other, *and* taking it would get the drone further on than
   it has been at any time since it met the wall. Without that second half it
   would let go too soon: back away from a wall, see open air towards the
   pad, and fly straight back into the same wall, for ever.

   Five more things keep that from taking all day:

   - *A dead end.* If the wall leads it into a corner, it turns back and
     tries the other end of the wall, instead of following the next wall all
     the way round the room. (Once for each pad. If the other end is a dead
     end too, it does go all the way round.)
   - *Doors and windows.* Feeling along a wall, it also feels the wall a
     metre higher and a metre lower. If it has seen that the wall opens
     sooner there (a doorway under it, a window over it), it changes height
     and carries on from there.
   - *A hand on nothing.* If it has turned right round without getting a
     metre and a half from where it began, its hand was never on anything.
     It lets go and looks again, instead of writing that height off.
   - *It remembers where it got past.* Each place where it let go of a wall
     is noted. The next time something is in the way near one of those
     places, that is the way round it tries first.
   - *It remembers the way back.* Sent back to somewhere it has been (the
     charging station), it follows its own trail there, cutting the corners
     it can see across, instead of finding the way all over again.

   If it comes right round to where it began, there is no way through at
   that height, and it tries again higher or lower: a wall may have a doorway
   near the floor and nothing at all up by the ceiling.

5. **Fly at door height, and come in from above.** Left to itself it
   travels about a metre and a half above the ground, where doorways and
   windows are. But it also wants to see the pad a little below the horizon,
   so it climbs for a pad that is up on a roof, and when the pad is almost
   straight below it comes down on it.

6. **Notice a mistake.** If it lands and the pad is still straight below, the
   pad is *underneath* what it landed on. It takes off again, flies clear,
   comes down beside it and goes in underneath. (It works the same thing out
   without touching down: over the edge of a roof, or kept from going down
   for three seconds by something just under its propellers, such as a beam
   beside the pad.) And the other way up: if the
   pad is well above it and something is over its head, the pad is *on top*
   of that thing. It flies straight on until there is open sky over it,
   climbs, and comes back in over the top.

It is slower than a planner and it does not always find the short way: it
cannot know about a doorway it has not seen. That is the point of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from env.camera import Camera
from env.rotations import euler_from_quat, rotate
from env.world import NOTHING, TARGET


def _wrap(angle):
    """An angle brought into -180..180 degrees (radians in, radians out). Works on arrays too."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Senses:
    """All the Wayfinder is ever given: one tick's worth of what the drone can sense."""

    quat: tuple  # AHRS: which way up, and which way round
    velocity: tuple  # m/s, optical flow
    camera: np.ndarray  # the picture
    below: float  # m, rangefinder: feet above whatever is underneath
    above: float  # m, rangefinder: clear air overhead
    feet: int  # how many feet are on the ground
    goal: tuple | None  # which way the pad is: a direction (length 1), never a distance

    @classmethod
    def of(cls, readings, toward) -> "Senses":
        """From the drone's instruments, and a pointer towards the pad (only its direction is kept)."""
        goal = None
        if toward is not None:
            size = math.sqrt(sum(c * c for c in toward))
            goal = tuple(c / size for c in toward) if size > 1e-9 else None
        return cls(
            quat=tuple(readings.quat),
            velocity=tuple(readings.velocity),
            camera=readings.camera,
            below=float(readings.below),
            above=float(readings.above),
            feet=int(readings.feet),
            goal=goal,
        )

    def shrunk(self, lengths: float, speeds: float) -> "Senses":
        """The same moment in a room that many times smaller, flown that many times slower (see ``for_drone``)."""
        if lengths == 1.0 and speeds == 1.0:
            return self
        return replace(
            self, velocity=tuple(v / speeds for v in self.velocity), below=self.below / lengths, above=self.above / lengths
        )


@dataclass
class Steer:
    """What the Wayfinder asks of whoever flies the drone."""

    velocity: tuple = (0.0, 0.0, 0.0)  # m/s, world axes
    face: float | None = None  # rad: turn the nose this way (None: leave it where it is)
    land: bool = False  # coming down on the pad: keep descending until the feet are on it
    doing: str = ""  # a word for the screen: what it is up to


class Memory:
    """A sketch of what the drone has seen, drawn around the place it started from.

    Every small cube of space is one of: not looked at yet, seen empty, or
    seen to have something in it. From the cubes with something in them come
    two more marks: ``near`` (closer to a seen surface than the drone likes to
    fly) and ``tight`` (closer than it will ever go).
    """

    CELL = 0.2  # m
    SPAN = (40.0, 40.0, 12.0)  # m: the sketch reaches 20 m each way from the start, and 6 m up and down
    # m, sideways and up/down: how close to a surface it will choose to fly. (The drone is 24 cm from its
    # middle to the tip of a propeller, and a cube is 20 cm: this leaves about 10 cm to spare, and a way
    # through an opening a metre and a half wide, the narrowest that the courses have, that is 60 cm wide.)
    NEAR = (0.45, 0.4)
    TIGHT = (0.38, 0.28)  # m: and how close it will ever let itself get
    BELIEVE = 2  # a cube counts as solid once this many pictures have shown something in it
    STEP = 0.1  # m: how finely rays through the sketch are checked
    FELT = 6.0  # m: what the rangefinder over its head touches nearer than this goes into the sketch
    TRAIL = 0.4  # m: the size of a breadcrumb cube

    def __init__(self, camera: Camera, lens, tilt: float):
        self.camera = camera
        self._lens = tuple(lens)  # where the lens is, from the middle of the drone
        self._tilt = tilt
        self.shape = tuple(int(round(span / self.CELL)) for span in self.SPAN)
        self.corner = -0.5 * np.asarray(self.SPAN)  # the sketch's lowest corner: the start is in the middle
        self.empty = np.zeros(self.shape, dtype=bool)
        self.hits = np.zeros(self.shape, dtype=np.uint8)
        self.near = np.zeros(self.shape, dtype=bool)
        self.tight = np.zeros(self.shape, dtype=bool)
        self.trail = np.zeros(tuple(int(round(span / self.TRAIL)) for span in self.SPAN), dtype=np.float32)
        self.pictures = 0
        self._last = None
        far = camera.params.max_range
        self._see_to = far - 0.5  # m: a surface dimmer than this is too faint to place
        # Points along a ray at which to note "the ray got this far": one a cube. Every other
        # picture starts half a cube further on, so that between them no cube is stepped over.
        self._ticks = [np.arange(start, far, self.CELL, dtype=np.float32) for start in (0.5 * self.CELL, self.CELL)]
        reach = int(math.ceil(self.NEAR[0] / self.CELL)) + 1
        span = np.arange(-reach, reach + 1)
        self._around = np.stack(np.meshgrid(span, span, span, indexing="ij"), axis=-1).reshape(-1, 3)
        self._shape = np.asarray(self.shape)
        self._felt = None  # where the rangefinders' readings were last added, and what they were

    # ------------------------------------------------------------------ drawing the sketch
    def _cells(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which cube each point is in, and whether that cube is inside the sketch at all."""
        cells = np.floor((points - self.corner) / self.CELL).astype(np.intp)
        return cells, ((cells >= 0) & (cells < self._shape)).all(axis=-1)

    def _flat(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray | bool]:
        """The same, as one number for each cube (its place in the grids laid out flat): quicker to work with.

        The second thing returned is simply True when every point is inside the sketch, as nearly always.
        """
        at = (points - self.corner) * (1.0 / self.CELL)
        cells = at.astype(np.int32)
        nx, ny, nz = self.shape
        x, y, z = cells[..., 0], cells[..., 1], cells[..., 2]
        flat = (x * ny + y) * nz + z
        if at.min() >= 0.0 and x.max() < nx and y.max() < ny and z.max() < nz:
            return flat, True
        inside = (at >= 0.0).all(axis=-1) & (x < nx) & (y < ny) & (z < nz)
        return flat, inside

    def look(self, position, quat, image) -> bool:
        """Add the camera's picture to the sketch. False if it is the picture already added."""
        if image is None or image is self._last:  # (None: the camera is turned off)
            return False
        self._last = image
        self.pictures += 1
        distance, kind = self.camera.decode(image)
        distance, kind = distance.ravel(), kind.ravel()
        lens = np.asarray(position) + np.asarray(rotate(quat, self._lens))
        directions = self.camera.ray_directions(Camera.basis(quat, self._tilt))

        # Empty air: everything a ray passed through before it hit something.
        # (It stops a little short, because the distance is a little noisy.)
        ticks = self._ticks[self.pictures % 2]
        clear_to = (np.minimum(distance, self.camera.params.max_range) - 0.15).astype(np.float32)
        reached = ticks[None, :] < clear_to[:, None]
        along = lens.astype(np.float32) + ticks[None, :, None] * directions.astype(np.float32)[:, None, :]
        cubes, inside = self._flat(along)
        self.empty.reshape(-1)[cubes[reached & inside]] = True  # (``inside`` is plain True when all of them are)

        # Surfaces: where the rays ended. (The pad's beacon glows, but it is not a thing to bump into.)
        ended = (kind != NOTHING) & (kind != TARGET) & (distance < self._see_to)
        if ended.any():
            self._surfaces(lens + distance[ended, None] * directions[ended], directions[ended])
        return True

    def _surfaces(self, points: np.ndarray, directions: np.ndarray) -> None:
        """Note that the camera saw something at each of these points."""
        # Step a little way into the surface, so a point on the face of a thing counts for the thing's own cube.
        flat, inside = self._flat(points + 0.05 * directions)
        if inside is not True:
            flat, points = flat[inside], points[inside]
        if not len(flat):
            return
        cubes, which = np.unique(flat, return_inverse=True)
        hits = self.hits.reshape(-1)
        seen = hits[cubes]
        hits[cubes] = np.minimum(seen, 249) + 1
        fresh = seen + 1 == self.BELIEVE  # cubes that have just become believable
        if not fresh.any():
            return
        # Where the surface is in each of those cubes: the average of the points that landed in it.
        count = np.bincount(which, minlength=len(cubes))
        found = np.stack([np.bincount(which, weights=points[:, k], minlength=len(cubes)) for k in range(3)], axis=1)
        found = (found / count[:, None])[fresh]
        self.empty.reshape(-1)[cubes[fresh]] = False
        cubes = np.stack(np.unravel_index(cubes[fresh], self.shape), axis=1)
        # Mark every cube whose middle is too close to that surface.
        around = cubes[:, None, :] + self._around[None, :, :]
        offset = (around + 0.5) * self.CELL + self.corner - found[:, None, :]
        sideways, updown = np.hypot(offset[..., 0], offset[..., 1]), np.abs(offset[..., 2])
        inside = ((around >= 0) & (around < self._shape)).all(axis=-1)
        for marks, (wide, tall) in ((self.near, self.NEAR), (self.tight, self.TIGHT)):
            close = around[inside & (sideways <= wide) & (updown <= tall)]
            marks[close[:, 0], close[:, 1], close[:, 2]] = True

    def feel(self, position, below: float, above: float, drop: float, reach: float) -> None:
        """Add what the two rangefinders say: the air under the feet and over the head is empty that far.

        And whatever stopped the beam over its head is a surface: the underside
        of something, or the ceiling. The camera cannot look up, so this is the
        only way the drone learns what it has flown under. (Like a picture, one
        reading alone is not believed.)
        """
        x, y, z = position
        felt = (round(x / 0.05), round(y / 0.05), round(z / 0.05), round(below / 0.1), round(above / 0.1))
        if felt == self._felt:
            return  # it has not moved, and they say what they said
        self._felt = felt
        if 0.0 <= above < self.FELT:
            self._surfaces(np.array([[x, y, z + above]]), np.array([[0.0, 0.0, 1.0]]))
        low = z - drop - max(0.0, below) + 0.15  # (stopping short of the surface itself)
        high = z + max(0.0, above) - 0.15
        if high <= low:
            return
        heights = np.arange(low, high, 0.5 * self.CELL)
        # The beam over the drone is as wide as the drone. The one under it is only as wide as its legs,
        # and hears the nearest thing in it: so only the air under its middle is known to be empty that far.
        for span, levels in (((0.0,), heights[heights < z]), ((-0.8 * reach, 0.0, 0.8 * reach), heights[heights >= z])):
            if len(levels):
                span = np.asarray(span)
                points = np.stack(np.meshgrid(x + span, y + span, levels, indexing="ij"), axis=-1).reshape(-1, 3)
                cubes, inside = self._flat(points)
                self.empty.reshape(-1)[cubes if inside is True else cubes[inside]] = True

    def visit(self, position, seconds: float, reach: float = 0.0) -> None:
        """Drop a breadcrumb: the drone has spent this long here. And where the drone is, there is air."""
        if reach > 0.0:
            span = np.array([-0.8 * reach, 0.0, 0.8 * reach])
            body = np.stack(np.meshgrid(span, span, (0.0,), indexing="ij"), axis=-1).reshape(-1, 3) + np.asarray(position)
            cubes, inside = self._flat(body)
            self.empty.reshape(-1)[cubes if inside is True else cubes[inside]] = True
        cell = np.floor((np.asarray(position) - self.corner) / self.TRAIL).astype(int)
        if ((cell >= 0) & (cell < self.trail.shape)).all():
            self.trail[cell[0], cell[1], cell[2]] = min(6.0, self.trail[cell[0], cell[1], cell[2]] + seconds)

    def forget_the_trail(self) -> None:
        self.trail[:] = 0.0

    # ------------------------------------------------------------------ reading the sketch
    def reach(self, origin, directions, length: float, blind=0.0, squeeze: bool = False, known: bool = True):
        """How far the drone could fly from ``origin`` along each direction: ``(metres, what stopped it)``.

        What stopped it is 0 (nothing, within ``length``), 1 (too close to
        something seen) or 2 (air nobody has looked at). ``blind`` is a
        stretch at the start where not having looked is forgiven (the camera
        cannot see just above itself). ``squeeze`` forgives a start that is
        closer to things than the drone likes: for the first half metre only
        ``tight`` stops it. ``known=False`` lets it through unseen air.
        """
        origin = np.asarray(origin, dtype=float)
        directions = np.atleast_2d(np.asarray(directions, dtype=float))
        t = np.arange(self.STEP, length + 1e-9, self.STEP)  # (the same points ``Wayfinder._tight_free`` looks at)
        cubes, inside = self._flat(origin + t[None, :, None] * directions[:, None, :])
        if inside is True:
            inside = np.ones(cubes.shape, dtype=bool)
        cubes = np.where(inside, cubes, 0)
        close = self.near.reshape(-1)[cubes]
        if squeeze:
            close = np.where(t[None, :] <= 0.5, self.tight.reshape(-1)[cubes], close)
        close &= inside
        unseen = ~(self.empty.reshape(-1)[cubes] & inside)
        if known:
            unseen &= t[None, :] > np.reshape(np.asarray(blind, dtype=float), (-1, 1))
        else:
            unseen &= ~inside
        stopped = close | unseen
        first = stopped.argmax(axis=1)
        any_stop = stopped.any(axis=1)
        rows = np.arange(len(directions))
        free = np.where(any_stop, t[first] - self.STEP, length)
        why = np.where(any_stop, np.where(close[rows, first], 1, 2), 0)
        return free, why

    def crumbs(self, points: np.ndarray) -> np.ndarray:
        """How well-trodden each of these points is: 0 (never been), 1 (a second and a half there), up to 4."""
        cells = np.floor((points - self.corner) / self.TRAIL).astype(np.intp)
        inside = ((cells >= 0) & (cells < np.asarray(self.trail.shape))).all(axis=-1)
        cells = np.where(inside[..., None], cells, 0)
        return self.trail[cells[..., 0], cells[..., 1], cells[..., 2]] / 1.5 * inside

    def state(self, point) -> tuple[bool, bool, bool]:
        """(seen empty, near something, tight against something) for the cube this point is in."""
        cell, inside = self._cells(np.asarray(point, dtype=float))
        if not inside:
            return False, False, False
        cell = tuple(cell)
        return bool(self.empty[cell]), bool(self.near[cell]), bool(self.tight[cell])

    def push_away(self, point, within: float = 0.8) -> np.ndarray:
        """A direction (world axes, length up to 1) that leads away from the solid things close to ``point``."""
        cell, inside = self._cells(np.asarray(point, dtype=float))
        if not inside:
            return np.zeros(3)
        n = int(math.ceil(within / self.CELL))
        low, high = np.maximum(cell - n, 0), np.minimum(cell + n + 1, self._shape)
        solid = np.argwhere(self.hits[low[0] : high[0], low[1] : high[1], low[2] : high[2]] >= self.BELIEVE)
        if not len(solid):
            return np.zeros(3)
        away = np.asarray(point) - ((solid + low + 0.5) * self.CELL + self.corner)
        distance = np.linalg.norm(away, axis=1)
        close = distance < within
        if not close.any():
            return np.zeros(3)
        push = (away[close] / np.maximum(distance[close], 0.05)[:, None] ** 3).sum(axis=0)
        size = np.linalg.norm(push)
        return push / size if size > 1e-9 else np.zeros(3)

    def level_under(self, position, down: float, reach: float) -> bool:
        """Is there ground under the whole drone, ``down`` metres below it? False at the edge of a roof.

        It is an edge if, under any corner of the drone, the camera has seen
        empty air where the ground ought to be. (A ray that skims a surface can
        leave "empty" on a cube that has something in it: that is not air.)
        An edge can hide half a cube inside the sketch, so it looks half a cube
        further out as well: there it wants to see a real drop, air two cubes
        deep, because the odd cube of "air" just under a floor is only noise.
        """
        x, y, z = position
        empty, hits = self.empty.reshape(-1), self.hits.reshape(-1)

        def air(reach: float, depths) -> bool:
            span = np.array([-reach, 0.0, reach])
            found = None
            for depth in depths:
                corners = np.stack(np.meshgrid(x + span, y + span, (z - down - depth,), indexing="ij"), axis=-1)
                cubes, inside = self._flat(corners.reshape(-1, 3))
                if inside is not True:
                    cubes = np.where(inside, cubes, 0)
                here = empty[cubes] & (hits[cubes] < self.BELIEVE) & inside
                found = here if found is None else found & here
            return bool(np.any(found))

        return not (air(reach, (0.5 * self.CELL,)) or air(reach + 0.5 * self.CELL, (0.5 * self.CELL, 1.5 * self.CELL)))

    def plan_view(self) -> tuple[np.ndarray, np.ndarray]:
        """The sketch from above: ``(height of the tallest solid cube, has it been looked at)`` per square."""
        solid = self.hits >= self.BELIEVE
        levels = (np.arange(self.shape[2]) + 1) * self.CELL + self.corner[2]
        tallest = np.where(solid.any(axis=2), (solid * levels).max(axis=2, initial=-np.inf, where=solid), -np.inf)
        return tallest, self.empty.any(axis=2) | solid.any(axis=2)


class Wayfinder:
    """Steers a drone to the pad by its own senses. See the top of this file for how."""

    # --- how it likes to fly
    FAST = 1.4  # m/s: as fast as it will go with a long clear stretch ahead
    CLIMB, SINK = 1.0, 0.8  # m/s
    LOOK = 4.0  # m: how far ahead it weighs a direction up
    ROOM = 0.35  # m: a direction with less clear air than this is not worth flying
    STOP = 0.15  # m: it is at a standstill with this much clear air ahead...
    QUICKEN = 0.7  # ...and gains this much speed (m/s) for each metre more
    FACING = math.radians(25.0)  # it sets off once its nose is within this of the way it is going
    CRUISE = 1.5  # m above the ground: where it likes to travel (and how high it climbs straight after take-off)
    HEADROOM = 0.45  # m of air it keeps over its head
    FOOTROOM = 0.3  # m of air it keeps under its feet while travelling
    LEVEL = 0.4  # m between the heights it considers
    UP, DOWN = 4, 8  # how many of them above where it is, and below
    BEARINGS = 36  # directions it considers at each height
    DECIDE = 0.1  # s between decisions
    VIEW_UP = math.radians(15.0)  # the camera sees no higher than this above level flight
    # --- the approach
    SLOPE = math.radians(12.0)  # it likes to see the pad at least this far below the horizon
    LOW_SLOPE = math.radians(4.0)  # ...or only this far, when the pad is underneath something
    SLOPE_GAIN = 1.2 / math.radians(10.0)  # m of height it wants to gain per radian the pad is too high
    OVER = math.radians(55.0)  # the pad is "below" once it is this far under the horizon
    STILL_OVER = math.radians(15.0)  # ...and, on the way down, for as long as it is this far under
    ON_TARGET = 0.2  # m: it comes down once it is this close to straight above the pad
    # --- what a direction costs
    W_TURN = 1.0  # pointing straight away from the pad
    W_LOW = 0.25  # per metre lower than it would like to be
    W_HIGH = 0.12  # per metre higher (less: up high there is less in the way)
    W_HIGH_UNDER = 0.4  # ...but a lot, when the pad is underneath something: it has to get down beside it
    W_RISE = 0.1  # per metre it would have to climb or sink to get there (that takes time)
    W_DEAD = 0.8  # a height at which it has been all the way round and found no way through
    AHEAD = math.radians(15.0)  # this close to the pad's direction counts as "towards the pad"
    ASIDE = math.radians(30.0)  # turning this far away from it is "going round something"
    STUB = 0.75  # m: going round something, a direction with less clear air than this is passed over
    HAND = math.radians(100.0)  # ...and the first direction it tries is this far round towards the thing
    GAIN = 0.3  # m: letting go must get it this much further on than where it met the thing
    OPEN_REACH = 1.5  # m: (it counts on no more clear air than this when it works that out)
    THROUGH = math.radians(60.0)  # a way no further aside than this, that gets it PAST metres further on than
    PAST = 1.0  # straight ahead does, is an opening it can see: it flies through, and does not go round
    LOST = 1.5  # m: turned right round without getting this far from where it began, its hand is on nothing
    INTO = math.radians(45.0)  # turning this far towards the thing, it is going in at an opening or round its end:
    KEEP_IN = 0.7  # ...it keeps on for this far (m) before it feels again, to get in past the edge
    RETRACE = True  # going back to somewhere it has been (the charging station), it follows its own trail there
    TRAIL_STEP = 0.5  # m between the points of the trail it remembers
    TRAIL_JOIN = 0.6  # m: back this close to an older part of its trail, it forgets the loop in between
    TRAIL_SEE = 8.0  # m: it cuts a corner of its trail along a straight line no longer than this, through air it has seen
    TRAIL_END = 3  # points: this near the start of its trail, the place's own direction will do
    TRAIL_PATIENCE = 8.0  # s: getting no nearer the start of its trail for this long, it gives the trail up
    RUNG = 1.0  # m: going round, it feels for an opening this far above and below the height it is at...
    RUNG_APART = 1.0  # ...and having changed height for one, not again until it has moved on this far
    ROUND_FAST = 1.0  # m/s: as fast as it goes while it is going round something
    DEAD_END = math.radians(75.0)  # turning this far away from the thing within BACK metres is a dead end: a corner
    BACK = 1.0
    KEEP = 0.25  # m: it keeps to the way it chose for this far before it feels for the wall again
    GATES = 16  # how many places where it got past something it remembers
    GATE_REACH = 12.0  # m: one further away than this is no help in choosing which way round to go
    ABOVE = math.radians(15.0)  # the pad is "overhead" when it is this far above the horizon...
    OPEN_SKY = 1.5  # ...and there is "open sky" over the drone when there is this much air (m) over it
    W_SHORT = 0.5  # no clear air at all that way (nothing for LONG metres or more)
    LONG = 3.0
    HELD_UP = 3.0  # s: kept off a pad that is straight below, by something just under it, for this long (all told): the pad is underneath that
    W_TRAIL = 0.35  # ground it has been over already (it adds up: several times over costs more)
    W_NOSE = 0.1  # behind it (it would have to turn right round)
    W_UNSEEN = 0.15  # somewhere it would have to go and look at first
    STICK = 0.12  # how much better another direction must be before it changes its mind

    def __init__(self, camera: Camera, lens, tilt: float, drop: float, reach: float):
        self.memory = Memory(camera, lens, tilt)
        self.drop = drop  # m: how far the feet hang below the middle of the drone
        self.body = reach  # m: from the middle of the drone to the tip of a propeller
        self.position = np.zeros(3)  # m from where it started, by dead reckoning
        self.time = 0.0
        self.landing = False  # coming down on the pad
        self.under = False  # the pad is underneath something: go in low
        self.choice: tuple[float, float, bool] | None = None  # (bearing, height, "go and look first")
        self.doing = ""
        self._rising = False
        self._since = 1e9  # s since the last decision
        self._stood = 0.0  # s standing on the ground
        self._not_here: float | None = None  # the height of a surface that turned out not to be the pad
        self._under_since = 0.0
        # Directions that came to nothing (it looked and learned nothing, or could not get going): (height, bearing) -> when
        self._dull: dict[tuple[int, int], float] = {}
        self._looking = 0.0
        self._last_moved = (0.0, np.zeros(3))  # when it last got anywhere, and where that was
        self._no_landing_until = 0.0  # it tried to come down and could not get there: not again before this
        self.side = 0  # going round something: +1 it turned left (the thing is on its right), -1 right, 0 not at all
        self._wound = 0.0  # rad: how far it has turned, all told, since it began going round
        self._last_way = 0.0
        self._onward = np.array([1.0, 0.0])  # the pad's direction (on the map) when it met the thing...
        self._met = 0.0  # ...and how far along that direction it was then
        self._dead: list[float] = []  # heights at which it went all the way round and found no way through
        self._shaft: tuple[float, float] | None = None  # the spot it is changing height over: it stays there until it has
        self._shaft_until = 0.0
        self._straight = False  # the height it has just chosen is to be reached straight up or down, not on a slant
        self._ways: list[tuple[float, float, float]] = []  # going round: where it has just been, and which way it went
        self._way_from: np.ndarray | None = None  # where it was when it last felt for the wall (None: feel again now)
        self._flipped = False  # it has turned back at a dead end once already (for this pad)
        self._fresh = False  # it has only just begun going round: its hand is not on the thing yet
        self._keep = self.KEEP  # how far it keeps to the way it last chose
        self._rung_from = None  # where it last changed height to feel on at another one
        self._edge_since = None  # since when it has hung over the edge of a roof with the pad straight down
        self._final_at = -math.inf  # when it was last on the final descent, straight down on to the pad
        self._round_from = np.zeros(2)  # where it began going round (at this height)...
        self._round_reach = 0.0  # ...and the furthest from there it has been since
        self._gates: list[np.ndarray] = []  # places where it got past something (a doorway, the end of a wall)
        self.beneath = False  # the pad is on top of something that is over its head: out from under it first
        self._beneath_since = 0.0
        self._sky_from: np.ndarray | None = None  # where the sky opened over it (None: something is overhead)
        self._adrift = False  # nothing tells it which way to go: straight on, then
        self._held = False  # the last move asked to go down, and something just below stopped it
        self._held_for = 0.0  # s: how long that has kept it off the pad (for this goal)
        self._dt = 0.0  # s: the length of this tick
        self._station_height: float | None = None  # how high, by its own reckoning, the charging station is
        self._trail: list[np.ndarray] = []  # the way it has come since it stood somewhere it will want to get back to
        self._retrace = False  # it is following that trail back
        self._aim: int | None = None  # the point of the trail it is making for...
        self._aim_at = -math.inf  # ...and when it last chose it
        self._nearest = (0, 0.0)  # the nearest it has got to the start of its trail (points), and when
        bearings = np.arange(self.BEARINGS) * (2.0 * math.pi / self.BEARINGS)
        self._bearings = bearings

    @classmethod
    def for_drone(cls, env, shrink: float = 1.0) -> "Wayfinder":
        """A Wayfinder that knows its own drone: where its lens is, how long its legs are, how wide it is.

        ``shrink``: for a room built larger than life. Everything in this file
        is sized for a room a few metres across: how close it will pass, how
        far its sketch reaches, how fast it dares to go. So in a room built
        four times larger than life it is told every length four times smaller
        (``Senses.shrunk``; its camera's picture is read as reaching a quarter
        as far, and its drone is a quarter the size), and finds its way through
        a room of the size it was made for. Whoever flies the drone makes what
        it asks for bigger again.
        """
        airframe, camera = env.dyn.airframe, env.sensors.camera
        if shrink != 1.0:
            camera = Camera(replace(camera.params, max_range=camera.params.max_range / shrink))
        return cls(
            camera,
            tuple(c / shrink for c in airframe.from_com(*airframe.camera_pos)),
            airframe.camera_tilt,
            drop=env.dyn.foot_drop / shrink,
            reach=airframe.radius / shrink,
        )

    def new_goal(self, back: bool = False) -> None:
        """There is a new place to go: start afresh (but keep the sketch of the room)."""
        self.memory.forget_the_trail()
        self.landing = self.under = False
        self.choice, self._not_here = None, None
        self._dull.clear()
        self._since = 1e9
        self.side, self._wound = 0, 0.0
        self._dead.clear()
        self._shaft = None
        self._no_landing_until = 0.0
        self._held_for = 0.0
        self._flipped = self.beneath = self._fresh = False
        self._rung_from = self._edge_since = None
        # ``back``: the new goal is the place its trail starts from. It may follow the trail there.
        self._retrace = bool(back) and self.RETRACE and len(self._trail) > self.TRAIL_END + 1
        self._aim, self._nearest = None, (len(self._trail), self.time)

    def mark_home(self) -> None:
        """It is standing somewhere it will want to get back to (the charging station).

        From here on it remembers the way it goes: a trail of its own
        positions, by dead reckoning. Going back, it can follow that trail
        instead of finding the way all over again.
        """
        # The station does not move, and its own reckoning of how high it is does: the height is added up from
        # the flow sensor, and creeps a little with every landing. Standing on the station again, it puts that
        # right. (Left alone it was half a metre out after twenty minutes. The floor it remembered from before
        # was then "something just below" it over the station, which kept it off until the battery was flat.)
        if self._station_height is None:
            self._station_height = float(self.position[2])
        else:
            self.position[2] = self._station_height
        self._trail = [self.position.copy()]
        self._retrace = False

    def _lay_trail(self) -> None:
        trail = self._trail
        if not trail or len(trail) > 6000 or float(np.linalg.norm(self.position - trail[-1])) < self.TRAIL_STEP:
            return
        if len(trail) > 5:
            # Back at a place it passed earlier? Then the loop it has flown since is no part of the way home.
            apart = np.linalg.norm(np.array(trail[:-4]) - self.position, axis=1)
            close = np.flatnonzero(apart < self.TRAIL_JOIN)
            if len(close):
                del trail[int(close[0]) + 1 :]
        trail.append(self.position.copy())

    def _back_along_the_trail(self):
        """Which way to fly to follow its own trail back, as the direction of a pad would be given. None: no need."""
        trail, here = np.array(self._trail), self.position
        apart = np.linalg.norm(trail - here, axis=1)
        close = np.flatnonzero(apart < 0.75)
        near = int(close[0]) if len(close) else int(np.argmin(apart))  # where on its trail it is
        if near <= self.TRAIL_END:
            return None  # nearly there: the place's own direction will do from here
        if near < self._nearest[0]:
            self._nearest = (near, self.time)
        elif self.time - self._nearest[1] > self.TRAIL_PATIENCE:
            return None  # it is not getting anywhere along the trail: find the way afresh
        if self._aim is None or self._aim >= near or self.time - self._aim_at > 0.5:
            self._aim_at = self.time
            flat = np.linalg.norm(trail[:near, :2] - here[:2], axis=1)
            aim = None
            for k in range(near):
                # The earliest point of the trail it can reach in a straight line through air it has seen:
                # that cuts off every corner it turned on the way out.
                if flat[k] >= 0.4 and apart[k] <= self.TRAIL_SEE:
                    if self.memory.reach(here, (trail[k] - here) / apart[k], apart[k])[0][0] >= apart[k] - 0.15:
                        aim = k
                        break
            if aim is None:  # none: then the next point back (that is not straight above or below it)
                back = [k for k in range(near - 1, -1, -1) if flat[k] >= 0.4]
                if not back:
                    return None
                aim = back[0]
            self._aim = aim
        to = trail[self._aim] - here
        flat = math.hypot(to[0], to[1])
        if flat < 1e-3:
            return None
        # (A point level with it is given as if it were a pad seen at the slope it likes: it holds that height.)
        slope = max(-math.radians(40.0), min(math.radians(10.0), math.atan2(to[2], flat) - self.SLOPE))
        return (math.cos(slope) * to[0] / flat, math.cos(slope) * to[1] / flat, math.sin(slope))

    # ------------------------------------------------------------------ every tick
    def step(self, s: Senses, dt: float) -> Steer:
        self.time += dt
        self._dt = dt
        standing = s.feet >= 3
        if not standing:  # (standing still, the flow sensor's jitter is not movement)
            self.position = self.position + np.asarray(s.velocity) * dt
            self.memory.visit(self.position, dt, self.body)
            self._lay_trail()
        self.memory.look(self.position, s.quat, s.camera)
        self.memory.feel(self.position, s.below, s.above, self.drop, self.body)
        yaw = euler_from_quat(s.quat)[2]
        if s.goal is None:
            return self._say(Steer(), "waiting")
        gx, gy, gz = s.goal
        if self._retrace:
            # On its way back to where its trail starts: the next stretch of the trail stands in for the goal.
            aim = None if standing else self._back_along_the_trail()
            if aim is None:
                self._retrace = standing and self._retrace
            else:
                gx, gy, gz = aim
        flat = math.hypot(gx, gy)
        bearing, slope = math.atan2(gy, gx), math.atan2(gz, flat)  # which way the pad is, and how far above level
        if self.under and self.time - self._under_since > 60.0:
            self.under, self._not_here = False, None

        if standing:
            return self._on_the_ground(slope, bearing, flat, dt)
        self._stood = 0.0
        if self._rising:
            if s.below < self.CRUISE and s.above > self.HEADROOM + 0.3:
                return self._say(Steer((0.0, 0.0, self.CLIMB), bearing if flat > 0.2 else None), "taking off")
            self._rising = False
        # Once it is coming down it stays with that: close to the ground the pad
        # is off to one side rather than below, however near the middle it is.
        over = slope < -self.OVER or (self.landing and (slope < -self.STILL_OVER or s.below < 0.3))
        if over and self._may_land():
            if not self.landing:
                self._last_moved = (self.time, self.position.copy())
            return self._come_down(s, gx, gy, gz, flat, bearing, yaw)
        self.landing = False
        # Is there open sky over it? (And has there been for a little way: it wants to be clear of the edge.)
        if s.above < self.OPEN_SKY:
            self._sky_from = None
        elif self._sky_from is None:
            self._sky_from = self.position.copy()
        if not self.beneath and slope > self.ABOVE and s.above < self.HEADROOM + self.LEVEL:
            # The pad is up there, and something is in between: it is on top of the thing over its head.
            self.beneath, self._beneath_since = True, self.time
        elif self.beneath and (slope < 0.0 or self.time - self._beneath_since > 40.0):
            self.beneath = False
        out = self._sky_from is not None and float(np.linalg.norm(self.position - self._sky_from)) > 0.3
        self._adrift = (self.beneath and not out) or (self.under and not self._may_land())
        return self._seek(s, bearing, slope, flat, yaw, dt)

    def _say(self, steer: Steer, doing: str) -> Steer:
        self.doing = steer.doing = doing
        return steer

    # ------------------------------------------------------------------ on the ground
    def _on_the_ground(self, slope: float, bearing: float, flat: float, dt: float) -> Steer:
        self._stood += dt
        if self.landing:
            # It came down here on purpose. If this is the pad, whoever runs the
            # game will say so (new_goal) in a moment. If nothing happens, it is not.
            if self._stood < 0.7:
                return self._say(Steer((0.0, 0.0, -self.SINK), land=True), "landed")
            if slope < -math.radians(40.0):  # the pad is still straight down: it is under this
                self.under, self._under_since = True, self.time
                self._not_here = float(self.position[2]) - self.drop
            self.landing = False
            self.memory.forget_the_trail()
        self._rising = True
        self.choice = self._shaft = None
        return self._say(Steer((0.0, 0.0, self.CLIMB), bearing if flat > 0.2 else None), "taking off")

    # ------------------------------------------------------------------ coming down on the pad
    def _may_land(self) -> bool:
        """Not on the thing that turned out to be over the pad: only once it is lower than that."""
        if self.time < self._no_landing_until:
            return False
        return not (self.under and self._not_here is not None and self.position[2] - self.drop > self._not_here - 0.2)

    def _come_down(self, s: Senses, gx: float, gy: float, gz: float, flat: float, bearing: float, yaw: float) -> Steer:
        self.landing, self.choice, self._shaft = True, None, None
        memory, here = self.memory, self.position
        height = s.below + self.drop
        # How far to the side the pad is, if it is on the surface underneath:
        # the pointer leans that far over in the height the rangefinder gives.
        off = height * flat / max(-gz, 0.2)
        # A long way to the side it turns its nose to the pad first, and then only flies through
        # air its camera has seen. The last little way, right over the pad, it just slides across.
        far = off > 0.35
        facing = abs(_wrap(bearing - yaw)) < math.radians(35.0)
        if flat > 1e-6 and (facing or not far):
            speed = min(0.8, 1.6 * off)
            sideways = (speed * gx / flat, speed * gy / flat)
        else:
            sideways = (0.0, 0.0)
        final = False  # the last of it, straight down on to the pad
        over_it = off <= self.ON_TARGET + 0.08 * height
        # (Level under the whole drone, and never less than one of the sketch's cubes to each side. In a room
        # made smaller the drone is a third of a cube across: asked about its own width only, the sketch
        # could not show an edge until the drone was past it, with a foot over the drop.)
        level = over_it and (s.below > 0.8 or memory.level_under(here, self.drop + s.below, max(self.body, memory.CELL)))
        if not (over_it and not level and s.below < 0.4):
            self._edge_since = None
        # The last hand's breadth is a commitment. Down there the pointer swings a long way for a
        # small drift, and there is no sliding sideways so close to the ground: if it hung there
        # lining up again it would only drift further. It puts down. (If that is not the pad, nothing
        # happens, and it takes off and tries again.)
        committed = s.below < 0.15 and self.time - self._final_at < 0.5
        if level or committed:
            down, final = -self.SINK, True
            self._final_at = self.time
        elif over_it:
            # Right at the edge of whatever is underneath: no place to put down. Further in, the way the pad is.
            down = 0.0 if s.below < 0.4 else -0.3
            if flat > 1e-6 and facing:
                sideways = (0.3 * gx / flat, 0.3 * gy / flat)
            if s.below < 0.4 and math.atan2(gz, flat) < -math.radians(40.0):
                # Just over the edge of a roof, and the pad still straight down. A pad is never put that
                # near an edge: it is underneath this. (No need to stand on the edge to find that out.)
                if self._edge_since is None:
                    self._edge_since = self.time
                elif self.time - self._edge_since > 2.0:
                    self.under, self._under_since, self._edge_since = True, self.time, None
                    self._not_here = float(here[2]) - self.drop - s.below
                    self.landing = False
                    memory.forget_the_trail()
                    return self._say(Steer((0.0, 0.0, 0.0), bearing), "flying")
            self._getting_nowhere(3.0, 4.0)
            return self._say(self._safely(Steer((sideways[0], sideways[1], down), bearing), s), "landing")
        elif height > 1.2 and off < 0.6 * height and (facing or not far):
            down = -0.4  # high up: keep coming down while it lines up
        else:
            down = 0.0
        steer = self._safely(Steer((sideways[0], sideways[1], down), bearing if far else None, land=final), s, known=far)
        shut = far and facing and down == 0.0 and height > 0.8 and math.hypot(steer.velocity[0], steer.velocity[1]) < 0.05
        wall = False
        if shut and not self.under:
            # Something is in the way at this height. The edge of a roof the pad is under (then there
            # is air lower down), or a wall the pad is behind (then it is shut all the way to the
            # ground)? Where it has not looked, it does not know, and goes down to see.
            way = np.array([[math.cos(bearing), math.sin(bearing), 0.0]])
            rungs = [here[2] - k * self.LEVEL for k in range(1, 13) if s.below - k * self.LEVEL > self.FOOTROOM]
            wall = bool(rungs)
            for z in rungs:
                free, why = memory.reach((here[0], here[1], z), way, 1.0)
                if free[0] >= self.ROOM or why[0] != 1:
                    wall = False
                    break
        if shut and not wall:
            steer = self._safely(Steer((0.0, 0.0, -0.4), bearing), s)  # lower, then: in underneath
        # The pad is straight down and it may not go down, for something just under its propellers (a
        # beam beside the pad, the edge of a roof): the pad is underneath that. Its feet will never get
        # there to find out, so after a few seconds of this it takes it that they have.
        if self._held and math.atan2(gz, flat) < -self.OVER:
            self._held_for += self._dt
            if self._held_for > self.HELD_UP:
                self.under, self._under_since, self._held_for = True, self.time, 0.0
                self._not_here = float(here[2]) - self.drop - 0.2
                self.landing = False
                memory.forget_the_trail()
                return self._say(Steer((0.0, 0.0, 0.0), bearing), "flying")
        # And if it is getting nowhere at all, it gives up coming down for a while and goes round instead.
        # (Sooner, and for longer, in front of a wall: a pad just the other side of one, seen from
        # high up, looks "almost straight below" as well.)
        self._getting_nowhere(1.0 if wall else 3.0, 8.0 if wall else 4.0)
        return self._say(steer, "landing")

    def _getting_nowhere(self, after: float, rest: float) -> None:
        """Coming down, if it has not moved for ``after`` seconds it gives that up for ``rest`` seconds."""
        since, where = self._last_moved
        if float(np.linalg.norm(self.position - where)) > 0.1:
            self._last_moved = (self.time, self.position.copy())
        elif self.time - since > after:
            self._no_landing_until = self.time + rest
            self._last_moved = (self.time, self.position.copy())

    # ------------------------------------------------------------------ finding the way
    def _seek(self, s: Senses, bearing: float, slope: float, flat: float, yaw: float, dt: float) -> Steer:
        memory, here = self.memory, self.position
        self._since += dt
        _, near, tight = memory.state(here)
        if tight:  # far too close to something: get away from it before anything else
            away = memory.push_away(here)
            if np.any(away):
                return self._say(Steer(tuple(0.5 * away), None), "backing off")
        if self._shaft is not None:
            # Half way to another height. It saw a way on from *this* spot at that height, and
            # from anywhere else it might not: so it does not change its mind until it is there.
            rise = self.choice[1] - here[2]
            stuck = s.above < self.HEADROOM + 0.05 if rise > 0.0 else s.below < self.FOOTROOM + 0.05
            if abs(rise) < 0.15 or stuck or self.time > self._shaft_until:
                self._shaft, self._since = None, 1e9
        if self._shaft is None and (self.choice is None or self._since >= self.DECIDE):
            self._straight = False
            self.choice = self._choose(s, bearing, slope, flat, yaw, near)
            self._since = 0.0
            if self.choice is not None and not self.choice[2] and abs(self.choice[1] - here[2]) > 0.5:
                # (Going round something, the way on was seen from this very spot: straight up or down, then.)
                if self.side or self._straight or not self._can_slant(self.choice[0], self.choice[1] - here[2], near):
                    self._shaft = (float(here[0]), float(here[1]))
                    self._shaft_until = self.time + abs(self.choice[1] - here[2]) / 0.5 + 2.0
        if self.choice is None:
            # Nowhere to go that it knows of: turn round and have a look.
            return self._say(Steer((0.0, 0.0, 0.0), yaw + 0.9), "looking round")
        way, height, look = self.choice
        turned = abs(_wrap(way - yaw))
        rise = height - here[2]
        climb = max(-self.SINK, min(self.CLIMB, 2.5 * rise)) if abs(rise) > 0.04 else 0.0
        heading = np.array([math.cos(way), math.sin(way), 0.0])
        speed = 0.0
        if look:
            self._looking = self._looking + dt if turned < math.radians(10.0) and abs(rise) < 0.15 else 0.0
            if self._looking > 0.35:  # it has had a good look, and is none the wiser: not worth another
                self._dull[self._key(height, way)] = self.time
                self._looking, self._since = 0.0, 1e9
        elif self._shaft is not None:
            back = np.clip(1.5 * (np.asarray(self._shaft) - here[:2]), -0.8, 0.8)  # straight up or down, over that spot
            steer = Steer((float(back[0]), float(back[1]), climb), way)
            return self._say(self._safely(steer, s), "climbing" if climb > 0.0 else "descending")
        elif turned < self.FACING:
            if abs(rise) < 0.2 or self._can_slant(way, rise, near):
                clear = memory.reach(here, heading, self.LOOK, squeeze=near)[0][0]
                fast = self.ROUND_FAST if self.side else self.FAST
                speed = max(0.0, min(fast, self.QUICKEN * (clear - self.STOP))) * math.cos(turned)
            # Facing the way it chose, and getting nowhere? Then that way is no good after all
            # (whatever the reason): leave it alone for a while and choose again.
            since, where = self._last_moved
            if float(np.linalg.norm(here - where)) > 0.15:
                self._last_moved = (self.time, here.copy())
            elif self.time - since > 1.5:
                for nudge in (-1, 0, 1):
                    rung, tenth = self._key(height, way)
                    self._dull[(rung, (tenth + nudge + 18) % 36 - 18)] = self.time
                self._last_moved, self._since = (self.time, here.copy()), 1e9
        else:
            self._last_moved = (self.time, here.copy())  # (turning to face it is not getting nowhere)
        steer = Steer((speed * heading[0], speed * heading[1], climb), way)
        doing = "looking" if look else "climbing" if climb > 0.2 else "descending" if climb < -0.2 else "flying"
        return self._say(self._safely(steer, s), doing)

    def _can_slant(self, way: float, rise: float, near: bool) -> bool:
        """Going down and along at once is fine where the camera has seen the slope to be clear."""
        if rise >= 0.0:
            return False
        run = max(1.0, -rise / math.tan(math.radians(35.0)))
        slant = np.array([run * math.cos(way), run * math.sin(way), rise])
        long = float(np.linalg.norm(slant))
        return bool(self.memory.reach(self.position, slant / long, long, squeeze=near)[0][0] >= long - 1e-6)

    def _key(self, height: float, way: float) -> tuple[int, int]:
        return int(round(height / self.LEVEL)), (int(round(_wrap(way) / math.radians(10.0))) + 18) % 36 - 18

    def _choose(self, s: Senses, bearing: float, slope: float, flat: float, yaw: float, near: bool):
        """Where next: ``(direction, height, "go and look first")``, or None if there is nowhere to go."""
        memory, here = self.memory, self.position
        up = min(memory.reach(here, (0.0, 0.0, 1.0), self.UP * self.LEVEL + 0.2, squeeze=near)[0][0],
                 s.above - self.HEADROOM)  # fmt: skip
        down = min(memory.reach(here, (0.0, 0.0, -1.0), self.DOWN * self.LEVEL + 0.2, squeeze=near)[0][0],
                   s.below - self.FOOTROOM)  # fmt: skip
        # The heights on offer: a ladder of them, 40 cm apart, plus the one it is at.
        rung = math.floor(here[2] / self.LEVEL)
        heights = [float(here[2])]
        for k in range(rung - self.DOWN, rung + self.UP + 2):
            z = (k + 0.5) * self.LEVEL
            if abs(z - here[2]) >= 0.15 and -down - 0.02 <= z - here[2] <= up + 0.02:
                heights.append(z)
        ways = self._bearings
        if flat > 0.15:  # the pad's own direction, and just either side of it
            ways = np.concatenate([ways, bearing + np.radians([-5.0, 0.0, 5.0])])
        directions = np.stack([np.cos(ways), np.sin(ways), np.zeros(len(ways))], axis=1)
        for old in [key for key, when in self._dull.items() if self.time - when > 6.0]:
            del self._dull[old]
        if all(any(abs(z - dead) < 0.5 for dead in self._dead) for z in heights):
            self._dead.clear()  # every height it can get to has been given up on: start again

        # Look along every direction, at every height: how far could it fly, and what would stop it?
        survey = []
        for z in heights:
            rise = z - here[2]
            # From a different height the first stretch cannot have been seen from here.
            blind = 0.0 if abs(rise) < 0.15 else 0.3 + (rise / math.tan(self.VIEW_UP) if rise > 0.0 else -0.5 * rise)
            free, why = memory.reach((here[0], here[1], z), directions, self.LOOK, blind=blind,
                                     squeeze=near and abs(rise) < 0.15)  # fmt: skip
            if self._dull:  # (directions that came to nothing a moment ago are left alone)
                level, tenths = int(round(z / self.LEVEL)), np.round(_wrap(ways) / math.radians(10.0)).astype(int)
                for at, tenth in self._dull:
                    if at == level:
                        free = np.where((tenths == tenth) | (tenths == tenth + 36) | (tenths == tenth - 36), 0.0, free)
                        why = np.where((tenths == tenth) | (tenths == tenth + 36) | (tenths == tenth - 36), 1, why)
            survey.append((z, rise, free, why))
        aside = _wrap(ways - bearing)  # how far to the left (+) or right (-) of the pad's direction each one points
        sure = min(1.0, flat / 0.4)  # (right over or under the pad, its direction on the map means little)
        adrift = self._adrift

        if self.side and (sure <= 0.7 or adrift):
            self.side = 0
        if self.side:
            choice = self._go_round(survey, ways, directions, aside, slope, s)
            if choice is not None:
                return choice
            self.side = 0  # nothing at all: stop going round, and think again

        # How much higher (+) or lower (-) it would like to be: high enough to see the pad at
        # the slope it likes, and no lower than its travelling height (unless the pad is under something).
        want = max(-2.0, min(1.6, (slope + (self.LOW_SLOPE if self.under else self.SLOPE)) * self.SLOPE_GAIN))
        if not self.under:
            want = max(want, self.CRUISE - s.below)
        turn = np.abs(aside) / math.pi * sure
        w_nose, w_trail = self.W_NOSE, self.W_TRAIL
        w_high = self.W_HIGH_UNDER if self.under else self.W_HIGH
        if adrift:
            # It is on top of the thing the pad is underneath, or underneath the thing the pad is
            # on top of: the pad's direction says nothing useful ("down", "up"). Straight on, then,
            # whichever way it is facing, until it comes out at the edge: there it can get down
            # and go in underneath, or climb and come in over the top.
            turn, w_nose, w_trail = 0.0 * turn, 1.0, 0.0
        nose = np.abs(_wrap(ways - yaw)) / math.pi
        marks = np.array([0.6, 1.2, 1.8])  # m along each direction: where breadcrumbs are looked for

        best, best_cost, best_free = None, math.inf, 0.0
        kept = self.choice
        for z, rise, free, why in survey:
            look = (free < self.ROOM) & (why == 2)  # not looked at yet: it could go and see
            usable = (free >= self.ROOM) | look
            if not usable.any():
                continue
            origin = np.array([here[0], here[1], z])
            trodden = memory.crumbs(origin + marks[None, :, None] * directions[:, None, :]).mean(axis=1)
            cost = (
                self.W_TURN * turn
                + (self.W_LOW * (want - rise) if rise < want else w_high * (rise - want))
                + self.W_RISE * abs(rise)
                + self.W_SHORT * np.clip((self.LONG - np.where(look, 0.5 * self.LONG, free)) / self.LONG, 0.0, 1.0)
                + w_trail * trodden
                + w_nose * nose
                + np.where(look, self.W_UNSEEN * (1.0 + 0.3 * abs(rise)), 0.0)
                + (self.W_DEAD if any(abs(z - dead) < 0.5 for dead in self._dead) else 0.0)
            )
            cost = np.where(usable, cost, math.inf)
            if kept is not None and abs(kept[1] - z) < 0.15:
                cost = cost - self.STICK * (np.abs(_wrap(ways - kept[0])) < math.radians(12.0))
            i = int(np.argmin(cost))
            if cost[i] < best_cost:
                best_cost, best, best_free = float(cost[i]), (float(ways[i]), float(z), bool(look[i])), float(free[i])
        if best is not None and sure > 0.7 and not adrift and not best[2] and abs(best[1] - here[2]) < 0.15:
            turned = float(_wrap(best[0] - bearing))
            open_ahead = float(survey[0][2][np.abs(aside) <= self.AHEAD].max())  # clear air towards the pad, up here
            # (An opening it can see, a little to one side, is not "something in the way": if the best
            # way gets it well past whatever is straight ahead, it simply flies through.)
            through = abs(turned) <= self.THROUGH and best_free * math.cos(turned) > open_ahead + self.PAST
            if through:
                # ...an opening has something on both sides of it. (Sliding along a wall that slants
                # across its way gets it further on as well, and that is no opening.)
                beyond = _wrap(ways - best[0]) * (1.0 if turned > 0.0 else -1.0)
                through = bool((survey[0][2][(beyond > 0.0) & (beyond <= self.THROUGH)] < self.OPEN_REACH).any())
            if abs(turned) > self.ASIDE and open_ahead < self.OPEN_REACH and through:
                self._remember_the_gate()
            if abs(turned) > self.ASIDE and open_ahead < self.OPEN_REACH and not through:
                # The best it can do is well off to one side: something is in the way. From here on it
                # goes round that thing, keeping it on the same hand, until it can get past.
                self.side, self._wound = (1 if turned > 0.0 else -1), 0.0
                self._ways, self._way_from = [], None
                self._onward = np.array([math.cos(bearing), math.sin(bearing)])
                self._met = float(here[:2] @ self._onward)
                self._round_from, self._round_reach, self._rung_from = here[:2].copy(), 0.0, None
                # Which way round? If it has got past something near here before, the way it went then.
                known = self._gate_side(bearing)
                changed = bool(known) and known != self.side
                if changed:
                    self.side = known
                # Its hand goes on the thing first: it feels from the pad's direction round to the side
                # it has chosen. (Starting from the way it liked best, the hand can land beyond the
                # thing, on nothing, and then it turns circles in the open.)
                self._last_way = float(_wrap(bearing + self.side * (self.HAND - math.radians(10.0))))
                self._fresh = True
                if changed:
                    return self._go_round(survey, ways, directions, aside, slope, s) or best
        return best

    def _remember_the_gate(self) -> None:
        """Here it found a way past something. (One note for each place.)"""
        here = self.position
        self._gates = [gate for gate in self._gates if float(np.linalg.norm(gate[:2] - here[:2])) > 1.0]
        self._gates = (self._gates + [here.copy()])[-self.GATES :]

    def _gate_side(self, bearing: float) -> int:
        """Which way to turn (+1 left, -1 right) for the nearest place where it got past something before. 0: none."""
        side, nearest = 0, self.GATE_REACH
        for gate in self._gates:
            to = gate[:2] - self.position[:2]
            far = float(np.linalg.norm(to))
            off = float(_wrap(math.atan2(to[1], to[0]) - bearing))
            if 0.75 < far < nearest and math.radians(35.0) < abs(off) < math.radians(150.0):
                side, nearest = (1 if off > 0.0 else -1), far
        return side

    def _go_round(self, survey, ways, directions, aside, slope: float, s: Senses):
        """One hand on the wall. Returns the next direction, or None if every one of them is shut."""
        memory, here = self.memory, self.position
        # 1. Can it let go? It needs clear air towards the pad (at any height it can get to), and
        #    going that way must take it further on than the place where it met the thing.
        #    (If the pad is very near there may not be much air beyond it: then less will do.)
        away = (s.below + self.drop) / math.tan(-slope) if slope < -math.radians(10.0) else math.inf
        need = min(self.STUB, max(self.ROOM, 0.8 * away))
        along = np.cos(ways) * self._onward[0] + np.sin(ways) * self._onward[1]
        so_far = float(here[:2] @ self._onward)
        best = None
        ahead = np.abs(aside) <= self.AHEAD
        for z, rise, free, why in survey:
            if any(abs(z - dead) < 0.5 for dead in self._dead) and abs(rise) >= 0.15:
                continue
            if rise >= 0.15 and ahead.any() and slope < -self.SLOPE:
                # Higher up is where the camera cannot see. Weighing up a climb it gives unseen air the
                # benefit of the doubt. Here it does that only if it would like to be higher in any case
                # (the pad is not well below it). Otherwise it lets go only for air it has looked at.
                free = np.zeros(len(ways))
                free[ahead] = memory.reach((here[0], here[1], z), directions[ahead], self.LOOK, blind=0.4)[0]
            gets_to = so_far + np.minimum(free, self.OPEN_REACH) * along
            ok = ahead & (free >= need) & (gets_to > self._met + self.GAIN)
            if ok.any():
                i = int(np.argmin(np.where(ok, np.abs(aside), math.inf)))
                if best is None or abs(rise) < abs(best[1] - here[2]):
                    best = (float(ways[i]), float(z), False)
        if best is not None:
            self.side, self._straight = 0, True
            self._remember_the_gate()  # this is a way past: worth remembering
            return best
        self._met = max(self._met, so_far)  # (the furthest on it has been is what letting go has to beat)
        self._round_reach = max(self._round_reach, float(np.linalg.norm(here[:2] - self._round_from)))

        # 2. Otherwise: the first open direction, starting well round towards the thing and turning away from it.
        z, _, free, why = survey[0]  # (at the height it is at)
        n = self.BEARINGS
        step = 2.0 * math.pi / n

        def sweep(free=free, why=why, z=z, looks=True):
            """(direction, height, "look first", how many steps round from the thing it is)."""
            first = int(round((self._last_way - self.side * self.HAND) / step))
            for room in (self.STUB, self.ROOM) if looks else (self.STUB,):
                for j in range(n):
                    i = (first + self.side * j) % n
                    if free[i] >= room:
                        return (float(ways[i]), z, False, j)
                    if looks and why[i] == 2 and room == self.STUB:
                        return (float(ways[i]), z, True, j)  # it cannot see round there: look, before going past
            return None

        # It keeps to the way it chose until it has got a little way along it (or that way shuts).
        # Feeling for the wall again before it has moved, with open air all round, it would stand and spin.
        kept = int(round(self._last_way / step)) % n
        if self._way_from is not None and free[kept] >= self.ROOM:
            if float(np.linalg.norm(here[:2] - self._way_from)) < self._keep:
                return (self._last_way, z, False)
        found = sweep()
        # A wall can open at another height: a doorway near the floor, a window higher up. If at a
        # height near this one, or (flying high) down at its travelling height, the thing opens sooner
        # than it does here, and it has seen that it does, it goes there to feel on.
        drop = s.below - self.CRUISE
        moved = self._rung_from is None or float(np.linalg.norm(here[:2] - self._rung_from)) > self.RUNG_APART
        other = None
        if moved and (found is None or found[3] >= 3):
            for at, rise, at_free, at_why in survey[1:]:
                if any(abs(at - dead) < 0.5 for dead in self._dead):
                    continue
                if not (abs(rise) <= self.RUNG or (drop > 0.5 and abs(rise + drop) < 0.25)):
                    continue
                if rise > 0.0:  # (higher up is where the camera cannot see: only air it has looked at counts)
                    at_free = memory.reach((here[0], here[1], at), directions, self.LOOK, blind=0.4)[0]
                door = sweep(at_free, at_why, at, looks=False)
                if door is not None and (found is None or door[3] <= found[3] - 3):
                    if other is None or (door[3], abs(rise)) < (other[3], abs(other[1] - here[2])):
                        other = door
        if other is not None:
            self._wound = 0.0 if self._fresh else self._wound + float(_wrap(other[0] - self._last_way))
            self._fresh = False
            self._last_way, self._way_from, self._straight = other[0], None, True
            self._rung_from = here[:2].copy()
            return other[:3]
        if found is None:
            return None
        found = found[:3]
        self._way_from = None if found[2] else here[:2].copy()
        if not found[2]:
            # Which way was it going a metre back along the thing? If it has had to turn a long way
            # from that, away from the thing, it has run into a corner. Rather than follow the next
            # wall all the way round the room, it turns back and tries the other end of this one
            # first. (Once: if that is a dead end too, then it does go all the way round.)
            then = None
            for x, y, way in self._ways:
                if math.hypot(here[0] - x, here[1] - y) >= self.BACK:
                    then = way
            while len(self._ways) > 1 and math.hypot(here[0] - self._ways[1][0], here[1] - self._ways[1][1]) >= self.BACK:
                self._ways.pop(0)
            if then is not None and float(_wrap(found[0] - then)) * self.side > self.DEAD_END and not self._flipped:
                self._flipped, self.side, self._wound = True, -self.side, 0.0
                self._fresh, self._round_from, self._round_reach = False, here[:2].copy(), 0.0
                self._last_way = float(_wrap(then + math.pi))
                found = sweep()
                self._ways = []
                if found is None or found[2]:
                    self._way_from = None
                    return None if found is None else found[:3]
                found = found[:3]
                self._last_way = found[0]
                self._ways.append((float(here[0]), float(here[1]), found[0]))
                return found
            self._ways.append((float(here[0]), float(here[1]), found[0]))
            # (How far it has turned is counted from the first way its hand found.)
            turn = 0.0 if self._fresh else float(_wrap(found[0] - self._last_way))
            self._wound = 0.0 if self._fresh else self._wound + turn
            self._fresh = False
            self._last_way = found[0]
            # Turning well in towards the thing, it has come to an opening in it, or to the end of it.
            # It goes on in past the edge before it feels for the thing again (feeling too soon, its
            # hand slips off the edge and it turns away). And it is a way past: worth remembering.
            self._keep = self.KEEP
            if -self.side * turn > self.INTO:
                self._keep = self.KEEP_IN
                if free[int(round(found[0] / step)) % n] >= self.OPEN_REACH:
                    self._remember_the_gate()
            if abs(self._wound) > 1.9 * math.pi:
                if self._round_reach < self.LOST:
                    # Right round, and it has hardly moved: there is nothing on that hand at all.
                    # It lets go (and does not write this height off: it has not been round anything).
                    self.side = 0
                    return found
                # All the way round, and back where it began: there is no way through at this height.
                self._dead.append(z)
                self._wound = 0.0
                self._round_from, self._round_reach = here[:2].copy(), 0.0
                for other, rise, _, _ in sorted(survey[1:], key=lambda row: abs(row[1])):
                    if abs(rise) > 0.5 and not any(abs(other - dead) < 0.5 for dead in self._dead):
                        self._straight = True
                        return (found[0], float(other), False)  # try again from another height
                self._dead.clear()
                return None
        return found

    # ------------------------------------------------------------------ not flying into things
    def _safely(self, steer: Steer, s: Senses, known: bool = True) -> Steer:
        """Slow down, or stop, rather than fly at anything it has seen. The last word on every move."""
        memory, here = self.memory, self.position
        v = np.asarray(steer.velocity, dtype=float)
        flat = math.hypot(v[0], v[1])
        self._held = False
        if flat > 0.05:
            # Sideways: never nearer to a seen surface than ``tight`` (and never into air it has not looked at).
            # (Where it likes to fly is for ``_choose`` to say. Were this to stop it for being nearer to
            # something than it likes, it could never fly back out of such a place once it was in one.)
            need = 0.35 + 0.5 * flat
            free = memory.reach(here, (v[0] / flat, v[1] / flat, 0.0), need + 0.2, squeeze=True, known=known)
            ok = self._tight_free(here, (v[0] / flat, v[1] / flat, 0.0), need + 0.2)
            clear = min(float(free[0][0]) if known else need + 0.2, ok)
            scale = max(0.0, min(1.0, (clear - 0.25) / (need - 0.25)))
            v[0], v[1] = v[0] * scale, v[1] * scale
        # Up and down: the rangefinders have the last word.
        if v[2] > 0.0:
            v[2] = min(v[2], max(0.0, 2.0 * (s.above - self.HEADROOM + 0.1)))
        elif v[2] < 0.0 and not steer.land:
            v[2] = max(v[2], -max(0.0, 2.0 * (s.below - self.FOOTROOM + 0.1)))
        if v[2] < 0.0 and s.below > 0.6:
            # The rangefinder feels what is under the drone's legs, not what is under its propellers.
            # If the sketch shows something just below and off to one side (the edge of a roof), it stays up.
            # (Even on its way down to land: this is not the ground it is coming down on, that is further off.)
            feet = (here[0], here[1], here[2] - self.drop - 0.2)
            if memory.state(feet)[2]:
                v[2], steer.land = 0.0, False
                self._held = True
        # And if it is already drifting towards something, stop.
        moving = np.asarray(s.velocity, dtype=float)
        moving[2] = 0.0
        pace = float(np.linalg.norm(moving))
        if pace > 0.4 and self._tight_free(here, moving / pace, 0.3 + 0.5 * pace) < 0.25 + 0.4 * pace:
            if float(v[:2] @ moving[:2]) > 0.0:
                v[0] = v[1] = 0.0
        steer.velocity = (float(v[0]), float(v[1]), float(v[2]))
        return steer

    def _tight_free(self, origin, direction, length: float) -> float:
        """How far along a direction before it would be ``tight`` against something seen."""
        memory = self.memory
        t = np.arange(memory.STEP, length + 1e-9, memory.STEP)
        cells, inside = memory._cells(np.asarray(origin) + t[:, None] * np.asarray(direction)[None, :])
        cells = np.where(inside[:, None], cells, 0)
        stopped = memory.tight[cells[:, 0], cells[:, 1], cells[:, 2]] & inside
        return float(t[stopped.argmax()] - memory.STEP) if stopped.any() else length
