"""The arena: a room with box-shaped obstacles, collision tests and ray casting.

Coordinates are metres. Left to itself the room spans x 0..8 (east), y 0..6
(north) and z 0..4 (up), which is the room the networks practise in; the
game's big room is 16 x 12 x 5 (``World(size)``). The floor is z = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# What a ray hit. The camera turns these into colours.
NOTHING, OBSTACLE, WALL, FLOOR, TARGET = -1, 0, 1, 2, 3
PLAIN = "box"  # what a box is made of when nobody says (env/palette.py: MATERIALS)


@dataclass(frozen=True)
class Mover:
    """A box that slides to and fro, for ever, along one of the room's axes."""

    box: tuple  # (xmin, ymin, zmin, xmax, ymax, zmax, look): where it is half-way along its slide, and what it is made of
    axis: int  # 0: east and west, 1: north and south, 2: up and down
    reach: float  # m: how far it goes from the middle of its slide, each way
    period: float  # s: there and back
    phase: float = 0.0  # where in that it begins (0 to 1)

    def at(self, t: float) -> tuple[float, ...]:
        """Where it is at this moment (six numbers)."""
        off = self.reach * math.sin(2.0 * math.pi * (t / self.period + self.phase))
        return tuple(float(v) + (off if k % 3 == self.axis else 0.0) for k, v in enumerate(self.box[:6]))

    def swept(self) -> tuple[float, ...]:
        """All the space it ever passes through, as one box."""
        return tuple(float(v) + (0.0 if k % 3 != self.axis else -self.reach if k < 3 else self.reach) for k, v in enumerate(self.box[:6]))


class World:
    def __init__(self, size: tuple[float, float, float] = (8.0, 6.0, 4.0)):
        self.size = size
        self.width, self.depth, self.height = size
        self._hi = np.array(size, dtype=np.float64)
        self.obstacles = np.zeros((0, 6), dtype=np.float64)  # rows: xmin, ymin, zmin, xmax, ymax, zmax
        self._looks: list[str] = []  # what each box is made of: only the pictures ask (see `looks`)
        self.movers: list[tuple[int, Mover]] = []  # the boxes that move: which row of `obstacles` each is
        self.scene = ""  # the kind of place it is, which decides the colours of the room itself (env/palette.py: SCENES)

    # ------------------------------------------------------------------ building
    def clear(self) -> None:
        self.obstacles = np.zeros((0, 6), dtype=np.float64)
        self._looks = []
        self.movers = []

    def add_obstacle(self, xmin, ymin, zmin, xmax, ymax, zmax, look: str = PLAIN) -> None:
        """One more box. ``look`` is what it is made of ("brick", "leaves"): the pictures' business and nothing else's."""
        self._looks = self.looks + [look]
        self.obstacles = np.vstack([self.obstacles, [xmin, ymin, zmin, xmax, ymax, zmax]])

    def add_mover(self, mover: Mover) -> None:
        """One more box, that moves. It is where it is at time 0 until `move` is called."""
        self.add_obstacle(*mover.at(0.0), *mover.box[6:])
        self.movers.append((len(self.obstacles) - 1, mover))

    def move(self, t: float) -> None:
        """Put every box that moves where it is at time ``t`` (s).

        The array of boxes stays the same one and only the numbers in it change. (Whoever draws the room takes a new
        array to mean a new room, and starts afresh.)
        """
        for row, mover in self.movers:
            self.obstacles[row] = mover.at(t)

    @property
    def looks(self) -> list[str]:
        """What each box is made of, in the order of ``obstacles``."""
        count = len(self.obstacles)
        return (self._looks + [PLAIN] * (count - len(self._looks)))[:count]

    def boxes(self) -> list[tuple]:
        """Every box as ``(xmin, ymin, zmin, xmax, ymax, zmax, look)``: what ``add_obstacle`` takes, to build the same room again."""
        return [(*box, look) for box, look in zip(self.obstacles.tolist(), self.looks)]

    def randomize(
        self,
        rng: np.random.Generator,
        count: int,
        keep_out: list[tuple[float, float, float, float]] = (),
    ) -> None:
        """Scatter ``count`` boxes, leaving the ``(x, y, z, radius)`` spheres clear."""
        self.clear()
        attempts = 0
        while len(self.obstacles) < count and attempts < 200:
            attempts += 1
            w, d = rng.uniform(0.4, 1.2, size=2)
            x0 = rng.uniform(0.0, self.width - w)
            y0 = rng.uniform(0.0, self.depth - d)
            style = rng.integers(3)
            if style == 0:  # pillar standing on the floor
                z0, z1 = 0.0, rng.uniform(1.0, self.height)
            elif style == 1:  # block hanging from the ceiling
                z0, z1 = self.height - rng.uniform(0.8, 2.0), self.height
            else:  # floating block
                h = rng.uniform(0.4, 1.2)
                z0 = rng.uniform(0.5, self.height - h - 0.5)
                z1 = z0 + h
            box = (x0, y0, z0, x0 + w, y0 + d, z1)
            if any(self._sphere_touches(box, *sphere) for sphere in keep_out):
                continue
            self.add_obstacle(*box)

    @staticmethod
    def _sphere_touches(box, cx: float, cy: float, cz: float, r: float) -> bool:
        nx = min(max(cx, box[0]), box[3])
        ny = min(max(cy, box[1]), box[4])
        nz = min(max(cz, box[2]), box[5])
        return (nx - cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2 < r * r

    # ------------------------------------------------------------------ queries
    def anything_within(self, x: float, y: float, z: float, radius: float) -> bool:
        """Cheap test: is any wall or obstacle within ``radius`` of the point?"""
        if (
            x < radius or y < radius or z < radius
            or x > self.width - radius or y > self.depth - radius or z > self.height - radius
        ):  # fmt: skip
            return True
        if not len(self.obstacles):
            return False
        centre = np.array((x, y, z))
        nearest = np.clip(centre, self.obstacles[:, :3], self.obstacles[:, 3:])  # closest point of every box
        return bool((((nearest - centre) ** 2).sum(axis=1) < radius * radius).any())

    def top_under(self, x: float, y: float, z: float = math.inf) -> float:
        """How high the ground is straight below a point: the top of the highest box under it, or 0 (the floor).

        Only boxes whose top is at or below ``z`` count: a block hanging overhead is not ground.
        """
        o = self.obstacles
        if not len(o):
            return 0.0
        under = (o[:, 0] <= x) & (x <= o[:, 3]) & (o[:, 1] <= y) & (y <= o[:, 4]) & (o[:, 5] <= z)
        return float(o[under, 5].max()) if under.any() else 0.0

    def underside_over(self, x: float, y: float, z: float, reach: float = 0.0) -> float:
        """How high the lowest thing over a spot is: the underside of a box above ``z``, or else the ceiling.

        ``reach`` widens the spot into a square that far each way, and a box
        over any part of the square counts. A box that ``z`` is inside of
        gives ``z`` itself: there is no room at all.
        """
        o = self.obstacles
        if not len(o):
            return self.size[2]
        over = (o[:, 0] <= x + reach) & (x - reach <= o[:, 3]) & (o[:, 1] <= y + reach) & (y - reach <= o[:, 4])
        over &= o[:, 5] > z
        return float(min(self.size[2], np.maximum(o[over, 2], z).min())) if over.any() else self.size[2]

    def tops_near(self, x: float, y: float, reach: float) -> tuple[tuple[float, float, float, float, float], ...]:
        """The boxes that come within ``reach`` of ``(x, y)`` on the map, as ``(xmin, ymin, xmax, ymax, top)``.

        Plain numbers, for the physics: these are the things near the drone that a foot could come down on.
        """
        o = self.obstacles
        if not len(o):
            return ()
        near = (o[:, 0] - reach <= x) & (x <= o[:, 3] + reach) & (o[:, 1] - reach <= y) & (y <= o[:, 4] + reach)
        if not near.any():
            return ()
        return tuple((b[0], b[1], b[3], b[4], b[5]) for b in o[near].tolist())

    def collision(self, points: np.ndarray) -> str | None:
        """Return ``"boundary"``, ``"obstacle"`` or ``None`` for a set of (x, y, z) points."""
        if points.min() < 0.0 or (points > self._hi).any():
            return "boundary"
        if len(self.obstacles):
            o = self.obstacles
            p = points[:, None, :]
            if ((p > o[:, :3]) & (p < o[:, 3:])).all(axis=2).any():
                return "obstacle"
        return None

    def raycast(
        self,
        origin: np.ndarray,
        directions: np.ndarray,
        target: tuple[float, float, float] | None = None,
        target_radius: float = 0.12,
        within: float | None = None,
        ahead: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fire rays from ``origin`` (inside the room) along unit ``directions`` (N, 3).

        Returns ``(distance, kind)``: how far each ray travels before hitting
        something, and what it hit (``OBSTACLE``, ``WALL``, ``FLOOR`` or
        ``TARGET``). Every ray hits at least the room itself.

        Two things a camera knows let most of the boxes be left out before
        any ray is tried against them, which is most of the work. ``within``:
        nothing farther than this matters (a camera's picture is black beyond
        its range), so a box that is farther away than that at its nearest
        point is left out; a ray that would have hit it is then given some
        longer distance, still out of range. ``ahead``: every ray points into
        the half of the room in front of this direction (true of a lens), so
        a box wholly behind it cannot be hit.
        """
        d = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
        inv = 1.0 / d

        # The room: we are inside it, so each ray leaves through exactly one face.
        t_axis = np.where(d > 0.0, (self._hi - origin) * inv, -origin * inv)
        axis = np.argmin(t_axis, axis=1)
        dist = t_axis[np.arange(len(d)), axis]
        kind = np.where((axis == 2) & (d[:, 2] < 0.0), FLOOR, WALL).astype(np.int8)

        # Obstacles: slab test of every ray against every box.
        o = self.obstacles
        if len(o) and (within is not None or ahead is not None):
            keep = np.ones(len(o), dtype=bool)
            low, high = o[:, :3] - origin, o[:, 3:] - origin  # the box's corners, from where the rays start
            if within is not None:
                gap = np.maximum(low, 0.0) + np.maximum(-high, 0.0)  # how far outside the box, along each axis
                keep &= (gap * gap).sum(axis=1) <= (within + 1e-6) ** 2
            if ahead is not None:
                keep &= np.maximum(ahead * low, ahead * high).sum(axis=1) > -1e-9  # its foremost corner is in front
            o = o[keep]
        if len(o):
            t_enter = t_exit = None
            for k in range(3):  # x, y, z: where does the ray cross this pair of faces?
                t1 = (o[:, k] - origin[k]) * inv[:, k : k + 1]
                t2 = (o[:, k + 3] - origin[k]) * inv[:, k : k + 1]
                near, far = np.minimum(t1, t2), np.maximum(t1, t2)
                t_enter = near if t_enter is None else np.maximum(t_enter, near)
                t_exit = far if t_exit is None else np.minimum(t_exit, far)
            hit = t_exit >= np.maximum(t_enter, 0.0)
            t_box = np.where(hit, np.maximum(t_enter, 0.0), np.inf).min(axis=1)
            nearer = t_box < dist
            dist = np.where(nearer, t_box, dist)
            kind[nearer] = OBSTACLE

        # The waypoint beacon: a small glowing ball.
        if target is not None:
            oc = origin - np.asarray(target, dtype=np.float64)
            b = directions @ oc
            disc = b * b - (oc @ oc - target_radius * target_radius)
            t_ball = -b - np.sqrt(np.maximum(disc, 0.0))
            nearer = (disc > 0.0) & (t_ball > 0.0) & (t_ball < dist)
            dist = np.where(nearer, t_ball, dist)
            kind[nearer] = TARGET
        return dist, kind
