"""Path planning: find a way through the course without hitting anything.

    course = Map.of_world(world)
    path = course.find_path(start, goal)      # a list of (x, y, z) corners, or None

Two steps:

1. **The map.** The room is cut into small cubes ("cells", 25 cm across) and
   each one is marked blocked or free. A cell is blocked if it is closer than
   a safety ``margin`` to any obstacle, wall, floor or ceiling. The drone is
   not a point (its propellers reach 25 cm from its centre) and it never flies
   a line perfectly, so everything is treated as fatter than it is. After
   that the drone *can* be treated as a point: wherever a free cell is, the
   whole drone fits.

2. **The search (A*).** Starting from the drone's cell, keep extending the
   most promising route found so far, where "promising" means: distance
   flown so far + straight-line distance still to go. Because the
   straight-line distance never overestimates, the first route that reaches
   the goal is the shortest one there is. Routes that brush past obstacles
   cost a little extra, so the path keeps its distance where it can.

The route A* returns goes cell by cell in a staircase. ``shorten`` replaces
it with the few corners that matter: it keeps skipping ahead to the farthest
point it can reach in a clear straight line.

A map can also be built up bit by bit, from what the camera has seen so far
(env/perception_mapper.py), and the path searched again whenever it changes.
Such a map also records which cells nobody has looked at yet (``unseen``).
The search treats those with suspicion: it may only enter one by a move the
drone's camera can check before the drone gets there. The camera looks
forwards and down, so that means level, or forwards-and-down; never upwards.
To climb, the drone has to use space it has already seen to be empty.

For the same reason such a map records where the *headroom* is unknown
(``roof``): cells with space nobody has looked at one or two cells above
them. The top of a doorway can hide just above the highest thing the camera
saw. So the search never climbs into a cell right underneath unseen space,
and flying along underneath it costs extra (``UNDER_UNSEEN_COST``), which
keeps the path a cell or two lower wherever there is room.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

Point = tuple[float, float, float]

# The 26 neighbours of a cell (every combination of -1/0/+1 except staying put).
_STEPS = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]

UNSEEN_COST = 1.5  # flying through space nobody has looked at "costs" this much more than seen, empty space
# Flying underneath space nobody has looked at costs this much more: (one clear cell in between, none in between)
UNDER_UNSEEN_COST = (1.7, 3.0)
CLIMB_IN_VIEW = 0.15  # a straight leg may rise this much per metre and still be watched by the camera


class Map:
    """Which parts of the room the drone's centre may be in."""

    def __init__(self, size: tuple[float, float, float], cell: float = 0.25, margin: float = 0.5):
        self.size = size
        self.cell = cell
        self.margin = margin
        self.shape = tuple(max(1, int(math.ceil(s / cell - 1e-9))) for s in size)
        # Each array has one extra layer of cells all the way round. That
        # border is always blocked, so the search never needs to ask "am I
        # still inside the room?".
        padded = tuple(n + 2 for n in self.shape)
        self.blocked = np.ones(padded, dtype=bool)
        self.blocked[1:-1, 1:-1, 1:-1] = False
        self._cost: list[float] | None = None  # worked out when first needed, thrown away when the map changes
        #: True for every cell nobody has looked at yet (same shape as ``blocked``).
        #: None when the whole course is known. A Mapper fills this in.
        self.unseen: np.ndarray | None = None
        #: How close overhead the unseen space is: 2 = the cell right above has not been
        #: looked at, 1 = the one above that, 0 = neither. None when the course is known.
        self.roof: np.ndarray | None = None
        #: True where a cell next to this one on its own level (corners included) has not been looked
        #: at: the drone is wider than a cell, so part of it would be in there. None when the course is known.
        self.beside: np.ndarray | None = None
        #: After a search that found no way: every cell it could get to (as places in the flattened arrays).
        #: None after one that found its way.
        self.within_reach: set[int] | None = None
        self._boxes: list[tuple[float, ...]] = []  # the boxes it was told about (``block_box``)
        nx, ny, nz = self.shape
        centres = [(np.arange(n) + 0.5) * cell for n in self.shape]
        for axis, (c, s) in enumerate(zip(centres, size)):  # too close to a wall, the floor or the ceiling
            near_edge = (c < margin) | (c > s - margin)
            index = [slice(1, -1)] * 3
            index[axis] = np.flatnonzero(near_edge) + 1
            self.blocked[tuple(index)] = True

    @classmethod
    def of_world(cls, world, cell: float = 0.25, margin: float = 0.5) -> "Map":
        """The map of a course that is known in full."""
        course = cls(world.size, cell, margin)
        for box in world.obstacles:
            course.block_box(*box)
        return course

    # ------------------------------------------------------------------ building
    def block_box(self, xmin, ymin, zmin, xmax, ymax, zmax) -> None:
        """Block every cell whose centre is within the safety margin of this box."""
        self._boxes.append((xmin, ymin, zmin, xmax, ymax, zmax))
        low = (xmin - self.margin, ymin - self.margin, zmin - self.margin)
        high = (xmax + self.margin, ymax + self.margin, zmax + self.margin)
        index = []
        for axis in range(3):
            first = max(0, int(math.ceil(low[axis] / self.cell - 0.5)))  # first cell whose centre is past `low`
            last = min(self.shape[axis] - 1, int(math.floor(high[axis] / self.cell - 0.5)))
            if last < first:
                return
            index.append(slice(first + 1, last + 2))
        self.blocked[tuple(index)] = True
        self._cost = None

    def block_point(self, x: float, y: float, z: float) -> bool:
        """Something solid was seen at this point: block the cells around it. True if the map changed."""
        reach = int(math.ceil(self.margin / self.cell))
        ci, cj, ck = (int(c // self.cell) for c in (x, y, z))
        changed = False
        for i in range(max(0, ci - reach), min(self.shape[0] - 1, ci + reach) + 1):
            for j in range(max(0, cj - reach), min(self.shape[1] - 1, cj + reach) + 1):
                for k in range(max(0, ck - reach), min(self.shape[2] - 1, ck + reach) + 1):
                    centre = ((i + 0.5) * self.cell, (j + 0.5) * self.cell, (k + 0.5) * self.cell)
                    if math.dist(centre, (x, y, z)) <= self.margin and not self.blocked[i + 1, j + 1, k + 1]:
                        self.blocked[i + 1, j + 1, k + 1] = True
                        changed = True
        if changed:
            self._cost = None
        return changed

    # ------------------------------------------------------------------ questions
    def cell_of(self, point) -> tuple[int, int, int]:
        return tuple(min(n - 1, max(0, int(c // self.cell))) for c, n in zip(point, self.shape))

    def centre_of(self, cell) -> Point:
        return tuple((c + 0.5) * self.cell for c in cell)

    def is_free(self, point) -> bool:
        """May the drone's centre be at this point?"""
        if any(c < 0.0 or c > s for c, s in zip(point, self.size)):
            return False
        i, j, k = self.cell_of(point)
        return not self.blocked[i + 1, j + 1, k + 1]

    def could_get_to(self, point) -> bool:
        """After a search that found no way: is this point in a cell that the search could get to?"""
        if self.within_reach is None or any(c < 0.0 or c > s for c, s in zip(point, self.size)):
            return False
        i, j, k = self.cell_of(point)
        return ((i + 1) * (self.shape[1] + 2) + (j + 1)) * (self.shape[2] + 2) + (k + 1) in self.within_reach

    def _cells_along(self, a, b):
        """The cells a straight line passes through, sampled every eighth of a cell. None if it leaves the room."""
        length = math.dist(a, b)
        steps = max(1, int(math.ceil(length / (0.125 * self.cell))))
        t = np.linspace(0.0, 1.0, steps + 1)[:, None]
        points = np.asarray(a) * (1.0 - t) + np.asarray(b) * t
        if (points < 0.0).any() or (points > np.asarray(self.size)).any():
            return None
        index = np.minimum((points // self.cell).astype(int), np.array(self.shape) - 1) + 1
        return index[:, 0], index[:, 1], index[:, 2]

    def clear_line(self, a, b) -> bool:
        """Can the drone fly straight from ``a`` to ``b``? Checked every eighth of a cell along the way."""
        cells = self._cells_along(a, b)
        if cells is None or self.blocked[cells].any():
            return False
        if self.unseen is not None:
            run, rise = math.hypot(b[0] - a[0], b[1] - a[1]), b[2] - a[2]
            if self.unseen[cells].any() and not -run <= rise <= CLIMB_IN_VIEW * run:
                return False  # through space nobody has looked at, only along a line the camera can watch
            if rise > 1e-9 and self.roof is not None and (self.roof[cells] == 2).any():
                return False  # and no climbing where the headroom is unknown
            if rise > 1e-9 and self.beside is not None and self.beside[cells].any():
                return False  # ...or where what is right beside it is
        return True

    def note_headroom(self) -> None:
        """Work out ``roof`` afresh from ``unseen``: how close overhead is space nobody has looked at?"""
        unseen = self.unseen
        roof = np.zeros(unseen.shape, dtype=np.int8)
        roof[:, :, :-2][unseen[:, :, 2:]] = 1  # one clear cell in between
        roof[:, :, :-1][unseen[:, :, 1:]] = 2  # none
        # (The outside layer of the array is the walls, floor and ceiling, which count as seen:
        # under the ceiling there is nothing unknown overhead.)
        self.roof = roof
        # And sideways. Climbing, the camera looks ahead and down and never at what the drone is rising past,
        # so a cell may only be climbed into if every cell round it on its own level has been looked at.
        beside = np.zeros(unseen.shape, dtype=bool)
        wide, deep = unseen.shape[:2]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    to = (slice(max(0, di), wide + min(0, di)), slice(max(0, dj), deep + min(0, dj)))
                    of = (slice(max(0, -di), wide + min(0, -di)), slice(max(0, -dj), deep + min(0, -dj)))
                    beside[to] |= unseen[of]
        self.beside = beside

    def unseen_length(self, a, b) -> float:
        """How many metres of the line from ``a`` to ``b`` run through, or right underneath, space nobody has looked at."""
        cells = None if self.unseen is None else self._cells_along(a, b)
        if cells is None:
            return 0.0
        doubtful = self.unseen[cells] if self.roof is None else self.unseen[cells] | (self.roof[cells] > 0)
        return float(doubtful.mean()) * math.dist(a, b)

    def nearest_free(self, point, reach: float = 2.0, looked_at: bool = False) -> tuple[int, int, int] | None:
        """The free cell closest to a point (the point itself may be inside the safety margin).

        ``looked_at``: on a map that is still being drawn, the closest free cell that the camera has seen,
        if there is one within reach. The inside of a big block is never seen and never marked: beside
        such a block the closest "free" cell can be one inside it. A route may end at a place like that
        (nothing leads there, and the search says so), but it must not begin with a hop into one.
        """
        here = self.cell_of(point)
        if not self.blocked[here[0] + 1, here[1] + 1, here[2] + 1]:
            return here
        span = int(math.ceil(reach / self.cell))
        lo = [max(0, c - span) for c in here]
        hi = [min(n - 1, c + span) for c, n in zip(here, self.shape)]
        around = (slice(lo[0] + 1, hi[0] + 2), slice(lo[1] + 1, hi[1] + 2), slice(lo[2] + 1, hi[2] + 2))
        free = ~self.blocked[around]
        if looked_at and self.unseen is not None:
            seen = free & ~self.unseen[around]
            if seen.any():
                free = seen
        free = np.argwhere(free)
        if not len(free):
            return None
        free += np.array(lo)
        away = (((free + 0.5) * self.cell - np.asarray(point)) ** 2).sum(axis=1)
        return tuple(int(c) for c in free[int(away.argmin())])

    # ------------------------------------------------------------------ the search
    def find_path(self, start, goal, shorten: bool = True, otherwise: str | None = None) -> list[Point] | None:
        """The shortest safe route from ``start`` to ``goal``, as a list of points. None if there is no way.

        ``otherwise`` says what to do instead when there is no way (yet):
        ``"nearest"`` returns the route to the reachable spot nearest the
        goal, ``"highest"`` to the highest reachable spot. Either way the
        route then does not end at ``goal``, which is how to tell.
        """
        first, last = self.nearest_free(start, looked_at=True), self.nearest_free(goal)
        if first is None or last is None:
            return None
        if any(all(low < c < high for c, low, high in zip(goal, box[:3], box[3:])) for box in self._boxes):
            return None  # the goal is inside something solid: nothing leads there
        cells = self._a_star(first, last, otherwise)
        if cells is None:
            return None
        path = [self.centre_of(c) for c in cells]
        # The route runs between cell centres; the real start and goal are
        # usually somewhere else inside their cells (or just inside the margin).
        start, goal = tuple(float(c) for c in start), tuple(float(c) for c in goal)
        path = [start] + (path[1:] if self.is_free(start) and len(path) > 1 else path)
        if cells[-1] == last:
            path = (path[:-1] if self.is_free(goal) and len(path) > 1 else path) + [goal]
        return self.shorten(path) if shorten else path

    def shorten(self, path: list[Point]) -> list[Point]:
        """Keep only the corners: from each one, jump to the farthest point in a clear straight line."""
        if len(path) < 3:
            return list(path)
        kept = [path[0]]
        at = 0
        while at < len(path) - 1:
            ahead = len(path) - 1
            # The first and last legs may run inside the safety margin (taking
            # off from the floor, say), so those two are always accepted.
            while ahead > at + 1 and not self._short_cut(path, at, ahead):
                ahead -= 1
            kept.append(path[ahead])
            at = ahead
        return kept

    def _short_cut(self, path: list[Point], at: int, ahead: int) -> bool:
        """May the path go straight from point ``at`` to point ``ahead``, leaving out the points between?"""
        if not self.clear_line(path[at], path[ahead]):
            return False
        if self.unseen is None:
            return True
        # The search went through seen space where it could. A short cut must
        # not swap that for a line through space nobody has looked at.
        the_long_way = sum(self.unseen_length(a, b) for a, b in zip(path[at:ahead], path[at + 1 : ahead + 1]))
        return self.unseen_length(path[at], path[ahead]) <= the_long_way + 0.5 * self.cell

    def _a_star(self, first, last, otherwise: str | None = None) -> list[tuple[int, int, int]] | None:
        sx, sy, sz = (n + 2 for n in self.shape)
        flat = lambda c: ((c[0] + 1) * sy + (c[1] + 1)) * sz + (c[2] + 1)  # noqa: E731
        blocked = self.blocked.ravel().tolist()
        unseen = self.unseen.ravel().tolist() if self.unseen is not None else None
        roof = self.roof.ravel().tolist() if unseen is not None and self.roof is not None else None
        beside = self.beside.ravel().tolist() if unseen is not None and self.beside is not None else None
        cost = self._costs()
        moves = []
        for di, dj, dk in _STEPS:
            step = self.cell * math.sqrt(di * di + dj * dj + dk * dk)
            # Moving diagonally slips between cells. Do not allow it past a
            # blocked one: every cell the move "touches" must be free too.
            touched = [
                (a * sy + b) * sz + c
                for a in {0, di} for b in {0, dj} for c in {0, dk}
                if (a, b, c) not in ((0, 0, 0), (di, dj, dk))
            ]  # fmt: skip
            # A move the camera cannot check first: upwards, or straight down.
            blind = dk > 0 or (dk < 0 and di == 0 and dj == 0)
            moves.append(((di * sy + dj) * sz + dk, step, touched, blind, dk > 0))

        start, goal = flat(first), flat(last)
        gi, gj, gk = last[0] + 1, last[1] + 1, last[2] + 1
        cell = self.cell

        def remaining(n: int) -> float:
            """Straight-line distance to the goal, if diagonal moves were always possible."""
            i, rest = divmod(n, sy * sz)
            j, k = divmod(rest, sz)
            d = sorted((abs(i - gi), abs(j - gj), abs(k - gk)))
            return cell * (1.7320508 * d[0] + 1.4142136 * (d[1] - d[0]) + (d[2] - d[1]))

        def route_to(end: int) -> list[tuple[int, int, int]]:
            route = [end]
            while route[-1] != start:
                route.append(came_from[route[-1]])
            cells = []
            for n in reversed(route):
                i, rest = divmod(n, sy * sz)
                j, k = divmod(rest, sz)
                cells.append((i - 1, j - 1, k - 1))
            return cells

        best = {start: 0.0}
        came_from: dict[int, int] = {}
        frontier = [(remaining(start), 0.0, start)]
        done = set()
        while frontier:
            _, so_far, here = heapq.heappop(frontier)
            if here == goal:
                self.within_reach = None
                return route_to(here)
            if here in done:
                continue
            done.add(here)
            for offset, step, touched, blind, climbing in moves:
                there = here + offset
                if blocked[there] or there in done:
                    continue
                price = cost[there]
                if climbing and beside is not None and beside[there]:
                    continue  # never climb past space nobody has looked at: the drone is wider than a cell
                if unseen is not None and unseen[there]:
                    if blind:
                        continue
                    price *= UNSEEN_COST
                elif roof is not None and roof[there]:
                    if climbing and roof[there] == 2:
                        continue  # never climb up against the edge of what has been seen
                    price *= UNDER_UNSEEN_COST[roof[there] - 1]
                if any(blocked[here + t] for t in touched):
                    continue
                total = so_far + step * price
                if total < best.get(there, math.inf):
                    best[there] = total
                    came_from[there] = here
                    heapq.heappush(frontier, (total + remaining(there), total, there))
        # No way to the goal. Every cell in `done` can be reached, though.
        self.within_reach = done
        if otherwise == "nearest":
            return route_to(min(done, key=lambda n: (remaining(n), best[n])))
        if otherwise == "highest":
            return route_to(min(done, key=lambda n: (-(n % sz), remaining(n), best[n])))
        return None

    def reach(self, start) -> np.ndarray | None:
        """Everywhere the search can get to from ``start``: True for each such cell (an array shaped like ``blocked``).

        None if ``start`` is nowhere near a free cell. (In a course that is known in full. Asking the search
        itself whether there is a way to one place costs as much as this does for every place at once.)
        """
        first = self.nearest_free(start)
        if first is None:
            return None
        free = ~self.blocked
        reached = np.zeros(free.shape, dtype=bool)
        reached[first[0] + 1, first[1] + 1, first[2] + 1] = True
        count = 1
        while True:  # spread to the free cells next door, until there are no more
            grown = reached.copy()
            grown[1:] |= reached[:-1]
            grown[:-1] |= reached[1:]
            grown[:, 1:] |= reached[:, :-1]
            grown[:, :-1] |= reached[:, 1:]
            grown[:, :, 1:] |= reached[:, :, :-1]
            grown[:, :, :-1] |= reached[:, :, 1:]
            grown &= free
            total = int(grown.sum())
            if total == count:
                return reached
            reached, count = grown, total

    def _costs(self) -> list[float]:
        """How much each cell costs to fly through: 1 in the open, more right beside something blocked."""
        if self._cost is None:
            beside = _spread(self.blocked)
            nearby = _spread(beside)
            cost = np.ones(self.blocked.shape)
            cost[nearby] = 1.3
            cost[beside] = 2.0
            self._cost = cost.ravel().tolist()
        return self._cost


def path_length(path: list[Point]) -> float:
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def _spread(mask: np.ndarray) -> np.ndarray:
    """Grow a True/False picture by one cell in every direction."""
    out = mask.copy()
    for axis in range(3):
        grown = out.copy()
        index_a, index_b = [slice(None)] * 3, [slice(None)] * 3
        index_a[axis], index_b[axis] = slice(1, None), slice(None, -1)
        grown[tuple(index_a)] |= out[tuple(index_b)]
        grown[tuple(index_b)] |= out[tuple(index_a)]
        out = grown
    return out
