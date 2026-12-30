"""Things to fly round, over, under and through between the gates of a race.

    strewn = strew(room_size, course, seed=7)      # what stands between the gates of course 7, and what moves there
    line = RaceLine(course, strewn.via)            # the racing line, led round all of it

The gates of a race stand round a ring, and with nothing between them the way from one to the next is a sweeping
curve that can be flown flat out with the eyes shut. So something is put on it: right on it, where the quick way
would have gone.

    pylon     a pillar standing on the line: left or right of it
    slalom    two of them, one after the other: left of the one and right of the next
    hurdle    a wall across the way: over it
    curtain   a slab hanging down from the ceiling: under it
    window    a wall with a hole in it, not quite where you would like it: through it
    tunnel    a long square tube: through it, and straight
    sweeper   a block that slides from side to side across the way, for ever: over it or under it
    piston    a tall block that goes up and down: round it

The last two *move* (``env.world.Mover``), always the same way for the same course: where they are depends only on
how long the race has been going on.

The racing line is then drawn again with a point to pass beside, over or inside each of them (``via``). An
obstacle is only kept if that line, at its own speeds, still keeps ``CLEAR`` metres from every obstacle (from
everywhere a moving one ever gets to) and from every frame. So the racing pilot, which flies the line, needs to know
nothing about any of this. A pilot at the keys has only their eyes.

The stretch that leads to the first gate has nothing on it: the drone takes off there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .race import CLEAR, Gate, Point, RaceLine, frames, gaps, start_spot
from .world import Mover

FROM_A_GATE = 5.0  # m: nothing stands nearer than this to the middle of a gate
HOLE = 5.8  # m: how wide and how high a window or a tunnel is
SPARE = 0.7  # m: the point to pass is this much further off than the line has to keep
WALLS = 1.6  # m: the line keeps this far from the walls, the floor and the ceiling of the room
SLOWEST = 5.0  # m/s: an obstacle that makes the line slower than this is not kept
TRIES = 24  # how many obstacles are thought of for each stretch, at most
KINDS = ("pylon", "slalom", "hurdle", "curtain", "window", "tunnel", "sweeper", "piston")
OFTEN = (0.14, 0.14, 0.14, 0.13, 0.15, 0.10, 0.12, 0.08)


@dataclass
class Strewn:
    boxes: list[tuple] = field(default_factory=list)  # (xmin, ymin, zmin, xmax, ymax, zmax, look): what stands still
    movers: list[Mover] = field(default_factory=list)  # ...and what does not
    via: dict[int, list[Point]] = field(default_factory=dict)  # points for the racing line to pass, after gate k and before the next
    kinds: list[str] = field(default_factory=list)  # what there is, in the order it is come to


@dataclass
class _Piece:
    boxes: list[tuple]
    movers: list[Mover]
    via: list[Point]

    def everywhere(self) -> list[tuple]:
        """Every box, and for one that moves the whole space it sweeps through."""
        return [box[:6] for box in self.boxes] + [mover.swept() for mover in self.movers]


def strew(size, course: list[Gate], seed: int) -> Strewn:
    """What stands between the gates of this course: the same for the same number."""
    dice = np.random.default_rng([int(seed), 6022])
    out = Strewn()
    line = RaceLine(course)
    solid = frames(course)
    x, y, _ = start_spot(course, line)
    top = line.point(line.marks[-1] + 0.5 * ((line.marks[0] - line.marks[-1]) % line.length))[2]
    lift_off = np.array([(x, y, z) for z in np.arange(0.0, top + 0.5, 0.5)])  # the way up from the pad to the line
    last = None
    for k in range(len(course) - 1):
        for _ in range(TRIES):
            kind = KINDS[int(dice.choice(len(KINDS), p=OFTEN))]
            if kind == last:
                continue  # (two of the same running are dull)
            piece = _make(kind, size, line, k, dice)
            if piece is None or not _fits(piece, size, course, lift_off):
                continue
            bent = RaceLine(course, via={**out.via, k: piece.via})
            if _good(bent, line, solid + piece.everywhere(), size, k):
                out.boxes += piece.boxes
                out.movers += piece.movers
                out.via[k] = piece.via
                out.kinds.append(kind)
                solid += piece.everywhere()
                line, last = bent, kind
                break
    return out


def _fits(piece: _Piece, size, course: list[Gate], lift_off: np.ndarray) -> bool:
    """Is all of it in the room, away from the gates, and out of the way of a drone that is taking off?"""
    boxes = np.array(piece.everywhere())
    if boxes[:, :3].min() < -1e-9 or (boxes[:, 3:] > np.array(size) + 1e-9).any():
        return False
    if gaps(boxes, np.array([gate.centre for gate in course])).min() < FROM_A_GATE:
        return False
    return bool(gaps(boxes, lift_off).min() >= 3.0)


def _good(line: RaceLine, before: RaceLine, solid, size, k: int) -> bool:
    """Can the line be raced like this? (Where it was no better ``before`` the obstacle, that is not the obstacle's fault.)"""

    def to_the_walls(line: RaceLine) -> float:
        return float(min(line.points.min(), (np.array(size) - line.points).min()))

    def slowest(line: RaceLine) -> float:
        start, end = (int(m / line.spacing) for m in line.stretch(k + 1))
        return float(line.speeds[np.arange(start, end + 1) % len(line.speeds)].min())

    if to_the_walls(line) < min(WALLS, to_the_walls(before)) or slowest(line) < min(SLOWEST, slowest(before)):
        return False
    return bool(gaps(solid, line.points).min() >= CLEAR)


def _make(kind: str, size, line: RaceLine, k: int, dice) -> _Piece | None:
    """One obstacle on the stretch from gate ``k`` to the next, where the line as it is now goes. None: it will not go there."""
    height = float(size[2])
    start, end = line.stretch(k + 1)
    long = end - start
    if long < 2.0 * FROM_A_GATE + (6.0 if kind == "slalom" else 3.0):
        return None
    share = dice.uniform(0.42, 0.58)
    p = np.array(line.point(start + share * long))
    d = np.array(line.point(start + share * long + 1.0)) - p
    d /= np.linalg.norm(d)
    a = 0 if abs(d[0]) >= abs(d[1]) else 1  # the room's axis that the line runs along here, more or less...
    b = 1 - a  # ...and the one across it (every box is square to the walls)
    side = 1.0 if dice.uniform() < 0.5 else -1.0
    beside = np.array([-d[1], d[0], 0.0]) / max(1e-9, math.hypot(d[0], d[1]))  # level, to the left of the way

    def box(at, along: tuple[float, float], across: tuple[float, float], up: tuple[float, float], look: str) -> tuple:
        """A box about ``at`` on the map, given along the way, across it, and in height."""
        low, high = [0.0, 0.0, up[0]], [0.0, 0.0, up[1]]
        low[a], high[a] = at[a] + along[0], at[a] + along[1]
        low[b], high[b] = at[b] + across[0], at[b] + across[1]
        return (*(float(v) for v in low), *(float(v) for v in high), look)

    def pylon(at, side: float, swing: float | None = None) -> tuple[tuple, Point]:
        """A pillar, and the point to pass it by: ``swing`` metres to the side of the way (None: it stands right on the way)."""
        half = dice.uniform(0.6, 1.0)
        tall = min(height, at[2] + dice.uniform(3.0, 5.0))
        off = 1.35 * half + CLEAR + SPARE
        swing = off if swing is None else swing
        foot = at + side * (swing - off) * beside
        return box(foot, (-half, half), (-half, half), (0.0, tall), "red"), tuple(float(v) for v in at + side * swing * beside)

    if kind == "pylon":
        one, via = pylon(p, side)
        return _Piece([one], [], [via])
    if kind == "slalom":
        # (Two pillars right on the way, this close together, could only be got round at a crawl. So they stand a
        # little to either side of it, and what is left is a wriggle.)
        apart = 0.5 * min(long - 2.0 * FROM_A_GATE - 1.0, dice.uniform(7.0, 10.0))
        first, second = (np.array(line.point(start + 0.5 * long + s * apart)) for s in (-1.0, 1.0))
        (one, via_one), (two, via_two) = pylon(first, side, 1.4), pylon(second, -side, 1.4)
        return _Piece([one, two], [], [via_one, via_two])
    if kind == "hurdle":
        wide, top = dice.uniform(4.5, 7.0), p[2] + dice.uniform(-0.5, 1.0)
        over = top + CLEAR + SPARE
        if over > height - WALLS - 0.5 or top < 1.5:
            return None
        return _Piece([box(p, (-0.3, 0.3), (-wide, wide), (0.0, top), "yellow")], [], [(float(p[0]), float(p[1]), float(over))])
    if kind == "curtain":
        wide, bottom = dice.uniform(4.5, 7.0), p[2] + dice.uniform(-1.0, 0.5)
        under = bottom - CLEAR - SPARE
        if under < WALLS + 0.5 or bottom > height - 2.0:
            return None
        return _Piece([box(p, (-0.3, 0.3), (-wide, wide), (bottom, height), "blue")], [], [(float(p[0]), float(p[1]), float(under))])
    if kind in ("window", "tunnel"):
        if abs(d[a]) < 0.9:
            return None  # (the way runs askew to the walls here, and a hole in something square to them would be met at a slant)
        half, at = HOLE / 2, p.copy()
        if kind == "window":
            at[b] += side * dice.uniform(1.5, 3.5)
            at[2] += dice.uniform(-2.0, 2.0)
        at[2] = min(max(at[2], half), height - half - 1.5)
        if at[2] - half < 1.0:
            at[2] = half  # it stands on the floor
        low, high = float(at[2] - half), float(at[2] + half)
        deep, thick = (0.3, dice.uniform(1.8, 3.0)) if kind == "window" else (dice.uniform(1.6, 2.8), 0.4)
        look, roof = ("concrete", 1.5) if kind == "window" else ("steel", 0.4)
        boxes = [
            box(at, (-deep, deep), (-half - thick, -half), (0.0, high + roof), look),
            box(at, (-deep, deep), (half, half + thick), (0.0, high + roof), look),
            box(at, (-deep, deep), (-half, half), (high, high + roof), look),
        ]
        if low > 0.0:
            boxes.append(box(at, (-deep, deep), (-half, half), (0.0 if kind == "window" else low - roof, low), look))
        ends = (0.0,) if kind == "window" else (-0.7 * deep, 0.7 * deep)
        forward = math.copysign(1.0, d[a])
        via = []
        for s in ends:
            q = at.copy()
            q[a] += forward * s
            via.append(tuple(float(v) for v in q))
        return _Piece(boxes, [], via)
    period, phase = float(dice.uniform(4.0, 7.0)), float(dice.uniform(0.0, 1.0))
    if kind == "sweeper":
        half, reach = dice.uniform(0.9, 1.3), dice.uniform(2.5, 4.5)
        up = side > 0.0
        off = half + CLEAR + SPARE
        via = (float(p[0]), float(p[1]), float(p[2] + (off if up else -off)))
        if not WALLS + 0.3 <= via[2] <= height - WALLS - 0.3 or p[2] - half < 0.2 or p[2] + half > height - 0.2:
            return None
        block = box(p, (-half, half), (-half, half), (p[2] - half, p[2] + half), "crate")
        return _Piece([], [Mover(block, b, float(reach), period, phase)], [via])
    half, reach = dice.uniform(0.7, 1.0), dice.uniform(1.5, 3.0)  # (a piston)
    tall = p[2] + 1.0
    if tall + reach > height or tall - reach < 1.0:
        return None
    # (It is a block in the air and not a post that comes up out of the floor: no box may stick out of the room, so
    # at the bottom of its stroke it just stands on the floor.)
    block = box(p, (-half, half), (-half, half), (reach, tall), "yellow")
    off = 1.35 * half + CLEAR + SPARE
    return _Piece([], [Mover(block, 2, float(reach), period, phase)], [tuple(float(v) for v in p + side * off * beside)])
