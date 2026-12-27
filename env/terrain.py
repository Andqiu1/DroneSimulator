"""Seeded terrain: a whole obstacle course grown from one number.

    from env import terrain
    terrain.generate(world, seed=7, style="hills")

The same seed always builds the same course, on any computer, on any day. So a
course has a name ("seed 7, hills"): it can be flown again, shared with someone
else, or used to compare two pilots fairly. A different seed gives a different
course.

Everything is built from boxes, because boxes are what the rest of the
simulator understands (collisions, the camera's ray casting, the pictures).

Styles:

    scatter   a few loose boxes: pillars, blocks hanging from the ceiling, floating blocks
    pillars   a forest of floor-to-ceiling columns
    walls     walls right across the room, each with one doorway or window to find
    hills     blocky rolling ground, like a landscape made of bricks
    mixed     a wall, some hills, a couple of columns and a hanging block
    any       one of the kinds on offer, picked by the seed (the five above, unless told otherwise)

and five more, which came later (``MORE_STYLES``). These are built from
*pieces*: shapes made of several boxes, many of them not standing on the floor
at all.

    city        buildings with set-back upper storeys, bridges to fly under, cranes, a tunnel
    platforms   things to land on at every height: tables, slabs floating in mid-air, shelves
                on the walls, flights of steps, stepped pyramids, slabs hung from the ceiling
    gates       things to fly through: gates, walls with a window, tunnels, beams to go over or under
    cave        things hanging from the ceiling (spikes, curtains, hung slabs) over columns
                and floating slabs
    everything  a wall or two, low hills, and a handful of the sixteen other pieces (about three of them
                in the small room, about nine in the big one)

The first five are what the networks were taught and measured on, so "any"
still means one of those five unless ``kinds`` says otherwise: adding a kind
must not change which course a number builds. The game offers all ten.

How the randomness works: a seed starts a random number generator, and from
then on every "random" choice is really the next number in a fixed sequence.
Same seed, same sequence, same course.
"""

from __future__ import annotations

import math

import numpy as np

from .world import World

STYLES = ("scatter", "pillars", "walls", "hills", "mixed")
MORE_STYLES = ("city", "platforms", "gates", "cave", "everything")
ALL_STYLES = STYLES + MORE_STYLES
Box = tuple[float, float, float, float, float, float]  # xmin, ymin, zmin, xmax, ymax, zmax
Sphere = tuple[float, float, float, float]  # x, y, z, radius

WALL_THICKNESS = 0.25  # m
OPENING = (1.5, 2.1)  # m, narrowest and widest doorway
HILL_CELL = 1.0  # m, size of one "brick" of ground
HILL_STEP = 0.25  # m, hills come in steps this high


def generate(
    world: World,
    seed: int | np.random.Generator,
    style: str = "mixed",
    amount: int = 4,
    keep_out: list[Sphere] | tuple[Sphere, ...] = (),
    kinds: tuple[str, ...] = STYLES,
    magnify: float = 1.0,
) -> str:
    """Rebuild ``world`` as a course of the given style. Returns the style used.

    ``seed`` is a whole number, or a random generator that is already running
    (the environment passes its own, so that ``reset(seed=...)`` decides the
    course along with everything else).

    ``amount`` is how much to build: 4 suits the standard 8 x 6 m room, and
    bigger rooms get proportionally more. 0 leaves the room empty.

    ``keep_out`` lists ``(x, y, z, radius)`` balls that must stay empty (around
    the drone and its target). Any box that would reach into one is left out.

    ``kinds`` is what "any" picks from.

    ``magnify`` builds the course larger than life: it is laid out in a room
    that many times smaller each way, and every box is then made that many
    times bigger (a doorway 1.5 m wide becomes one 6 m wide at ``magnify=4``).
    A very big room filled at life size would hold thousands of boxes, with
    gaps no wider than in a small room: nothing to fly fast through. The balls
    in ``keep_out`` are given at their real size.
    """
    if magnify != 1.0:
        model = World(tuple(s / magnify for s in world.size))
        balls = [tuple(v / magnify for v in ball) for ball in keep_out]
        style = generate(model, seed, style, amount, balls, kinds)
        world.clear()
        for box in model.obstacles:
            world.add_obstacle(*(float(v) * magnify for v in box))
        return style
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if style == "any":
        style = kinds[int(rng.integers(len(kinds)))]
    if style not in ALL_STYLES:
        raise ValueError(f"Unknown terrain style {style!r}; choose from {ALL_STYLES + ('any',)}")

    width, depth, height = world.size
    scale = width * depth / 48.0  # the standard room is 8 x 6 = 48 square metres
    if style == "scatter" or amount <= 0:
        # The original course: in the standard room, kept exactly as it always was.
        world.randomize(rng, round(amount * scale), keep_out)
        return style

    boxes: list[Box] = []
    if style == "pillars":
        boxes += _pillars(rng, world.size, count=round((amount + 2) * scale))
    elif style == "walls":
        boxes += _walls(rng, world.size, count=max(1, round(amount / 2 * scale ** 0.5)))[0]
    elif style == "hills":
        boxes += _hills(rng, world.size, cover=0.5)
    elif style in RECIPES:
        boxes += _furnish(rng, world.size, RECIPES[style], amount * scale, [], keep_out)
    elif style == "everything":
        wall, doorways = _walls(rng, world.size, count=max(1, round(amount / 4 * scale ** 0.5)))
        hills = _clear_of(_hills(rng, world.size, cover=0.15), doorways)
        # Each piece keeps its distance from what is already there, so that there is a way between
        # them, and stays out of the doorways. A piece is placed whole or not at all.
        taken = [(b[0], b[1], b[3], b[4]) for b in wall + hills]
        boxes += wall + hills
        boxes += _furnish(rng, world.size, EVERYTHING, amount * scale, taken, tuple(keep_out) + tuple(doorways))
    else:  # mixed
        wall, doorways = _walls(rng, world.size, count=1)
        boxes += wall
        boxes += _clear_of(_hills(rng, world.size, cover=0.3), doorways)
        boxes += _clear_of(_pillars(rng, world.size, count=max(1, round(amount / 2 * scale))), doorways)
        boxes += _clear_of(_hanging(rng, world.size, count=max(1, round(amount / 4 * scale))), doorways)

    world.clear()
    for box in boxes:
        if not any(World._sphere_touches(box, *ball) for ball in keep_out):
            world.add_obstacle(*box)
    return style


def describe(world: World) -> str:
    """One line about a course, for the screen: how many boxes and how tall."""
    if not len(world.obstacles):
        return "an empty room"
    return f"{len(world.obstacles)} boxes, up to {world.obstacles[:, 5].max():.1f} m tall"


# ---------------------------------------------------------------------- the pieces
Footprint = tuple[float, float, float, float]  # xmin, ymin, xmax, ymax: the floor a piece stands over (or hangs over)


def _furnish(rng: np.random.Generator, size, recipe, amount: float, taken: list[Footprint], keep_out=()) -> list[Box]:
    """Fill the room with pieces. ``recipe`` lists ``(maker, share)``: how many of each, per unit of ``amount``.

    The pieces go in in a shuffled order, each where the dice put it. One
    that would stand too close to another (closer than its ``GAP``), or
    reach into a ``keep_out`` ball, is thrown away whole and drawn again, a
    limited number of times. So a crowded room simply ends up with fewer
    pieces, and never with half a table.
    """
    makers = [make for make, share in recipe for _ in range(max(1, round(share * amount)))]
    boxes: list[Box] = []
    for i in rng.permutation(len(makers)).tolist():
        make = makers[i]
        gap = GAP.get(make, 1.5)
        for _ in range(25):
            piece = [tuple(float(v) for v in box) for box in make(rng, size)]
            x0, y0 = min(b[0] for b in piece), min(b[1] for b in piece)
            x1, y1 = max(b[3] for b in piece), max(b[4] for b in piece)
            if any(max(x0 - tx1, tx0 - x1) < gap and max(y0 - ty1, ty0 - y1) < gap for tx0, ty0, tx1, ty1 in taken):
                continue
            if any(World._sphere_touches(box, *ball) for box in piece for ball in keep_out):
                continue
            taken.append((x0, y0, x1, y1))
            boxes += piece
            break
    return boxes


def _put(rng: np.random.Generator, size, boxes, inset: float = 0.6) -> list[Box]:
    """Stand a piece somewhere in the room: turned a random way round, and at least ``inset`` from the walls.

    The piece comes in its own coordinates, lying along x.
    """
    b = np.array(boxes, dtype=float)
    if rng.uniform() < 0.5:  # a quarter turn
        b = b[:, [1, 0, 2, 4, 3, 5]]
    for axis in (0, 1):
        if rng.uniform() < 0.5:  # the other way round
            b[:, [axis, axis + 3]] = -b[:, [axis + 3, axis]]
    low, high = b[:, :2].min(axis=0), b[:, 3:5].max(axis=0)
    for axis in (0, 1):
        room = size[axis] - inset - (high[axis] - low[axis])
        b[:, [axis, axis + 3]] += float(rng.uniform(inset, max(inset, room))) - low[axis]
    return [tuple(row) for row in b.tolist()]


def _level(rng: np.random.Generator, low: float, high: float) -> float:
    """A height between ``low`` and ``high`` in 25 cm steps (things to land on come in the same steps as the hills)."""
    first, last = math.ceil(low / 0.25 - 1e-9), math.floor(high / 0.25 + 1e-9)
    return 0.25 * int(rng.integers(first, max(first, last) + 1))


def _longest(size, most: float) -> float:
    """How long a long piece may be: ``most``, or less in a small room."""
    return min(most, min(size[0], size[1]) - 2.2)


# --- pieces that stand on the floor ---------------------------------------------------
def _building(rng: np.random.Generator, size) -> list[Box]:
    """A building of one to three storeys. Each storey above the first is set back, leaving a terrace."""
    w, d = rng.uniform(1.4, 2.6, size=2)
    top = _level(rng, 0.75, 0.45 * size[2])
    boxes = [(0.0, 0.0, 0.0, w, d, top)]
    x0, y0, x1, y1 = 0.0, 0.0, float(w), float(d)
    for _ in range(int(rng.integers(0, 3))):
        cut_x, cut_y = rng.uniform(0.4, 0.9, size=2)
        from_low_x, from_low_y = rng.uniform(size=2) < 0.5  # which two sides the terrace is on
        rise = _level(rng, 0.5, 1.0)
        x0, x1 = (x0 + cut_x, x1) if from_low_x else (x0, x1 - cut_x)
        y0, y1 = (y0 + cut_y, y1) if from_low_y else (y0, y1 - cut_y)
        if x1 - x0 < 0.8 or y1 - y0 < 0.8 or top + rise > 0.75 * size[2]:
            break
        boxes.append((x0, y0, top, x1, y1, top + rise))
        top += rise
    return _put(rng, size, boxes)


def _bridge(rng: np.random.Generator, size) -> list[Box]:
    """Two piers and a deck across them: fly underneath, or land on the deck."""
    span = rng.uniform(2.0, _longest(size, 3.6))
    wide = rng.uniform(1.3, 1.7)
    under = _level(rng, 1.5, min(2.5, size[2] - 2.25))  # clear height under the deck
    pier, deck = 0.4, 0.25
    return _put(rng, size, [
        (0.0, 0.0, 0.0, pier, wide, under), (pier + span, 0.0, 0.0, 2 * pier + span, wide, under),
        (0.0, 0.0, under, 2 * pier + span, wide, under + deck),
    ])  # fmt: skip


def _crane(rng: np.random.Generator, size) -> list[Box]:
    """A tower with an arm sticking out sideways from its top."""
    tower = rng.uniform(0.8, 1.1)
    top = _level(rng, 2.25, max(2.25, min(3.5, size[2] - 1.5)))
    reach, arm = rng.uniform(1.5, 2.2), rng.uniform(0.5, 0.8)
    return _put(rng, size, [
        (0.0, 0.0, 0.0, tower, tower, top),
        (tower, (tower - arm) / 2, top - 0.3, tower + reach, (tower + arm) / 2, top),
    ])  # fmt: skip


def _tunnel(rng: np.random.Generator, size) -> list[Box]:
    """Two walls and a roof: fly through it, or land on top."""
    long = rng.uniform(2.0, _longest(size, 3.6))
    inside, high, wall = rng.uniform(1.7, 1.9), rng.uniform(1.7, 1.9), 0.25
    return _put(rng, size, [
        (0.0, 0.0, 0.0, long, wall, high), (0.0, wall + inside, 0.0, long, 2 * wall + inside, high),
        (0.0, 0.0, high, long, 2 * wall + inside, high + 0.25),
    ])  # fmt: skip


def _table(rng: np.random.Generator, size) -> list[Box]:
    """A flat slab on one leg: land on top, or fly underneath."""
    w, d = rng.uniform(1.2, 2.0, size=2)
    top = _level(rng, 1.0, 0.6 * size[2])
    return _put(rng, size, [
        (w / 2 - 0.15, d / 2 - 0.15, 0.0, w / 2 + 0.15, d / 2 + 0.15, top - 0.15), (0.0, 0.0, top - 0.15, w, d, top),
    ])  # fmt: skip


def _steps(rng: np.random.Generator, size) -> list[Box]:
    """A flight of steps, with a landing at the top big enough for a pad."""
    tread, rise = 0.8, 0.25 * int(rng.integers(1, 3))
    wide = rng.uniform(1.4, 2.0)
    count = int(rng.integers(3, 6))
    count = max(2, min(count, int(0.6 * size[2] / rise), int((_longest(size, 5.0) - 0.6) / tread)))
    boxes = [(i * tread, 0.0, 0.0, (i + 1) * tread, wide, (i + 1) * rise) for i in range(count - 1)]
    boxes.append(((count - 1) * tread, 0.0, 0.0, (count - 1) * tread + 1.4, wide, count * rise))
    return _put(rng, size, boxes)


def _pyramid(rng: np.random.Generator, size) -> list[Box]:
    """A stepped pyramid: square slabs, each smaller than the one below."""
    base = rng.uniform(2.4, _longest(size, 3.4))
    step = rng.uniform(0.35, 0.5)
    boxes = []
    for i in range(int(rng.integers(2, 5))):
        side = base - 2 * step * i
        if side < 0.8 or 0.5 * (i + 1) > 0.6 * size[2]:
            break
        boxes.append((step * i, step * i, 0.5 * i, step * i + side, step * i + side, 0.5 * (i + 1)))
    return _put(rng, size, boxes)


def _gate(rng: np.random.Generator, size) -> list[Box]:
    """Two posts and a bar across the top: fly through, or go round."""
    span, clear = rng.uniform(1.6, 2.2), rng.uniform(1.5, min(2.2, size[2] - 1.2))
    post, top = 0.25, clear + 0.3
    return _put(rng, size, [
        (0.0, 0.0, 0.0, post, post, top), (post + span, 0.0, 0.0, 2 * post + span, post, top),
        (post, 0.0, clear, post + span, post, top),
    ], inset=0.8)  # fmt: skip


def _frame(rng: np.random.Generator, size) -> list[Box]:
    """A piece of wall standing by itself, with a window in it: fly through the window, or go round."""
    hole_w, hole_h = rng.uniform(1.5, 1.9), rng.uniform(1.4, 1.7)
    sill = rng.uniform(0.7, max(0.7, min(1.6, size[2] - hole_h - 1.0)))
    side, thick = rng.uniform(0.4, 0.9), 0.25
    top = sill + hole_h + rng.uniform(0.3, 0.6)
    return _put(rng, size, [
        (0.0, 0.0, 0.0, side, thick, top), (side + hole_w, 0.0, 0.0, 2 * side + hole_w, thick, top),
        (side, 0.0, 0.0, side + hole_w, thick, sill), (side, 0.0, sill + hole_h, side + hole_w, thick, top),
    ], inset=0.8)  # fmt: skip


def _beams(rng: np.random.Generator, size) -> list[Box]:
    """One beam, or two with a gap between them, held up by a column at each end: go over, under or between."""
    long = rng.uniform(2.5, _longest(size, 4.5))
    column, thick = 0.3, 0.3
    low = rng.uniform(0.9, 1.3)
    high = low + thick + rng.uniform(1.5, 1.7)
    if rng.uniform() < 0.5 and high + thick < size[2] - 1.0:
        beams = [low, high]  # two: fly between them
    else:
        beams = [rng.uniform(1.0, size[2] - 2.0)]
    top = beams[-1] + thick
    boxes = [(0.0, 0.0, 0.0, column, column, top), (column + long, 0.0, 0.0, 2 * column + long, column, top)]
    boxes += [(column, 0.0, z, column + long, column, z + thick) for z in beams]
    return _put(rng, size, boxes, inset=0.8)


def _column(rng: np.random.Generator, size) -> list[Box]:
    """A column standing on the floor that stops short of the ceiling: go round, or over."""
    w = rng.uniform(0.4, 0.9)
    return _put(rng, size, [(0.0, 0.0, 0.0, w, w, _level(rng, 1.0, size[2] - 1.75))])


# --- pieces that do not stand on the floor ---------------------------------------------
def _floating(rng: np.random.Generator, size) -> list[Box]:
    """A slab floating in mid-air: land on it, or go under it or round it."""
    w, d = rng.uniform(1.2, 2.2, size=2)
    bottom = _level(rng, 1.0, size[2] - 2.25)
    return _put(rng, size, [(0.0, 0.0, bottom, w, d, bottom + 0.25)])


def _shelf(rng: np.random.Generator, size) -> list[Box]:
    """A slab sticking out of one of the room's walls: land on it, or fly under it."""
    long, deep = rng.uniform(1.6, 3.0), rng.uniform(1.5, 1.9)
    top = _level(rng, 1.0, 0.6 * size[2])
    wall = int(rng.integers(4))
    across = 0 if wall < 2 else 1  # the axis the shelf sticks out along
    start = float(rng.uniform(0.6, size[1 - across] - 0.6 - long))
    out = (0.0, deep) if wall % 2 == 0 else (size[across] - deep, size[across])
    box = [0.0, 0.0, top - 0.2, 0.0, 0.0, top]
    box[across], box[across + 3] = out
    box[1 - across], box[4 - across] = start, start + long
    return [tuple(box)]


def _spike(rng: np.random.Generator, size) -> list[Box]:
    """A column hanging down from the ceiling: fly under it, or round it."""
    w = rng.uniform(0.4, 0.9)
    return _put(rng, size, [(0.0, 0.0, rng.uniform(1.6, size[2] - 1.0), w, w, size[2])], inset=0.3)


def _curtain(rng: np.random.Generator, size) -> list[Box]:
    """A wall that hangs from the ceiling and stops above the floor: fly underneath."""
    long = rng.uniform(2.0, _longest(size, 4.0))
    return _put(rng, size, [(0.0, 0.0, rng.uniform(1.5, 2.1), long, 0.25, size[2])], inset=0.3)


def _swing(rng: np.random.Generator, size) -> list[Box]:
    """A slab hung from the ceiling by a rod at each end: land on it between the rods, or fly under it."""
    long, wide = rng.uniform(2.4, max(2.4, _longest(size, 3.2))), rng.uniform(1.2, 1.5)
    top = _level(rng, 1.5, size[2] - 2.0)
    rod = 0.12
    return _put(rng, size, [
        (0.0, 0.0, top - 0.2, long, wide, top),
        (0.1, (wide - rod) / 2, top, 0.1 + rod, (wide + rod) / 2, size[2]),
        (long - 0.1 - rod, (wide - rod) / 2, top, long - 0.1, (wide + rod) / 2, size[2]),
    ])  # fmt: skip


#: How far apart a piece must stand from the others (m, measured on the floor plan). 1.5 unless listed here.
GAP = {_spike: 1.0, _column: 1.2, _curtain: 1.2, _shelf: 1.0, _gate: 1.4, _frame: 1.4, _table: 1.2}

#: What each of the later kinds of course is made of: (piece, how many per unit of "amount").
RECIPES = {
    "city": ((_building, 0.8), (_bridge, 0.25), (_crane, 0.25), (_tunnel, 0.12)),
    "platforms": ((_table, 0.4), (_floating, 0.35), (_shelf, 0.25), (_steps, 0.2), (_pyramid, 0.2), (_swing, 0.2)),
    "gates": ((_gate, 0.4), (_frame, 0.35), (_beams, 0.3), (_tunnel, 0.2), (_building, 0.2)),
    "cave": ((_spike, 0.7), (_curtain, 0.3), (_swing, 0.25), (_column, 0.5), (_floating, 0.3)),
}
EVERYTHING = tuple(
    (make, 0.12)
    for make in (_building, _bridge, _crane, _tunnel, _table, _steps, _pyramid, _gate, _frame, _beams, _column,
                 _floating, _shelf, _spike, _curtain, _swing)  # fmt: skip
)


def _pillars(rng: np.random.Generator, size, count: int) -> list[Box]:
    """Floor-to-ceiling columns, never so close together that nothing can pass between them."""
    width, depth, height = size
    boxes: list[Box] = []
    centres: list[tuple[float, float]] = []
    for _ in range(40 * count):
        if len(boxes) == count:
            break
        w = float(rng.uniform(0.4, 0.8))
        x, y = float(rng.uniform(0.8, width - 0.8)), float(rng.uniform(0.8, depth - 0.8))
        if any(math.hypot(x - cx, y - cy) < 2.0 for cx, cy in centres):
            continue
        centres.append((x, y))
        boxes.append((x - w / 2, y - w / 2, 0.0, x + w / 2, y + w / 2, height))
    return boxes


def _hanging(rng: np.random.Generator, size, count: int) -> list[Box]:
    """Blocks hanging down from the ceiling: fly under them."""
    width, depth, height = size
    boxes = []
    for _ in range(count):
        w, d = rng.uniform(0.6, 1.4, size=2)
        x, y = rng.uniform(0.0, width - w), rng.uniform(0.0, depth - d)
        boxes.append((float(x), float(y), float(height - rng.uniform(0.8, 1.8)), float(x + w), float(y + d), height))
    return boxes


def _walls(rng: np.random.Generator, size, count: int) -> tuple[list[Box], list[Sphere]]:
    """Walls across the short way of the room, each with one opening.

    Also returns a ball around each opening, so that other pieces can be kept
    from blocking the only way through.
    """
    width, depth, height = size
    along = 0 if width >= depth else 1  # the walls cut across the longer side
    length, span = size[along], size[1 - along]
    boxes: list[Box] = []
    doorways: list[Sphere] = []
    for i in range(count):
        # Spread the walls out evenly, then nudge each one.
        at = length * (i + 1) / (count + 1) + float(rng.uniform(-0.12, 0.12)) * length / (count + 1)
        gap = float(rng.uniform(*OPENING))
        start = float(rng.uniform(0.6, span - 0.6 - gap))  # where the opening begins, along the wall
        if rng.uniform() < 0.5:  # a doorway, from the floor up
            low, high = 0.0, float(rng.uniform(1.9, min(2.6, height - 0.6)))
        else:  # a window, part-way up
            low = float(rng.uniform(0.7, 1.2))
            high = low + float(rng.uniform(1.4, 1.8))

        def piece(s0: float, s1: float, z0: float, z1: float) -> Box:
            a0, a1 = at - WALL_THICKNESS / 2, at + WALL_THICKNESS / 2
            return (a0, s0, z0, a1, s1, z1) if along == 0 else (s0, a0, z0, s1, a1, z1)

        # The wall either side of the opening is built in panels about a metre
        # long, so that clearing a space (around the drone, say) takes out one
        # panel and not half the wall.
        for s0, s1 in ((0.0, start), (start + gap, span)):
            panels = max(1, round((s1 - s0) / 1.0))
            for n in range(panels):
                boxes.append(piece(s0 + (s1 - s0) * n / panels, s0 + (s1 - s0) * (n + 1) / panels, 0.0, height))
        boxes.append(piece(start, start + gap, high, height))  # above the opening
        if low > 0.0:
            boxes.append(piece(start, start + gap, 0.0, low))  # the sill below a window
        middle = (at, start + gap / 2) if along == 0 else (start + gap / 2, at)
        doorways.append((middle[0], middle[1], (low + high) / 2, 1.3))
    return boxes, doorways


def _hills(rng: np.random.Generator, size, cover: float) -> list[Box]:
    """Blocky rolling ground. ``cover`` is roughly the share of the floor that ends up raised.

    Random heights are drawn on a coarse net of points 2 m apart and blended
    smoothly in between ("value noise"), which gives rounded hills instead of
    random spikes. The ground is then cut into 1 m bricks with heights in
    25 cm steps, and neighbouring bricks of the same height are joined up.
    """
    width, depth, height = size
    nx, ny = max(1, round(width / HILL_CELL)), max(1, round(depth / HILL_CELL))
    net = rng.uniform(0.0, 1.0, size=(nx // 2 + 2, ny // 2 + 2))
    tallest = 0.4 * height

    levels = np.zeros((nx, ny), dtype=int)
    for i in range(nx):
        for j in range(ny):
            u, v = (i + 0.5) / 2.0, (j + 0.5) / 2.0  # position on the net
            i0, j0 = int(u), int(v)
            fu, fv = _smooth(u - i0), _smooth(v - j0)
            value = (
                net[i0, j0] * (1 - fu) * (1 - fv) + net[i0 + 1, j0] * fu * (1 - fv)
                + net[i0, j0 + 1] * (1 - fu) * fv + net[i0 + 1, j0 + 1] * fu * fv
            )  # fmt: skip
            raised = max(0.0, value - (1.0 - cover)) / cover  # 0 below the "water line", up to 1 at the peaks
            levels[i, j] = int(round(raised * tallest / HILL_STEP))

    boxes: list[Box] = []
    dx, dy = width / nx, depth / ny
    for j in range(ny):
        i = 0
        while i < nx:  # join runs of equal height along x into one long brick
            run = i
            while run + 1 < nx and levels[run + 1, j] == levels[i, j]:
                run += 1
            if levels[i, j] > 0:
                boxes.append((i * dx, j * dy, 0.0, (run + 1) * dx, (j + 1) * dy, levels[i, j] * HILL_STEP))
            i = run + 1
    return boxes


def _smooth(t: float) -> float:
    """Ease in and out between 0 and 1 (so hills have rounded tops, not creases)."""
    return t * t * (3.0 - 2.0 * t)


def _clear_of(boxes: list[Box], balls: list[Sphere]) -> list[Box]:
    return [box for box in boxes if not any(World._sphere_touches(box, *ball) for ball in balls)]
