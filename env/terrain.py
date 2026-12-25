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
    any       one of the above, picked by the seed

How the randomness works: a seed starts a random number generator, and from
then on every "random" choice is really the next number in a fixed sequence.
Same seed, same sequence, same course.
"""

from __future__ import annotations

import math

import numpy as np

from .world import World

STYLES = ("scatter", "pillars", "walls", "hills", "mixed")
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
) -> str:
    """Rebuild ``world`` as a course of the given style. Returns the style used.

    ``seed`` is a whole number, or a random generator that is already running
    (the environment passes its own, so that ``reset(seed=...)`` decides the
    course along with everything else).

    ``amount`` is how much to build: 4 suits the standard 8 x 6 m room, and
    bigger rooms get proportionally more. 0 leaves the room empty.

    ``keep_out`` lists ``(x, y, z, radius)`` balls that must stay empty (around
    the drone and its target). Any box that would reach into one is left out.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if style == "any":
        style = STYLES[int(rng.integers(len(STYLES)))]
    if style not in STYLES:
        raise ValueError(f"Unknown terrain style {style!r}; choose from {STYLES + ('any',)}")

    if style == "scatter" or amount <= 0:
        world.randomize(rng, amount, keep_out)  # the original course: kept exactly as it always was
        return style

    width, depth, height = world.size
    scale = width * depth / 48.0  # the standard room is 8 x 6 = 48 square metres
    boxes: list[Box] = []
    if style == "pillars":
        boxes += _pillars(rng, world.size, count=round((amount + 2) * scale))
    elif style == "walls":
        boxes += _walls(rng, world.size, count=max(1, round(amount / 2 * scale ** 0.5)))[0]
    elif style == "hills":
        boxes += _hills(rng, world.size, cover=0.5)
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
