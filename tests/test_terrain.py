"""Does a seed always build the same course, and is every course a fair one?"""

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from env import DroneEnv, EnvConfig, terrain
from env.world import World

EVERY_STYLE = terrain.STYLES + ("any",)


def course(seed, style, **kwargs):
    world = World(kwargs.pop("size", (8.0, 6.0, 4.0)))
    built = terrain.generate(world, seed, style, **kwargs)
    return world, built


# ---------------------------------------------------------------- one seed, one course
@pytest.mark.parametrize("style", EVERY_STYLE)
def test_the_same_seed_always_builds_the_same_course(style):
    first, built_first = course(42, style)
    again, built_again = course(42, style)
    assert built_first == built_again
    assert np.array_equal(first.obstacles, again.obstacles)  # exactly, not just nearly
    assert len(first.obstacles) > 0


@pytest.mark.parametrize("style", terrain.STYLES)
def test_different_seeds_build_different_courses(style):
    layouts = {course(seed, style)[0].obstacles.round(6).tobytes() for seed in range(12)}
    assert len(layouts) == 12


def test_seed_7_is_the_course_it_was_when_this_test_was_written():
    """Guards the promise that a seed means the same course tomorrow: change the generator and this fails."""
    world, _ = course(7, "walls")
    assert len(world.obstacles) == 11
    assert world.obstacles[0] == pytest.approx([2.6217, 0.0, 0.0, 2.8717, 0.9141, 4.0], abs=1e-3)
    hills, _ = course(7, "hills")
    assert len(hills.obstacles) == 23 and hills.obstacles[:, 5].max() == pytest.approx(1.25)


def test_a_running_generator_can_be_the_seed():
    """The environment hands over its own random generator, so reset(seed=...) decides the course too."""
    a, _ = course(np.random.default_rng(5), "mixed")
    b, _ = course(np.random.default_rng(5), "mixed")
    c, _ = course(5, "mixed")
    assert np.array_equal(a.obstacles, b.obstacles) and np.array_equal(a.obstacles, c.obstacles)


def test_any_picks_its_style_from_the_seed():
    styles = {course(seed, "any")[1] for seed in range(40)}
    assert styles == set(terrain.STYLES)
    assert course(3, "any")[1] == course(3, "any")[1]


def test_an_unknown_style_is_refused():
    with pytest.raises(ValueError, match="Unknown terrain style"):
        course(0, "volcano")


def test_scatter_is_exactly_the_original_course():
    """Networks were trained on it, and old seeds must still mean what they meant."""
    keep_out = [(4.0, 3.0, 2.0, 1.2)]
    new = World()
    terrain.generate(new, np.random.default_rng(9), "scatter", 4, keep_out)
    old = World()
    old.randomize(np.random.default_rng(9), 4, keep_out)
    assert np.array_equal(new.obstacles, old.obstacles)


# ---------------------------------------------------------------- every course is a fair one
@pytest.mark.parametrize("style", terrain.STYLES)
def test_every_box_is_a_real_box_inside_the_room(style):
    for seed in range(15):
        world, _ = course(seed, style)
        o = world.obstacles
        assert (o[:, 3:] > o[:, :3]).all()  # positive size along x, y and z
        assert (o[:, :3] >= -1e-9).all() and (o[:, 3:] <= np.array(world.size) + 1e-9).all()


@pytest.mark.parametrize("style", EVERY_STYLE)
def test_the_keep_out_balls_stay_empty(style):
    balls = [(1.0, 1.0, 1.0, 1.0), (6.5, 4.5, 2.0, 1.2)]
    for seed in range(15):
        world, _ = course(seed, style, keep_out=balls)
        for box in world.obstacles:
            assert not any(World._sphere_touches(box, *ball) for ball in balls)


def test_hills_are_ground_in_quarter_metre_steps():
    for seed in range(10):
        world, _ = course(seed, "hills")
        o = world.obstacles
        assert (o[:, 2] == 0.0).all()  # every brick stands on the floor
        assert np.allclose(o[:, 5] / terrain.HILL_STEP, np.round(o[:, 5] / terrain.HILL_STEP))
        assert o[:, 5].max() <= 0.4 * world.height + 1e-9  # room to fly over them
        covered = ((o[:, 3] - o[:, 0]) * (o[:, 4] - o[:, 1])).sum() / (world.width * world.depth)
        assert 0.1 < covered < 0.85  # some ground, some hills


def test_pillars_reach_the_ceiling_and_leave_gaps():
    for seed in range(10):
        world, _ = course(seed, "pillars")
        o = world.obstacles
        assert len(o) >= 4 and (o[:, 2] == 0.0).all() and (o[:, 5] == world.height).all()
        centres = (o[:, :2] + o[:, 3:5]) / 2
        for i in range(len(o)):
            for j in range(i):
                assert np.linalg.norm(centres[i] - centres[j]) >= 2.0


def test_every_wall_has_an_opening_big_enough_to_fly_through():
    for seed in range(20):
        world, _ = course(seed, "walls")
        walls = world.obstacles
        for x in sorted({round(float(b[0] + b[3]) / 2, 6) for b in walls}):  # each wall, by where it stands
            parts = walls[np.isclose((walls[:, 0] + walls[:, 3]) / 2, x)]
            solid = np.zeros((60, 40), dtype=bool)  # the wall seen face-on, in 10 cm squares
            for b in parts:
                solid[int(round(b[1] * 10)) : int(round(b[4] * 10)), int(round(b[2] * 10)) : int(round(b[5] * 10))] = True
            hole = np.argwhere(~solid)
            assert len(hole), f"seed {seed}: a wall with no way through"
            wide = (hole[:, 0].max() - hole[:, 0].min() + 1) / 10
            tall = (hole[:, 1].max() - hole[:, 1].min() + 1) / 10
            assert wide >= 1.4 and tall >= 1.3, f"seed {seed}: opening only {wide} x {tall} m"


def test_bigger_rooms_get_more_of_everything():
    small, _ = course(1, "pillars")
    big, _ = course(1, "pillars", size=(16.0, 12.0, 4.0))
    assert len(big.obstacles) > 2 * len(small.obstacles)
    assert (big.obstacles[:, 3:] <= np.array(big.size)).all()
    hills, _ = course(1, "hills", size=(16.0, 12.0, 4.0))
    assert hills.obstacles[:, 3].max() > 8.0 and hills.obstacles[:, 4].max() > 6.0


def test_describe():
    assert terrain.describe(World()) == "an empty room"
    assert terrain.describe(course(7, "hills")[0]) == "23 boxes, up to 1.2 m tall"


# ---------------------------------------------------------------- in the environment
def test_reset_with_a_seed_decides_the_course():
    env = DroneEnv(EnvConfig(terrain="any"))
    env.reset(seed=11)
    first, style = env.world.obstacles.copy(), env.terrain_built
    env.reset(seed=12)
    assert not np.array_equal(first, env.world.obstacles) or env.terrain_built != style
    env.reset(seed=11)
    assert np.array_equal(first, env.world.obstacles) and env.terrain_built == style


def test_a_named_course_is_the_same_in_every_episode():
    env = DroneEnv(EnvConfig(terrain="hills", terrain_seed=7, num_obstacles=4))
    env.reset(seed=1)
    first, start = env.world.obstacles.copy(), env.dyn.position
    env.reset(seed=2)
    assert env.dyn.position != start  # a different throw...
    assert env.terrain_built == "hills"
    # ...over the same hills (apart from bricks cleared away around the drone and its target).
    bricks = {tuple(b) for b in course(7, "hills")[0].obstacles.round(6)}
    assert {tuple(b) for b in env.world.obstacles.round(6)} <= bricks
    assert {tuple(b) for b in first.round(6)} <= bricks


def test_the_course_can_be_chosen_per_reset_or_changed_for_good():
    env = DroneEnv()
    env.reset(seed=0)
    assert env.terrain_built == "scatter"  # the default has not changed
    env.reset(seed=0, options={"terrain": "walls", "terrain_seed": 7})
    assert env.terrain_built == "walls" and len(env.world.obstacles) >= 4
    env.reset(seed=0)
    assert env.terrain_built == "scatter"
    env.set_terrain("pillars")
    env.reset(seed=0)
    assert env.terrain_built == "pillars"
    with pytest.raises(ValueError):
        env.set_terrain("volcano")
    env.reset(seed=0, options={"obstacles": []})
    assert env.terrain_built == "custom" and len(env.world.obstacles) == 0


@pytest.mark.parametrize("style", terrain.STYLES)
def test_the_drone_never_starts_inside_the_terrain(style):
    env = DroneEnv(EnvConfig(terrain=style))
    env.set_spawn(radius=1.5, speed=2.0)
    for seed in range(25):
        _, info = env.reset(seed=seed)
        assert env.world.collision(env.hull_points()) is None
        assert not env.world.anything_within(*env.dyn.position, 0.6)
        assert not env.world.anything_within(*env.target, 0.6)


def test_terrain_passes_the_env_checker():
    check_env(DroneEnv(EnvConfig(terrain="any")), warn=False)


def test_anything_within_agrees_with_the_slow_way():
    world, _ = course(3, "mixed")
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, y, z = rng.uniform((0.6, 0.6, 0.6), (7.4, 5.4, 3.4))
        slow = any(World._sphere_touches(box, x, y, z, 0.5) for box in world.obstacles.tolist())
        assert world.anything_within(x, y, z, 0.5) == slow


# ---------------------------------------------------------------- the later kinds: pieces made of several boxes
SMALL, BIG = (8.0, 6.0, 4.0), (16.0, 12.0, 5.0)
PIECES = (
    terrain._building, terrain._bridge, terrain._crane, terrain._tunnel, terrain._table, terrain._steps,
    terrain._pyramid, terrain._gate, terrain._frame, terrain._beams, terrain._column, terrain._floating,
    terrain._shelf, terrain._spike, terrain._curtain, terrain._swing,
)  # fmt: skip


def pieces(make, size=BIG, count=25):
    rng = np.random.default_rng(11)
    return [np.array(make(rng, size)) for _ in range(count)]


def along(box):
    """The length of a box along the floor: the longer of its two sides."""
    return max(box[3] - box[0], box[4] - box[1])


@pytest.mark.parametrize("style", terrain.MORE_STYLES)
@pytest.mark.parametrize("size", (SMALL, BIG))
def test_the_later_kinds_are_real_boxes_inside_the_room_and_the_same_for_the_same_seed(style, size):
    for seed in range(12):
        world, built = course(seed, style, size=size)
        again, _ = course(seed, style, size=size)
        o = world.obstacles
        assert built == style and len(o) > 0
        assert np.array_equal(o, again.obstacles)
        assert (o[:, 3:] > o[:, :3]).all()
        assert (o[:, :3] >= -1e-9).all() and (o[:, 3:] <= np.array(size) + 1e-9).all()


@pytest.mark.parametrize("style", terrain.MORE_STYLES)
def test_the_later_kinds_keep_out_of_the_balls_too(style):
    balls = [(1.0, 1.0, 1.0, 1.0), (14.5, 10.5, 2.0, 1.2), (8.0, 6.0, 0.0, 1.2)]
    for seed in range(12):
        world, _ = course(seed, style, size=BIG, keep_out=balls)
        for box in world.obstacles:
            assert not any(World._sphere_touches(box, *ball) for ball in balls)


def test_any_means_the_first_five_unless_more_are_offered():
    """The networks were measured on the first five: a seed must go on building the course it always built."""
    assert {course(seed, "any")[1] for seed in range(60)} == set(terrain.STYLES)
    assert {course(seed, "any", kinds=terrain.ALL_STYLES)[1] for seed in range(200)} == set(terrain.ALL_STYLES)
    assert len(terrain.ALL_STYLES) == 10 and set(terrain.MORE_STYLES).isdisjoint(terrain.STYLES)


@pytest.mark.parametrize("style", terrain.MORE_STYLES)
def test_the_later_kinds_are_not_just_boxes_standing_on_the_floor(style):
    off_the_floor = 0
    for seed in range(10):
        world, _ = course(seed, style, size=BIG)
        o = world.obstacles
        off_the_floor += int((o[:, 2] > 0.0).sum())
        assert (o[:, 2] > 0.0).any(), f"{style} {seed}: everything stands on the floor"
        assert len(o) >= 10  # a full room, not a few loose boxes
    assert off_the_floor >= 60


def test_a_cave_hangs_from_the_ceiling():
    for seed in range(10):
        world, _ = course(seed, "cave", size=BIG)
        o = world.obstacles
        hanging = o[(o[:, 5] == BIG[2]) & (o[:, 2] > 0.0)]
        assert len(hanging) >= 5
        assert (hanging[:, 2] >= 1.5 - 1e-9).all()  # room to fly underneath every one of them


@pytest.mark.parametrize("style", terrain.MORE_STYLES + terrain.STYLES)
@pytest.mark.parametrize("size", (SMALL, BIG))
def test_there_is_a_way_through_every_course(style, size):
    """From one corner to the other, keeping half a metre from everything: the pieces leave room between them."""
    from env.pathfinder import Map

    start, goal = (1.0, 1.0, 1.0), (size[0] - 1.0, size[1] - 1.0, 1.5)
    for seed in range(8):
        world, _ = course(seed, style, size=size, keep_out=[(*start, 0.9), (*goal, 0.9)])
        assert Map.of_world(world).find_path(start, goal) is not None, f"{style} {seed}: no way through"


@pytest.mark.parametrize("make", PIECES, ids=lambda make: make.__name__.strip("_"))
@pytest.mark.parametrize("size", (SMALL, BIG))
def test_every_piece_fits_in_the_room_whichever_way_round_it_is_put(make, size):
    for piece in pieces(make, size, 40):
        assert (piece[:, 3:] > piece[:, :3]).all()
        assert (piece[:, :3] >= -1e-9).all() and (piece[:, 3:] <= np.array(size) + 1e-9).all()


def test_a_piece_is_placed_whole_or_not_at_all():
    """A table is a leg and a slab. A ball in the way must take out both or neither."""
    balls = [(x, y, 1.0, 1.0) for x in (3.0, 8.0, 13.0) for y in (3.0, 9.0)]
    rng = np.random.default_rng(3)
    boxes = terrain._furnish(rng, BIG, ((terrain._table, 1.0),), 30, [], balls)
    assert len(boxes) >= 6 and len(boxes) % 2 == 0
    for leg, slab in zip(boxes[::2], boxes[1::2]):
        assert leg[2] == 0.0 and leg[5] == pytest.approx(slab[2])  # the leg reaches from the floor to the slab
        assert slab[0] < leg[0] and leg[3] < slab[3] and slab[1] < leg[1] and leg[4] < slab[4]  # and stands under it
        assert not any(World._sphere_touches(box, *ball) for box in (leg, slab) for ball in balls)


def test_pieces_keep_their_distance_from_one_another():
    taken = []
    terrain._furnish(np.random.default_rng(5), BIG, ((terrain._building, 1.0),), 30, taken)
    assert len(taken) >= 6
    for i, (ax0, ay0, ax1, ay1) in enumerate(taken):
        for bx0, by0, bx1, by1 in taken[:i]:
            assert max(ax0 - bx1, bx0 - ax1) >= 1.5 - 1e-9 or max(ay0 - by1, by0 - ay1) >= 1.5 - 1e-9


def test_a_building_s_upper_storeys_stand_on_the_one_below_and_are_set_back():
    storeys = 0
    for piece in pieces(terrain._building, count=60):
        assert piece[0][2] == 0.0
        for below, above in zip(piece, piece[1:]):
            assert above[2] == pytest.approx(below[5])  # stands on it
            assert (above[:2] >= below[:2] - 1e-9).all() and (above[3:5] <= below[3:5] + 1e-9).all()  # inside its outline
            assert (above[3] - above[0]) < (below[3] - below[0]) and (above[4] - above[1]) < (below[4] - below[1])
        assert piece[-1][5] <= 0.75 * BIG[2] + 1e-9
        storeys = max(storeys, len(piece))
    assert storeys == 3


def test_a_pyramid_and_a_flight_of_steps_go_up_in_even_steps():
    for piece in pieces(terrain._pyramid):
        assert len(piece) >= 2
        for i, (below, above) in enumerate(zip(piece, piece[1:])):
            assert above[2] == pytest.approx(below[5]) == pytest.approx(0.5 * (i + 1))
            assert (above[:2] > below[:2]).all() and (above[3:5] < below[3:5]).all()
    for piece in pieces(terrain._steps):
        tops = sorted(piece[:, 5].tolist())
        rises = np.diff([0.0] + tops)
        assert len(piece) >= 2 and (piece[:, 2] == 0.0).all()
        assert np.allclose(rises, rises[0]) and rises[0] in (0.25, 0.5)
        landing = piece[int(piece[:, 5].argmax())]
        assert landing[3] - landing[0] >= 1.4 - 1e-9 and landing[4] - landing[1] >= 1.4 - 1e-9  # room for a pad


def test_the_pieces_to_fly_through_have_openings_big_enough_to_fly_through():
    for left, right, deck in pieces(terrain._bridge):
        assert deck[2] >= 1.5 and deck[2] == pytest.approx(left[5]) == pytest.approx(right[5])  # clear height under it
        assert along(deck) >= 2.8 - 1e-9  # the deck reaches right across both piers
        gap = max(right[0] - left[3], left[0] - right[3], right[1] - left[4], left[1] - right[4])
        assert gap >= 2.0 - 1e-9
    for left, right, bar in pieces(terrain._gate):
        assert bar[2] >= 1.5 - 1e-9 and along(bar) >= 1.6 - 1e-9
        assert left[2] == right[2] == 0.0 and left[5] == pytest.approx(bar[5])
    for left, right, sill, lintel in pieces(terrain._frame):
        assert lintel[2] - sill[5] >= 1.4 - 1e-9 and along(sill) >= 1.5 - 1e-9  # the window
        assert sill[2] == 0.0 and sill[5] >= 0.7 - 1e-9 and lintel[5] <= BIG[2]
    for wall, other, roof in pieces(terrain._tunnel):
        assert roof[2] >= 1.7 - 1e-9 and roof[2] == pytest.approx(wall[5])
        inside = max(other[0] - wall[3], wall[0] - other[3], other[1] - wall[4], wall[1] - other[4])
        assert 1.7 - 1e-9 <= inside <= 1.9 + 1e-9 and along(roof) >= 2.0 - 1e-9
    doubles = 0
    for piece in pieces(terrain._beams, count=40):
        beams = sorted(piece[2:].tolist(), key=lambda box: box[2])
        assert beams[0][2] >= 0.9 - 1e-9 and along(beams[0]) >= 2.5 - 1e-9
        if len(beams) == 2:
            doubles += 1
            assert beams[1][2] - beams[0][5] >= 1.5 - 1e-9  # room to fly between the two
    assert 5 < doubles < 35


def test_the_pieces_off_the_floor_are_where_they_say():
    width, depth, height = BIG
    for (slab,) in pieces(terrain._floating):
        assert slab[2] >= 1.0 and slab[5] <= height - 2.0 + 1e-9  # touches neither the floor nor the ceiling
    for (shelf,) in pieces(terrain._shelf, count=40):
        assert shelf[0] == 0.0 or shelf[1] == 0.0 or shelf[3] == width or shelf[4] == depth  # grows out of a wall
        assert shelf[2] > 0.5 and min(shelf[3] - shelf[0], shelf[4] - shelf[1]) >= 1.5 - 1e-9
    for (spike,) in pieces(terrain._spike):
        assert spike[5] == height and spike[2] >= 1.6 - 1e-9
    for (curtain,) in pieces(terrain._curtain):
        assert curtain[5] == height and 1.5 - 1e-9 <= curtain[2] <= 2.1 + 1e-9 and along(curtain) >= 2.0 - 1e-9
    for slab, rod, other in pieces(terrain._swing):
        assert rod[5] == other[5] == height and rod[2] == pytest.approx(slab[5]) == pytest.approx(other[2])
        assert slab[2] >= 1.25 and along(slab) >= 2.4 - 1e-9
    for tower, arm in pieces(terrain._crane):
        assert tower[2] == 0.0 and arm[5] == pytest.approx(tower[5]) and arm[2] > 1.5  # the arm is at the top
        assert along(arm) >= 1.5 - 1e-9
    for leg, slab in pieces(terrain._table):
        assert leg[2] == 0.0 and leg[5] == pytest.approx(slab[2]) and slab[5] >= 1.0 - 1e-9
    for (column,) in pieces(terrain._column):
        assert column[2] == 0.0 and 1.0 - 1e-9 <= column[5] <= height - 1.75 + 1e-9


def test_scatter_fills_a_bigger_room_with_more_boxes():
    small, _ = course(4, "scatter")
    big, _ = course(4, "scatter", size=BIG)
    assert len(small.obstacles) == 4 and len(big.obstacles) >= 12


def test_the_environment_offers_the_later_kinds_only_when_told_to():
    plain = DroneEnv(EnvConfig(terrain="any"))
    more = DroneEnv(EnvConfig(terrain="any", terrain_kinds=terrain.ALL_STYLES, arena=BIG))
    built_plain, built_more = set(), set()
    for seed in range(40):
        plain.reset(seed=seed)
        more.reset(seed=seed)
        built_plain.add(plain.terrain_built)
        built_more.add(more.terrain_built)
    assert built_plain <= set(terrain.STYLES)
    assert built_more & set(terrain.MORE_STYLES) and built_more <= set(terrain.ALL_STYLES)
    more.set_terrain("cave")
    more.reset(seed=1)
    assert more.terrain_built == "cave"
