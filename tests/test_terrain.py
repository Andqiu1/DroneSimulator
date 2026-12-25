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
