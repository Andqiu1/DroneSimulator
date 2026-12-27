"""Does the planner find safe, short paths, and does the drone follow them?"""

import math

import numpy as np
import pytest

from controllers import FlightController, LandingApproach, Navigator, PathFollower
from env import DroneEnv, EnvConfig, terrain
from env.pathfinder import Map, path_length
from env.world import World

START, GOAL = (0.9, 0.9, 1.0), (7.1, 5.1, 1.5)
CALM = dict(euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))


def room(*boxes):
    world = World()
    for box in boxes:
        world.add_obstacle(*box)
    return world


def seeded(seed, style):
    world = World()
    terrain.generate(world, seed, style, keep_out=[(*START, 0.9), (*GOAL, 0.9)])
    return world


def gap_to_anything(world, point):
    """Distance from a point to the nearest obstacle, wall, floor or ceiling."""
    p = np.asarray(point)
    gap = min(p.min(), (np.array(world.size) - p).min())
    for box in world.obstacles:
        gap = min(gap, float(np.linalg.norm(p - np.clip(p, box[:3], box[3:]))))
    return gap


def along(path, step=0.05):
    """Points every few centimetres along a path."""
    for a, b in zip(path, path[1:]):
        for t in np.arange(0.0, 1.0, step / max(step, math.dist(a, b))):
            yield tuple(np.asarray(a) * (1 - t) + np.asarray(b) * t)
    yield path[-1]


# ---------------------------------------------------------------- the map
def test_the_map_blocks_everything_within_the_margin():
    world = room((3.0, 2.0, 0.0, 4.0, 3.0, 4.0))
    course = Map.of_world(world, cell=0.25, margin=0.5)
    assert course.shape == (32, 24, 16)
    assert not course.is_free((3.5, 2.5, 2.0))  # inside the pillar
    assert not course.is_free((2.7, 2.5, 2.0))  # 30 cm from it
    assert course.is_free((2.3, 2.5, 2.0))  # 70 cm from it
    assert not course.is_free((0.3, 3.0, 2.0)) and not course.is_free((4.0, 3.0, 0.3))  # too near a wall, the floor
    assert course.is_free((0.7, 0.7, 0.7)) and not course.is_free((9.0, 3.0, 2.0))
    # Every free cell really is at least the margin from everything (give or take half a cell).
    for cell in np.argwhere(~course.blocked[1:-1, 1:-1, 1:-1])[::37]:
        assert gap_to_anything(world, course.centre_of(cell)) >= 0.5 - 1e-9


def test_clear_line_sees_what_is_in_the_way():
    course = Map.of_world(room((3.0, 0.0, 0.0, 4.0, 4.0, 4.0)))  # a wall from the south side, open at the north end
    assert not course.clear_line((1.0, 2.0, 2.0), (6.0, 2.0, 2.0))
    assert course.clear_line((1.0, 5.2, 2.0), (6.0, 5.2, 2.0))
    assert course.clear_line((1.0, 1.0, 1.0), (1.0, 5.0, 3.0))
    assert not course.clear_line((1.0, 1.0, 1.0), (1.0, 1.0, 9.0))  # out through the ceiling


def test_nearest_free_cell():
    course = Map.of_world(room())
    assert course.nearest_free((4.0, 3.0, 2.0)) == course.cell_of((4.0, 3.0, 2.0))
    on_the_floor = course.nearest_free((4.1, 3.1, 0.08))  # a drone standing on its legs
    assert course.centre_of(on_the_floor) == pytest.approx((4.125, 3.125, 0.625))  # straight up
    assert Map.of_world(room((0.0, 0.0, 0.0, 8.0, 6.0, 4.0))).nearest_free((4.0, 3.0, 2.0)) is None


# ---------------------------------------------------------------- the search
def test_an_empty_room_gives_a_straight_line():
    path = Map.of_world(room()).find_path(START, GOAL)
    assert path == [START, GOAL]


def test_it_goes_round_a_wall_and_takes_the_short_way():
    wall = (3.8, 0.0, 0.0, 4.2, 4.5, 4.0)  # blocks the south three quarters of the room, floor to ceiling
    world = room(wall)
    course = Map.of_world(world)
    path = course.find_path((1.0, 1.0, 2.0), (7.0, 1.0, 2.0))
    assert path[0] == (1.0, 1.0, 2.0) and path[-1] == (7.0, 1.0, 2.0)
    assert max(p[1] for p in path) > 5.0  # it had to go up round the north end
    assert all(gap_to_anything(world, p) > 0.35 for p in along(path))
    # The shortest way round: to the corner of the wall's safety margin and back down.
    shortest = math.dist((1.0, 1.0), (3.3, 5.0)) + 1.4 + math.dist((4.7, 5.0), (7.0, 1.0))
    assert shortest - 0.3 < path_length(path) < shortest + 0.8
    assert len(path) <= 6  # a few corners, not a staircase of cells


def test_it_flies_over_a_low_wall_instead_of_all_the_way_round():
    low_wall = (3.8, 0.0, 0.0, 4.2, 6.0, 1.5)  # right across the room, but only 1.5 m high
    path = Map.of_world(room(low_wall)).find_path((1.0, 3.0, 1.0), (7.0, 3.0, 1.0))
    assert max(p[2] for p in path) >= 2.0 and path_length(path) < 7.5


def test_it_finds_the_window_in_a_wall():
    wall = [(3.8, 0.0, 0.0, 4.2, 2.0, 4.0), (3.8, 3.6, 0.0, 4.2, 6.0, 4.0),  # either side
            (3.8, 2.0, 0.0, 4.2, 3.6, 1.0), (3.8, 2.0, 2.6, 4.2, 3.6, 4.0)]  # below and above the window
    world = room(*wall)
    path = Map.of_world(world).find_path((1.0, 1.0, 3.0), (7.0, 5.0, 3.0))
    crossing = [p for p in along(path) if 3.8 <= p[0] <= 4.2]
    assert crossing and all(2.0 < p[1] < 3.6 and 1.0 < p[2] < 2.6 for p in crossing)
    assert all(gap_to_anything(world, p) > 0.35 for p in along(path))


def test_no_path_when_the_way_is_shut():
    sealed = (3.8, 0.0, 0.0, 4.2, 6.0, 4.0)  # wall to wall, floor to ceiling
    assert Map.of_world(room(sealed)).find_path((1.0, 3.0, 2.0), (7.0, 3.0, 2.0)) is None


def test_it_does_not_squeeze_diagonally_between_two_blocked_cells():
    course = Map((2.0, 2.0, 1.0), cell=0.25, margin=0.0)
    course.blocked[1:-1, 1:-1, 1:-1] = True
    course.blocked[2, 2, 2] = course.blocked[3, 3, 2] = False  # two free cells touching only at an edge
    assert course._a_star((1, 1, 1), (2, 2, 1)) is None
    course.blocked[3, 2, 2] = False  # open one of the cells between them
    assert course._a_star((1, 1, 1), (2, 2, 1)) == [(1, 1, 1), (2, 1, 1), (2, 2, 1)]


def test_the_path_keeps_its_distance_where_there_is_room():
    """Cells right beside something blocked cost extra, so in the open the path does not hug the margin."""
    world = room((3.0, 2.2, 0.0, 5.0, 3.8, 4.0))  # a big block in the middle of the room
    course = Map.of_world(world)
    raw = course.find_path((1.0, 3.0, 2.0), (7.0, 3.0, 2.0), shorten=False)
    hugging = sum(gap_to_anything(world, p) < 0.75 for p in raw[1:-1])
    assert hugging <= 0.4 * len(raw)


def test_start_and_goal_may_be_inside_the_safety_margin():
    course = Map.of_world(room())
    path = course.find_path((2.0, 2.0, 0.08), (6.0, 4.0, 0.3))  # from standing on the floor to hovering low
    assert path[0] == (2.0, 2.0, 0.08) and path[-1] == (6.0, 4.0, 0.3)
    assert max(p[2] for p in path) >= 0.5  # it climbs out of the margin to travel


@pytest.mark.parametrize("style", terrain.STYLES)
def test_every_seeded_course_can_be_crossed_safely(style):
    for seed in range(12):
        world = seeded(seed, style)
        course = Map.of_world(world)
        path = course.find_path(START, GOAL)
        assert path is not None, f"{style} seed {seed}: no way across"
        assert all(course.clear_line(a, b) for a, b in zip(path, path[1:]))
        assert min(gap_to_anything(world, p) for p in along(path)) > 0.35
        assert path_length(path) < 16.0 and len(path) <= 12


def test_what_the_camera_sees_can_be_added_to_the_map():
    course = Map((8.0, 6.0, 4.0))
    assert course.find_path((1.0, 3.0, 2.0), (7.0, 3.0, 2.0)) == [(1.0, 3.0, 2.0), (7.0, 3.0, 2.0)]
    changed = [course.block_point(4.0, y, z) for y in np.arange(1.5, 4.6, 0.25) for z in np.arange(0.5, 3.6, 0.25)]
    assert all(changed[:1]) and not course.block_point(4.0, 3.0, 2.0)  # the second sighting changes nothing
    assert not course.is_free((4.0, 3.0, 2.0)) and not course.is_free((4.3, 3.0, 2.0)) and course.is_free((4.8, 3.0, 2.0))
    path = course.find_path((1.0, 3.0, 2.0), (7.0, 3.0, 2.0))
    assert len(path) > 2 and not course.clear_line((1.0, 3.0, 2.0), (7.0, 3.0, 2.0))


# ---------------------------------------------------------------- the carrot
L_SHAPE = [(0.0, 0.0, 1.0), (4.0, 0.0, 1.0), (4.0, 3.0, 1.0)]


def drone_at(follower, point):
    """Put the drone at a point. (Progress is only looked for a little way ahead, so tell it a few times.)"""
    for _ in range(6):
        carrot = follower.update(point)
    return carrot


def test_the_carrot_runs_ahead_of_the_drone():
    f = PathFollower(L_SHAPE, lookahead=1.0, corner=0.5)
    assert f.length == pytest.approx(7.0)
    assert f.update((0.0, 0.0, 1.0)) == pytest.approx((1.0, 0.0, 1.0))
    assert f.update((1.5, 0.2, 1.0)) == pytest.approx((2.5, 0.0, 1.0))  # measured along the path, not sideways
    assert f.along == pytest.approx(1.5) and f.off_path == pytest.approx(0.2) and f.remaining == pytest.approx(5.5)


def test_the_carrot_waits_at_a_corner_until_the_drone_is_nearly_there():
    f = PathFollower(L_SHAPE, lookahead=1.0, corner=0.5)
    assert drone_at(f, (3.2, 0.0, 1.0)) == pytest.approx((4.0, 0.0, 1.0))  # 80 cm short: the carrot stops at the corner
    assert drone_at(f, (3.4, 0.0, 1.0)) == pytest.approx((4.0, 0.0, 1.0))
    assert drone_at(f, (3.6, 0.0, 1.0)) == pytest.approx((4.0, 0.6, 1.0))  # 40 cm short: now it goes round
    assert drone_at(f, (4.0, 1.0, 1.0)) == pytest.approx((4.0, 2.0, 1.0))


def test_the_carrot_stops_at_the_end_and_knows_when_the_drone_has_arrived():
    f = PathFollower(L_SHAPE, lookahead=1.0)
    assert drone_at(f, (4.0, 2.5, 1.0)) == pytest.approx((4.0, 3.0, 1.0)) and not f.arrived
    assert drone_at(f, (4.0, 2.9, 1.0)) == pytest.approx((4.0, 3.0, 1.0)) and f.arrived
    assert f.goal == (4.0, 3.0, 1.0)


def test_progress_never_goes_backwards():
    f = PathFollower(L_SHAPE, lookahead=1.0)
    drone_at(f, (2.0, 0.0, 1.0))
    drone_at(f, (1.0, 0.0, 1.0))  # blown back a metre
    assert f.along == pytest.approx(2.0) and f.carrot == pytest.approx((3.0, 0.0, 1.0))


def test_a_path_that_doubles_back_is_followed_all_the_way_round():
    hairpin = [(0.0, 0.0, 1.0), (5.0, 0.0, 1.0), (5.0, 0.4, 1.0), (0.0, 0.4, 1.0)]
    f = PathFollower(hairpin, lookahead=1.0)
    f.update((1.0, 0.2, 1.0))  # just as near the return leg as the outward one
    assert f.along == pytest.approx(1.0)  # still on the way out


def test_progress_is_only_looked_for_a_little_way_ahead():
    """So a drone cannot "skip" to a later part of the path just by being near it."""
    f = PathFollower(L_SHAPE, lookahead=1.0)
    f.update((4.0, 2.0, 1.0))  # dropped in near the far leg, 6 m along
    assert f.along == pytest.approx(1.5)  # one look: lookahead + 0.5 m at most
    assert drone_at(f, (4.0, 2.0, 1.0)) == pytest.approx((4.0, 3.0, 1.0)) and f.along == pytest.approx(6.0)


def test_a_single_point_is_a_path_too():
    f = PathFollower([(1.0, 2.0, 3.0)])
    assert f.update((1.0, 2.1, 3.0)) == (1.0, 2.0, 3.0) and f.arrived and f.length == 0.0
    with pytest.raises(ValueError):
        PathFollower([])


# ---------------------------------------------------------------- flying it
def fly_mission(world, pilot_gains=None, seconds=40.0, **follow):
    """Plan across the course and fly it with the PID pilot. Returns what happened."""
    env = DroneEnv(EnvConfig(episode_seconds=seconds))
    boxes = [tuple(b) for b in world.obstacles]
    env.reset(seed=0, options=dict(CALM, position=START, target=GOAL, obstacles=boxes))
    navigator = Navigator(env, **follow)
    assert navigator.go_to(GOAL)
    pilot = FlightController.for_drone(env.dyn)
    closest, off_path, arrived_at = 9.0, 0.0, None
    for step in range(int(seconds * 60)):
        navigator.update()
        _, _, terminated, _, info = env.step(np.array(pilot.hold_position(env.readings, env.dt), dtype=np.float32))
        assert not terminated, f"crashed ({info['crash']}) after {step / 60:.1f} s"
        hull = env.hull_points()
        closest = min(closest, min(gap_to_anything(env.world, p) for p in hull[::4]))
        off_path = max(off_path, navigator.follower.off_path)
        if arrived_at is None and navigator.arrived and np.linalg.norm(env.dyn.velocity) < 0.1:
            arrived_at = step / 60
        if arrived_at is not None and step / 60 > arrived_at + 2.0:
            break
    return dict(arrived_at=arrived_at, closest=closest, off_path=off_path, error=math.dist(env.dyn.position, GOAL),
                length=navigator.follower.length, plans=navigator.plans)


@pytest.mark.parametrize("style,seed", [("pillars", 1), ("walls", 2), ("walls", 7), ("hills", 4), ("mixed", 3), ("mixed", 5)])
def test_the_drone_follows_the_planned_path_and_stops_on_the_goal(style, seed):
    result = fly_mission(seeded(seed, style))
    assert result["arrived_at"] is not None and result["arrived_at"] < 20.0
    assert result["closest"] > 0.15  # the nearest any part of the drone came to anything
    assert result["off_path"] < 0.3
    assert result["error"] < 0.05  # and it stops dead on the goal
    assert result["plans"] == 1  # the map was complete, so there was nothing to plan again


def test_a_longer_lookahead_flies_faster():
    world = seeded(1, "pillars")
    slow, fast = fly_mission(world, lookahead=0.8, corner=0.4), fly_mission(world, lookahead=2.0, corner=0.6)
    assert fast["arrived_at"] < 0.75 * slow["arrived_at"]
    assert fast["closest"] > 0.15


def test_the_navigator_works_from_sensor_readings_only():
    env = DroneEnv(EnvConfig(num_obstacles=0))
    env.reset(seed=0, options=dict(CALM, position=(2.0, 2.0, 1.5), target=(6.0, 4.0, 2.0)))
    navigator = Navigator(env)
    measured = navigator.position()
    assert measured != env.dyn.position  # the position fix is noisy...
    assert math.dist(measured, env.dyn.position) < 0.08  # ...by a few centimetres


def test_the_navigator_plans_again_when_the_way_ahead_turns_out_to_be_blocked():
    env = DroneEnv(EnvConfig(episode_seconds=40.0))
    env.reset(seed=0, options=dict(CALM, position=(1.0, 3.0, 2.0), target=(7.0, 3.0, 2.0), obstacles=[]))
    course = Map(env.world.size)  # a map that starts out empty, as if nothing had been seen yet
    navigator = Navigator(env, course=course)
    assert navigator.go_to((7.0, 3.0, 2.0)) and len(navigator.path) == 2
    pilot = FlightController.for_drone(env.dyn)
    for step in range(1500):
        if step == 30:  # a pillar turns up dead ahead (and in the map, as the camera would put it there)
            env.world.add_obstacle(3.6, 2.4, 0.0, 4.4, 3.6, 4.0)
            course.block_box(3.6, 2.4, 0.0, 4.4, 3.6, 4.0)
        navigator.update()
        _, _, terminated, _, info = env.step(np.array(pilot.hold_position(env.readings, env.dt), dtype=np.float32))
        assert not terminated, info["crash"]
        if navigator.arrived:
            break
    assert navigator.arrived and navigator.plans == 2 and len(navigator.path) > 2


def test_with_no_way_through_the_navigator_holds_position():
    env = DroneEnv()
    sealed = [(3.8, 0.0, 0.0, 4.2, 6.0, 4.0)]
    env.reset(seed=0, options=dict(CALM, position=(1.0, 3.0, 2.0), target=(7.0, 3.0, 2.0), obstacles=sealed))
    navigator = Navigator(env)
    assert not navigator.go_to((7.0, 3.0, 2.0)) and navigator.stuck
    assert math.dist(env.waypoint, (1.0, 3.0, 2.0)) < 0.08  # it stays put
    assert not navigator.arrived


# ---------------------------------------------------------------- space nobody has looked at yet
def unexplored(size=(8.0, 6.0, 4.0)):
    """A map of a room in which nothing has been looked at."""
    course = Map(size)
    course.unseen = np.zeros_like(course.blocked)
    course.unseen[1:-1, 1:-1, 1:-1] = True
    return course


def look_at(course, low, high):
    """Mark a box-shaped piece of the room as seen (and empty)."""
    a = [int(round(c / course.cell)) + 1 for c in low]
    b = [int(round(c / course.cell)) + 1 for c in high]
    course.unseen[a[0] : b[0], a[1] : b[1], a[2] : b[2]] = False


def on_a_big_block():
    """A map drawn by a drone standing on top of a block 2 m high: it has seen the top, and the air over it.

    The top of the block and the margin round it are blocked. What is inside the block, lower down, nobody
    has seen and nothing has marked: to the map those are free cubes that have not been looked at.
    """
    course = unexplored()
    look_at(course, (0.0, 0.0, 2.0), (8.0, 6.0, 4.0))
    layer = lambda height: int(round(height / course.cell)) + 1  # noqa: E731
    course.blocked[1:-1, 1:-1, layer(1.5) : layer(2.75)] = True
    return course, (4.1, 3.1, 2.06)  # ...and where it is standing: inside the margin


def test_a_route_never_begins_with_a_hop_into_space_nobody_has_looked_at():
    course, start = on_a_big_block()
    # The nearest free cube is inside the block, underneath: nobody has looked at it.
    inside = course.nearest_free(start)
    assert course.centre_of(inside)[2] < 1.5 and course.unseen[inside[0] + 1, inside[1] + 1, inside[2] + 1]
    # Asked for one that has been looked at, it is the air above: a little further, and really there.
    above = course.nearest_free(start, looked_at=True)
    assert course.centre_of(above)[2] > 2.75 and not course.unseen[above[0] + 1, above[1] + 1, above[2] + 1]
    # A route begins there. (It used to begin with a hop down into the block.)
    path = course.find_path(start, (6.0, 3.0, 3.2))
    assert path is not None and path[0] == start and all(point[2] > 2.75 for point in path[1:])


def test_with_nothing_looked_at_within_reach_a_route_begins_at_the_nearest_free_cube_as_before():
    course, start = on_a_big_block()
    course.unseen[1:-1, 1:-1, 1:-1] = True  # (nothing has been looked at after all)
    assert course.nearest_free(start, looked_at=True) == course.nearest_free(start)
    known = Map.of_world(room())  # and on a map that is known in full there is nothing to prefer
    assert known.unseen is None
    assert known.nearest_free((4.1, 3.1, 0.08), looked_at=True) == known.nearest_free((4.1, 3.1, 0.08))


def assert_the_camera_could_watch(course, path):
    """Wherever a path runs through unseen space, it is level, climbing only gently, or going forwards and down."""
    for n, (a, b) in enumerate(zip(path, path[1:])):
        cells = {course.cell_of(p) for p in list(along([a, b], step=0.03))}
        if any(course.unseen[i + 1, j + 1, k + 1] for i, j, k in cells):
            run, rise = math.hypot(b[0] - a[0], b[1] - a[1]), b[2] - a[2]
            # (The first and last legs join the real start and goal to the middle of the next cell,
            # so they can be steeper than the 45 degrees the search allows. The camera sees down to 80.)
            steepest = 3.8 if n in (0, len(path) - 2) else 1.0
            assert -steepest * run - 1e-9 <= rise <= 0.15 * run + 1e-9, (a, b)


def test_unseen_space_can_be_crossed_on_the_level():
    course = unexplored()
    path = course.find_path((1.0, 3.0, 1.1), (7.0, 3.0, 1.1))
    assert path is not None and len(path) == 2  # straight across, as hopeful as ever


def test_unseen_space_cannot_be_climbed_into():
    course = unexplored()
    assert course.find_path((1.0, 3.0, 1.1), (7.0, 3.0, 2.6)) is None
    assert course.find_path((1.0, 3.0, 1.1), (1.0, 3.0, 2.6)) is None  # straight up least of all


def test_it_climbs_where_it_has_looked_and_nowhere_else():
    course = unexplored()
    look_at(course, (3.0, 2.0, 0.5), (4.0, 4.0, 3.5))  # one seen "lift shaft" in the middle of the room
    path = course.find_path((1.0, 3.0, 1.1), (7.0, 3.0, 2.6))
    assert path is not None and path[-1] == (7.0, 3.0, 2.6)
    assert_the_camera_could_watch(course, path)
    points = list(along(path))
    climbing = [b for a, b in zip(points, points[1:]) if b[2] > a[2] + 0.02]
    assert climbing and all(2.9 < p[0] < 4.1 and 1.9 < p[1] < 4.1 for p in climbing)


def test_unseen_space_can_be_entered_forwards_and_down_but_not_straight_down():
    course = unexplored()
    path = course.find_path((1.0, 3.0, 2.6), (7.0, 3.0, 1.1))
    assert path is not None
    assert_the_camera_could_watch(course, path)
    drop = course.find_path((4.0, 3.0, 2.6), (4.0, 3.0, 1.1))  # the goal is straight below
    assert drop is not None and len(drop) > 2  # it has to come down in a zig-zag it can watch
    assert_the_camera_could_watch(course, drop)
    look_at(course, (3.5, 2.5, 0.5), (4.5, 3.5, 3.0))
    assert len(course.find_path((4.0, 3.0, 2.6), (4.0, 3.0, 1.1))) == 2  # seen: straight down is fine


def test_a_straight_line_through_unseen_space_must_be_one_the_camera_can_watch():
    course = unexplored()
    assert course.clear_line((1.0, 3.0, 1.1), (5.0, 3.0, 1.1))  # level
    assert course.clear_line((1.0, 3.0, 1.1), (5.0, 3.0, 1.6))  # a gentle climb, 1 in 8
    assert not course.clear_line((1.0, 3.0, 1.1), (3.0, 3.0, 2.1))  # a steep climb: the camera cannot look up there
    assert course.clear_line((1.0, 3.0, 2.6), (3.0, 3.0, 1.1))  # forwards and down
    assert not course.clear_line((1.0, 3.0, 2.6), (1.5, 3.0, 1.1))  # nearly straight down
    course.unseen[:] = False
    assert course.clear_line((1.0, 3.0, 1.1), (3.0, 3.0, 2.1))  # once it has all been seen, anything goes


def test_seen_space_is_preferred_when_it_costs_little_extra():
    course = unexplored()
    look_at(course, (0.5, 3.5, 0.5), (7.5, 4.5, 2.0))  # a seen corridor a little to one side of the straight line
    path = course.find_path((1.0, 3.0, 1.1), (7.0, 3.0, 1.1))
    middle = [p for p in along(path) if 2.5 < p[0] < 5.5]
    assert all(p[1] > 3.5 for p in middle)  # it takes the corridor
    far = unexplored()
    look_at(far, (0.5, 5.0, 0.5), (7.5, 5.5, 2.0))  # a corridor a long way to the side is not worth the detour
    assert len(far.find_path((1.0, 1.0, 1.1), (7.0, 1.0, 1.1))) == 2


def test_with_no_way_it_can_make_for_the_nearest_or_the_highest_spot_instead():
    course = unexplored()
    look_at(course, (0.5, 0.5, 0.5), (3.0, 5.5, 2.0))  # it has seen the near end of the room, up to 2 m
    start, goal = (1.0, 3.0, 1.1), (2.0, 3.0, 3.2)
    assert course.find_path(start, goal) is None  # the goal is up where it has not looked
    near = course.find_path(start, goal, otherwise="nearest")
    assert near[-1] != goal and near[-1][2] == pytest.approx(1.875)  # as high as it has seen...
    assert math.hypot(near[-1][0] - 2.0, near[-1][1] - 3.0) < 0.3  # ...right underneath the goal
    high = course.find_path((1.0, 3.0, 0.9), (7.0, 3.0, 0.9), otherwise="highest")
    assert high[-1] == (7.0, 3.0, 0.9)  # there is a way, so "otherwise" does not come into it
    wall = unexplored()
    look_at(wall, (0.5, 0.5, 0.5), (3.0, 5.5, 2.0))
    wall.block_box(3.9, 0.0, 0.0, 4.1, 6.0, 4.0)  # right across the room
    top = wall.find_path((1.0, 3.0, 0.9), (7.0, 3.0, 0.9), otherwise="highest")
    assert top[-1][2] == pytest.approx(1.875) and top[-1][0] < 3.4  # the top of what it has seen, this side of the wall
    assert_the_camera_could_watch(wall, top)
    look_at(course, (0.5, 0.5, 2.0), (3.0, 5.5, 3.5))  # now it has looked higher
    assert course.find_path(start, goal, otherwise="nearest")[-1] == goal


# ---------------------------------------------------------------- headroom: what is overhead, just out of view?
def test_the_map_knows_how_close_overhead_the_unseen_space_is():
    course = unexplored()
    look_at(course, (0.5, 0.5, 0.5), (7.5, 5.5, 2.0))  # everything has been looked at, up to 2 m
    course.note_headroom()
    at = lambda z: int(course.roof[tuple(c + 1 for c in course.cell_of((4.0, 3.0, z)))])  # noqa: E731
    assert at(1.9) == 2  # the cell right above has not been looked at
    assert at(1.6) == 1  # one clear cell in between
    assert at(1.4) == 0 and at(0.6) == 0  # two or more: nothing to worry about
    course.unseen[:] = False
    course.note_headroom()
    assert not course.roof.any()  # all seen: no unknown headroom anywhere (the ceiling is a wall like any other)


def test_it_never_climbs_right_up_against_unseen_space():
    """The top of a doorway can hide just above the highest thing the camera saw."""
    course = unexplored()
    look_at(course, (0.5, 0.5, 0.5), (3.0, 5.5, 2.0))
    course.note_headroom()
    top = course.find_path((1.0, 3.0, 0.9), (2.0, 3.0, 3.2), otherwise="highest")
    assert top[-1][2] == pytest.approx(1.625)  # one cell short of the top of what it has seen (1.875)
    assert course.find_path((1.0, 3.0, 0.9), (2.0, 3.0, 1.9)) is None  # so a goal up there has to wait for a better look
    assert not course.clear_line((1.0, 3.0, 1.1), (2.5, 3.0, 1.9))  # and no straight line climbs there either
    assert course.clear_line((1.0, 3.0, 1.1), (2.5, 3.0, 1.6))
    look_at(course, (0.5, 0.5, 2.0), (3.0, 5.5, 2.5))  # it has looked higher now
    course.note_headroom()
    assert course.find_path((1.0, 3.0, 0.9), (2.0, 3.0, 1.9))[-1] == (2.0, 3.0, 1.9)


def test_it_would_rather_fly_a_little_lower_than_right_under_unseen_space():
    course = unexplored()
    look_at(course, (0.5, 0.5, 0.5), (7.5, 5.5, 2.0))
    start, goal = (1.0, 3.0, 1.9), (7.0, 3.0, 1.1)  # it starts right under the unseen space
    straight = course.find_path(start, goal)
    assert len(straight) == 2  # with nothing known about headroom: one straight line, slowly coming down
    course.note_headroom()
    path = course.find_path(start, goal)
    assert path[-1] == goal
    assert all(p[2] < 1.5 for p in along(path) if p[0] > 2.0)  # now it comes down first, then goes across
    assert path_length(path) < path_length(straight) + 0.5  # which costs next to nothing


def test_it_still_flies_under_unseen_space_when_that_is_the_only_way():
    course = unexplored()
    look_at(course, (0.5, 0.5, 0.5), (7.5, 5.5, 0.75))  # only one layer has been looked at
    course.note_headroom()
    path = course.find_path((1.0, 3.0, 0.6), (7.0, 3.0, 0.6))
    assert path is not None and path[-1] == (7.0, 3.0, 0.6)


def test_a_known_map_has_no_unseen_space_and_plans_as_before():
    course = Map.of_world(room())
    assert course.unseen is None and course.roof is None
    assert len(course.find_path((1.0, 3.0, 1.1), (1.0, 3.0, 3.0))) == 2  # straight up is fine when the room is known
    assert course.find_path((1.0, 3.0, 1.1), (7.0, 3.0, 3.0), otherwise="nearest")[-1] == (7.0, 3.0, 3.0)


# ---------------------------------------------------------------- landing: over the spot first
def room_with_a_floor(position=(3.0, 2.0, 1.5), **options):
    env = DroneEnv(EnvConfig(landing=True, num_obstacles=0, episode_seconds=30.0))
    env.reset(seed=0, options=dict(CALM, position=position, target=position, **options))
    return env


def test_the_drone_is_brought_over_the_spot_before_it_is_told_to_land():
    env = room_with_a_floor()
    spot, above = (4.0, 3.0), 0.6
    approach = LandingApproach(env, spot, height=above)
    assert not approach.told and env.landing_spot is None
    assert env.waypoint == pytest.approx((*spot, env.dyn.rest_height + above))  # first: to above the spot
    pilot = FlightController.for_drone(env.dyn)
    for step in range(600):
        if approach.update():
            break
        _, _, terminated, _, _ = env.step(np.array(pilot.hold_position(env.readings, env.dt), dtype=np.float32))
        assert not terminated
    assert approach.told and 0.5 < step * env.dt < 6.0
    # The moment the order is given, it is over the spot and all but stopped.
    assert math.hypot(env.dyn.x - spot[0], env.dyn.y - spot[1]) < 0.15
    assert abs(env.dyn.z - env.dyn.rest_height - above) < 0.25 and np.linalg.norm(env.dyn.velocity) < 0.3
    assert env.landing_spot == spot and env.waypoint == pytest.approx((*spot, env.dyn.rest_height))
    assert approach.update()  # and the order stays given


def test_a_drone_that_never_settles_over_the_spot_is_told_to_land_anyway():
    env = room_with_a_floor()
    approach = LandingApproach(env, (4.0, 3.0), close=0.0, patience=2.0)  # "close enough" is never reached
    pilot = FlightController.for_drone(env.dyn)
    for step in range(300):
        if approach.update():
            break
        env.step(np.array(pilot.hold_position(env.readings, env.dt), dtype=np.float32))
    assert approach.told and step * env.dt == pytest.approx(2.0, abs=0.05)


def test_starting_an_approach_takes_back_an_earlier_order_to_land():
    env = room_with_a_floor(land=(3.0, 2.0))
    assert env.landing_spot == (3.0, 2.0)
    approach = LandingApproach(env, (5.0, 3.0))
    assert env.landing_spot is None and not approach.told  # it has to fly there first
    assert env.waypoint[2] > 0.5


# ---------------------------------------------------------------- found by the audit
def test_reach_is_everywhere_the_search_can_get_to():
    wall = [(3.8, 0.0, 0.0, 4.2, 6.0, 4.0)]  # right across the room, floor to ceiling
    course = Map.of_world(room(*wall))
    start = (1.0, 3.0, 1.0)
    reached = course.reach(start)

    def got_to(point):
        i, j, k = course.cell_of(point)
        return bool(reached[i + 1, j + 1, k + 1])

    assert got_to((2.0, 1.0, 2.5)) and not got_to((6.0, 3.0, 1.0)) and not got_to((4.0, 3.0, 1.0))
    assert not reached[0].any() and not reached[:, :, -1].any()  # never out through the walls
    door = [(3.8, 0.0, 0.0, 4.2, 2.0, 4.0), (3.8, 3.6, 0.0, 4.2, 6.0, 4.0)]
    open_course = Map.of_world(room(*door))
    rng = np.random.default_rng(0)
    for course in (course, open_course):
        reached = course.reach(start)
        agree = 0
        for point in rng.uniform((0.6, 0.6, 0.6), (7.4, 5.4, 3.4), size=(40, 3)).tolist():
            if course.is_free(point):  # exactly the places the search finds a way to
                assert got_to(point) == (course.find_path(start, point) is not None)
                agree += 1
        assert agree > 15
    assert got_to((6.0, 3.0, 1.0))  # through the door
    assert Map((0.9, 0.9, 0.9)).reach((0.4, 0.4, 0.4)) is None  # a room too small to be anywhere in


def test_there_is_no_path_to_a_goal_inside_something_solid():
    """It used to be given a path that ended inside the pillar."""
    pillar = (3.0, 2.0, 0.0, 4.0, 3.0, 4.0)
    course = Map.of_world(room(pillar))
    assert course.find_path((1.0, 1.0, 1.0), (3.5, 2.5, 1.0)) is None
    assert course.find_path((1.0, 1.0, 1.0), (3.5, 2.5, 1.0), otherwise="nearest") is None
    beside = course.find_path((1.0, 1.0, 1.0), (2.8, 2.5, 1.0))  # inside the safety margin is still somewhere to go
    assert beside is not None and beside[-1] == (2.8, 2.5, 1.0)


def test_it_never_climbs_past_space_nobody_has_looked_at():
    """The drone is wider than a cell. Climbing a shaft one cell wide, its propellers are in the cells beside it:
    the game's autopilot once climbed up beside a box it had never seen, and into it."""
    course = unexplored()
    look_at(course, (0.5, 0.5, 0.5), (7.5, 5.5, 1.5))  # the bottom of the room: all seen
    look_at(course, (3.0, 3.0, 1.5), (3.25, 3.25, 3.5))  # and one shaft going up, a single cell wide
    course.note_headroom()
    start, goal = (1.0, 3.1, 1.1), (3.1, 3.1, 3.0)
    assert course.find_path(start, goal) is None
    top = course.find_path(start, goal, otherwise="highest")
    assert top[-1][2] < 1.5  # as high as the part it has seen all round, and no higher
    assert not course.clear_line((3.1, 3.1, 1.1), (3.1, 3.1, 3.0))
    look_at(course, (2.75, 2.75, 1.5), (3.5, 3.5, 3.5))  # the shaft is three cells wide now: seen all round the middle
    course.note_headroom()
    path = course.find_path(start, goal)
    assert path is not None and path[-1] == goal
    climbing = [b for a, b in zip(list(along(path)), list(along(path))[1:]) if b[2] > a[2] + 0.02 and b[2] > 1.6]
    assert climbing and all(2.95 < p[0] < 3.3 and 2.95 < p[1] < 3.3 for p in climbing)  # up the middle of it
    # Level flight, and coming down, are as they were: the camera looks where it is going then.
    assert course.clear_line((1.0, 3.1, 1.1), (6.0, 3.1, 1.1))


def test_a_search_that_finds_no_way_says_where_it_could_get_to():
    """An explorer that is stuck asks this, to choose where to look from and whether to go back the way it came."""
    course = Map((8.0, 6.0, 4.0))
    assert course.within_reach is None and not course.could_get_to((1.0, 3.0, 1.0))
    course.block_box(3.9, 0.0, 0.0, 4.1, 6.0, 4.0)  # a wall right across
    assert course.find_path((1.0, 3.0, 1.0), (7.0, 3.0, 1.0)) is None
    assert course.could_get_to((1.0, 3.0, 1.0)) and course.could_get_to((3.3, 5.4, 3.4))  # anywhere this side of it
    assert not course.could_get_to((7.0, 3.0, 1.0)) and not course.could_get_to((4.5, 3.0, 1.0))  # not past it
    assert not course.could_get_to((3.6, 3.0, 1.0))  # nor inside its safety margin
    assert not course.could_get_to((1.0, 3.0, 0.2)) and not course.could_get_to((-1.0, 3.0, 1.0))  # nor outside the room
    reach = np.zeros(course.blocked.shape, dtype=bool)
    reach.reshape(-1)[list(course.within_reach)] = True
    assert np.array_equal(reach[1:-1, 1:-1, 1:-1], course.reach((1.0, 3.0, 1.0))[1:-1, 1:-1, 1:-1])
    # A search that finds its way has nothing to say about it.
    assert course.find_path((1.0, 3.0, 1.0), (3.0, 5.0, 2.0)) is not None
    assert course.within_reach is None and not course.could_get_to((1.0, 3.0, 1.0))
    # With no safety margin the cubes along the walls can be got to. Outside the walls is still outside.
    course = Map((8.0, 6.0, 4.0), margin=0.0)
    course.block_box(3.75, 0.0, 0.0, 4.25, 6.0, 4.0)
    assert course.find_path((1.0, 3.0, 1.0), (7.0, 3.0, 1.0)) is None
    assert course.could_get_to((0.1, 3.0, 1.0)) and course.could_get_to((1.0, 5.9, 3.9))
    assert not course.could_get_to((-0.1, 3.0, 1.0)) and not course.could_get_to((1.0, 6.1, 1.0))
    assert not course.could_get_to((1.0, 3.0, 4.1)) and not course.could_get_to((1.0, 3.0, -0.1))
