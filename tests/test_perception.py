"""Can the drone build a map of a room it was told nothing about, using only its camera?"""

import math

import numpy as np
import pytest

from controllers import FlightController, Navigator, PathFollower, new_mission
from env import DroneEnv, EnvConfig
from env.pathfinder import Map
from env.perception_mapper import Mapper
from env.sensors import SensorNoise
from evaluate import PidPilot, clearance, fly_mission

HERE = (2.0, 3.0, 1.2)
STILL = dict(position=HERE, euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), target=HERE)
BOX = (4.0, 2.5, 0.0, 4.5, 3.5, 2.0)  # two metres in front of the drone, which faces +x


def hovering(*boxes, noise=False, **start):
    env = DroneEnv(EnvConfig(noise=SensorNoise() if noise else SensorNoise.none()))
    env.reset(seed=0, options={**STILL, **start, "obstacles": list(boxes)})
    return env


def watch(env, mapper, pictures=8):
    """Hold still and let the mapper look at this many fresh pictures."""
    pid = FlightController.for_drone(env.dyn)
    changed = mapper.look(env.readings)
    while mapper.pictures < pictures:
        env.step(np.array(pid.hold_position(env.readings, env.dt), dtype=np.float32))
        changed = mapper.look(env.readings) or changed
    return changed


def cube_centres(mapper):
    return (np.argwhere(mapper.solid) + 0.5) * mapper.course.cell


def distance_to_box(points, box):
    points = np.atleast_2d(points)
    return np.linalg.norm(points - np.clip(points, box[:3], box[3:]), axis=1)


# ---------------------------------------------------------------- what gets mapped
def test_an_empty_room_stays_an_empty_map():
    env = hovering()
    mapper = Mapper(env)
    assert not watch(env, mapper)
    assert not mapper.solid.any()
    assert np.array_equal(mapper.course.blocked, Map(env.world.size).blocked)  # walls and floor only, as known from the start


def test_a_box_in_view_is_mapped_where_it_really_is():
    env = hovering(BOX)
    mapper = Mapper(env)
    assert watch(env, mapper)
    cubes = cube_centres(mapper)
    assert len(cubes) >= 20
    assert distance_to_box(cubes, BOX).max() < 0.2  # every cube touches the real box
    # It is the face towards the camera that was seen: the cubes sit on the near side.
    assert cubes[:, 0].min() == pytest.approx(4.125) and cubes[:, 0].max() <= 4.4
    # And the face is covered from side to side, and from the floor up to where the camera can see.
    assert cubes[:, 1].min() < 2.7 and cubes[:, 1].max() > 3.3
    assert cubes[:, 2].min() < 0.3 and cubes[:, 2].max() > 1.5


def test_with_noisy_sensors_the_box_is_still_mapped_within_a_cube_of_the_truth():
    env = hovering(BOX, noise=True)
    mapper = Mapper(env)
    watch(env, mapper, pictures=30)
    cubes = cube_centres(mapper)
    assert len(cubes) >= 20
    assert distance_to_box(cubes, BOX).max() < 0.3
    assert np.median(distance_to_box(cubes, BOX)) < 0.13


def test_what_the_camera_cannot_see_is_not_mapped():
    behind = (0.2, 2.5, 0.0, 0.7, 3.5, 2.0)  # behind the drone
    hidden = (5.5, 2.7, 0.0, 6.0, 3.3, 1.5)  # in front, but behind the first box
    env = hovering(BOX, behind, hidden)
    mapper = Mapper(env)
    watch(env, mapper)
    cubes = cube_centres(mapper)
    assert distance_to_box(cubes, BOX).max() < 0.2
    assert distance_to_box(cubes, behind).min() > 1.0 and distance_to_box(cubes, hidden).min() > 0.8


def test_walls_floor_and_the_waypoint_beacon_are_not_obstacles():
    env = hovering(position=(6.8, 3.0, 1.0), target=(7.4, 3.0, 0.8))  # nose a metre from the wall, beacon in view
    mapper = Mapper(env)
    assert not watch(env, mapper)
    assert not mapper.solid.any()


def test_turning_round_maps_what_was_behind():
    behind = (0.2, 2.5, 0.0, 0.7, 3.5, 2.0)
    env = hovering(behind)
    mapper = Mapper(env)
    watch(env, mapper)
    assert not mapper.solid.any()
    pilot = PidPilot(env)
    pilot.look(math.pi)  # face the other way
    for _ in range(180):
        env.step(pilot.act(env.observe(), env))
        mapper.look(env.readings)
    assert abs(abs(env.dyn.euler[2]) - math.pi) < 0.1
    cubes = cube_centres(mapper)
    assert len(cubes) >= 10 and distance_to_box(cubes, behind).max() < 0.25


# ---------------------------------------------------------------- what has been looked at
def looked_at(mapper, point):
    return bool(mapper.seen[mapper.course.cell_of(point)])


def test_to_begin_with_nothing_has_been_looked_at():
    env = hovering()
    mapper = Mapper(env)
    assert not mapper.seen.any() and mapper.seen_cells == 0
    assert mapper.course.unseen[1:-1, 1:-1, 1:-1].all() and not mapper.course.unseen[0].any()


def test_one_look_marks_the_space_the_camera_looks_through():
    env = hovering()  # an empty room, the drone at (2, 3, 1.2) facing +x
    mapper = Mapper(env)
    mapper.look(env.readings)
    assert looked_at(mapper, HERE)  # where the drone itself is
    assert looked_at(mapper, (4.0, 3.0, 1.0)) and looked_at(mapper, (6.0, 3.0, 0.5))  # ahead
    assert looked_at(mapper, (3.0, 3.0, 0.2)) and looked_at(mapper, (4.0, 4.5, 0.6))  # ahead and down; off to one side
    assert not looked_at(mapper, (0.8, 3.0, 1.2))  # behind
    assert not looked_at(mapper, (2.0, 3.0, 2.5))  # straight above
    assert not looked_at(mapper, (3.0, 3.0, 2.5))  # ahead, but too far up: the camera cannot look up that steeply
    assert looked_at(mapper, (7.0, 3.0, 2.5))  # that high is only in view a long way off
    assert np.array_equal(mapper.course.unseen[1:-1, 1:-1, 1:-1], ~mapper.seen)
    assert mapper.seen_cells == mapper.seen.sum() > 1000


def test_the_space_behind_a_box_stays_unseen():
    env = hovering(BOX)
    mapper = Mapper(env)
    watch(env, mapper)
    assert looked_at(mapper, (3.5, 3.0, 1.0))  # in front of the box
    assert not looked_at(mapper, (5.5, 3.0, 0.8))  # in its shadow
    assert looked_at(mapper, (5.5, 4.8, 0.8))  # beside its shadow


def test_turning_right_round_sees_everything_on_the_level():
    env = hovering()
    mapper = Mapper(env)
    pilot = PidPilot(env)
    for step in range(330):
        pilot.look(env.dyn.euler[2] + 0.6)  # keep turning
        env.step(pilot.act(env.observe(), env))
        mapper.look(env.readings)
    level = mapper.seen[2:-2, 2:-2, mapper.course.cell_of(HERE)[2]]  # the layer the drone is in (away from the walls)
    assert level.mean() > 0.97
    assert not looked_at(mapper, (2.0, 3.0, 3.0))  # but still not what is straight above it


def test_it_keeps_track_of_headroom_it_has_not_seen():
    env = hovering()
    mapper = Mapper(env)
    roof = lambda point: int(mapper.course.roof[tuple(c + 1 for c in mapper.course.cell_of(point))])  # noqa: E731
    assert roof(HERE) == 2  # to begin with, nothing overhead has been looked at anywhere
    mapper.look(env.readings)
    # The camera cannot look straight up: all that is known above the drone is the space its own body fills.
    assert roof(HERE) > 0 and roof((2.0, 3.0, 1.45)) == 2
    assert roof((2.6, 3.0, 1.2)) > 0  # nor above the space just ahead: the top edge of the picture passes under it
    assert roof((4.0, 3.0, 1.2)) == 0 and roof((4.0, 3.0, 1.7)) > 0  # further off the view reaches higher...
    assert roof((6.5, 3.0, 1.2)) == 0 and roof((6.5, 3.0, 2.2)) == 0  # ...and far ahead, well above flying height
    assert roof((3.0, 3.0, 0.3)) == 0  # and low down in front, the space above has been seen too
    # It is worked out from what has been seen, and from nothing else.
    interior = mapper.course.roof[1:-1, 1:-1, 1:-1]
    above, two_above = ~mapper.seen[:, :, 1:], ~mapper.seen[:, :, 2:]
    assert np.array_equal(interior[:, :, :-1] == 2, above)
    assert np.array_equal(interior[:, :, :-2] == 1, two_above & ~above[:, :, :-1])
    assert not interior[:, :, -1].any()  # the top layer: above it is the ceiling, which is a wall like any other


# ---------------------------------------------------------------- how it is built
def test_a_cube_has_to_be_seen_twice_before_it_counts():
    env = hovering(BOX)
    mapper = Mapper(env)
    assert not mapper.look(env.readings)  # the first sighting: noted, not yet believed
    assert mapper.hits.max() == 1 and not mapper.solid.any()
    assert watch(env, mapper, pictures=3)
    assert mapper.solid.any()
    assert Mapper(env, believe_after=1).look(env.readings)  # a trusting mapper believes at once


def test_the_same_picture_is_only_counted_once():
    env = hovering(BOX)
    mapper = Mapper(env)
    mapper.look(env.readings)
    before = mapper.hits.copy()
    assert not mapper.look(env.readings)
    assert mapper.pictures == 1 and np.array_equal(mapper.hits, before)


def test_the_map_comes_from_the_picture_and_not_from_the_simulator():
    env = hovering(BOX)
    mapper = Mapper(env, believe_after=1)
    readings = env.readings  # the picture has been taken...
    env.world.clear()  # ...and now the box is taken away
    assert mapper.look(readings)
    assert distance_to_box(cube_centres(mapper), BOX).max() < 0.2  # it maps what the picture showed


def test_far_away_things_are_left_until_they_are_closer():
    far = (7.4, 2.5, 0.0, 7.9, 3.5, 2.0)  # 5.4 m away: too dim to place properly
    env = hovering(far)
    mapper = Mapper(env)
    watch(env, mapper)
    assert not mapper.solid.any()
    near = Mapper(env, max_range=6.0)
    watch(env, near)
    assert near.solid.any()


def room_cells(course):
    """Centre of every cell, and which of them the map blocks beyond what an empty room blocks."""
    centres = (np.argwhere(np.ones(course.shape, dtype=bool)) + 0.5) * course.cell
    added = course.blocked[1:-1, 1:-1, 1:-1] & ~Map(course.size, course.cell, course.margin).blocked[1:-1, 1:-1, 1:-1]
    return centres, added.ravel()


@pytest.mark.parametrize("noise", [False, True])
def test_the_planner_keeps_its_safety_margin_from_what_was_seen_and_no_more(noise):
    env = hovering(BOX, noise=noise)
    mapper = Mapper(env)
    watch(env, mapper, pictures=40 if noise else 8)
    course = mapper.course
    centres, added = room_cells(course)
    # Nothing is blocked that is not within the margin of the real box (give or take the measuring errors)...
    slack = 0.2 if noise else 0.08
    assert distance_to_box(centres[added], BOX).max() <= course.margin + slack
    # ...and everything within the margin of the face it looked at is.
    face = (4.0, 2.65, 0.3, 4.0, 3.35, 1.5)
    blocked = course.blocked[1:-1, 1:-1, 1:-1].ravel()
    assert blocked[distance_to_box(centres, face) <= course.margin - (0.12 if noise else 0.06)].all()
    # In front of the box the drone is kept just as far away as if it had been told about the box.
    known = Map.of_world(env.world)
    agree = [
        course.is_free((x, y, z)) == known.is_free((x, y, z))
        for y in (2.7, 3.0, 3.3) for z in (0.6, 1.0, 1.4) for x in (3.1, 3.3, 3.6, 3.8)
    ]  # fmt: skip
    assert all(agree) if not noise else np.mean(agree) > 0.9


def test_measuring_errors_do_not_make_obstacles_fatter():
    """Forty noisy pictures of a box: the map must not creep outwards from the box's real face."""
    env = hovering(BOX, noise=True)
    mapper = Mapper(env)
    watch(env, mapper, pictures=40)
    found = mapper.surface_points()
    assert len(found) == mapper.solid.sum() >= 20
    off = distance_to_box(found, BOX)
    assert np.median(off) < 0.03 and off.max() < 0.15  # the surface is found to within a few centimetres
    course = mapper.course
    centres, added = room_cells(course)
    in_front = (centres[:, 0] < 4.0) & (abs(centres[:, 1] - 3.0) < 0.4) & (abs(centres[:, 2] - 1.0) < 0.5)
    reach = 4.0 - centres[added & in_front][:, 0].min()  # how far in front of the face the blocked cells go
    assert 0.4 <= reach <= 0.65  # the margin (0.5 m), to the nearest cell: not the 0.75 m a cube-sized error would give


def test_seen_from_above_the_map_gives_heights():
    env = hovering(BOX)
    mapper = Mapper(env)
    assert mapper.plan_view().shape == mapper.course.shape[:2] and mapper.plan_view().max() == 0.0
    watch(env, mapper)
    heights = mapper.plan_view()
    i, j = mapper.course.cell_of((4.1, 3.0, 0.0))[:2]
    assert 1.5 <= heights[i, j] <= 2.0  # as far up the box as the camera could see
    assert heights[mapper.course.cell_of((2.0, 3.0, 0.0))[:2]] == 0.0


# ---------------------------------------------------------------- flying a course it was not told about
WALL = (3.9, 0.0, 0.0, 4.1, 4.2, 4.0)  # right across the way; the only gap is at the far side of the room


def explore(env, goal, seconds=25.0):
    """Fly to ``goal`` through a room the drone was told nothing about. Never a crash, never a blind move."""
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    navigator.mapper.look(env.readings)
    navigator.go_to(goal)
    return navigator, follow(env, navigator, seconds)


def follow(env, navigator, seconds):
    """Fly an exploring navigator until it arrives or gives up. Returns the nearest the drone came to anything."""
    navigator.flown = []  # (for the tests: where the drone has been...
    navigator.went_back = False  # ...and whether it ever went back the way it came)
    pilot = PidPilot(env)
    closest = math.inf
    for _ in range(int(seconds * 60)):
        carrot = navigator.update()
        i, j, k = navigator.course.cell_of(carrot)
        assert not navigator.course.unseen[i + 1, j + 1, k + 1], "the carrot went into space nobody had looked at"
        pilot.look(navigator.heading())
        _, _, terminated, _, info = env.step(pilot.act(env.observe(), env))
        assert not terminated, f"crashed: {info['crash']}"
        closest = min(closest, clearance(env))
        navigator.flown.append(tuple(env.dyn.position))
        navigator.went_back = navigator.went_back or navigator._retracing
        if (navigator.arrived or navigator.gave_up) and np.linalg.norm(env.dyn.velocity) < 0.1:
            break
    return closest


def test_it_starts_out_by_planning_straight_through_the_wall_it_has_not_seen():
    env = hovering(WALL, position=(1.5, 1.5, 1.2), target=(1.5, 1.5, 1.2))
    navigator = Navigator(env, mapper=Mapper(env))
    assert navigator.go_to((6.5, 1.5, 1.2))
    path = navigator.path
    assert all(abs(p[1] - 1.5) < 0.3 for p in path)  # straight across: as far as it knows, the room is empty
    truth = Map.of_world(env.world)
    assert not all(truth.clear_line(a, b) for a, b in zip(path, path[1:]))  # which really goes through the wall
    # (It is not quite a straight line: it dips a little at first, to stay below the space above
    # the drone, which the camera cannot see from where it is.)
    assert min(p[2] for p in path) >= 0.8 and max(p[2] for p in path) <= 1.2 + 1e-9


def test_an_exploring_drone_finds_the_wall_and_the_way_round_it():
    env = hovering(WALL, position=(1.5, 1.5, 1.2), target=(1.5, 1.5, 1.2))
    goal = (6.5, 1.5, 1.2)
    navigator, closest = explore(env, goal)
    assert navigator.arrived and math.dist(env.dyn.position, goal) < 0.2
    assert navigator.plans >= 2  # the first plan had to be thrown away
    assert closest > 0.15  # it never came close to hitting anything
    # It went round by the gap at the far side of the room, and nowhere through the wall. (This used to be
    # "... or the drone is at the goal", which the line above had already made sure of.)
    crossing = [p for p in navigator.flown if WALL[0] - 0.3 <= p[0] <= WALL[3] + 0.3]
    assert crossing and min(p[1] for p in crossing) > WALL[4] + 0.2
    assert distance_to_box(cube_centres(navigator.mapper), WALL).max() < 0.3  # and the wall is on its map


RIGHT_ACROSS = (3.9, 0.0, 0.0, 4.1, 6.0, 4.0)  # no way through at all
# The same, with one window in it: 2 m wide, from 2.0 m to 3.6 m up. Far too high to see from below, close to.
WINDOW = [(3.9, 0.0, 0.0, 4.1, 6.0, 2.0), (3.9, 0.0, 3.6, 4.1, 6.0, 4.0), (3.9, 0.0, 2.0, 4.1, 2.0, 3.6), (3.9, 4.0, 2.0, 4.1, 6.0, 3.6)]  # fmt: skip


def test_it_does_not_try_to_climb_over_a_wall_it_has_only_seen_the_bottom_of():
    """The camera cannot see the top of the wall from here. An over-hopeful drone "goes over" and hits it."""
    env = hovering(RIGHT_ACROSS, noise=True, position=(1.5, 3.0, 1.2), target=(1.5, 3.0, 1.2))
    navigator, closest = explore(env, (6.5, 3.0, 1.2), seconds=60.0)
    assert navigator.gave_up and not navigator.arrived  # there is no way: it says so, and hovers
    assert closest > 0.12 and env.dyn.x < 3.6
    assert np.linalg.norm(env.dyn.velocity) < 0.1
    assert navigator._climbs >= 1 and env.dyn.z > 2.0  # it did go up for a better look first, where it had seen it was safe
    assert navigator.heading() is None  # and it has stopped looking round


def test_a_drone_that_does_not_turn_has_not_looked_round():
    """Looking round is measured by how far the drone has really turned, not by how long it has dithered.

    The heading reading jitters by a fraction of a degree. Adding up every
    twitch used to credit a drone that never turned at all with a degree of
    "looking round" every second.
    """
    env = hovering(RIGHT_ACROSS, noise=True, position=(1.5, 3.0, 1.2), target=(1.5, 3.0, 1.2))
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    navigator.go_to((6.5, 3.0, 1.2))
    controller = FlightController.for_drone(env.dyn)
    for _ in range(30 * 60):  # half a minute in front of the wall, with a pilot that is never told where to look
        navigator.update()
        env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
    assert navigator.stuck and navigator.heading() is not None  # it is asking to be turned
    assert abs(env.dyn.euler[2]) < 0.05  # nobody turned it
    assert abs(navigator._scanned) < 0.05  # so it has not looked round at all (rad)
    assert navigator._climbs == 0 and not navigator.gave_up  # and it has not moved on to the next idea


def test_the_end_of_a_path_that_stops_short_is_not_arriving():
    env = hovering(RIGHT_ACROSS, position=(1.5, 3.0, 1.2), target=(1.5, 3.0, 1.2))
    navigator = Navigator(env, mapper=Mapper(env, believe_after=1), lookahead=1.0)
    for _ in range(4):  # let it see the wall first
        navigator.mapper.look(env.readings)
        env.step(np.array(env.dyn.n, dtype=np.float32) * 0 + env.action_space.sample() * 0 + 0.0)
    assert not navigator.go_to((6.5, 3.0, 1.2))  # no way through
    assert navigator.partial and navigator.path[-1] != navigator.goal and navigator.path[-1][0] < 3.6
    pilot = PidPilot(env)
    for _ in range(600):
        navigator.update()
        pilot.look(navigator.heading())
        env.step(pilot.act(env.observe(), env))
        assert not navigator.arrived
        if navigator.stuck:
            break
    assert navigator.stuck and env.dyn.x > 2.5  # it got as near as it could, and is now looking round
    assert navigator.heading() is not None


def test_a_window_too_high_to_see_is_found_by_climbing_where_it_has_looked():
    env = hovering(*WINDOW, noise=True, position=(2.9, 3.0, 1.0), target=(2.9, 3.0, 1.0))  # a metre from the wall
    goal = (6.5, 3.0, 1.2)
    navigator, closest = explore(env, goal, seconds=40.0)
    assert navigator.arrived and math.dist(env.dyn.position, goal) < 0.2
    assert closest > 0.12


# ---------------------------------------------------------------- going somewhere else for a look
def pen(height, far=2.75, near=1.75, away=4.25, thick=0.2):
    """Three walls against the west wall of the room: a pen with no way out but over the top."""
    return [
        (0.0, away, 0.0, far + thick, away + thick, height),
        (0.0, near - thick, 0.0, far + thick, near, height),
        (far, near, 0.0, far + thick, away, height),
    ]


OUT = (6.5, 3.0, 1.2)  # somewhere outside the pen
LID = (0.0, 1.55, 2.0, 2.95, 4.45, 2.2)  # lies on top of a pen 2 m tall


def test_in_a_pen_it_goes_to_the_far_side_for_a_look_and_climbs_out(monkeypatch):
    """The camera cannot look up. Standing under the air it needs to rise through, the drone never sees it.

    The pen is 2 m tall and the drone may rise only into cubes it has looked at, with the cubes round
    them and the one above. From where it turned round, the ones overhead are out of view. From the
    far side of the pen they are in plain view.
    """
    inside = (1.5, 3.0, 1.2)
    env = hovering(*pen(2.0), noise=True, position=inside, target=inside)
    navigator, closest = explore(env, OUT, seconds=60.0)
    assert navigator.arrived and math.dist(env.dyn.position, OUT) < 0.2 and closest > 0.2
    assert navigator._looks >= 1 and not navigator.went_back
    # It turned right round by the wall nearest the goal, saw no way, and went to the far side of the pen to look back.
    assert navigator._tried[0][0] > 1.8 and min(x for x, _, _ in navigator.flown) < 0.9

    # The control: the same drone without the rule turns round where it is, cannot rise, and gives up.
    monkeypatch.setattr(Navigator, "LOOKS", 0)
    env = hovering(*pen(2.0), noise=True, position=inside, target=inside)
    navigator, _ = explore(env, OUT, seconds=60.0)
    assert navigator.gave_up and not navigator.arrived and env.dyn.x < 2.6 and navigator._looks == 0


def test_in_a_taller_pen_it_climbs_a_flight_at_a_time():
    """Each look from across the pen shows it a little more of the air above the other side: up it goes, to and fro."""
    inside = (1.5, 3.0, 1.0)
    env = hovering(*pen(2.5), noise=True, position=inside, target=inside)
    navigator, closest = explore(env, OUT, seconds=90.0)
    assert navigator.arrived and closest > 0.2
    assert navigator._looks >= 2 and max(z for _, _, z in navigator.flown) > 3.0  # over a wall 2.5 m tall


def test_with_a_lid_on_the_pen_it_looks_and_then_gives_up():
    """Going for a look is not a way of never giving up. With nothing left to look at, it stops."""
    inside = (1.5, 3.0, 1.0)
    env = hovering(*pen(2.0), LID, noise=True, position=inside, target=inside)
    navigator, closest = explore(env, OUT, seconds=60.0)
    assert navigator.gave_up and not navigator.arrived and closest > 0.2
    assert 1 <= navigator._looks <= 3 and env.steps * env.dt < 30.0
    assert env.dyn.x < 2.6 and env.dyn.z < 1.9 and navigator.heading() is None  # hovering in the pen, not looking round


def test_a_pen_too_narrow_to_look_across_is_one_it_cannot_leave():
    """What it cannot do. In a pen a metre across, nowhere is far enough back to see the air above the other side."""
    inside = (1.0, 3.0, 1.2)
    env = hovering(*pen(2.0, far=2.0, near=2.0, away=4.0), noise=True, position=inside, target=inside)
    navigator, closest = explore(env, OUT, seconds=60.0)
    assert navigator.gave_up and closest > 0.2 and env.dyn.x < 1.9
    assert not navigator.went_back  # it never left the pen, so there is no way back to anywhere else


def test_shut_in_a_hollow_it_goes_back_the_way_it_came():
    """Course 308, hills. The drone flew down into a hollow a metre across, through a gap that the map,
    once it had seen the hills on both sides, called too narrow. Nothing in the hollow has a view of the air
    above it. Where the drone had come from, there was room to climb: it flies back along its own track."""
    env = DroneEnv(EnvConfig(episode_seconds=60.0))
    navigator = new_mission(env, 308, "hills", explore=True)
    closest = follow(env, navigator, 60.0)
    assert navigator.arrived and closest > 0.2
    assert navigator.went_back and navigator._looks == 1
    # It went back through cubes that the map calls too close to something: that is the point of it.
    assert any(not navigator.course.is_free(point) for point in navigator.flown)


def shut_in(seen_below, walls=None, here=(2.0, 3.5, 1.1)):
    """A navigator in a pen with walls to the ceiling. It has looked at every cube below this level, and found no way."""
    env = hovering(position=here, target=here)
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    mapper, course = navigator.mapper, navigator.course
    for box in walls or pen(4.0):
        course.block_box(*box)
    mapper.seen[:, :, :seen_below] = True
    course.unseen[1:-1, 1:-1, 1:-1] = ~mapper.seen
    course.note_headroom()
    navigator.goal = OUT
    assert course.find_path(here, OUT, otherwise="highest")[-1] != OUT and course.within_reach
    return navigator


def test_it_looks_from_where_most_of_what_keeps_it_down_is_in_view():
    """The pen's floor is 7 cubes by 6. Everything below 2 m has been looked at and nothing above.

    It can stand as high as 1.625 m (the cube above it there has been seen, and the one above that
    has not). The cubes it needs to see are the ones at 2.125 m: half a metre up, so not in view from
    nearer than a metre and a half. Only a corner is that far from anything, and it takes the nearest.
    """
    navigator = shut_in(seen_below=8)
    here = navigator.position()
    first = navigator._somewhere_to_look_from(here)
    assert first == pytest.approx((2.125, 3.625, 1.625))  # the corner it is next to
    navigator._tried.append(first)  # having looked round from there, it goes to the next nearest corner
    second = navigator._somewhere_to_look_from(here)
    assert second == pytest.approx((2.125, 2.375, 1.625))
    navigator._tried.append((2.0, 2.5, 1.5))  # (half a metre from a place it has tried is too near to try)
    assert navigator._somewhere_to_look_from(here) == pytest.approx((0.625, 3.625, 1.625))
    # A cube it has not looked at but can fly into (level, with the camera on it) is not what keeps it down.
    # This one is right under the first corner, out of view from there and in view from the other three.
    navigator._tried.clear()
    navigator.mapper.seen[8, 14, 3] = False
    navigator.course.unseen[1:-1, 1:-1, 1:-1] = ~navigator.mapper.seen
    navigator.course.note_headroom()
    assert navigator.course.find_path(here, OUT, otherwise="highest")[-1] != OUT
    assert navigator.course.could_get_to((2.125, 3.625, 0.875))
    assert navigator._somewhere_to_look_from(here) == first


def knowing(reach, hidden, here=(1.0, 3.0, 1.1)):
    """A navigator in an empty room that has looked at every cube but the ``hidden`` ones, and whose last
    search could get to the ``reach`` cubes and no others."""
    env = hovering(position=here, target=here)
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    mapper, course = navigator.mapper, navigator.course
    mapper.seen[:] = True
    for cube in hidden:
        mapper.seen[cube] = False
    course.unseen[1:-1, 1:-1, 1:-1] = ~mapper.seen
    course.note_headroom()
    deep, tall = course.shape[1] + 2, course.shape[2] + 2
    course.within_reach = {((i + 1) * deep + (j + 1)) * tall + (k + 1) for i, j, k in reach}
    return navigator


def middle(cube):
    return tuple((n + 0.5) * 0.25 for n in cube)


def test_it_knows_what_its_camera_would_see_from_a_spot():
    """The top of the picture is 20 degrees above level, the bottom is nearly straight down, and it reaches 5 m."""
    under, hidden = (8, 12, 4), (8, 12, 6)  # it can stand here, and has not seen the cube two above

    def look_from(spot, tried=(), solid=()):
        navigator = knowing([under, spot], [hidden])
        navigator._tried.extend(tried)
        for cube in solid:
            navigator.mapper.hits[cube] = navigator.mapper.believe_after
        return navigator._somewhere_to_look_from(navigator.position())

    assert knowing([under], [hidden])._somewhere_to_look_from((1.0, 3.0, 1.1)) is None  # not from right underneath
    # Half a metre below the cube: a metre and a half away it is in the picture, and from any nearer it is above it.
    assert look_from((14, 12, 4)) == pytest.approx(middle((14, 12, 4)))
    assert look_from((13, 12, 4)) is None and look_from((9, 12, 4)) is None
    assert look_from((8, 18, 4)) == pytest.approx(middle((8, 18, 4)))  # (whichever way it lies)
    assert look_from((11, 12, 5)) == pytest.approx(middle((11, 12, 5)))  # (and from one cube higher, 75 cm will do)
    assert look_from((10, 12, 5)) is None
    # From above: 1.75 m higher, it has to be off to one side by more than half a metre.
    assert look_from((11, 12, 13)) == pytest.approx(middle((11, 12, 13)))
    assert look_from((10, 12, 13)) is None and look_from((8, 12, 13)) is None
    # Five metres is as far as it sees.
    assert look_from((27, 12, 4)) == pytest.approx(middle((27, 12, 4)))
    assert look_from((29, 12, 4)) is None
    # Not from where it has looked round already, and not through anything it knows to be solid.
    assert look_from((14, 12, 4), tried=[middle((14, 12, 4))]) is None
    assert look_from((14, 12, 4), tried=[middle((16, 12, 4))]) is None  # (half a metre from there is the same place)
    assert look_from((14, 12, 4), tried=[middle((17, 12, 4))]) is not None
    assert look_from((14, 12, 4), solid=[(11, 12, 5)]) is None
    assert look_from((14, 12, 4), solid=[(11, 14, 5)]) is not None  # (something solid that is not in the way)


def test_in_a_big_room_it_chooses_among_spots_on_every_level():
    """With thousands of cubes to stand in, it weighs up four hundred of them. Taking every 21st, in a room
    it can get about in on seven levels, took them all from the lowest level: too low to see anything from."""
    here = (2.0, 2.0, 1.0)
    env = DroneEnv(EnvConfig(arena=(16.0, 12.0, 5.0), noise=SensorNoise.none()))
    env.reset(seed=0, options={**STILL, "position": here, "target": here, "obstacles": []})
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    mapper, course = navigator.mapper, navigator.course
    course.block_box(7.9, 0.0, 0.0, 8.1, 12.0, 5.0)  # a wall right across, and everything below 2.5 m looked at
    mapper.seen[:, :, :10] = True
    course.unseen[1:-1, 1:-1, 1:-1] = ~mapper.seen
    course.note_headroom()
    navigator.goal = (14.0, 6.0, 1.0)
    assert course.find_path(here, navigator.goal, otherwise="highest")[-1][2] == pytest.approx(2.125)
    assert len(course.within_reach) == 28 * 44 * 7  # (seven levels of it, so every 21st cube is on the same one)
    spot = navigator._somewhere_to_look_from(here)
    assert spot is not None and spot[2] == pytest.approx(2.125)  # as high as it can stand: most to see from there
    assert 2.0 < spot[0] < 6.0 and 3.0 < spot[1] < 9.0  # and out in the middle of its side of the wall


def test_what_keeps_it_down_may_be_beside_where_it_would_rise_to():
    """A pen two cubes wide. All of it has been looked at but the cubes along both sides at one level:
    air, inside the walls' safety margin, that the drone's propellers would be in as it rose past."""
    walls, inside = pen(4.0, far=1.5), (0.75, 3.0, 1.1)
    navigator = shut_in(seen_below=16, walls=walls, here=inside)
    assert navigator._somewhere_to_look_from(inside) is None  # nothing is keeping it down: it can go to the top
    navigator.mapper.seen[1, :, 7] = navigator.mapper.seen[4, :, 7] = False
    navigator.course.unseen[1:-1, 1:-1, 1:-1] = ~navigator.mapper.seen
    navigator.course.note_headroom()
    assert navigator.course.find_path(inside, OUT, otherwise="highest")[-1][2] == pytest.approx(1.625)  # no higher now
    spot = navigator._somewhere_to_look_from(inside)
    assert spot is not None and spot[2] == pytest.approx(1.625) and abs(spot[1] - 3.0) > 0.5  # from one end of the pen


def test_there_is_nowhere_to_look_from_with_something_in_the_way_or_nothing_left_to_see():
    navigator = shut_in(seen_below=8)
    here = navigator.position()
    assert navigator._somewhere_to_look_from(here) is not None
    navigator.mapper.hits[5, 8:16, :] = navigator.mapper.believe_after  # a screen down the middle of the pen
    assert navigator._somewhere_to_look_from(here) is None
    # All of it looked at, as high as the walls go: nothing is keeping it down but the walls.
    assert shut_in(seen_below=16)._somewhere_to_look_from(here) is None
    # A pen too small to look across.
    small = shut_in(seen_below=8, walls=pen(4.0, far=2.0, near=2.0, away=4.0), here=(1.0, 3.0, 1.1))
    assert small._somewhere_to_look_from(small.position()) is None
    # And a navigator whose last search found its way has nothing to go on.
    navigator.course.within_reach = None
    assert navigator._somewhere_to_look_from(here) is None


def test_at_the_place_it_went_to_look_from_it_stops_and_turns_right_round():
    """Arriving is not enough: it came for the view. (Flying on to wherever is nearest the goal would take
    it straight back to where it could not see.)"""
    here = (0.75, 3.5, 1.1)
    navigator = shut_in(seen_below=8, here=here)
    navigator._aim, navigator._elsewhere, navigator.partial = "elsewhere", here, True
    navigator.follower = PathFollower([here], **navigator.follow)
    navigator.follower.update(here)
    navigator._scanned = 1.0
    assert navigator.follower.arrived and not navigator.stuck
    navigator.update()
    assert navigator.stuck and not navigator.partial and navigator._scanned == 0.0
    assert navigator.follower.path == [pytest.approx(here, abs=1e-6)] and navigator.heading() is not None  # turning


def test_after_a_look_from_somewhere_else_it_tries_getting_nearer_and_then_climbing():
    here = (0.75, 3.5, 1.1)
    navigator = shut_in(seen_below=8, here=here)
    navigator._aim, navigator.stuck = "elsewhere", True
    navigator._after_looking_round(here)
    # No way out to be seen from over here. The nearest it can get to the goal is across the pen, and it
    # has not looked round from there: that first.
    assert navigator._aim == "nearest" and navigator.partial and not navigator.stuck
    assert navigator.follower.goal[0] > 2.0 and navigator._tried == [here] and navigator._climbs == 0
    # Had it looked round from there already, it would climb.
    navigator._tried.append(navigator.follower.goal)
    navigator._aim, navigator.stuck = "elsewhere", True
    navigator._after_looking_round(here)
    assert navigator._aim == "highest" and navigator.follower.goal[2] == pytest.approx(1.625)
    assert navigator._climbs == 1 and navigator._looks == 0


def going_back(wall):
    """A navigator on its way back along its own track, in a room it has looked all over."""
    here = (1.0, 3.0, 1.2)
    env = hovering(position=here, target=here)
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    navigator.mapper.seen[:] = True
    navigator.course.unseen[1:-1, 1:-1, 1:-1] = False
    navigator.course.note_headroom()
    if wall:
        navigator.course.block_box(3.9, 0.0, 0.0, 4.1, 6.0, 4.0)
    navigator.goal = (6.5, 3.0, 1.2)
    navigator._aim, navigator.partial, navigator._retracing = "elsewhere", True, True
    navigator.follower = PathFollower([here, (1.0, 5.0, 1.2)], **navigator.follow)
    navigator._planned_at, navigator._seen_at_plan = -1.0, -1000  # (it is a while since it planned, and it has seen more)
    return navigator


def test_going_back_the_way_it_came_it_takes_a_way_to_the_goal_if_one_turns_up():
    navigator = going_back(wall=False)
    navigator.update()
    assert not navigator._retracing and not navigator.partial and navigator._aim == "nearest"
    assert navigator.follower.goal == pytest.approx(navigator.goal)


def test_going_back_the_way_it_came_it_settles_for_nothing_less_than_a_way_to_the_goal():
    """Somewhere a little nearer the goal is where it has just come from."""
    navigator = going_back(wall=True)
    navigator.update()
    assert navigator._retracing and navigator.partial and navigator._aim == "elsewhere"
    assert navigator.follower.goal == pytest.approx((1.0, 5.0, 1.2))
    # At the end of the track it stops, and looks round from there.
    navigator.follower.update(navigator.follower.goal)
    navigator.follower.arrived = True
    navigator.update()
    assert not navigator._retracing and navigator.stuck and navigator._scanned == 0.0


def test_the_way_back_is_its_own_track_to_the_last_place_it_can_no_longer_get_to():
    here = (3.0, 3.0, 1.0)
    env = hovering(position=here, target=here)
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    course = navigator.course
    navigator.mapper.seen[:] = True
    course.unseen[1:-1, 1:-1, 1:-1] = False
    course.note_headroom()
    # It flew in from the west along y = 3. Since then a wall has been mapped right across behind it
    # (what it flew through is a gap in that wall, which the map, with its margin, calls no gap at all).
    navigator._track = [(float(x), 3.0, 1.0) for x in np.arange(0.5, 3.01, 0.125)]
    course.block_box(1.9, 0.0, 0.0, 2.1, 6.0, 4.0)  # with its margin: nothing from 1.5 to 2.5 m is free
    assert not any(course.is_free((x, 3.0, 1.0)) for x in np.arange(1.625, 2.5, 0.25))
    navigator.goal = (0.6, 3.0, 1.0)
    assert course.find_path(here, navigator.goal) is None
    # The last free place on the far side is at 1.375 m: back to there, by the track, in order.
    back = navigator._the_way_it_came(here)
    assert back[0] == pytest.approx(here) and back[-1] == pytest.approx((1.375, 3.0, 1.0))
    assert [point[0] for point in back[-9:]] == pytest.approx(list(np.arange(2.375, 1.37, -0.125)))
    assert all(math.dist(a, b) < 0.6 for a, b in zip(back, back[1:]))
    # Working that out took a search that found its way (to where the track came in), and after one of
    # those there is nothing to say where it cannot get to: no way back until a search has failed again.
    assert course.within_reach is None and navigator._the_way_it_came(here) is None
    assert course.find_path(here, navigator.goal) is None and navigator._the_way_it_came(here) == back
    # A track that never left the part it can still get about in leads nowhere new.
    navigator._track = [(float(x), 3.0, 1.0) for x in np.arange(2.75, 3.01, 0.125)]
    assert course.find_path(here, navigator.goal) is None and navigator._the_way_it_came(here) is None


def test_the_track_starts_again_when_the_drone_is_put_somewhere_else_and_with_each_goal():
    env = hovering(noise=True)
    navigator = Navigator(env, mapper=Mapper(env), lookahead=1.0)
    navigator.go_to((6.0, 3.0, 1.2))
    pilot = PidPilot(env)
    for _ in range(120):
        navigator.update()
        pilot.look(navigator.heading())
        env.step(pilot.act(env.observe(), env))
    track = list(navigator._track)
    assert len(track) > 5 and track[0] == pytest.approx(HERE, abs=0.05)
    assert all(0.1 < math.dist(a, b) < 0.3 for a, b in zip(track, track[1:]))  # a point every half cube or so
    env.reset(seed=1, options={**STILL, "position": (6.0, 4.5, 1.5), "target": (6.0, 4.5, 1.5), "obstacles": []})
    navigator.update()
    assert len(navigator._track) == 1 and navigator._track[0] == pytest.approx((6.0, 4.5, 1.5), abs=0.05)
    for _ in range(60):
        navigator.update()
        env.step(pilot.act(env.observe(), env))
    assert len(navigator._track) > 1
    navigator._looks, navigator._retracing = 3, True
    navigator.go_to((2.0, 3.0, 1.2))
    assert navigator._track == [] and navigator._looks == 0 and not navigator._retracing


def test_with_no_mapper_the_same_drone_would_have_flown_into_the_wall():
    """The control experiment: the wall is really in the way of the first, hopeful plan."""
    env = hovering(WALL, position=(1.5, 1.5, 1.2), target=(1.5, 1.5, 1.2))
    navigator = Navigator(env, course=Map(env.world.size))  # an empty map that never learns
    navigator.go_to((6.5, 1.5, 1.2))
    pilot = PidPilot(env)
    for _ in range(600):
        navigator.update()
        _, _, terminated, _, info = env.step(pilot.act(env.observe(), env))
        if terminated:
            break
    assert info["crash"] == "obstacle"


@pytest.mark.parametrize("style,seed", [("pillars", 1), ("walls", 2), ("walls", 4), ("hills", 3), ("mixed", 5), ("scatter", 6)])
def test_exploring_missions_arrive_without_a_crash(style, seed):
    env = DroneEnv(EnvConfig(episode_seconds=40.0))
    run = fly_mission(env, PidPilot(env), seed, style, explore=True)
    assert run["arrived"] and not run["crashed"]
    assert run["closest"] > 0.12 and run["error"] < 0.15


@pytest.mark.parametrize("seed", [153, 124])
def test_it_keeps_clear_of_the_top_of_a_doorway_it_could_not_see(seed):
    """Two courses on which an earlier explorer came within 1 cm and 16 cm of the top of a door.

    It had flown in sideways, with the top of the door just above what the camera
    could see, and the space underneath marked "seen". The planner now keeps a cell or
    two below space nobody has looked at, wherever there is room.
    """
    env = DroneEnv(EnvConfig(episode_seconds=40.0))
    run = fly_mission(env, PidPilot(env), seed, "any", explore=True)
    assert run["arrived"] and not run["crashed"]
    assert run["closest"] > 0.2


def test_an_exploring_mission_starts_with_an_empty_map_and_a_known_one_does_not():
    env = DroneEnv(EnvConfig())
    told = new_mission(env, 4, "walls")
    assert told.mapper is None and told.course.blocked.sum() > Map(env.world.size).blocked.sum()
    exploring = new_mission(env, 4, "walls", explore=True)
    assert exploring.mapper is not None and exploring.course is exploring.mapper.course
    assert exploring.mapper.pictures == 1  # it has had one look, which is not enough to believe anything
    assert np.array_equal(exploring.course.blocked, Map(env.world.size).blocked)
    assert exploring.goal == told.goal and len(env.world.obstacles) > 0  # the same course, just not known


# ---------------------------------------------------------------- pointing the camera
def test_the_pid_pilot_turns_its_nose_to_look_where_it_is_told():
    env = hovering()
    pilot = PidPilot(env)
    for bearing in (1.0, -2.5, 3.0):
        pilot.look(bearing)
        for _ in range(150):
            env.step(pilot.act(env.observe(), env))
        error = env.dyn.euler[2] - bearing
        assert abs(math.atan2(math.sin(error), math.cos(error))) < 0.05
    assert math.dist(env.dyn.position, HERE) < 0.05  # and it stayed where it was while turning
    pilot.look(None)  # no bearing: keep facing the same way
    for _ in range(60):
        env.step(pilot.act(env.observe(), env))
    assert abs(env.dyn.euler[2] - 3.0) < 0.05


def test_the_bearing_points_at_the_carrot():
    env = hovering(position=(1.5, 1.5, 1.2), target=(1.5, 1.5, 1.2))
    navigator = Navigator(env)
    navigator.go_to((1.5, 4.5, 1.2))  # due "north" (+y)
    navigator.update()
    assert navigator.heading() == pytest.approx(math.pi / 2, abs=0.05)
    navigator.go_to((1.6, 1.5, 1.2))  # hardly any distance at all: no bearing worth turning for
    navigator.update()
    assert navigator.heading() is None


def test_the_quick_way_of_marking_what_was_looked_through_marks_the_same_cubes():
    """The mapper works out the cubes each ray passes only up to where the ray stops, and writes them as one flat
    list. The long way round (every point of every ray, then throw most away) must mark exactly the same cubes."""
    from env.camera import Camera
    from env.rotations import rotate

    boxes = [BOX, (1.0, 0.5, 0.0, 1.6, 1.2, 3.0), (5.5, 1.0, 1.5, 7.0, 2.0, 2.2), (0.0, 4.5, 0.0, 8.0, 5.0, 0.6)]
    marked = 0
    for k, yaw in enumerate(np.linspace(-math.pi, math.pi, 9)):
        place = (2.0 + 0.4 * k, 3.0 - 0.15 * k, 0.6 + 0.3 * k)
        env = hovering(*boxes, noise=True, position=place, target=place, euler=(0.05 * k, -0.04 * k, float(yaw)))
        mapper = Mapper(env)
        readings = env.readings
        assert mapper.look(readings) is not None and mapper.pictures == 1
        # The long way:
        long_way = np.zeros_like(mapper.seen)
        position = tuple(w - t for w, t in zip(env.waypoint, readings.to_waypoint))
        cell, shape = mapper.course.cell, np.array(mapper.course.shape)
        distance, _ = mapper.camera.decode(readings.camera)
        lens = np.asarray(position) + np.asarray(rotate(readings.quat, mapper._lens))
        directions = mapper.camera.ray_directions(Camera.basis(readings.quat, mapper._tilt))
        clear_to = np.minimum(distance.ravel(), mapper.camera.params.max_range) - 0.5 * cell
        reached = mapper._ticks[None, :] < clear_to[:, None]
        along = lens + mapper._ticks[None, :, None] * directions[:, None, :]
        passed = np.floor(along[reached] / cell).astype(int)
        passed = passed[((passed >= 0) & (passed < shape)).all(axis=1)]
        long_way[passed[:, 0], passed[:, 1], passed[:, 2]] = True
        own = np.floor((np.asarray(position) + mapper._body) / cell).astype(int)
        own = own[((own >= 0) & (own < shape)).all(axis=1)]
        long_way[own[:, 0], own[:, 1], own[:, 2]] = True
        assert np.array_equal(long_way, mapper.seen), k
        marked += int(mapper.seen.sum())
    assert marked > 9 * 500
