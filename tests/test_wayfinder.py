"""Can the drone find the pad with nothing but its own senses and the pad's direction?

Most of these tests fly a *ghost*: a drone with no weight, that goes exactly
where the Wayfinder tells it to. It has the real camera and the real
rangefinders, looking at a real room, but none of the flying: so a test is
about what the Wayfinder *decides*, and it runs quickly. The game's tests
(``test_game.py``) fly the real drone the same way.
"""

import inspect
import math

import numpy as np
import pytest

import controllers.wayfinder as wayfinder_module
from controllers.wayfinder import Memory, Senses, Steer, Wayfinder
from env.airframe import Airframe
from env.camera import Camera
from env.rotations import quat_from_euler, rotate
from env.sensors import HEAD
from env.world import World

AIRFRAME = Airframe()
LENS = AIRFRAME.from_com(*AIRFRAME.camera_pos)
TILT = AIRFRAME.camera_tilt
BODY = AIRFRAME.radius
DROP = 0.064  # m: how far the feet hang below the middle of the drone
DT = 1 / 30
PAD_RADIUS = 0.5


def picture(camera, world, position, yaw=0.0, beacon=None):
    """What the drone's camera sees from a place, facing a way."""
    quat = quat_from_euler(0.0, 0.0, yaw)
    lens = np.asarray(position) + np.asarray(rotate(quat, LENS))
    return camera.render(world, lens, Camera.basis(quat, TILT), beacon), quat


class Ghost:
    """A drone with no weight in a room: it moves exactly as it is told, and turns at a steady rate."""

    TURN = math.radians(110.0)  # rad/s

    def __init__(self, world, start, pad, yaw=0.0):
        """``start`` is ``(x, y)``: standing on whatever is highest there. Or ``(x, y, z)``: on whatever is under z."""
        self.world, self.pad = world, tuple(pad)
        self.start = np.array([start[0], start[1], world.top_under(*start) + DROP])
        self.p = self.start.copy()
        self.yaw = yaw
        self.v = np.zeros(3)
        self.camera = Camera()
        self.finder = Wayfinder(self.camera, LENS, TILT, drop=DROP, reach=BODY)
        self.time = 0.0
        self.closest = math.inf  # m: the nearest its middle ever came to anything (walls and floor apart)
        self.blind = 0  # ticks in which it flew into air it had not looked at
        self.track = []
        self.said = []

    @property
    def standing(self) -> bool:
        return self.p[2] - DROP - self.world.top_under(self.p[0], self.p[1], self.p[2]) < 0.004

    def senses(self) -> Senses:
        x, y, z = self.p
        image, quat = picture(self.camera, self.world, self.p, self.yaw, self.pad)
        below = z - DROP - self.world.top_under(x, y, z)
        above = max(0.0, self.world.underside_over(x, y, z + HEAD, BODY) - (z + HEAD))
        toward = np.asarray(self.pad) - self.p
        return Senses(
            quat=quat, velocity=tuple(self.v), camera=image, below=below, above=above,
            feet=4 if self.standing else 0, goal=tuple(toward / np.linalg.norm(toward)),
        )  # fmt: skip

    def tick(self) -> Steer:
        steer = self.finder.step(self.senses(), DT)
        v = np.asarray(steer.velocity, dtype=float)
        if self.standing and v[2] <= 0.0:
            v = np.zeros(3)  # feet on the ground: it stays where it is
        flat = math.hypot(v[0], v[1])
        if flat > 0.3:  # is the air it is flying into air it has looked at?
            ahead = self.finder.position + 0.3 * np.array([v[0] / flat, v[1] / flat, 0.0])
            self.blind += not self.finder.memory.state(ahead)[0] and not self.finder.landing
        self.p = self.p + v * DT
        floor = self.world.top_under(self.p[0], self.p[1], self.p[2] + 0.05) + DROP
        self.p[2] = max(self.p[2], floor)
        self.v = v
        if steer.face is not None:
            turn = math.atan2(math.sin(steer.face - self.yaw), math.cos(steer.face - self.yaw))
            self.yaw += max(-self.TURN * DT, min(self.TURN * DT, turn))
        self.time += DT
        self.track.append(tuple(self.p))
        if not self.said or self.said[-1] != steer.doing:
            self.said.append(steer.doing)
        self._how_close()
        return steer

    def _how_close(self) -> None:
        x, y, z = self.p
        w, d, _ = self.world.size
        gaps = [x, w - x, y, d - y]
        for x0, y0, z0, x1, y1, z1 in self.world.obstacles.tolist():
            if z0 - HEAD < z < z1 + DROP:  # beside it, not over or under it
                gaps.append(math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)))
        self.closest = min(self.closest, *gaps)

    @property
    def on_the_pad(self) -> bool:
        return (
            self.standing
            and math.hypot(self.p[0] - self.pad[0], self.p[1] - self.pad[1]) < PAD_RADIUS
            and abs(self.p[2] - DROP - self.pad[2]) < 0.05
        )

    def fly(self, seconds: float) -> bool:
        """Let it fly until it is standing on the pad (True) or the time is up (False)."""
        while self.time < seconds:
            self.tick()
            if self.on_the_pad and self.finder.landing:
                return True
        return False


def room(*boxes, size=(8.0, 6.0, 4.0)) -> World:
    world = World(size)
    for box in boxes:
        world.add_obstacle(*box)
    return world


# ---------------------------------------------------------------- what it is given
def test_it_is_told_which_way_the_pad_is_and_never_how_far():
    class Readings:
        quat, velocity, camera, below, above, feet = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), None, 1.0, 2.0, 0

    near, far = Senses.of(Readings, (3.0, 4.0, 0.0)), Senses.of(Readings, (300.0, 400.0, 0.0))
    assert near.goal == pytest.approx((0.6, 0.8, 0.0))
    assert near == far  # ten metres away or a kilometre: it cannot tell
    assert Senses.of(Readings, None).goal is None and Senses.of(Readings, (0.0, 0.0, 0.0)).goal is None


def test_its_senses_are_its_own_instruments_and_nothing_else():
    """No position, no map, no list of obstacles: there is nowhere in ``Senses`` to put one."""
    assert set(Senses.__dataclass_fields__) == {"quat", "velocity", "camera", "below", "above", "feet", "goal"}
    assert list(inspect.signature(Wayfinder.step).parameters) == ["self", "s", "dt"]


def test_it_has_no_planner_and_no_map_of_the_room_to_plan_on():
    """Nothing from the path planner, the mapper or the navigator is within its reach."""
    source = inspect.getsource(wayfinder_module)
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not any(word in line for line in imports for word in ("pathfinder", "navigator", "mapper", "terrain"))
    reachable = {getattr(thing, "__module__", "") or "" for thing in vars(wayfinder_module).values()}
    assert not any(word in name for name in reachable for word in ("pathfinder", "navigator", "mapper", "terrain"))
    assert not any(hasattr(Wayfinder, name) for name in ("plan", "path", "find_path", "replan", "map"))


def test_with_no_pad_to_go_to_it_waits():
    ghost = Ghost(room(), (2.0, 3.0), (6.0, 3.0, 0.0))
    s = ghost.senses()
    steer = ghost.finder.step(Senses(s.quat, s.velocity, s.camera, s.below, s.above, s.feet, None), DT)
    assert steer.velocity == (0.0, 0.0, 0.0) and steer.doing == "waiting"


# ---------------------------------------------------------------- what it remembers
BOX = (4.0, 2.0, 0.0, 5.0, 4.0, 3.0)  # a block two metres ahead of a drone at (2, 3), facing +x


def looked(times=2, beacon=None, at=(2.0, 3.0, 1.5), world=None):
    """A memory that has been shown ``times`` pictures of the block, from one place."""
    camera, world = Camera(), world or room(BOX)
    memory = Memory(camera, LENS, TILT)
    for _ in range(times):
        image, quat = picture(camera, world, at, 0.0, beacon)
        memory.look((0.0, 0.0, 0.0), quat, image)
    return memory


def test_the_sketch_holds_what_the_camera_saw_empty_and_what_it_saw_solid():
    memory = looked()
    # (The sketch is drawn around the start: the block's face is 2 m ahead of there.)
    assert memory.state((1.0, 0.0, 0.1)) == (True, False, False)  # open air on the way to it
    assert memory.state((1.5, 0.0, 0.1)) == (True, False, False)  # half a metre off the face: it may fly here
    assert memory.state((1.7, 0.0, 0.1)) == (True, True, True)  # 30 cm off: far too close
    assert not memory.state((3.5, 0.0, 0.1))[0]  # inside the block: never seen empty
    assert not memory.state((-1.0, 0.0, 0.1))[0]  # behind the drone: not looked at
    # "Too close" is always inside "closer than it likes", and is the smaller of the two.
    assert not (memory.tight & ~memory.near).any() and memory.tight.sum() < memory.near.sum()


def test_one_picture_alone_is_not_believed():
    """A single noisy picture can put a speck where there is nothing. Two agree, or it does not count."""
    assert not looked(times=1).near.any()
    assert looked(times=2).near.any()


def test_the_same_picture_is_only_added_once():
    camera, world = Camera(), room(BOX)
    memory = Memory(camera, LENS, TILT)
    image, quat = picture(camera, world, (2.0, 3.0, 1.5))
    assert memory.look((0.0, 0.0, 0.0), quat, image)
    assert not memory.look((0.0, 0.0, 0.0), quat, image)  # the camera is slower than the control loop
    assert memory.pictures == 1 and not memory.near.any()


def test_the_pads_beacon_is_not_something_to_bump_into():
    with_beacon, without = looked(beacon=(3.2, 3.0, 1.3), world=room()), looked(world=room())
    assert with_beacon.state((1.1, 0.0, -0.1)) == (True, False, False)  # just this side of it: open air
    assert not with_beacon.state((1.3, 0.0, -0.3))[1]  # where it hangs: nothing to keep clear of
    assert (with_beacon.near == without.near).all()  # the sketch has the floor and the walls in it, and no ball


def test_how_far_it_can_fly_stops_at_things_and_at_air_it_has_not_looked_at():
    memory = looked()
    free, why = memory.reach((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 4.0)
    assert free[0] == pytest.approx(1.4, abs=0.15) and why[0] == 1  # stopped half a metre short of the block
    free, why = memory.reach((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 4.0)
    assert free[0] < 0.3 and why[0] == 2  # behind it: it has not looked
    free, why = memory.reach((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 4.0, known=False)
    assert free[0] == pytest.approx(4.0) and why[0] == 0  # (asked only about what it has *seen* to be in the way)
    both, _ = memory.reach((0.0, 0.0, 0.0), [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)], 4.0)
    assert both[0] > 1.0 > both[1]  # many directions at once


def test_the_rangefinders_clear_the_air_under_its_feet_and_over_its_head():
    memory = Memory(Camera(), LENS, TILT)
    memory.feel((0.0, 0.0, 0.0), below=1.5, above=2.0, drop=DROP, reach=BODY)
    assert memory.state((0.0, 0.0, 1.5))[0] and memory.state((0.0, 0.0, -1.0))[0]
    assert not memory.state((0.0, 0.0, 2.3))[0] and not memory.state((0.0, 0.0, -1.7))[0]  # not beyond what they felt
    assert memory.state((0.15, 0.15, 1.0))[0]  # overhead the beam is as wide as the drone...
    assert not memory.state((0.25, 0.0, -1.0))[0]  # ...underneath it is narrow
    assert not memory.near.any()  # one reading of what is overhead is not believed, any more than one picture is


def test_what_the_rangefinder_over_its_head_touches_goes_into_the_sketch():
    """The camera cannot look up: this is how the drone learns what it has flown under."""
    memory = Memory(Camera(), LENS, TILT)
    for x in (0.0, 0.06, 0.12):  # flying along under something 70 cm over its head
        memory.feel((x, 0.0, 1.0), below=0.9, above=0.7, drop=DROP, reach=BODY)
    assert memory.hits[tuple(memory._cells(np.array([0.05, 0.0, 1.75]))[0])] >= Memory.BELIEVE
    assert not memory.state((0.05, 0.0, 1.75))[0]  # that cube is not empty air any more
    assert memory.state((0.05, 0.0, 1.5))[2]  # right under it is too close...
    assert memory.state((0.35, 0.0, 1.75))[1] and not memory.state((0.9, 0.0, 1.75))[1]  # ...and so is just beside it
    assert memory.state((0.05, 0.0, 1.0)) == (True, False, False)  # where the drone is flying is fine
    noted = int(memory.hits.sum())
    memory.feel((3.0, 0.0, 1.0), below=0.9, above=7.0, drop=DROP, reach=BODY)  # too far off to be worth a note
    assert int(memory.hits.sum()) == noted


def test_breadcrumbs_build_up_where_it_lingers_and_are_dropped_for_a_new_pad():
    memory = Memory(Camera(), LENS, TILT)
    spot = np.array([[1.0, 1.0, 1.0]])
    assert memory.crumbs(spot)[0] == 0.0
    for _ in range(30):
        memory.visit((1.0, 1.0, 1.0), 0.1)
    assert memory.crumbs(spot)[0] == pytest.approx(2.0)  # three seconds there
    assert memory.crumbs(np.array([[3.0, 1.0, 1.0]]))[0] == 0.0
    memory.forget_the_trail()
    assert memory.crumbs(spot)[0] == 0.0


def test_the_sketch_seen_from_above():
    tallest, seen = looked().plan_view()
    assert seen.any() and not seen.all()
    assert np.isfinite(tallest).any() and tallest[np.isfinite(tallest)].max() == pytest.approx(1.5, abs=0.8)


# ---------------------------------------------------------------- where it thinks it is
def test_it_keeps_track_of_where_it_is_by_adding_up_its_own_speed():
    ghost = Ghost(room(), (2.0, 3.0), (6.0, 3.0, 0.0))
    for _ in range(int(6.0 / DT)):
        ghost.tick()
    moved = ghost.p - ghost.start
    assert np.linalg.norm(moved) > 2.0
    assert ghost.finder.position == pytest.approx(moved, abs=0.1)  # (measured from where it started, not on any map)


def test_standing_still_the_flow_sensors_jitter_does_not_move_it():
    ghost = Ghost(room(), (2.0, 3.0), (6.0, 3.0, 0.0))
    s = ghost.senses()
    for _ in range(100):
        ghost.finder.step(Senses(s.quat, (0.3, -0.2, 0.0), s.camera, 0.0, s.above, 4, None), DT)
    assert ghost.finder.position == pytest.approx((0.0, 0.0, 0.0))


# ---------------------------------------------------------------- finding the way
def test_across_an_empty_room_it_takes_off_flies_over_and_lands_on_the_pad():
    ghost = Ghost(room(), (1.5, 1.5), (6.5, 4.5, 0.0))
    assert ghost.fly(25.0)
    assert ghost.said[:2] == ["taking off", "flying"] or ghost.said[:3] == ["taking off", "climbing", "flying"]
    assert "landing" in ghost.said and ghost.said[-1] in ("landing", "landed")
    assert max(z for _, _, z in ghost.track) < 2.5  # it has no reason to go high
    assert ghost.blind == 0


WALL_WITH_A_GAP = (3.9, 0.0, 0.0, 4.1, 4.4, 4.0)  # across the room from one side, floor to ceiling: 1.6 m left open
WALL = [(3.9, 0.0, 0.0, 4.1, 2.1, 4.0), (3.9, 3.9, 0.0, 4.1, 6.0, 4.0), (3.9, 2.1, 2.2, 4.1, 3.9, 4.0)]  # a doorway in it


@pytest.mark.parametrize("start, pad", [((1.5, 1.5), (6.5, 1.5, 0.0)), ((1.5, 3.0), (6.5, 2.0, 0.0)), ((6.5, 1.0), (1.5, 1.2, 0.0))])
def test_it_goes_round_a_wall_nobody_told_it_about(start, pad):
    ghost = Ghost(room(WALL_WITH_A_GAP), start, pad)
    assert ghost.fly(90.0), ghost.said[-6:]
    assert ghost.closest > BODY + 0.05  # and never brushed it
    assert ghost.blind == 0  # nor flew anywhere it had not looked first


@pytest.mark.parametrize("start, pad", [((1.5, 3.2), (6.5, 3.0, 0.0)), ((1.5, 1.0), (6.5, 5.0, 0.0)), ((6.8, 5.0), (1.2, 1.0, 0.0))])
def test_it_finds_the_doorway_in_a_wall_right_across_the_room(start, pad):
    ghost = Ghost(room(*WALL), start, pad)
    assert ghost.fly(120.0), ghost.said[-6:]
    through = [p for p in ghost.track if 3.9 < p[0] < 4.1]
    assert through and all(2.1 + BODY < y < 3.9 - BODY and z < 2.2 - HEAD for _, y, z in through)
    assert ghost.closest > BODY + 0.05 and ghost.blind == 0


def test_it_lands_on_a_pad_that_is_up_on_a_roof():
    block = (4.5, 2.0, 0.0, 6.5, 4.0, 1.2)
    ghost = Ghost(room(block), (1.5, 3.0), (5.5, 3.0, 1.2))
    assert ghost.fly(40.0), ghost.said[-6:]
    assert ghost.p[2] == pytest.approx(1.2 + DROP, abs=0.01)
    assert ghost.closest > BODY + 0.05


def test_a_pad_under_a_roof_it_lands_on_the_roof_notices_and_goes_in_underneath():
    slab = (4.5, 2.0, 2.0, 6.5, 4.0, 2.2)  # floating two metres up, with the pad on the floor below it
    ghost = Ghost(room(slab), (1.5, 3.0), (5.5, 3.0, 0.0))
    ghost.finder.CRUISE = 2.8  # (make it come in over the top, as it would for a pad it believed was up there)
    assert ghost.fly(120.0), ghost.said[-8:]
    assert ghost.finder.under  # it worked out that the pad was underneath
    assert "landed" in ghost.said[:-1]  # ...by landing on the slab first
    assert ghost.p[2] == pytest.approx(DROP, abs=0.01)


def test_a_pad_on_the_roof_over_its_head_it_comes_out_from_under_and_goes_over_the_top():
    slab = (4.5, 2.0, 2.0, 6.5, 4.0, 2.2)  # the same slab, but now the pad is on top and the drone starts underneath
    ghost = Ghost(room(slab), (5.0, 2.6, 1.0), (5.5, 3.0, 2.2))
    assert ghost.p[2] == pytest.approx(DROP)  # (on the floor, under the slab)
    was_beneath, landed = False, False
    while ghost.time < 60.0 and not landed:
        ghost.tick()
        was_beneath = was_beneath or ghost.finder.beneath
        landed = ghost.on_the_pad and ghost.finder.landing
    assert landed, ghost.said[-8:]
    assert was_beneath  # it worked out that the pad was on the thing over its head
    assert ghost.p[2] == pytest.approx(2.2 + DROP, abs=0.01)
    assert ghost.closest > BODY + 0.05 and ghost.blind == 0


def test_at_a_dead_end_it_turns_back_and_tries_the_other_end_of_the_wall():
    """The pad's direction leans towards the closed end of the wall: that is the way it tries first."""
    ghost = Ghost(room(WALL_WITH_A_GAP), (1.5, 2.0), (6.5, 1.0, 0.0))
    assert ghost.fly(60.0), ghost.said[-6:]
    assert ghost.finder._flipped  # it ran into the corner, and turned back
    ys = [y for _, y, _ in ghost.track]
    assert min(ys) < 1.0 and max(ys) > 4.4 + BODY  # down to the corner first, then back up and through the gap
    assert ghost.closest > BODY + 0.05 and ghost.blind == 0


def test_it_remembers_where_it_got_past_and_goes_straight_there_the_next_time():
    ghost = Ghost(room(WALL_WITH_A_GAP), (1.5, 2.0), (6.5, 1.0, 0.0))
    assert ghost.fly(60.0)
    first = ghost.time
    gates = [gate + ghost.start for gate in ghost.finder._gates]  # (its notes are measured from where it started)
    assert any(4.4 < y < 6.0 and abs(x - 4.0) < 1.0 for x, y, _ in gates)  # the gap in the wall is one of them
    ghost.finder.new_goal()
    ghost.pad = (1.5, 2.0, 0.0)  # back again
    before = len(ghost.track)
    assert ghost.fly(first + 60.0)
    assert not ghost.finder._flipped  # no dead end this time
    assert min(y for _, y, _ in ghost.track[before:]) > 0.9  # it did not go down to the corner again
    assert ghost.time - first < 0.8 * first  # ...and so it was quicker


def test_flying_high_it_comes_down_to_door_height_where_it_has_seen_a_doorway():
    """It takes off from a roof, so it meets the wall well above the doorway. The pad is off to one side."""
    block = (0.5, 2.0, 0.0, 2.0, 4.0, 2.0)
    ghost = Ghost(room(block, *WALL), (1.2, 3.0), (6.5, 5.0, 0.0))
    assert ghost.p[2] == pytest.approx(2.0 + DROP)
    assert ghost.fly(60.0), ghost.said[-6:]
    assert max(z for _, _, z in ghost.track) > 3.0  # it was up above the doorway (which is 2.2 m high)...
    through = [p for p in ghost.track if 3.9 < p[0] < 4.1]
    assert through and all(2.1 + BODY < y < 3.9 - BODY and z < 2.2 - HEAD for _, y, z in through)  # ...and came down for it
    assert ghost.closest > BODY + 0.05 and ghost.blind == 0


def test_a_pad_just_behind_a_wall_is_not_a_pad_to_come_down_on_from_this_side():
    """From high up, a pad close behind a wall looks "almost straight below". The wall says otherwise."""
    block = (0.5, 0.5, 0.0, 2.0, 2.5, 2.0)  # it takes off from a roof, so it reaches the wall three and a half metres up
    ghost = Ghost(room(block, WALL_WITH_A_GAP), (1.2, 1.5), (5.0, 1.5, 0.0))
    assert ghost.fly(60.0), ghost.said[-6:]
    assert ghost.said.count("landing") >= 2  # it began to come down, found the way shut, and went round instead
    in_front = [z for x, _, z in ghost.track if 2.3 < x < 3.9]
    assert min(in_front) > 1.2  # it did not sink to the floor in front of the wall
    assert ghost.closest > BODY + 0.05 and ghost.blind == 0


# A wall with a window in it (sill a metre up), and a second wall with a wide opening: small course 208 of the game.
WINDOW_WALL = [
    (2.28, 0.0, 0.0, 2.53, 0.72, 4.0), (2.28, 2.59, 0.0, 2.53, 6.0, 4.0),
    (2.28, 0.72, 2.80, 2.53, 2.59, 4.0), (2.28, 0.72, 0.0, 2.53, 2.59, 1.02),
]  # fmt: skip
OPEN_WALL = [(5.45, 0.0, 0.0, 5.70, 1.79, 4.0), (5.45, 4.70, 0.0, 5.70, 6.0, 4.0)]


def test_an_opening_it_can_see_a_little_to_one_side_it_simply_flies_through():
    """The pad's direction just misses the window. That is not a wall to feel its way round."""
    ghost = Ghost(room(*WINDOW_WALL, *OPEN_WALL), (1.2, 1.94), (6.75, 3.99, 0.0), yaw=math.pi)
    going_round = 0
    while ghost.time < 20.0 and not (ghost.on_the_pad and ghost.finder.landing):
        ghost.tick()
        going_round += ghost.finder.side != 0
    assert ghost.on_the_pad, ghost.said[-6:]
    assert going_round * DT < 0.5
    assert ghost.finder._dead == [] and ghost.blind == 0 and ghost.closest > BODY + 0.05


def test_it_finds_the_window_again_from_the_other_side_of_the_wall():
    ghost = Ghost(room(*WINDOW_WALL, *OPEN_WALL), (6.75, 3.99), (1.15, 4.88, 0.0), yaw=0.5)
    assert ghost.fly(60.0), ghost.said[-6:]
    assert ghost.finder._dead == [] and ghost.blind == 0 and ghost.closest > BODY + 0.05


def test_with_its_hand_on_nothing_it_lets_go_and_does_not_write_that_height_off():
    """Going round, it keeps one hand on the thing. If there is no thing, it must not circle for ever,
    and it must not decide "no way through at this height" after turning round on the spot."""
    ghost = Ghost(room(), (1.5, 3.0), (6.5, 3.0, 0.0))
    while ghost.p[2] < 1.3:
        ghost.tick()
    finder = ghost.finder
    finder.side, finder._wound, finder._last_way, finder._fresh = 1, 0.0, 0.0, False  # "something is on my left"...
    finder._onward, finder._met = np.array([1.0, 0.0]), 99.0  # ...and no way on is good enough to let go for
    finder._round_from, finder._round_reach = finder.position[:2].copy(), 0.0
    began = ghost.time
    while finder.side and ghost.time < began + 30.0:
        ghost.tick()
    assert finder.side == 0 and ghost.time - began < 10.0
    assert finder._dead == []
    assert ghost.fly(60.0)


@pytest.mark.parametrize("start,yaw", [((4.28, 2.7), 0.0), ((3.7, 2.12), -0.5 * math.pi)])
def test_over_the_edge_of_a_roof_with_the_pad_straight_down_it_does_not_touch_down_to_find_out(start, yaw):
    """A pad is never put that near the edge of a roof: it must be underneath. (Standing on an edge is how drones are lost.)"""
    slab = (3.0, 2.0, 2.2, 4.4, 3.4, 2.45)
    ghost = Ghost(room(slab), start, (start[0], start[1], 0.0), yaw=yaw)  # 12 cm from the edge, looking out over it
    stood_on_the_roof_again = False
    knew = False
    while ghost.time < 60.0 and not (ghost.on_the_pad and ghost.finder.landing):
        ghost.tick()
        stood_on_the_roof_again |= ghost.standing and ghost.time > 1.5 and ghost.p[2] > 2.0
        knew |= ghost.finder.under
    assert ghost.on_the_pad, ghost.said[-6:]
    assert knew and not stood_on_the_roof_again
    assert ghost.closest > BODY + 0.05 and ghost.blind == 0


def test_a_drone_smaller_than_the_sketchs_cubes_still_keeps_a_cube_from_the_edge_of_a_roof(monkeypatch):
    """In a room made smaller for it (the game's huge room) the drone is a third of a cube across.

    Asked only about its own width, the sketch said "level" until the drone was past the edge of a roof,
    and it put down with a foot over the drop: that is how drones were lost there. It asks about a cube
    to each side at the least. Here the pad is on the floor, 3 cm past the edge of a block, so the block
    is what is underneath when the pad is "straight down": wherever it does put down on the block, it is
    not at the edge. (As it was: 10 cm from the edge. Now: 23 cm.)
    """
    block = (3.0, 2.0, 0.0, 4.4, 3.4, 2.0)
    ghost = Ghost(room(block), (1.5, 2.7), (4.43, 2.7, 0.0))
    ghost.finder.body = BODY / 4.0
    asked = []
    looked = Memory.level_under
    monkeypatch.setattr(Memory, "level_under", lambda self, at, down, reach: asked.append(reach) or looked(self, at, down, reach))
    stood, nearest = 0, math.inf
    while ghost.time < 45.0:
        ghost.tick()
        if ghost.standing and ghost.time > 1.5 and ghost.p[2] > 0.5:  # standing on the block
            stood += 1
            x, y = ghost.p[0], ghost.p[1]
            nearest = min(nearest, x - block[0], block[3] - x, y - block[1], block[4] - y)
    assert asked and min(asked) == pytest.approx(Memory.CELL)  # (a life-size drone asks about its own width: wider than a cube)
    assert stood > 0 and nearest > Memory.CELL - 0.02


# ---------------------------------------------------------------- its own trail, back to where it started
def test_going_back_where_it_came_from_it_follows_its_own_trail():
    """Out: round a wall it knew nothing about. Back: along the way it came, with no feeling its way at all."""
    ghost = Ghost(room(WALL_WITH_A_GAP), (1.5, 2.0), (6.5, 1.0, 0.0))
    ghost.finder.mark_home()  # "I shall want to get back here"
    assert ghost.fly(60.0)
    out = ghost.time
    trail = np.array(ghost.finder._trail) + ghost.start
    assert len(trail) > 8 and np.allclose(trail[0], ghost.start, atol=0.05)
    assert np.all(np.linalg.norm(np.diff(trail, axis=0), axis=1) < 1.0)  # a point every half metre or so
    ghost.pad = (1.5, 2.0, 0.0)
    ghost.finder.new_goal(back=True)
    going_round = on_the_trail = 0
    while ghost.time < out + 60.0 and not (ghost.on_the_pad and ghost.finder.landing):
        ghost.tick()
        going_round += ghost.finder.side != 0
        on_the_trail += ghost.finder._retrace
    assert ghost.on_the_pad, ghost.said[-6:]
    assert on_the_trail * DT > 3.0 and going_round * DT < 1.0
    assert ghost.time - out < 0.6 * out  # much quicker than finding the way was
    assert ghost.blind == 0 and ghost.closest > BODY + 0.05


def test_the_trail_is_only_followed_when_it_is_told_it_is_going_back(monkeypatch):
    ghost = Ghost(room(WALL_WITH_A_GAP), (1.5, 2.0), (6.5, 1.0, 0.0))
    ghost.finder.mark_home()
    assert ghost.fly(60.0)
    ghost.finder.new_goal()  # a new pad: nothing to do with where it has been
    assert not ghost.finder._retrace
    ghost.finder.new_goal(back=True)
    assert ghost.finder._retrace
    monkeypatch.setattr(Wayfinder, "RETRACE", False)  # (and it can be told never to)
    ghost.finder.new_goal(back=True)
    assert not ghost.finder._retrace
    fresh = Ghost(room(), (1.5, 2.0), (6.5, 1.0, 0.0))
    fresh.finder.new_goal(back=True)  # it has never been told "remember this place": no trail to follow
    assert not fresh.finder._retrace and fresh.finder._trail == []


def test_a_loop_in_the_trail_is_forgotten():
    """Out along a street, round a block and back to the street: the way home is the street, not the block."""
    finder = Ghost(room(), (1.0, 1.0), (6.0, 5.0, 0.0)).finder
    finder.mark_home()
    street = [(x, 0.0) for x in np.arange(0.5, 4.01, 0.5)]
    block = [(4.0, y) for y in np.arange(0.5, 2.01, 0.5)] + [(x, 2.0) for x in np.arange(3.5, 1.99, -0.5)]
    block += [(2.0, y) for y in np.arange(1.5, 0.49, -0.5)]  # ...and it is coming back to the street at x = 2
    for x, y in street + block:
        finder.position = np.array([x, y, 0.0])
        finder._lay_trail()
    trail = np.array(finder._trail)
    assert len(trail) == 6 and trail[:, 0].max() <= 2.01  # the far end of the street and the block are gone
    assert np.all(np.abs(trail[:-1, 1]) < 0.01) and np.allclose(trail[-1], (2.0, 0.5, 0.0))
    for x in (2.5, 3.0):  # and it goes on from there
        finder.position = np.array([x, 0.0, 0.0])
        finder._lay_trail()
    assert np.allclose(finder._trail[-1], (3.0, 0.0, 0.0)) and len(finder._trail) <= 8


def test_the_last_hands_breadth_of_a_landing_is_a_commitment():
    """Just over the pad, a small drift swings the pad's direction a long way. It must not hang there lining up again."""
    ghost = Ghost(room(), (1.5, 3.0), (5.0, 3.0, 0.0))
    steer = None
    while ghost.time < 40.0:
        steer = ghost.tick()
        if ghost.finder.landing and steer.land and ghost.p[2] - DROP < 0.12:
            break
    assert steer is not None and steer.land and ghost.p[2] - DROP < 0.12
    ghost.p[:2] += (0.3, 0.1)  # a gust, or a bounce: it is now well off the middle, and a few centimetres up
    for _ in range(3):
        assert ghost.tick().land  # still going down
    while ghost.time < 45.0 and not ghost.standing:
        ghost.tick()
    assert ghost.standing and ghost.on_the_pad


def test_going_round_something_in_the_open_it_does_not_stand_and_spin():
    """With open air all round, feeling for the wall again before it has moved would turn it round and round."""
    ghost = Ghost(room(WALL_WITH_A_GAP), (1.5, 1.5), (6.5, 1.5, 0.0))
    still, longest, last = 0.0, 0.0, None
    while ghost.time < 60.0 and not (ghost.on_the_pad and ghost.finder.landing):
        steer = ghost.tick()
        moving = math.hypot(steer.velocity[0], steer.velocity[1]) > 0.05 or abs(steer.velocity[2]) > 0.05
        still = 0.0 if moving or steer.doing in ("landing", "landed", "taking off") else still + DT
        longest = max(longest, still)
    assert ghost.on_the_pad
    assert longest < 3.0  # (turning to face a new way takes a second or two; it never dithers longer than that)


def test_boxed_in_it_turns_round_to_look_rather_than_fly_blind():
    """Facing into a corner with the pad behind it: it has seen nothing that way, so first it looks."""
    ghost = Ghost(room(), (1.0, 1.0), (7.0, 5.0, 0.0), yaw=math.radians(-135.0))
    for _ in range(int(4.0 / DT)):
        ghost.tick()
    assert ghost.blind == 0
    assert ghost.fly(40.0)


def test_a_new_pad_drops_the_breadcrumbs_but_keeps_the_sketch():
    ghost = Ghost(room(WALL_WITH_A_GAP), (1.5, 1.5), (6.5, 1.5, 0.0))
    assert ghost.fly(90.0)
    seen, crumbs = int(ghost.finder.memory.empty.sum()), float(ghost.finder.memory.trail.sum())
    assert seen > 1000 and crumbs > 1.0
    ghost.finder.new_goal()
    assert ghost.finder.memory.trail.sum() == 0.0 and int(ghost.finder.memory.empty.sum()) == seen
    assert not ghost.finder.landing and ghost.finder.choice is None
    ghost.pad = (1.5, 1.5, 0.0)  # and back again, knowing the wall this time
    start = ghost.time
    assert ghost.fly(start + 60.0)


def test_for_drone_measures_the_drone_it_is_given():
    from env import DroneEnv

    env = DroneEnv()
    env.reset(seed=0)
    finder = Wayfinder.for_drone(env)
    assert finder.drop == pytest.approx(env.dyn.foot_drop) and finder.body == pytest.approx(env.dyn.airframe.radius)
    assert finder.memory.camera is env.sensors.camera
    env.close()


def test_held_off_the_pad_by_a_beam_beside_it_it_goes_in_from_the_side():
    """A pad on the floor, 7 cm beside a beam two metres up, and the drone arrives from above (found by the
    second round of reviewers on course 112, where the charging station is beside such a beam). The pad is
    straight below and the beam is just under one propeller: it may not go down. It used to give up, fly off
    and come back the same way, again and again. Now three seconds of that are enough: the pad is underneath."""
    world = room((0.6, 2.6, 0.0, 1.4, 3.4, 2.6), (3.0, 3.07, 2.07, 7.5, 3.37, 2.37))
    drone = Ghost(world, (1.0, 3.0), (5.0, 3.0, 0.0))  # it sets off from the top of a block 2.6 m high
    assert drone.fly(25.0), f"not down after {drone.time:.0f} s"  # (it took 32 s)
    assert drone.finder.under and drone.closest > 0.1 and not drone.blind


def test_standing_on_the_charging_station_again_it_puts_its_height_right():
    """Found in a 30-minute game with no map: the height it adds up from the flow sensor crept half a metre in
    twenty minutes. The floor it remembered from before then seemed to be "something just below" it over the
    charging station, it was kept off, and the battery ran out. The station does not move: standing on it
    again, it takes its height to be what it was the first time."""
    finder = Wayfinder(Camera(), LENS, TILT, drop=DROP, reach=BODY)
    finder.position = np.array([1.0, 2.0, 0.3])
    finder.mark_home()  # the first time it stands there: this is how high the station is, by its reckoning
    assert finder.position.tolist() == [1.0, 2.0, 0.3]
    finder.position = np.array([1.2, 1.9, -0.15])  # back after twenty minutes: nearly half a metre out
    finder.mark_home()
    assert finder.position.tolist() == [1.2, 1.9, 0.3]  # the height is put right, and nothing else is touched
    assert [point.tolist() for point in finder._trail] == [[1.2, 1.9, 0.3]]  # and its trail starts from there
    finder.new_goal()
    finder.position = np.array([1.1, 2.1, 0.6])
    finder.mark_home()  # (it is the same station whatever it has been sent to do since)
    assert finder.position[2] == 0.3
