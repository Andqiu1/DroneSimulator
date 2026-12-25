"""Following a path: turning a planned route into something a pilot can fly.

The pilots in this project (the PID controller and the neural network) know
one trick: fly to a waypoint and stop there. To make one follow a whole path,
the waypoint is turned into a *carrot*: a point that keeps moving along the
path, always a little ahead of the drone, like a carrot on a stick. The pilot
chases it and never quite catches it, until the carrot reaches the end of the
path and waits there. Then the pilot does its usual trick and stops dead on it.

    PathFollower   moves the carrot along one path
    Navigator      plans the path (env/pathfinder.py), follows it, and plans
                   again if the way turns out to be blocked
    new_mission    builds a seeded course, puts the drone at one end and the
                   goal at the other, and hands back a Navigator ready to go

Two details matter:

* **Corners.** If the carrot ran on round a corner while the drone was still
  short of it, the drone would cut the corner, straight through whatever the
  path was avoiding. So the carrot waits at each corner until the drone is
  nearly there.
* **Only sensor readings.** The drone's position comes from its position fix
  (noisy by a centimetre or two), never from the simulator's true state.
"""

from __future__ import annotations

import math

import numpy as np

from env import terrain
from env.pathfinder import Map, Point, path_length
from env.world import World


class PathFollower:
    def __init__(self, path: list[Point], lookahead: float = 1.5, corner: float = 0.5, arrive: float = 0.15):
        if len(path) < 1:
            raise ValueError("a path needs at least one point")
        self.path = [tuple(float(c) for c in p) for p in path]
        self.lookahead = lookahead  # m: how far ahead of the drone the carrot runs
        self.corner = corner  # m: how close the drone must be to a corner before the carrot goes round it
        self.arrive = arrive  # m: "there" means this close to the end of the path
        # Distance along the path at which each of its points sits.
        self.marks = [0.0]
        for a, b in zip(self.path, self.path[1:]):
            self.marks.append(self.marks[-1] + math.dist(a, b))
        self.length = self.marks[-1]
        self.along = 0.0  # m: how far along the path the drone has got (never goes backwards)
        self.carrot = self.path[0]
        self.off_path = 0.0  # m: how far the drone is from the path right now
        self.arrived = False

    @property
    def goal(self) -> Point:
        return self.path[-1]

    @property
    def remaining(self) -> float:
        """Metres of path still to fly."""
        return self.length - self.along

    def point_at(self, along: float) -> Point:
        """The point this many metres along the path."""
        along = min(max(along, 0.0), self.length)
        for i in range(len(self.path) - 1):
            if along <= self.marks[i + 1] and self.marks[i + 1] > self.marks[i]:
                t = (along - self.marks[i]) / (self.marks[i + 1] - self.marks[i])
                a, b = self.path[i], self.path[i + 1]
                return tuple(a[k] + t * (b[k] - a[k]) for k in range(3))
        return self.path[-1]

    def update(self, position) -> Point:
        """Tell the follower where the drone is. Returns where the carrot is now."""
        # Where on the path is the drone? Look only a little way ahead of
        # where it was last time, so that a path which doubles back on itself
        # cannot make it skip a whole loop.
        best, best_gap = self.along, math.inf
        reach = self.along + self.lookahead + 0.5
        for i in range(len(self.path) - 1):
            if self.marks[i + 1] < self.along or self.marks[i] > reach:
                continue
            a, b = self.path[i], self.path[i + 1]
            leg = self.marks[i + 1] - self.marks[i]
            if leg <= 0.0:
                continue
            t = sum((position[k] - a[k]) * (b[k] - a[k]) for k in range(3)) / (leg * leg)
            low = (self.along - self.marks[i]) / leg  # no going backwards
            high = (reach - self.marks[i]) / leg
            t = min(max(t, max(0.0, low)), min(1.0, high))
            nearest = tuple(a[k] + t * (b[k] - a[k]) for k in range(3))
            gap = math.dist(position, nearest)
            if gap < best_gap - 1e-9:
                best, best_gap = self.marks[i] + t * leg, gap
        if best_gap < math.inf:
            self.along, self.off_path = best, best_gap
        else:  # a path with a single point
            self.off_path = math.dist(position, self.path[0])

        # The carrot runs `lookahead` ahead, but stops at the next corner until
        # the drone is within `corner` of it.
        ahead = self.along + self.lookahead
        for mark in self.marks[1:-1]:
            if mark - self.along >= self.corner:
                ahead = min(ahead, mark)
                break
        self.carrot = self.point_at(ahead)
        self.arrived = math.dist(position, self.goal) <= self.arrive and self.remaining <= self.arrive
        return self.carrot


class Navigator:
    """Gets a drone from where it is to a goal: plans a path, then leads the pilot along it.

        navigator = Navigator(env)            # knows the whole course in advance
        navigator.go_to(goal)
        every step:  navigator.update()       # moves env's waypoint; then let the pilot act

    With ``course`` given, it uses that map instead (one being built from the
    camera, say), and ``update`` plans again whenever the path ahead has
    turned out to be blocked.
    """

    def __init__(self, env, course: Map | None = None, margin: float = 0.5, cell: float = 0.25, **follow):
        self.env = env
        self.course = course or Map.of_world(env.world, cell, margin)
        self.follow = follow  # lookahead / corner / arrive for the PathFollower
        self.goal: Point | None = None
        self.follower: PathFollower | None = None
        self.plans = 0  # how many times a path has been planned for the present goal
        self.stuck = False  # True when there is no way to the goal on the present map

    @property
    def path(self) -> list[Point]:
        return self.follower.path if self.follower else []

    @property
    def arrived(self) -> bool:
        return bool(self.follower and self.follower.arrived)

    def position(self) -> Point:
        """Where the sensors say the drone is (waypoint minus the measured vector to it)."""
        way, to_way = self.env.waypoint, self.env.readings.to_waypoint
        return tuple(w - t for w, t in zip(way, to_way))

    def go_to(self, goal) -> bool:
        """Plan a path to ``goal`` from where the drone is now. False if there is no way."""
        self.goal = tuple(float(c) for c in goal)
        self.plans = 0
        return self.replan()

    def replan(self) -> bool:
        here = self.position()
        path = self.course.find_path(here, self.goal)
        self.plans += 1
        self.stuck = path is None
        if path is None:
            # No way through (yet): hold position where we are.
            self.follower = PathFollower([here], **self.follow)
            self.env.set_waypoint(*here)
            return False
        self.follower = PathFollower(path, **self.follow)
        self.env.set_waypoint(*self.follower.update(here))
        return True

    def blocked_ahead(self) -> bool:
        """Does the path still to be flown run through anything the map now says is solid?

        The two ends of a path may sit inside the safety margin on purpose (a
        drone standing on the floor, a goal close to the ground), so points
        that close to either end are not counted. Nor is a path that only
        clips the very corner of a blocked cell: it takes two blocked points
        in a row (half a cell apart) to count.
        """
        f = self.follower
        if f is None or len(f.path) < 2:
            return False
        course = self.course
        slack = course.margin + course.cell
        along, in_a_row = f.along, 0
        while along < f.length:
            point = f.point_at(along)
            if not course.is_free(point) and min(math.dist(point, f.path[0]), math.dist(point, f.goal)) > slack:
                in_a_row += 1
                if in_a_row == 2:
                    return True
            else:
                in_a_row = 0
            along += 0.5 * course.cell
        return False

    def update(self) -> Point:
        """Call once per step, before the pilot acts. Moves the waypoint; returns it."""
        if self.goal is None:
            return self.env.waypoint
        if self.stuck or self.blocked_ahead():
            self.replan()
        carrot = self.follower.update(self.position())
        self.env.set_waypoint(*carrot)
        return carrot


def new_mission(env, seed: int, style: str = "any", cell: float = 0.25, margin: float = 0.5, **follow) -> Navigator:
    """Start a mission: cross course number ``seed`` from one end of the room to the other.

    The seed decides everything: the course (see env/terrain.py), where the
    drone starts and where it has to go. So mission 7 is the same mission
    every time, for every pilot.

    The drone starts hovering, still and level, facing the far end. The
    environment is reset here, and the Navigator that comes back has already
    planned the way; call its ``update()`` before every step.
    """
    rng = np.random.default_rng(seed)
    width, depth, height = env.world.size
    scratch = World(env.world.size)
    for _ in range(50):  # (nearly always the first try; the seed still decides which try it is)
        near = (rng.uniform(0.8, 1.4), rng.uniform(0.8, depth - 0.8), rng.uniform(0.8, 1.6))
        far = (width - rng.uniform(0.8, 1.4), rng.uniform(0.8, depth - 0.8), rng.uniform(0.8, min(2.4, height - 0.8)))
        start, goal = (near, far) if rng.uniform() < 0.5 else (far, near)
        start, goal = tuple(float(c) for c in start), tuple(float(c) for c in goal)
        built = terrain.generate(
            scratch, rng, style, env.config.num_obstacles, keep_out=[(*start, 0.9), (*goal, 0.9)]
        )
        course = Map.of_world(scratch, cell, margin)
        if course.find_path(start, goal) is not None:
            break
    else:
        raise RuntimeError(f"no crossable course found for seed {seed}")

    facing = math.atan2(goal[1] - start[1], goal[0] - start[0])
    still = dict(velocity=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), euler=(0.0, 0.0, facing))
    boxes = [tuple(box) for box in scratch.obstacles.tolist()]
    env.reset(seed=seed, options=dict(still, position=start, target=goal, obstacles=boxes))
    env.terrain_built = built
    navigator = Navigator(env, course=course, **follow)
    navigator.go_to(goal)
    return navigator


__all__ = ["Navigator", "PathFollower", "new_mission", "path_length"]
