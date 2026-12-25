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
from env.drone_env import LOOK_ROUND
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
        self.carrot_along = 0.0  # m: how far along the path the carrot is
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
        self.carrot_along = min(ahead, self.length)
        self.carrot = self.point_at(ahead)
        self.arrived = math.dist(position, self.goal) <= self.arrive and self.remaining <= self.arrive
        return self.carrot


class Navigator:
    """Gets a drone from where it is to a goal: plans a path, then leads the pilot along it.

        navigator = Navigator(env)            # knows the whole course in advance
        navigator.go_to(goal)
        every step:  navigator.update()       # moves env's waypoint; then let the pilot act

    With ``course`` given, it uses that map instead, and ``update`` plans
    again whenever the path ahead has turned out to be blocked.

    With ``mapper`` given (env/perception_mapper.py), the drone does not know
    the course at all, and has to explore. Every step the camera's picture is
    added to the mapper's map, and the path is planned on what has been seen
    so far. An explorer is careful:

    * it only flies into space it has looked at. The carrot waits at the edge
      of what has been seen while the nose (and so the camera) points along
      the path (``heading()`` says where; the pilot has to turn that way);
    * if there is no way to the goal yet, it flies to the nearest spot it can
      reach, and turns right round there to look at everything;
    * if that does not help, it climbs to the highest spot it can reach (the
      camera sees further up from higher up) and looks round from there;
    * and if nothing helps, it gives up and hovers where it is (``gave_up``),
      rather than fly somewhere it cannot see.
    """

    REPLAN_EVERY = 0.3  # s: while looking for a way, plan again at most this often
    WORTH_A_LOOK = 20  # newly seen cubes that make it worth planning again
    PATIENCE = 2.0  # s: how long to wait at the edge of unseen space before going another way
    SCAN_AHEAD = LOOK_ROUND  # rad: while turning to look round, aim this far ahead of the nose
    CLIMBS = 6  # how many times it may try from "the highest spot it can reach"

    def __init__(self, env, course: Map | None = None, mapper=None, margin: float = 0.5, cell: float = 0.25, **follow):
        self.env = env
        self.mapper = mapper
        self.course = mapper.course if mapper else (course or Map.of_world(env.world, cell, margin))
        self.follow = follow  # lookahead / corner / arrive for the PathFollower
        self.goal: Point | None = None
        self.follower: PathFollower | None = None
        self.plans = 0  # how many times a path has been planned for the present goal
        self.stuck = False  # True when there is no way to the goal on the present map
        self.partial = False  # the present path ends short of the goal: it leads to a better place to look from
        self.gave_up = False  # an explorer that has run out of safe things to try
        self.waited = 0  # how many times it gave up waiting to see into some space, and went another way
        self._planned_at = 0.0
        self._seen_at_plan = 0
        self._scanned = 0.0  # rad turned so far while looking round
        self._yaw = None
        self._climbs = 0
        self._aim = "nearest"  # what the present path makes for when it cannot reach the goal: "nearest" or "highest"
        self._tried: list[Point] = []  # spots it has already looked right round from
        self._held_at, self._held_since = None, 0.0
        self._look_at: Point | None = None

    @property
    def path(self) -> list[Point]:
        return self.follower.path if self.follower else []

    @property
    def arrived(self) -> bool:
        """At the goal (and not merely at the end of a path that stops short of it)."""
        return bool(self.follower and self.follower.arrived and not self.stuck and not self.partial)

    def position(self) -> Point:
        """Where the sensors say the drone is (waypoint minus the measured vector to it)."""
        way, to_way = self.env.waypoint, self.env.readings.to_waypoint
        return tuple(w - t for w, t in zip(way, to_way))

    def go_to(self, goal) -> bool:
        """Plan a path to ``goal`` from where the drone is now. False if there is no way."""
        self.goal = tuple(float(c) for c in goal)
        self.plans = self.waited = self._climbs = 0
        self.gave_up = False
        self._scanned, self._tried = 0.0, []
        if self.mapper:
            self.mapper.look(self.env.readings, self.position())  # an explorer looks before it plans
        return self.replan()

    def replan(self, otherwise: str = "nearest", only_whole: bool = False) -> bool:
        """Plan again from where the drone is. True if the new path goes all the way to the goal.

        An explorer that finds no way makes for somewhere else instead
        (``otherwise``: the "nearest" spot to the goal it can reach, or the
        "highest"), unless ``only_whole`` says to carry on as it was.
        """
        here = self.position()
        path = self.course.find_path(here, self.goal, otherwise=otherwise if self.mapper else None)
        self.plans += 1
        self._planned_at = self.env.steps * self.env.dt
        self._seen_at_plan = self.mapper.seen_cells if self.mapper else 0
        whole = path is not None and math.dist(path[-1], self.goal) < 1e-9
        if only_whole and not whole:
            return False
        self._held_at = None
        self._aim = otherwise
        self.partial = path is not None and not whole
        # Stuck: no way at all, or the best that can be done is to stay put.
        if path is None or (self.partial and math.dist(path[-1], here) < 0.3):
            self._hold(here)
            return False
        self.stuck = False
        self._scanned = 0.0
        self.follower = PathFollower(path, **self.follow)
        self.env.set_waypoint(*self.follower.update(here))
        return whole

    def _hold(self, here: Point) -> None:
        """Nowhere to go for now: stay here. (An explorer turns on the spot meanwhile, to look round.)"""
        self.stuck, self.partial = True, False
        self.follower = PathFollower([here], **self.follow)
        self.env.set_waypoint(*here)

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

    def heading(self) -> float | None:
        """The compass bearing (rad) the nose should point along, so that the camera sees what is coming.

        Normally that is the bearing of the path ahead. An explorer with
        nowhere to go turns steadily round instead, to look at everything.
        None when there is nothing to turn for.
        """
        if self.follower is None or self.gave_up:
            return None
        if self.stuck and self.mapper:
            return self.env.readings.euler[2] + self.SCAN_AHEAD
        here, ahead = self.position(), self._look_at or self.follower.carrot
        dx, dy = ahead[0] - here[0], ahead[1] - here[1]
        return math.atan2(dy, dx) if math.hypot(dx, dy) > (0.15 if self.mapper else 0.4) else None

    def update(self) -> Point:
        """Call once per step, before the pilot acts. Moves the waypoint; returns it."""
        if self.goal is None:
            return self.env.waypoint
        here = self.position()
        if self.mapper is None:
            if self.stuck or self.blocked_ahead():
                self.replan()
            carrot = self.follower.update(here)
        else:
            carrot = self._explore(here)
        self.env.set_waypoint(*carrot)
        return carrot

    # ------------------------------------------------------------------ exploring
    def _explore(self, here: Point) -> Point:
        """One step of finding the way through a course nobody described. Returns the carrot."""
        mapper, now = self.mapper, self.env.steps * self.env.dt
        found_something = mapper.look(self.env.readings, here)
        yaw = self.env.readings.euler[2]
        if self.stuck and self._yaw is not None:
            # Count how far it has turned while looking round: to the left, the
            # way heading() asks. (Signed, so that a heading reading that only
            # jitters to and fro does not add up to "turned right round".)
            self._scanned += math.atan2(math.sin(yaw - self._yaw), math.cos(yaw - self._yaw))
        self._yaw = yaw

        if self.gave_up:
            return self.follower.update(here)
        # Is there more to go on than when the present path was planned?
        learned = found_something or mapper.seen_cells - self._seen_at_plan >= self.WORTH_A_LOOK
        learned = learned and now - self._planned_at >= self.REPLAN_EVERY
        if self.blocked_ahead():
            self.replan(self._aim)
        elif self.stuck:  # turning on the spot, looking round
            if learned:
                # After a climb, finish looking round unless a way right to the goal turns up.
                self.replan("nearest", only_whole=self._aim == "highest")
            elif self._scanned > 2.0 * math.pi + self.SCAN_AHEAD:
                self._after_looking_round(here)
        elif self.partial:  # on the way to a better place to look from
            if self.follower.arrived:
                if self._aim == "highest":
                    self._hold(here)  # at the top: look round from up here
                    self._scanned = 0.0
                else:
                    self.replan("nearest")
            elif learned:
                self.replan(self._aim)

        f = self.follower
        carrot = f.update(here)
        self._look_at = f.point_at(f.along + f.lookahead)
        # The carrot may not go into space nobody has looked at: hold it one cube short.
        edge = self._edge_of_the_seen(f)
        if edge is None:
            self._held_at = None
            return carrot
        hold = max(f.along, edge - self.course.cell)
        if hold < f.carrot_along:
            carrot = f.point_at(hold)
        self._look_at = f.point_at(edge + self.course.cell)
        if self._held_at is None or abs(edge - self._held_at) > 1e-6:
            self._held_at, self._held_since = edge, now
        if now - self._held_since > self.PATIENCE:
            # Waiting too long for a look that never comes? Rule that way out and go another.
            self.waited += 1
            along = edge
            while along <= min(f.length, edge + 0.75):
                if self._unseen(f.point_at(along)):
                    i, j, k = self.course.cell_of(f.point_at(along))
                    self.course.blocked[i + 1, j + 1, k + 1] = True
                along += 0.5 * self.course.cell
            self.course._cost = None
            self.replan(self._aim)
            carrot = self.follower.update(here)
        return carrot

    def _unseen(self, point) -> bool:
        i, j, k = self.course.cell_of(point)
        return bool(self.course.unseen[i + 1, j + 1, k + 1])

    def _edge_of_the_seen(self, f: PathFollower) -> float | None:
        """How far along the path the first unseen cube is, looking a little past the carrot. None: all seen."""
        along, last = f.along, min(f.length, f.along + f.lookahead + self.course.cell)
        while along <= last + 1e-9:
            if self._unseen(f.point_at(along)):
                return along
            along += 0.5 * self.course.cell
        return None

    def _after_looking_round(self, here: Point) -> None:
        """It has turned right round on the spot and still sees no way to the goal. What next?"""
        self._scanned = 0.0
        self._tried.append(here)
        if self._aim == "highest":
            # That was from the top of a climb. Can it get anywhere new, nearer the goal, with what it saw?
            if self.replan("nearest"):
                return
            if not self.stuck and all(math.dist(self.follower.goal, spot) > 0.5 for spot in self._tried):
                return
        # Climb: from higher up the camera sees further up.
        self._climbs += 1
        if self.replan("highest"):
            return
        not_much_higher = self.follower.goal[2] - here[2] < 2.0 * self.course.cell
        if self.stuck or not_much_higher or self._climbs > self.CLIMBS:
            self._give_up(here)

    def _give_up(self, here: Point) -> None:
        self._hold(here)
        self.gave_up = True


def new_mission(
    env, seed: int, style: str = "any", explore: bool = False, cell: float = 0.25, margin: float = 0.5, **follow
) -> Navigator:
    """Start a mission: cross course number ``seed`` from one end of the room to the other.

    With ``explore``, the drone is not told what the course looks like. It
    starts with an empty map and fills it in from its camera as it flies
    (env/perception_mapper.py), planning again each time the way is blocked.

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
    if explore:
        from env.perception_mapper import Mapper

        follow.setdefault("lookahead", 1.0)  # slower: it has to see things before it reaches them
        follow.setdefault("corner", 0.35)  # and tighter round corners: there may be more there than it knows
        navigator = Navigator(env, mapper=Mapper(env, cell, margin), **follow)
        navigator.mapper.look(env.readings)
    else:
        navigator = Navigator(env, course=course, **follow)
    navigator.go_to(goal)
    return navigator


__all__ = ["Navigator", "PathFollower", "new_mission", "path_length"]
