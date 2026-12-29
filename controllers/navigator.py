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
    LandingApproach  brings the drone over a spot on the floor, then tells it to land
    Rounds         keeps the drone at work, and sends it to the charging station
                   whenever its battery is low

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
    def __init__(
        self, path: list[Point], lookahead: float = 1.5, corner: float = 0.5, arrive: float = 0.15, first_corner: float | None = None
    ):
        if len(path) < 1:
            raise ValueError("a path needs at least one point")
        self.path = [tuple(float(c) for c in p) for p in path]
        self.lookahead = lookahead  # m: how far ahead of the drone the carrot runs
        self.corner = corner  # m: how close the drone must be to a corner before the carrot goes round it
        self.first_corner = corner if first_corner is None else first_corner  # m: ...and to the first one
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
        for i, mark in enumerate(self.marks[1:-1]):
            if mark - self.along >= (self.corner if i else self.first_corner):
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
    * if it can get no higher, it goes somewhere else for a look: to the spot
      it can reach from which the camera would see most of the cubes that are
      keeping it down (the camera cannot look up, so what is just overhead
      has to be looked at from across the room). If no spot has such a view,
      it goes back the way it came, to the last place it was that the map no
      longer lets it plan a way to, and looks round from there;
    * and if nothing helps, it gives up and hovers where it is (``gave_up``),
      rather than fly somewhere it cannot see.
    """

    REPLAN_EVERY = 0.3  # s: while looking for a way, plan again at most this often
    WORTH_A_LOOK = 20  # newly seen cubes that make it worth planning again
    PATIENCE = 2.0  # s: how long to wait at the edge of unseen space before going another way
    SCAN_AHEAD = LOOK_ROUND  # rad: while turning to look round, aim this far ahead of the nose
    CLIMBS = 6  # how many times it may try from "the highest spot it can reach"
    LOOKS = 8  # how many times it may go somewhere else for a look, before it gives up
    # How far up the camera sees for each metre away: the top of its picture is 20 degrees above level.
    # (How far away it sees is the mapper's ``max_range``.)
    SEES_UP = 0.34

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
        # What the present path makes for when it cannot reach the goal: the "nearest" spot to it,
        # the "highest", or somewhere "elsewhere" to look from.
        self._aim = "nearest"
        self._looks = 0  # how many times it has gone somewhere else for a look
        self._elsewhere: Point | None = None  # ...and where to, this time
        self._track: list[Point] = []  # where it has been, on the way to the present goal
        self._retracing = False  # going back the way it came (the present path is part of the track, backwards)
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
        self.plans = self.waited = self._climbs = self._looks = 0
        self.gave_up = False
        self._scanned, self._tried = 0.0, []
        self._track, self._retracing = [], False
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
        if otherwise == "elsewhere":  # on its way to look from somewhere else: carry on there
            path = self.course.find_path(here, self._elsewhere)
        else:
            path = self.course.find_path(here, self.goal, otherwise=otherwise if self.mapper else None)
        self.plans += 1
        self._planned_at = self.env.steps * self.env.dt
        self._seen_at_plan = self.mapper.seen_cells if self.mapper else 0
        whole = path is not None and math.dist(path[-1], self.goal) < 1e-9
        if only_whole and not whole:
            return False
        self._held_at = None
        self._retracing = False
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
        if now < self._planned_at:  # the clock has gone back (the drone was stood on its pad again): start timing afresh
            self._planned_at, self._held_at = now, None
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
        # Where it has been: there is a way back along that, whatever the map says by now.
        if not self._track or math.dist(here, self._track[-1]) > 0.5:
            self._track = [here]  # (the first point; or it was picked up and put down somewhere else)
        elif math.dist(here, self._track[-1]) >= 0.5 * self.course.cell:
            self._track.append(here)
        # Is there more to go on than when the present path was planned?
        learned = found_something or mapper.seen_cells - self._seen_at_plan >= self.WORTH_A_LOOK
        learned = learned and now - self._planned_at >= self.REPLAN_EVERY
        if self._retracing:  # going back the way it came: the map may call that blocked, and it is not
            if self.follower.arrived:
                self._retracing = False
                self._hold(here)  # back where there was more to choose from: look round from here
                self._scanned = 0.0
            elif learned:
                self.replan("nearest", only_whole=True)
        elif self.blocked_ahead():
            self.replan(self._aim)
        elif self.stuck:  # turning on the spot, looking round
            if learned:
                # After a climb, finish looking round unless a way right to the goal turns up.
                self.replan("nearest", only_whole=self._aim != "nearest")
            elif self._scanned > 2.0 * math.pi + self.SCAN_AHEAD:
                self._after_looking_round(here)
        elif self.partial:  # on the way to a better place to look from
            if self.follower.arrived:
                if self._aim != "nearest":
                    self._hold(here)  # at the top, or at the place it came to look from: look round from here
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
            f = self.follower
            carrot = f.update(here)
            edge = self._edge_of_the_seen(f)  # (the new path's carrot stays out of unseen space as well)
            if edge is not None and max(f.along, edge - self.course.cell) < f.carrot_along:
                carrot = f.point_at(max(f.along, edge - self.course.cell))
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
        if self._aim != "nearest":
            # That was from the top of a climb, or from somewhere it went for a look.
            # Can it get anywhere new, nearer the goal, with what it saw?
            if self.replan("nearest"):
                return
            if not self.stuck and all(math.dist(self.follower.goal, spot) > 0.5 for spot in self._tried):
                return
        # Climb: from higher up the camera sees further up.
        if self.replan("highest"):
            return
        not_much_higher = self.follower.goal[2] - here[2] < 2.0 * self.course.cell
        if self.stuck or not_much_higher or self._climbs >= self.CLIMBS:
            self._look_from_somewhere_else(here)
        else:
            self._climbs += 1

    def _look_from_somewhere_else(self, here: Point) -> None:
        """Nothing nearer and nothing higher. Before giving up: is there a better place to look from?

        The camera cannot look up. What is just above the drone it has never
        seen, and it may not rise into what it has not seen. From across the
        room the same cubes are in plain view.
        """
        if self._looks >= self.LOOKS:
            self._give_up(here)
            return
        self._looks += 1
        spot = self._somewhere_to_look_from(here)
        if spot is not None:
            self._elsewhere = spot
            self.replan("elsewhere")
            return
        # Nowhere it can get to has a view of them. Then the way it came: it may have flown in through a gap
        # that the map, knowing more now, calls too narrow, and where it was before there was more to try.
        back = self._the_way_it_came(here)
        if back is None:
            self._give_up(here)
            return
        self.stuck, self.partial, self._retracing = False, True, True
        self._aim, self._elsewhere, self._held_at = "elsewhere", back[-1], None
        self.follower = PathFollower(back, **self.follow)
        self.env.set_waypoint(*self.follower.update(here))

    def _the_way_it_came(self, here: Point) -> list[Point] | None:
        """A path back along its own track to the last place it was that it can no longer get to. None: no such place."""
        course, track = self.course, self._track
        if course.within_reach is None:
            return None  # (the last search found its way: there is nothing to say where it cannot get to)
        back_to = next((n for n in range(len(track) - 1, -1, -1) if course.is_free(track[n]) and not course.could_get_to(track[n])), None)
        if back_to is None:
            return None
        # Fly as the map allows to where the track came into the part it can still get about in, then along the track.
        came_in = next((n for n in range(back_to + 1, len(track)) if course.could_get_to(track[n])), len(track) - 1)
        first = course.find_path(here, track[came_in]) or [here, track[came_in]]
        return first + track[back_to:came_in][::-1]

    def _somewhere_to_look_from(self, here: Point) -> Point | None:
        """The spot it can get to from which the camera would see most of what is keeping it down. None: there is none."""
        course, cell = self.course, self.course.cell
        if not course.within_reach:
            return None
        reach = np.zeros(course.blocked.shape, dtype=bool)
        reach.reshape(-1)[list(course.within_reach)] = True
        # Where could it rise to, if only it had seen enough? One level above anywhere it can get to.
        above = np.zeros_like(reach)
        above[:, :, 1:] = reach[:, :, :-1]
        rise_to = _round_about(above) & ~course.blocked & ~reach
        # What it would have to have seen first: those cubes, the ones round each of them, and the one above each.
        needed = _round_about(rise_to)
        needed[:, :, 1:] |= rise_to[:, :, :-1]
        hidden = np.argwhere(needed & course.unseen)
        spots, hidden = _some_of(np.argwhere(reach), 400), _some_of(hidden, 600)
        if not len(hidden) or not len(spots):
            return None
        spots, hidden = (spots - 0.5) * cell, (hidden - 0.5) * cell  # (the arrays have a border one cell wide)
        for tried in self._tried:  # not from where it has looked round already
            spots = spots[np.linalg.norm(spots - np.asarray(tried), axis=1) > 0.5]
        if not len(spots):
            return None
        to = hidden[None, :, :] - spots[:, None, :]
        level = np.hypot(to[:, :, 0], to[:, :, 1])
        in_view = (to[:, :, 2] <= self.SEES_UP * level) & (to[:, :, 2] >= -3.0 * level)
        in_view &= np.linalg.norm(to, axis=2) <= self.mapper.max_range
        solid, shape = self.mapper.solid, np.array(course.shape)
        for part in np.linspace(0.0, 1.0, 8)[1:-1]:  # and nothing it knows of in the way
            cubes = np.clip(np.floor((spots[:, None, :] + part * to) / cell).astype(int), 0, shape - 1)
            in_view &= ~solid[cubes[:, :, 0], cubes[:, :, 1], cubes[:, :, 2]]
        sees = in_view.sum(axis=1)
        if not sees.max():
            return None
        best = np.flatnonzero(sees == sees.max())
        nearest = best[np.linalg.norm(spots[best] - np.asarray(here), axis=1).argmin()]
        return tuple(float(c) for c in spots[nearest])

    def _give_up(self, here: Point) -> None:
        self._hold(here)
        self.gave_up = True


class LandingApproach:
    """Brings the drone over a spot on the floor, and then tells it to land there.

    To a pilot, "land" means "come straight down and stand" (see
    ``DroneEnv.set_landing``). Getting over the spot first is this class's
    job: it puts the waypoint ``height`` above the spot, waits until the
    drone has got there and all but stopped, and only then gives the order.
    A drone that a wind will not let settle is told to land anyway after
    ``patience`` seconds. Call ``update`` every step.

    Like everything here it goes by the drone's own sensors, not by the
    simulator's true state.
    """

    def __init__(self, env, spot, height: float = 0.6, close: float = 0.1, slow: float = 0.2, patience: float = 6.0):
        self.env = env
        self.spot = (float(spot[0]), float(spot[1]))
        self.close, self.slow, self.patience = close, slow, patience
        self.told = False  # has the order to land been given?
        self._waited = 0.0
        env.set_landing(None)
        env.set_waypoint(*self.spot, env.dyn.rest_height + height)

    def update(self) -> bool:
        """Give the order to land if it is time to. True once it has been given."""
        if self.told:
            return True
        env, r = self.env, self.env.readings
        self._waited += env.dt
        way, v = r.to_waypoint, r.velocity
        there = math.hypot(way[0], way[1]) < self.close and abs(way[2]) < 2.0 * self.close
        stopped = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) < self.slow
        if (there and stopped) or self._waited > self.patience:
            env.set_landing(self.spot)
            self.told = True
        return self.told


class Rounds:
    """Keeps a drone at work for as long as you like, charging its own battery when it needs to.

    The work is flying from one place in the room to the next: each a spot
    with room to stop in, picked at random and reached along a planned path. When the battery
    gauge falls to ``low`` the drone flies to the charging station instead,
    lands on it, stands there until the battery is full, takes off and goes
    back to work. ``state`` says which it is doing:

        "working"    flying to the next place
        "returning"  battery low: flying to the station
        "landing"    over the station, coming down (``LandingApproach``)
        "charging"   standing on the station

    The pilot only ever does what it always does: fly to the waypoint, face
    where it is told (``heading()``), and land when it is told. Call
    ``update`` before every step. It goes by the drone's own sensors.

    ``stops`` has one entry for each trip to the station: when it ``left``
    work and with how much ``battery``, when it stood ``down`` on the
    station, when it took off again (``up``), whether it left ``charged``,
    and how many ``tries`` the landing took (a landing that has not led to
    charging within ``patience`` seconds is called off and begun again).
    """

    def __init__(self, env, navigator, station, seed: int = 0, low: float = 0.3, height: float = 0.6, patience: float = 15.0):
        self.env, self.navigator = env, navigator
        self.station = (float(station[0]), float(station[1]))
        self.above = (*self.station, env.dyn.rest_height + height)  # where it comes down from
        self.low, self.height, self.patience = low, height, patience
        self.rng = np.random.default_rng(seed)
        self.state = "working"
        self.visits = 0  # places reached so far
        self.stops: list[dict] = []
        self.approach: LandingApproach | None = None
        self._since = 0.0
        self._waiting_since: float | None = None  # when it last found nowhere to go (None: it has somewhere)
        self._set_off()

    @property
    def charges(self) -> int:
        """How many times it has left the station with a full battery."""
        return sum(stop["charged"] for stop in self.stops)

    def heading(self) -> float | None:
        """Where the nose should point: along the path while flying, wherever it likes while landing and charging."""
        return self.navigator.heading() if self.state in ("working", "returning") else None

    ROOM = 0.4  # m: free space wanted on every side of a place to fly to, on top of the planner's own margin

    def _roomy(self, place) -> bool:
        """Is there room to stop here? (A drone that arrives at speed runs on a little before it has stopped.)"""
        free, far, near = self.navigator.course.is_free, self.ROOM, 0.7 * self.ROOM
        x, y, z = place
        around = [(x + far, y, z), (x - far, y, z), (x, y + far, z), (x, y - far, z), (x, y, z + far), (x, y, z - far)]
        around += [(x + a, y + b, z) for a in (-near, near) for b in (-near, near)]
        return free(place) and all(free(point) for point in around)

    LOOK_AGAIN = 3.0  # s: with nowhere to go, how long it stays where it is before it looks for somewhere again

    def _set_off(self) -> None:
        """On to the next place. If there is none to be found, stay here for now, and look again in a while."""
        self._waiting_since = None if self._next_place() else self.env.steps * self.env.dt

    def _next_place(self) -> bool:
        """Pick somewhere new to fly to: with room to stop in, more than 2 m away, and with a way to it.

        False if there is nowhere: a room can be filled up with things while the drone is at work in it.
        """
        nav = self.navigator
        width, depth, height = self.env.world.size
        here = nav.position()
        for _ in range(200):
            place = (
                float(self.rng.uniform(0.8, width - 0.8)),
                float(self.rng.uniform(0.8, depth - 0.8)),
                float(self.rng.uniform(0.8, min(2.4, height - 0.8))),
            )
            if math.dist(place, here) > 2.0 and self._roomy(place) and nav.go_to(place):
                return True
        return False

    def update(self) -> str:
        """Decide what the drone should be doing now, and move its waypoint. Returns ``state``."""
        env, nav, r = self.env, self.navigator, self.env.readings
        now = env.steps * env.dt
        speed = math.sqrt(r.velocity[0] ** 2 + r.velocity[1] ** 2 + r.velocity[2] ** 2)
        if self.state == "working":
            nav.update()
            if r.battery <= self.low:
                self.stops.append({"left": now, "battery": r.battery, "down": None, "up": None, "charged": False, "tries": 0})
                nav.go_to(self.above)
                self.state = "returning"
            elif self._waiting_since is not None:
                if now < self._waiting_since or now - self._waiting_since > self.LOOK_AGAIN:
                    self._set_off()
            elif nav.arrived and speed < 0.2:
                self.visits += 1
                self._set_off()
        elif self.state == "returning":
            nav.update()
            if nav.arrived:
                self.approach = LandingApproach(env, self.station, self.height)
                self.stops[-1]["tries"] += 1
                self.state, self._since = "landing", now
        else:  # landing, or charging
            stop = self.stops[-1]
            self.approach.update()
            if self.state == "landing" and self.approach.told and r.feet >= 3 and speed < 0.3:
                self.state = "charging"
                if stop["down"] is None:
                    stop["down"] = now
            if r.battery >= 0.999:  # full: back to work
                stop["up"], stop["charged"] = now, True
                env.set_landing(None)
                self._set_off()
                self.state = "working"
            elif now - self._since > self.patience:  # it is not charging (it missed the station?): go round again
                env.set_landing(None)
                nav.go_to(self.above)
                self.state = "returning"
        return self.state


def new_mission(
    env, seed: int, style: str = "any", explore: bool = False, cell: float = 0.25, margin: float = 0.5,
    anywhere: bool = False, **follow,
) -> Navigator:  # fmt: skip
    """Start a mission: cross course number ``seed`` from one end of the room to the other.

    With ``anywhere``, the start and the goal can be anywhere in the room (a
    good way apart), not at opposite ends: the goal is somewhere different
    every time, and so is the way to it.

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
    apart = 0.45 * math.hypot(width, depth)  # ``anywhere``: at least this far from start to goal
    for _ in range(50):  # (nearly always the first try; the seed still decides which try it is)
        if anywhere:
            while True:
                start, goal = (
                    (rng.uniform(0.8, width - 0.8), rng.uniform(0.8, depth - 0.8), rng.uniform(0.8, top))
                    for top in (1.6, min(2.4, height - 0.8))
                )
                if math.dist(start[:2], goal[:2]) >= apart:
                    break
        else:
            near = (rng.uniform(0.8, 1.4), rng.uniform(0.8, depth - 0.8), rng.uniform(0.8, 1.6))
            far = (width - rng.uniform(0.8, 1.4), rng.uniform(0.8, depth - 0.8), rng.uniform(0.8, min(2.4, height - 0.8)))
            start, goal = (near, far) if rng.uniform() < 0.5 else (far, near)
        start, goal = tuple(float(c) for c in start), tuple(float(c) for c in goal)
        built = terrain.generate(
            scratch, rng, style, env.config.num_obstacles, keep_out=[(*start, 0.9), (*goal, 0.9)],
            kinds=env.config.terrain_kinds,
        )  # fmt: skip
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


__all__ = ["LandingApproach", "Navigator", "PathFollower", "Rounds", "new_mission", "path_length"]


def _some_of(cells: np.ndarray, most: int) -> np.ndarray:
    """No more than ``most`` of these cubes, from all over (every nth one of a big room's would all be on one level)."""
    if len(cells) <= most:
        return cells
    return cells[np.sort(np.random.default_rng(0).choice(len(cells), most, replace=False))]


def _round_about(cells: np.ndarray) -> np.ndarray:
    """Each True cell, and the eight round it on its own level."""
    out = cells.copy()
    for axis in (0, 1):
        grown = out.copy()
        index_a, index_b = [slice(None)] * 3, [slice(None)] * 3
        index_a[axis], index_b[axis] = slice(1, None), slice(None, -1)
        grown[tuple(index_a)] |= out[tuple(index_b)]
        grown[tuple(index_b)] |= out[tuple(index_a)]
        out = grown
    return out
