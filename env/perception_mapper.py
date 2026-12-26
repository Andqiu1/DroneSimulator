"""Perception: building a map of an unknown room from the camera's pictures.

    mapper = Mapper(env)                  # knows the size of the room, and nothing in it
    mapper.look(env.readings)             # add what the camera sees right now
    path = mapper.course.find_path(...)   # plan on what has been seen so far

Each pixel of the depth camera says what kind of surface it sees (by its
colour) and how far away that surface is (by its brightness). The drone also
knows roughly where it is (position fix) and which way it is facing (AHRS).
Put together, every pixel becomes a point in the room:

    point = where the lens is + distance x the direction that pixel looks in

Every point that lands on an obstacle marks one small cube of the map as
solid, and the mapper remembers the average of the points that landed in each
cube: its best estimate of where the surface really is. (Averaging matters.
A cube is 25 cm across and one measurement can be 10 cm out; block out the
whole cube and every obstacle grows fatter, until the gaps between them close
up.) The planner's map (env/pathfinder.py) then blocks everything within its
safety margin of those surface points, just as it would for an obstacle known
in advance.

The same picture also shows where there is *nothing*: every cube a ray passed
through on its way to whatever it hit has been looked at and found empty. So
each cube of the room ends up as one of three things:

    solid     the camera has seen something there
    seen      the camera has looked through it: empty
    unseen    nobody has looked yet: could be anything

The planner flies freely through seen space, keeps its safety margin from
solid cubes, and enters unseen space only where the camera will get a look
first (see env/pathfinder.py). That last rule matters: the camera looks
forwards and down, so it cannot see what is above the drone. Without the
rule, a drone that has seen the bottom half of a wall plans a route "over the
top" and climbs straight into the half it never saw.

For the same reason the mapper keeps track of **headroom**: for every cube,
whether the one or two cubes above it have been looked at. The top of a
doorway can hide just above the highest thing the camera saw, with the space
underneath marked "seen". The planner never climbs into a cube right under
unseen space, and prefers to fly a cube or two lower than that.

This is a real limit of a camera that cannot look up, and the rule does not
remove it altogether: where the only way on is right underneath unseen
space, the drone takes it.

Things worth knowing:

* **Only what has been seen is in the map.** Anything behind an obstacle, or
  outside the camera's view, stays unknown until the drone looks at it.
* **Noise.** The picture is a little noisy and so are the position and
  attitude it is combined with, so a point can be 5-15 cm out. A cube is only
  believed solid once it has been hit twice.
* **Nothing but sensor readings goes in.** The picture, the position fix and
  the AHRS attitude: never the simulator's own list of obstacles.
"""

from __future__ import annotations

import math

import numpy as np

from .camera import Camera
from .pathfinder import Map
from .rotations import rotate
from .world import OBSTACLE


class Mapper:
    def __init__(
        self,
        env,
        cell: float = 0.25,
        margin: float = 0.5,
        believe_after: int = 2,
        max_range: float = 5.0,
    ):
        self.env = env
        self.camera: Camera = env.sensors.camera
        airframe = env.dyn.airframe
        self._lens = airframe.from_com(*airframe.camera_pos)  # where the lens is, from the centre of mass
        self._tilt = airframe.camera_tilt
        self.course = Map(env.world.size, cell, margin)  # what the planner uses: starts as an empty room
        self.hits = np.zeros(self.course.shape, dtype=np.int32)  # in how many pictures each cube was seen as solid
        self._points = np.zeros(self.course.shape, dtype=np.int32)  # how many measured points landed in each cube
        self._sum = np.zeros((*self.course.shape, 3))  # and the sum of those points (sum / count = the average)
        self.seen = np.zeros(self.course.shape, dtype=bool)  # cubes the camera has looked at (or the drone has been in)
        self.seen_cells = 0  # how many of them
        self.course.unseen = np.zeros_like(self.course.blocked)
        self.course.unseen[1:-1, 1:-1, 1:-1] = True  # to begin with, nothing has been looked at
        self.course.note_headroom()  # ...so no cube's headroom is known
        self.believe_after = believe_after  # hits needed before a cube counts
        self.max_range = max_range  # m: farther pixels are too dim to place an obstacle by
        self.pictures = 0
        # Points along a ray at which to note "the ray got this far": every half cube, out to the camera's limit.
        self._ticks = np.arange(0.0, self.camera.params.max_range + 1e-9, 0.5 * cell)
        self._last = None  # the last picture looked at (the camera is slower than the control loop)
        # Every cell that could be within the safety margin of a point somewhere in a cube, as offsets from the cube.
        reach = int(math.ceil(margin / cell)) + 1
        span = np.arange(-reach, reach + 1)
        self._around = np.stack(np.meshgrid(span, span, span, indexing="ij"), axis=-1).reshape(-1, 3)
        # The drone's own body: points within its arm's reach of its centre.
        span = np.linspace(-0.25, 0.25, 5)
        body = np.stack(np.meshgrid(span, span, span * 0.4, indexing="ij"), axis=-1).reshape(-1, 3)
        self._body = body[np.linalg.norm(body[:, :2], axis=1) <= 0.25 + 1e-9]

    @property
    def solid(self) -> np.ndarray:
        """True for every cube the camera has seen something solid in."""
        return self.hits >= self.believe_after

    def look(self, readings, position=None) -> bool:
        """Add the camera's present picture to the map. True if the planner's map changed.

        ``position`` is where the drone believes it is; left out, it is worked
        out from the position fix (the waypoint minus the measured vector to it).
        """
        image = readings.camera
        if image is None or image is self._last:
            return False  # no picture (the camera is turned off), or the same picture as last step
        self._last = image
        self.pictures += 1
        if position is None:
            position = tuple(w - t for w, t in zip(self.env.waypoint, readings.to_waypoint))

        distance, kind = self.camera.decode(image)
        distance, kind = distance.ravel(), kind.ravel()
        cell, shape = self.course.cell, np.array(self.course.shape)
        lens = np.asarray(position) + np.asarray(rotate(readings.quat, self._lens))
        directions = self.camera.ray_directions(Camera.basis(readings.quat, self._tilt))

        # --- empty space: every cube a ray passes through before it hits anything ---
        # (stopping half a cube short of whatever it hit, because the distance is a little noisy)
        clear_to = np.minimum(distance, self.camera.params.max_range) - 0.5 * cell
        # (Worked out only for the points the rays reach, and written into the map as one flat list:
        # the same cubes as doing it for every point of every ray, for half the work.)
        ray, tick = np.nonzero(self._ticks[None, :] < clear_to[:, None])
        passed = np.floor((lens + self._ticks[tick, None] * directions[ray]) / cell).astype(np.intp)
        x, y, z = passed[:, 0], passed[:, 1], passed[:, 2]
        inside = (x >= 0) & (x < shape[0]) & (y >= 0) & (y < shape[1]) & (z >= 0) & (z < shape[2])
        self.seen.reshape(-1)[(x[inside] * shape[1] + y[inside]) * shape[2] + z[inside]] = True
        # The drone itself is somewhere too: there is nothing solid where it is.
        own = np.floor((np.asarray(position) + self._body) / cell).astype(int)
        own = own[((own >= 0) & (own < shape)).all(axis=1)]
        self.seen[own[:, 0], own[:, 1], own[:, 2]] = True
        self.seen_cells = int(self.seen.sum())
        self.course.unseen[1:-1, 1:-1, 1:-1] = ~self.seen
        # Headroom: 2 where the cube right above has not been looked at, 1 where the one above that has not.
        # (The top layers have the ceiling above them, and are inside the ceiling's safety margin anyway.)
        self.course.note_headroom()

        # --- solid things: where the rays that hit an obstacle end ---
        solid = (kind == OBSTACLE) & (distance < self.max_range)
        if not solid.any():
            return False
        surface = lens + distance[solid, None] * directions[solid]  # where each of those rays ended
        # Which cube is that in? Step a little way *into* the surface first, so
        # that a point on the face of an obstacle counts for the obstacle's cube.
        cells = np.floor((surface + 0.25 * cell * directions[solid]) / cell).astype(int)
        inside = ((cells >= 0) & (cells < shape)).all(axis=1)
        cells, surface = cells[inside], surface[inside]
        if not len(cells):
            return False
        index = (cells[:, 0], cells[:, 1], cells[:, 2])
        np.add.at(self._points, index, 1)
        np.add.at(self._sum, index, surface)
        cells = np.unique(cells, axis=0)  # a cube is "seen solid" once per picture, however many rays hit it
        index = (cells[:, 0], cells[:, 1], cells[:, 2])
        self.hits[index] += 1
        new = cells[self.hits[index] == self.believe_after]  # cubes that have just become believable
        if not len(new):
            return False

        # Block every cell whose centre is within the safety margin of the surface found in each new cube.
        found = self.surface_points(new)
        around = new[:, None, :] + self._around[None, :, :]
        near = np.linalg.norm((around + 0.5) * cell - found[:, None, :], axis=2) <= self.course.margin + 0.1 * cell
        around = around[near]
        around = around[((around >= 0) & (around < shape)).all(axis=1)]
        blocked = self.course.blocked
        fresh = ~blocked[around[:, 0] + 1, around[:, 1] + 1, around[:, 2] + 1]
        if not fresh.any():
            return False
        blocked[around[:, 0] + 1, around[:, 1] + 1, around[:, 2] + 1] = True
        self.course._cost = None  # the planner's costs are out of date
        return True

    def surface_points(self, cubes=None) -> np.ndarray:
        """Where the surface is in each solid cube: the average of every point measured there, shape ``(n, 3)``."""
        if cubes is None:
            cubes = np.argwhere(self.solid)
        index = (cubes[:, 0], cubes[:, 1], cubes[:, 2])
        return self._sum[index] / np.maximum(1, self._points[index])[:, None]

    def plan_view(self) -> np.ndarray:
        """The map from above: for each square of floor, the height (m) of the tallest solid cube seen there."""
        solid = self.solid
        levels = np.arange(1, self.course.shape[2] + 1) * self.course.cell
        return (solid * levels).max(axis=2)
