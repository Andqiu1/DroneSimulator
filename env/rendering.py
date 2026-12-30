"""3D viewer and instrument panel (pygame).

The left side is a 3D view of the room: you are looking at the *true* state of
the world. There are three places to watch from:

    "room"   outside the room, looking in (you can walk around it)
    "chase"  third person: fixed just behind and above the drone, turning with it
    "fpv"    first person: through the drone's nose, tilting as it tilts

The right side is the instrument panel. Nearly everything on it comes from the
drone's *sensors*, so that is what the drone itself knows. (The exceptions are
the obstacle outlines on the map, the thrust, power and current figures, which
are read straight from the simulator, and the camera picture, which is drawn
with sixteen times as many pixels as the drone's own copy: see ``FEED``.)

There is no 3D graphics library here. Each corner of each shape is projected
onto the screen by hand (`_Projection`), and shapes are painted far-to-near so
that near things cover far things (the "painter's algorithm").

Sharpness. Three things keep the picture from looking blocky:

* The window is drawn at the display's own pixels. Windows would otherwise
  draw it small and stretch it (at a display scale of 150%, every pixel
  becomes a smudge one and a half pixels wide). Everything is laid out in
  *layout units* and multiplied by ``Renderer.scale`` on the way to the
  screen, so a bigger window has more detail in it, not bigger pixels.
* Every edge is anti-aliased: a pixel that an edge only partly covers is
  only partly coloured, so slanted lines do not turn into staircases.
* The camera picture on the panel is drawn at ``FEED`` x ``FEED`` pixels.

The drone. The drone you see is a 3D model read from a file
(``assets/quadcopter.obj``; ``env/model.py`` reads it). Nothing about its
shape is in this file: ``DronePainter`` only works out which of the model's
faces are in front of which, lights them, and paints them.

Speed. All of that is several times the work of the blocky picture it
replaced, and it is still drawn 60 times a second, by three means:

* ``Helper``: a second Python process paints the drone and takes the sharp
  camera picture, on another core of the processor, while the game goes on.
* ``_draw_still``: in the room view, where the viewer stands still, the room
  and its boxes are painted once and kept.
* ``Renderer.governor``: if frames are still taking too long, the faint grid
  lines are drawn without smoothing until there is time to spare again.

A picture that is only made in memory (tests, ``render_mode="rgb_array"``)
uses none of the three: everything is painted in one process, the same way
every time.
"""

from __future__ import annotations

import heapq
import math
import os
import sys
import time
from collections import deque
from dataclasses import replace
from operator import itemgetter

import numpy as np
import pygame
import pygame.gfxdraw

from .camera import Camera
from .model import Model, PaintOrder
from .palette import (  # noqa: F401  (other modules take their colours from here)
    BACKGROUND, FLOOR, WALL_NS, WALL_EW, CEILING, GRID, WALL_GRID, EDGE, SHADOW, OBSTACLE, HAZE, TARGET, TRAIL, PATH,
    CHARGER, FOG, BODY, FRONT_ROTOR, REAR_ROTOR, THRUST, NOSE, FRONT_LIGHT, REAR_LIGHT, PANEL_BG, WELL, FRAME, TEXT,
    DIM, HUD, SKY, GROUND, CCW, CW, MATERIALS, PARCEL, paint, scene,
)
from .rotations import quat_to_matrix
from .world import FLOOR as FLOOR_KIND
from .world import OBSTACLE as OBSTACLE_KIND
from .world import TARGET as TARGET_KIND
from .world import WALL as WALL_KIND

# The size of the window in layout units. One layout unit is one pixel when the scale is 1.
VIEW_W, VIEW_H = 880, 680
PANEL_W = 360
#: The camera picture on the panel has this many pixels a side. The drone's own copy (the one
#: the networks, the mapper and the Wayfinder are given) has 32, and is not changed by this.
FEED = 128
#: The big message in the middle of the picture is clear of this many lines of words at the top left. With more
#: lines than this above it, it is moved down a line for each.
BANNER_CLEAR = 4

ROOM, CHASE, FPV = "room", "chase", "fpv"
VIEW_NAMES = {ROOM: "room view", CHASE: "third person", FPV: "first person"}

# The colours live in env/palette.py.
LIGHT = (0.30, -0.45, 0.84)  # direction the light comes from (a unit vector)

# Corners of a box are numbered by bits (1 = +x, 2 = +y, 4 = +z); each face
# lists its corners anticlockwise as seen from outside.
_BOX_FACES = ([0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6])
# A lightning bolt, drawn flat on the floor inside a circle of radius 1.
_BOLT = np.array(
    [(0.10, 0.80, 0.0), (-0.42, -0.10, 0.0), (-0.06, -0.10, 0.0), (-0.16, -0.80, 0.0), (0.42, 0.12, 0.0), (0.06, 0.12, 0.0)]
)
_UNIT_CIRCLE = np.array([(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)])
_COMPASS = {0: "N", 90: "E", 180: "S", 270: "W"}

_system_scale: float | None = None


def system_scale() -> float:
    """Windows' display scale (1.5 for "150%"), after telling Windows that this program places its own pixels.

    Until it is told so, Windows lays the window out as if the display scale
    were 100% and then stretches the finished picture, which is what makes it
    look soft and blocky. This has to happen before the first window opens.
    Anywhere but Windows it does nothing and answers 1.
    """
    global _system_scale
    if _system_scale is None:
        _system_scale = 1.0
        if sys.platform == "win32":
            try:
                import ctypes

                try:
                    ctypes.windll.shcore.SetProcessDpiAwareness(1)
                except (AttributeError, OSError):
                    ctypes.windll.user32.SetProcessDPIAware()
                _system_scale = max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96.0)
            except Exception:  # an old Windows, or no desktop at all: carry on as before
                _system_scale = 1.0
    return _system_scale


def fitting_scale(desktop: tuple[int, int]) -> float:
    """The biggest scale (in steps of a quarter) whose window still sits comfortably on a desktop of this size."""
    fit = min(0.92 * desktop[0] / (VIEW_W + PANEL_W), 0.86 * desktop[1] / VIEW_H)
    return max(1.0, min(3.0, math.floor(4.0 * fit) / 4.0))


def window_scale(system: float, desktop: tuple[int, int] | None = None) -> float:
    """The scale a window is drawn at when none is asked for.

    The display's own scale (``system``: 1.5 where Windows is set to 150%), to
    the quarter below: the window is then the size it would be anyway, with
    every one of its pixels drawn and none stretched. Smaller if that would
    not fit the desktop. (Bigger is there for the asking, ``--scale 2``, but
    every pixel has to be painted 60 times a second by the processor alone.)
    """
    scale = max(1.0, math.floor(4.0 * system) / 4.0)
    return scale if desktop is None else min(scale, fitting_scale(desktop))


_drone_model: Model | None = None


def drone_model() -> Model:
    """The drone's 3D model, read from its file the first time it is wanted."""
    global _drone_model
    if _drone_model is None:
        _drone_model = Model.load()
    return _drone_model


_CORNER_PICK = np.array([(3 if i & 1 else 0, 4 if i & 2 else 1, 5 if i & 4 else 2) for i in range(8)])  # a box's 8 corners, from its 6 numbers


def _box_corners(x0, y0, z0, x1, y1, z1) -> np.ndarray:
    return np.array([(x1 if i & 1 else x0, y1 if i & 2 else y0, z1 if i & 4 else z0) for i in range(8)])


def _turned_box(centre, size, yaw: float = 0.0, tip: float = 0.0) -> np.ndarray:
    """The 8 corners of a box that is tipped nose-down by ``tip`` and then turned by ``yaw`` (radians)."""
    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    corners = np.array([(hx if i & 1 else -hx, hy if i & 2 else -hy, hz if i & 4 else -hz) for i in range(8)])
    ct, st, cy, sy = math.cos(tip), math.sin(tip), math.cos(yaw), math.sin(yaw)
    tipped = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    turned = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return corners @ tipped.T @ turned.T + np.asarray(centre, dtype=float)


def _clip_segment(x0, y0, x1, y1, xmin, ymin, xmax, ymax):
    """Trim a 2D line to a rectangle (Liang-Barsky). Returns None if none of it is inside."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0.0:
            if q < 0.0:
                return None
            continue
        t = q / p
        if p < 0.0:
            if t > t1:
                return None
            t0 = max(t0, t)
        else:
            if t < t0:
                return None
            t1 = min(t1, t)
    return x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy


def _wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _mix(colour, other, share: float) -> tuple[int, int, int]:
    """``colour`` with ``share`` (0 to 1) of ``other`` stirred in."""
    keep = 1.0 - share
    return (int(colour[0] * keep + other[0] * share), int(colour[1] * keep + other[1] * share), int(colour[2] * keep + other[2] * share))


def paint_order(boxes: np.ndarray, eye) -> list[int]:
    """The order to paint boxes in so that near ones cover far ones: far first.

    Sorting by the distance to each box's middle is not enough. A long wall's
    middle can be further away than the middle of a small box that stands
    behind the wall's near end, and the small box would then be painted over
    the wall. So each pair of boxes is asked a sharper question.

    Box A can never hide any of box B if some flat sheet, square to one of the
    three axes, has A on one side of it and both B and the eye on the other:
    a line of sight that has reached A has already left B's side of the sheet.
    When A can never hide B but B could hide A, A has to be painted first.
    Those are the rules; among the boxes that no rule holds back, the furthest
    goes first.

    ``boxes`` is ``(n, 6)``: xmin, ymin, zmin, xmax, ymax, zmax. Boxes that run
    into one another have no such sheet between them, and fall back to
    distance. Three or more boxes can hold one another back in a ring; the
    ring is broken at the furthest of them.
    """
    n = len(boxes)
    if n == 0:
        return []
    boxes = np.asarray(boxes, dtype=float)
    lo, hi, e = boxes[:, :3], boxes[:, 3:], np.asarray(eye, dtype=float)
    slack = 1e-6  # boxes that touch (one standing on another) count as apart
    # cannot[a, b]: a can never hide b.
    past_high = (lo[:, None, :] >= hi[None, :, :] - slack) & (e <= lo)[:, None, :]  # a is beyond b's high side; the eye is not beyond a's low side
    past_low = (hi[:, None, :] <= lo[None, :, :] + slack) & (e >= hi)[:, None, :]
    cannot = (past_high | past_low).any(axis=2)
    first = cannot & ~cannot.T  # first[a, b]: a must be painted before b
    distance = np.linalg.norm(0.5 * (lo + hi) - e, axis=1).tolist()
    waiting = first.sum(axis=0).tolist()  # how many boxes each one is still waiting for
    after: list[list[int]] = [[] for _ in range(n)]  # after[a]: the boxes that wait for a
    for a, b in np.argwhere(first).tolist():
        after[a].append(b)
    ready = [(-distance[i], i) for i in range(n) if waiting[i] == 0]
    heapq.heapify(ready)
    left = set(range(n))
    order = []
    while left:
        if ready:
            pick = heapq.heappop(ready)[1]
        else:  # a ring of boxes each waiting for the next: start with the furthest of them
            pick = max(left, key=distance.__getitem__)
            waiting[pick] = 0
        if pick not in left:
            continue
        left.discard(pick)
        order.append(pick)
        for b in after[pick]:
            waiting[b] -= 1
            if waiting[b] == 0 and b in left:
                heapq.heappush(ready, (-distance[b], b))
    return order


class _Projection:
    """A pinhole camera for the viewer: turns 3D points (metres) into pixels.

    Single points are handled with plain Python numbers and whole shapes with
    one numpy call each; both are much quicker than many tiny numpy calls.

    ``px`` is how many pixels wide a line "one wide" is drawn (the window's
    scale), and ``smooth`` turns anti-aliasing on.
    """

    def __init__(
        self, surface: pygame.Surface, eye, forward, focal: float, near: float = 0.25, up=(0.0, 0.0, 1.0),
        px: float = 1.0, smooth: bool = True,
    ):  # fmt: skip
        self.surface = surface
        self.eye = np.asarray(eye, dtype=float)
        forward = np.asarray(forward, dtype=float)
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, up)  # "up" only has to be roughly up; this squares it off
        right /= np.linalg.norm(right)
        self.basis = np.array([right, np.cross(right, forward), forward])  # rows: right, up, forward
        self.forward = forward
        self.focal = focal  # pixels
        self.near = near  # anything closer than this (m) is cut away
        self.px = px
        self.smooth = smooth
        width, height = surface.get_size()
        self.cx, self.cy = width / 2, height / 2
        self._eye = tuple(self.eye.tolist())
        self._rows = tuple(tuple(row) for row in self.basis.tolist())
        # The part of space the viewer can see is a pyramid (a "frustum"). Each
        # of its sides is a plane (a, b, c, d): a point (x, y, z) in the viewer's
        # axes is on the visible side while a*x + b*y + c*z + d >= 0. The pyramid
        # is made three times wider than the window, so only shapes that stick
        # out a long way get trimmed.
        tx, ty = 1.5 * width / focal, 1.5 * height / focal
        self._spread = (tx, ty)
        self._side = (0.5 * width / focal, 0.5 * height / focal)  # the picture's own edges, the same way
        self._planes = ((0.0, 0.0, 1.0, -near), (-1.0, 0.0, tx, 0.0), (1.0, 0.0, tx, 0.0),
                        (0.0, -1.0, ty, 0.0), (0.0, 1.0, ty, 0.0))  # fmt: skip
        self._reach = 4.0 * max(width, height)  # pixels: beyond this, lines get trimmed before drawing
        self._window = (-8.0, -8.0, width + 8.0, height + 8.0)

    # --- maths -------------------------------------------------------------
    def camera(self, points) -> np.ndarray:
        """World points -> the viewer's own axes: (right, up, distance ahead)."""
        return (np.asarray(points, dtype=float) - self.eye) @ self.basis.T

    def _pixel_array(self, cam: np.ndarray) -> np.ndarray:
        """Perspective: divide by distance, so far things come out small."""
        scale = self.focal / cam[:, 2]
        out = np.empty((len(cam), 2))
        out[:, 0] = self.cx + cam[:, 0] * scale
        out[:, 1] = self.cy - cam[:, 1] * scale
        return out

    def pixels(self, cam: np.ndarray) -> list:
        return self._pixel_array(cam).tolist()

    def _point(self, p) -> tuple[float, float, float]:
        """One world point -> (right, up, ahead), in plain Python."""
        ex, ey, ez = self._eye
        x, y, z = p[0] - ex, p[1] - ey, p[2] - ez
        r, u, f = self._rows
        return (r[0] * x + r[1] * y + r[2] * z, u[0] * x + u[1] * y + u[2] * z, f[0] * x + f[1] * y + f[2] * z)

    def depth(self, point) -> float:
        ex, ey, ez = self._eye
        return math.sqrt((point[0] - ex) ** 2 + (point[1] - ey) ** 2 + (point[2] - ez) ** 2)

    def ray(self, pixel) -> np.ndarray:
        """World direction of the line of sight through a pixel of this view."""
        d = np.array([(pixel[0] - self.cx) / self.focal, -(pixel[1] - self.cy) / self.focal, 1.0])
        return d @ self.basis

    def wide(self, width: float) -> int:
        """A line width in layout units -> whole pixels (never less than one)."""
        return max(1, int(round(width * self.px)))

    # --- drawing -------------------------------------------------------------
    def line(self, a, b, colour, width: float = 1, plain: bool = False) -> None:
        """A straight line between two points of the world. ``plain``: without smoothing, which is several times quicker."""
        ax, ay, az = self._point(a)
        bx, by, bz = self._point(b)
        near = self.near
        if az < near and bz < near:
            return
        if az < near:  # slide the end that is behind the viewer up to the near plane
            t = (bz - near) / (bz - az)
            ax, ay, az = bx + (ax - bx) * t, by + (ay - by) * t, near
        elif bz < near:
            t = (az - near) / (az - bz)
            bx, by, bz = ax + (bx - ax) * t, ay + (by - ay) * t, near
        sa, sb = self.focal / az, self.focal / bz
        x0, y0, x1, y1 = self.cx + ax * sa, self.cy - ay * sa, self.cx + bx * sb, self.cy - by * sb
        reach = self._reach
        if not (-reach < x0 < reach and -reach < y0 < reach and -reach < x1 < reach and -reach < y1 < reach):
            # One end is a very long way off the screen: keep only the visible piece.
            trimmed = _clip_segment(x0, y0, x1, y1, *self._window)
            if trimmed is None:
                return
            x0, y0, x1, y1 = trimmed
        if plain:
            pygame.draw.line(self.surface, colour, (x0, y0), (x1, y1), self.wide(width))
        else:
            self.stroke((x0, y0), (x1, y1), colour, self.wide(width))

    def stroke(self, a, b, colour, pixels: int = 1) -> None:
        """A straight line between two pixels of this view."""
        if self.smooth:
            pygame.draw.aaline(self.surface, colour, a, b, pixels)
        else:
            pygame.draw.line(self.surface, colour, a, b, pixels)

    def polyline(self, points, colour, width: float = 1) -> None:
        """A path through many points. Stretches that pass behind the viewer are simply left out."""
        cam = self.camera(points)
        ahead = cam[:, 2] >= self.near
        if not ahead.any():
            return
        cam[~ahead, 2] = 1.0  # any harmless distance: these points are not drawn
        spots = self._pixel_array(cam)
        usable = ahead & (np.abs(spots).max(axis=1) < self._reach)
        pixels = self.wide(width)
        # Where does each unbroken run of usable points begin and end?
        change = np.flatnonzero(np.diff(np.concatenate(([False], usable, [False])).astype(np.int8)))
        for start, stop in zip(change[::2].tolist(), change[1::2].tolist()):
            if stop - start < 2:
                continue
            run = spots[start:stop].tolist()
            if not self.smooth:
                pygame.draw.lines(self.surface, colour, False, run, pixels)
            elif pixels == 1:
                pygame.draw.aalines(self.surface, colour, False, run)
            else:
                for a, b in zip(run, run[1:]):
                    pygame.draw.aaline(self.surface, colour, a, b, pixels)

    def polygon(self, points, colour, outline=None, edge: bool = True) -> None:
        """A flat shape in the world. ``edge`` off: its edge is not smoothed (for shapes whose edges are drawn over anyway)."""
        cam = self._clip(self.camera(points))
        if cam is not None:
            self.fill(self.pixels(cam), colour, outline, edge)

    def glass(self, points, colour, alpha: int, rim: int | None = None) -> None:
        """A see-through polygon: ``alpha`` is how solid it is (0 to 255). ``rim`` draws its edge, more solid."""
        cam = self._clip(self.camera(points))
        if cam is None:
            return
        spots = self._pixel_array(cam)
        if np.abs(spots).max() > 16000.0:
            return
        spots = np.rint(spots).astype(int).tolist()
        pygame.gfxdraw.filled_polygon(self.surface, spots, (*colour, alpha))
        if rim is not None and self.smooth:
            pygame.gfxdraw.aapolygon(self.surface, spots, (*colour, rim))

    def ball(self, centre, radius: float, colour, outline=None) -> None:
        x, y, z = self._point(centre)
        if z < self.near + radius:
            return
        scale = self.focal / z
        spot = (self.cx + x * scale, self.cy - y * scale)
        if abs(spot[0]) > self._reach or abs(spot[1]) > self._reach:
            return
        size = max(2.0, scale * radius)
        self.disc(spot, size, colour)
        if outline is not None:
            self.disc(spot, size, outline, 1)

    def disc(self, spot, radius: float, colour, rim: int = 0) -> None:
        """A circle on the screen: filled, or (``rim`` pixels wide) only its edge."""
        if self.smooth:
            pygame.draw.aacircle(self.surface, colour, spot, radius, rim)
        else:
            pygame.draw.circle(self.surface, colour, spot, radius, rim)

    def survey(self, boxes: np.ndarray) -> list:
        """Work out, for all the boxes at once, where each one's corners land: what ``box`` needs to paint each.

        (Fifty boxes one at a time is fifty times the small fixed cost of each
        numpy call; all at once it is paid once.)
        """
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 6)
        if not len(boxes):
            return []
        corners = boxes[:, _CORNER_PICK]  # (boxes, 8, 3)
        cam = (corners - self.eye) @ self.basis.T
        z, across, up = cam[:, :, 2], cam[:, :, 0], cam[:, :, 1]
        tx, ty = self._spread
        wide, high = self._side
        ahead = z.max(axis=1) >= self.near
        whole = (z.min(axis=1) >= self.near) & (np.abs(across) <= tx * z).all(axis=1) & (np.abs(up) <= ty * z).all(axis=1)
        # All of it off one and the same side of the picture: nothing to paint.
        gone = ((across > wide * z).all(axis=1) | (across < -wide * z).all(axis=1) | (up > high * z).all(axis=1) | (up < -high * z).all(axis=1))  # fmt: skip
        show = (ahead & (whole | ~gone)).tolist()
        scale = self.focal / np.where(whole[:, None], z, 1.0)
        spots = np.stack((self.cx + across * scale, self.cy - up * scale), axis=2).tolist()
        whole, corners = whole.tolist(), corners.tolist()
        return [(corners[i], cam[i], spots[i] if whole[i] else None) if show[i] else None for i in range(len(boxes))]

    def box(self, surveyed, colour, haze: float = 0.0, top=None, fade=HAZE) -> None:
        """A solid box (one entry of ``survey``): paint only the faces turned toward the viewer.

        ``top``: the colour of its top, if that is another one. ``fade``: what far things fade towards (by ``haze``)."""
        if surveyed is None:
            return  # all of it is behind the viewer, or off the picture
        c, cam, spots = surveyed
        whole = spots is not None  # all in view: every corner's pixel is already worked out
        ex, ey, ez = self._eye
        for face in _BOX_FACES:
            p0, p1, p3 = c[face[0]], c[face[1]], c[face[3]]
            ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            vx, vy, vz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx  # the face's outward normal
            if nx * (ex - p0[0]) + ny * (ey - p0[1]) + nz * (ez - p0[2]) <= 0.0:
                continue  # facing away from the viewer
            if whole:
                outline = [spots[i] for i in face]
            else:  # part of the box is out of view: trim this face to the part that can be seen
                clipped = self._clip(cam[face])
                if clipped is None:
                    continue
                outline = self.pixels(clipped)
            length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            light = 0.5 + 0.5 * max(0.0, (nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]) / length)
            own = colour if top is None or nz <= 0.0 else top
            shade = (own[0] * light, own[1] * light, own[2] * light)
            if haze > 0.0:
                shade = _mix(shade, fade, haze)
            shade = (int(shade[0]), int(shade[1]), int(shade[2]))
            edge = (int(shade[0] * 0.55), int(shade[1] * 0.55), int(shade[2] * 0.55))
            self.fill(outline, shade, edge)

    def fill(self, spots: list, colour, outline=None, edge: bool = True) -> None:
        """A polygon from its pixels. With no ``outline`` its own colour is used to smooth its edge."""
        if colour is not None:
            pygame.draw.polygon(self.surface, colour, spots)
        if not edge and outline is None:
            return
        if self.smooth:
            pygame.draw.aalines(self.surface, colour if outline is None else outline, True, spots)
        elif outline is not None:
            pygame.draw.polygon(self.surface, outline, spots, 1)

    _fill = fill  # (its old name)

    def _clip(self, cam: np.ndarray) -> np.ndarray | None:
        """Cut a polygon down to the part the viewer can see (Sutherland-Hodgman clipping)."""
        z = cam[:, 2]
        if z.min() >= self.near:
            tx, ty = self._spread
            if (np.abs(cam[:, 0]) <= tx * z).all() and (np.abs(cam[:, 1]) <= ty * z).all():
                return cam  # all of it is in view: nothing to cut
        elif z.max() < self.near:
            return None
        points = cam.tolist()
        for a, b, c, d in self._planes:  # trim against one side of the pyramid at a time
            kept = []
            last = points[-1]
            last_side = a * last[0] + b * last[1] + c * last[2] + d
            for p in points:
                side = a * p[0] + b * p[1] + c * p[2] + d
                if (side >= 0.0) != (last_side >= 0.0):  # this edge crosses the plane: add the crossing point
                    t = last_side / (last_side - side)
                    kept.append([last[i] + (p[i] - last[i]) * t for i in range(3)])
                if side >= 0.0:
                    kept.append(p)
                last, last_side = p, side
            if len(kept) < 3:
                return None
            points = kept
        return np.array(points)


class _Part:
    """Some of a model's faces, ready to be painted: in paint order from any side, with their colours."""

    def __init__(self, model: Model, faces: list[int], centre, shaft=None):
        materials = [model.materials[model.face_material[k]] for k in faces]
        self.order = PaintOrder(model.points, [model.faces[k] for k in faces], [m.solid < 1.0 for m in materials])
        self.shaft = None if shaft is None else np.asarray(shaft, dtype=float) - centre  # a propeller turns about this
        # Only the points these faces use are kept (the order holds every point of the model, and the rest
        # would be turned and projected every frame for nothing).
        used = np.unique([i for piece in self.order.pieces for i in piece]).astype(int)
        renumber = np.full(len(self.order.xyz), -1)
        renumber[used] = np.arange(len(used))
        self.xyz = self.order.xyz[used] - np.asarray(centre, dtype=float)
        self.corners = [renumber[list(piece)].tolist() for piece in self.order.pieces]
        of = self.order.piece_face
        used = [materials[f] for f in of]
        self.count = len(of)
        self.normals = model.normals[faces][of] if self.count else np.zeros((0, 3))
        self.colour = 255.0 * np.array([m.colour for m in used]).reshape(-1, 3)
        self.shine = 255.0 * np.array([m.shine for m in used])
        self.gloss = np.array([max(1.0, m.gloss) for m in used])
        self.glow = np.array([m.glow is not None for m in used], dtype=bool)
        self.lamp = 255.0 * np.array([m.glow if m.glow is not None else (0.0, 0.0, 0.0) for m in used]).reshape(-1, 3)
        self.alpha = [int(round(255 * min(1.0, max(0.0, m.solid)))) for m in used]
        # Each lamp (an object made of a glowing material) gets a soft halo round it: where, how big, what colour.
        self.halo: list[int] = [-1] * self.count  # for each piece: which lamp it belongs to
        self.lamps: list[tuple[int, float, tuple]] = []  # (a point at its middle, its radius in metres, colour)
        owner: dict[str, int] = {}
        extra = []
        for piece, face in enumerate(of):
            if not self.glow[piece]:
                continue
            name = model.face_object[faces[face]]
            if name not in owner:
                mine = [p for p, f in enumerate(of) if self.glow[p] and model.face_object[faces[f]] == name]
                spots = np.concatenate([self.xyz[self.corners[p]] for p in mine])
                middle = spots.mean(axis=0)
                owner[name] = len(self.lamps)
                extra.append(middle)
                self.lamps.append((len(self.xyz) + len(extra) - 1, float(np.linalg.norm(spots - middle, axis=1).max()), tuple(int(v) for v in self.lamp[piece])))
            self.halo[piece] = owner[name]
        if extra:
            self.xyz = np.concatenate((self.xyz, np.array(extra)))
        # For painting quickly: for each piece, something that picks its corners out of the list of all the points.
        self.pick = [itemgetter(*c) for c in self.corners]
        self.plain = all(a >= 255 for a in self.alpha)  # nothing see-through in it


class DronePainter:
    """Paints the drone's 3D model (``env/model.py``, read from ``assets/quadcopter.obj``) into a view.

    Nothing about the drone's shape is in here: every face that is painted
    comes out of the model file. What this does is the photography:

    * Order. The faces are painted far-to-near, exactly, from wherever the
      viewer is (``PaintOrder``). The propellers are separate (they turn), and
      go on before the body when the viewer is below them and after it when
      above.
    * Light. Each face is one flat colour, worked out from which way it faces:
      a main light from above and to one side, a weaker one from the other
      side, light from the sky on whatever faces up (and a little off the
      floor on whatever faces down), and a highlight where a shiny face (the
      motors, the lens) reflects the main light at the viewer. Lamps glow
      whatever the light, and one that can be seen has a soft halo.
    * Smooth edges. The model is painted twice too big onto a copy of the
      patch of picture it covers, and the copy is shrunk back: each pixel
      becomes the average of four, so no edge is a staircase. (Four times too
      big when the drone is small in the picture. Two and four are the sizes
      that shrink back to exactly the picture that was there before.)
    * A propeller that is spinning is swapped for its blur (the model has both).
    """

    SPIN = 0.03  # a rotor turning faster than this (as a share of flat out) is shown as a blur
    KEY, FILL, SKY_LIGHT = 0.66, 0.16, 0.46  # how strong the main light, the light from the other side and the sky are
    FILL_FROM = (-0.62, 0.52, 0.26)  # where the weaker light comes from (a unit vector, near enough)
    SMALL, HUGE = 14_000, 700_000  # (pixels) a patch up to SMALL is painted four times too big; up to HUGE, twice

    def __init__(self, model: Model, centre=(0.0, 0.0, 0.0)):
        self.model = model
        centre = np.asarray(centre, dtype=float)
        numbered: dict[int, dict[str, list[int]]] = {}
        body = []
        for k, name in enumerate(model.face_object):
            kind, _, number = name.rpartition("_")
            if kind in ("propeller", "propeller_blur") and number.isdigit():
                numbered.setdefault(int(number), {}).setdefault(kind, []).append(k)
            else:
                body.append(k)
        self.body = _Part(model, body, centre)
        self.rotors: list[dict] = []
        for number in sorted(numbered):
            kinds = numbered[number]
            every = kinds.get("propeller", []) + kinds.get("propeller_blur", [])
            spots = model.points[np.unique([i for k in every for i in model.faces[k]])]
            shaft = spots.mean(axis=0)  # (a propeller is the same all the way round, so its middle is its shaft)
            radius = float(np.linalg.norm((spots - shaft)[:, :2], axis=1).max())
            still = _Part(model, kinds.get("propeller", kinds.get("propeller_blur", [])), centre, shaft)
            blur = _Part(model, kinds.get("propeller_blur", kinds.get("propeller", [])), centre, shaft)
            self.rotors.append(dict(number=number, still=still, blur=blur, shaft=shaft - centre, radius=radius))
        self.level = float(np.mean([r["shaft"][2] for r in self.rotors])) if self.rotors else 0.0
        low, high = model.bounds()
        self.reach = float(np.linalg.norm(np.maximum(np.abs(low - centre), np.abs(high - centre))))  # nothing is further out

    def _plan(self, eye, basis, focal, near, cx, cy, rotation, origin, speeds, clock):
        """What to paint and where it lands: None if the drone is behind the viewer (or the viewer is inside it).

        ``eye`` and ``basis`` (rows: right, up, ahead) are the viewer; ``focal``
        is in pixels and (``cx``, ``cy``) is the pixel straight ahead.
        """
        origin, eye = np.asarray(origin, dtype=float), np.asarray(eye, dtype=float)
        basis = np.asarray(basis, dtype=float)
        if float((origin - eye) @ basis[2]) < near + self.reach:
            return None
        inside = (eye - origin) @ rotation  # where the viewer is, in the model's own axes

        # What to paint, in order: (part, its points in the model's axes, the viewer as that part sees it, its normals).
        jobs = [(self.body, self.body.xyz, inside, self.body.normals)]
        turning = []
        for k, rotor in enumerate(self.rotors):
            speed = float(speeds[k]) if k < len(speeds) else 0.0
            if speed < self.SPIN:
                part, angle = rotor["still"], 0.0
            else:  # as under a strobe light, the blur seems to creep round far slower than the propeller really turns
                part, angle = rotor["blur"], (1.7 + 2.6 * speed) * clock * (1 if k % 2 else -1) + k
            c, s = math.cos(angle), math.sin(angle)
            turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            shaft = rotor["shaft"]
            away = float(np.linalg.norm(inside - shaft))
            turning.append((away, k, (part, (part.xyz - shaft) @ turn.T + shaft, (inside - shaft) @ turn + shaft, part.normals @ turn.T)))
        turning = [job for _, _, job in sorted(turning, key=lambda t: (-t[0], t[1]))]  # the furthest propeller first
        jobs = turning + jobs if inside[2] < self.level else jobs + turning
        jobs = [job for job in jobs if len(job[1])]  # (a model can have nothing in a part: no body, say)
        if not jobs:
            return None

        # Where on the picture does it all land?
        spots, lows, highs = [], [], []
        to_viewer = rotation.T @ basis.T  # the model's axes -> the viewer's, in one step
        shift = (origin - eye) @ basis.T
        for _, xyz, _, _ in jobs:
            cam = xyz @ to_viewer + shift
            scale = focal / cam[:, 2]
            pixels = np.empty((len(cam), 2))
            pixels[:, 0] = cx + cam[:, 0] * scale
            pixels[:, 1] = cy - cam[:, 1] * scale
            spots.append((pixels, cam[:, 2]))
            lows.append(pixels.min(axis=0))
            highs.append(pixels.max(axis=0))
        middle = (cx + shift[0] * focal / shift[2], cy - shift[1] * focal / shift[2])  # where the drone's own middle lands
        return inside, jobs, spots, (*np.min(lows, axis=0).tolist(), *np.max(highs, axis=0).tolist()), middle

    @staticmethod
    def _patch(bounds, width: int, height: int, beyond: int = 0):
        """The whole pixels that ``bounds`` covers of a picture ``width`` x ``height`` (and up to ``beyond`` outside it)."""
        left, top = max(-beyond, math.floor(bounds[0]) - 2), max(-beyond, math.floor(bounds[1]) - 2)
        right, bottom = min(width + beyond, math.ceil(bounds[2]) + 3), min(height + beyond, math.ceil(bounds[3]) + 3)
        return None if right <= left or bottom <= top else (left, top, right, bottom)

    def _times(self, smooth: bool, area: int) -> int:
        """How many times too big to paint a patch of ``area`` pixels (and then shrink it, for smooth edges)."""
        return 1 if not smooth or area > self.HUGE else 2 if area > self.SMALL else 4

    def _lay_on(self, canvas, cover, plan, rotation, corner, times: int, focal: float) -> None:
        """Paint what ``plan`` says onto ``canvas``, whose top left pixel is ``corner`` of the picture, ``times`` too big.

        ``cover``, if given, is a second canvas of the same size, on which
        everything is painted in white instead of in its colours: it ends up
        saying how much of each pixel the drone covers (see ``sprite``).
        """
        inside, jobs, spots, _, _ = plan
        key, fill, sky = np.asarray(LIGHT) @ rotation, np.asarray(self.FILL_FROM) @ rotation, rotation[2]
        polygon, see_through, disc = pygame.draw.polygon, pygame.gfxdraw.filled_polygon, pygame.gfxdraw.filled_circle
        white = (255, 255, 255)
        glare = []  # the lamps that were painted: (where, how big, colour)
        for (part, _, viewer, normals), (pixels, depth) in zip(jobs, spots):
            order = part.order.far_to_near(viewer)
            if not order:
                continue
            # Light: one flat colour for each face.
            to_viewer = viewer / float(np.linalg.norm(viewer))  # (the drone is small and the viewer far off: the same direction from every face)
            if not part.plain:  # a see-through face is lit on whichever side is looked at
                normals = np.where((normals @ to_viewer) < 0.0, -1.0, 1.0)[:, None] * normals
            half = to_viewer + key
            half /= np.linalg.norm(half)
            lit = self.SKY_LIGHT * (0.71 + 0.29 * (normals @ sky)) + self.KEY * np.maximum(normals @ key, 0.0) + self.FILL * np.maximum(normals @ fill, 0.0)
            gleam = part.shine * np.maximum(normals @ half, 0.0) ** part.gloss
            shade = part.colour * lit[:, None] + gleam[:, None]
            if part.lamps:
                shade[part.glow] = part.lamp[part.glow]
            shade = np.minimum(shade, 255.0).astype(int).tolist()
            points, pick, alpha = ((pixels - corner) * times).tolist(), part.pick, part.alpha
            if part.plain and cover is None:
                for piece in order:
                    polygon(canvas, shade[piece], pick[piece](points))
            else:
                for piece in order:
                    if alpha[piece] >= 255:
                        outline = pick[piece](points)
                        polygon(canvas, shade[piece], outline)
                        if cover is not None:
                            polygon(cover, white, outline)
                    else:
                        outline = [(int(x), int(y)) for x, y in pick[piece](points)]
                        see_through(canvas, outline, (*shade[piece], alpha[piece]))
                        if cover is not None:
                            see_through(cover, outline, (255, 255, 255, alpha[piece]))
            if part.lamps:
                halo = part.halo
                for lamp in {halo[piece] for piece in order} - {-1}:
                    at, radius, colour = part.lamps[lamp]
                    glare.append((points[at], times * focal * radius / float(depth[at]), colour))
        # A lamp that can be seen dazzles a little: a soft halo round it. (Seen = its own colour is still
        # what is on the picture at its middle, now that everything nearer has been painted over it.)
        wide, high = canvas.get_size()
        for (x, y), size, colour in glare:
            x, y = int(x), int(y)
            if 0 <= x < wide and 0 <= y < high and size < 2000 and max(abs(a - b) for a, b in zip(canvas.get_at((x, y))[:3], colour)) <= 8:
                for ring in (2.9, 2.6, 2.3, 2.0, 1.7, 1.4):
                    disc(canvas, x, y, max(1, int(ring * size)), (*colour, 8))
                    if cover is not None:
                        disc(cover, x, y, max(1, int(ring * size)), (255, 255, 255, 8))

    def paint(self, proj: _Projection, rotation: np.ndarray, origin, speeds=(), clock: float = 0.0) -> None:
        """Draw the drone: ``rotation`` (3 x 3) and ``origin`` put it in the world; ``speeds`` are its rotors' (0 to 1)."""
        plan = self._plan(proj.eye, proj.basis, proj.focal, proj.near, proj.cx, proj.cy, rotation, origin, speeds, clock)
        patch = None if plan is None else self._patch(plan[3], *proj.surface.get_size())
        if patch is None:
            return  # behind the viewer, or off the edge of the picture
        left, top, right, bottom = patch
        times = self._times(proj.smooth, (right - left) * (bottom - top))
        if times == 1:
            self._lay_on(proj.surface, None, plan, rotation, (0.0, 0.0), 1, proj.focal)
            return
        under = proj.surface.subsurface((left, top, right - left, bottom - top))
        canvas = pygame.transform.scale(under, (times * under.get_width(), times * under.get_height()))
        self._lay_on(canvas, None, plan, rotation, (left, top), times, proj.focal)
        pygame.transform.smoothscale(canvas, under.get_size(), under)

    def sprite(self, view, rotation: np.ndarray, origin, speeds=(), clock: float = 0.0):
        """The same drone as ``paint`` draws, as a cut-out picture that can be laid over any background later.

        ``view`` is the viewer: ``(eye, basis, focal, near, cx, cy, smooth,
        (width, height))``, the numbers a ``_Projection`` holds. The answer is
        ``(bytes, (w, h), (left, top), (x, y))``: the cut-out, its size, where
        its top left pixel goes on the picture, and where the middle of the
        drone is on the picture. None if there is nothing to see.

        The window's helper process makes these (``Helper``), so that the game
        need not wait while the drone is painted. A cut-out has to know, for
        each pixel, how much of it the drone covers. So the drone is painted
        twice: in its colours on black, and in white on black. The second says
        how much is covered; and the first, on black, is then each pixel's
        colour already multiplied by how much is covered, which is the form
        that lays over a background in one step (``BLEND_PREMULTIPLIED``).
        """
        eye, basis, focal, near, cx, cy, smooth, (width, height) = view
        rotation = np.asarray(rotation, dtype=float)
        plan = self._plan(eye, basis, focal, near, cx, cy, rotation, origin, speeds, clock)
        patch = None if plan is None else self._patch(plan[3], width, height, beyond=48)
        if patch is None:
            return None
        left, top, right, bottom = patch
        wide, high = right - left, bottom - top
        times = self._times(smooth, wide * high)
        colours, cover = pygame.Surface((times * wide, times * high)), pygame.Surface((times * wide, times * high))
        self._lay_on(colours, cover, plan, rotation, (left, top), times, focal)
        if times > 1:
            colours, cover = pygame.transform.smoothscale(colours, (wide, high)), pygame.transform.smoothscale(cover, (wide, high))
        cut_out = np.empty((high, wide, 4), dtype=np.uint8)
        cut_out[:, :, :3] = pygame.surfarray.array3d(colours).transpose(1, 0, 2)
        cut_out[:, :, 3] = pygame.surfarray.array3d(cover)[:, :, 1].T
        return cut_out.tobytes(), (wide, high), (left, top), plan[4]

    def footprint(self, rotation: np.ndarray, origin) -> list[tuple[float, float, float]]:
        """Where the drone's shadow falls, as circles ``(x, y, radius)``: one under the body and one under each propeller."""
        origin = np.asarray(origin, dtype=float)
        nearest = min((float(np.linalg.norm(r["shaft"][:2])) for r in self.rotors), default=0.16)
        circles = [(float(origin[0]), float(origin[1]), 0.5 * nearest)]
        for rotor in self.rotors:
            hub = rotor["shaft"] @ rotation.T + origin
            circles.append((float(hub[0]), float(hub[1]), rotor["radius"]))
        return circles


def sharp_picture(fine: Camera, shot: tuple, top: int = 0, bottom: int | None = None) -> np.ndarray:
    """Rows ``top`` to ``bottom`` of the picture that the camera ``fine`` takes at ``shot``.

    ``shot`` is ``(boxes, room, lens, basis, waypoint)``: the obstacles, the
    room's size, where the lens is, which way the camera points, and where the
    glowing target is. It is the picture ``Camera.render`` would take, made a
    quicker way. ``World.raycast`` tests every ray against every box. Here
    each box is first drawn as a rectangle on the picture (the one its eight
    corners fit in), and only the rays through that rectangle are tested
    against it.
    """
    boxes, room, origin, basis, waypoint = shot
    params, n = fine.params, fine.params.resolution
    bottom = n if bottom is None else bottom
    deep = bottom - top
    directions = fine.rays[top * n : bottom * n] @ basis
    d = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
    inv = 1.0 / d

    # The room: the lens is inside it, so each ray leaves through exactly one of its faces.
    t_axis = np.where(d > 0.0, (np.asarray(room, dtype=np.float64) - origin) * inv, -origin * inv)
    axis = np.argmin(t_axis, axis=1)
    dist = t_axis[np.arange(len(d)), axis]
    kind = np.where((axis == 2) & (d[:, 2] < 0.0), FLOOR_KIND, WALL_KIND).astype(np.int8)

    if len(boxes):
        lo, hi = boxes[:, :3], boxes[:, 3:]
        # Only the boxes within the camera's range of the lens can show (further is black, whatever it is).
        near = np.linalg.norm(np.clip(origin, lo, hi) - origin, axis=1) <= params.max_range
        lo, hi = lo[near], hi[near]
    if len(boxes) and len(lo):
        corners = np.stack([np.where(np.array([bool(i & 1), bool(i & 2), bool(i & 4)]), hi, lo) for i in range(8)], axis=1)
        seen = (corners - origin) @ basis.T  # (boxes, 8, 3): how far ahead, to the right and down each corner is
        ahead = seen[:, :, 0]
        focal = (n / 2.0) / math.tan(params.fov / 2.0)
        whole = (ahead < 0.02).any(axis=1)  # a corner beside or behind the lens: no telling where its edges fall
        safe = np.maximum(ahead, 0.02)
        cols, rows = n / 2.0 + focal * seen[:, :, 1] / safe - 0.5, n / 2.0 + focal * seen[:, :, 2] / safe - 0.5
        c0 = np.where(whole, 0, np.clip(np.floor(cols.min(axis=1)) - 1, 0, n)).astype(int).tolist()
        c1 = np.where(whole, n, np.clip(np.ceil(cols.max(axis=1)) + 2, 0, n)).astype(int).tolist()
        # (Rows are counted from the top of this band of the picture.)
        r0 = (np.where(whole, top, np.clip(np.floor(rows.min(axis=1)) - 1, top, bottom)) - top).astype(int).tolist()
        r1 = (np.where(whole, bottom, np.clip(np.ceil(rows.max(axis=1)) + 2, top, bottom)) - top).astype(int).tolist()
        dist2, kind2 = dist.reshape(deep, n), kind.reshape(deep, n)
        across = np.ascontiguousarray(inv.T).reshape(3, deep, n)  # 1 / (each ray's x, y and z), as three pictures
        low, high = (lo - origin).tolist(), (hi - origin).tolist()
        for b in range(len(lo)):
            if c1[b] <= c0[b] or r1[b] <= r0[b]:
                continue  # not in the picture at all
            rows, cols = slice(r0[b], r1[b]), slice(c0[b], c1[b])
            enter = leave = None
            for k in range(3):  # x, y, z: where does each ray cross this pair of the box's faces?
                part = across[k, rows, cols]
                t1, t2 = low[b][k] * part, high[b][k] * part
                first, last = np.minimum(t1, t2), np.maximum(t1, t2)
                enter = first if enter is None else np.maximum(enter, first, out=enter)
                leave = last if leave is None else np.minimum(leave, last, out=leave)
            np.maximum(enter, 0.0, out=enter)
            far = dist2[rows, cols]
            nearer = (leave >= enter) & (enter < far)
            far[nearer] = enter[nearer]
            kind2[rows, cols][nearer] = OBSTACLE_KIND

    # The waypoint's beacon: a small glowing ball.
    to_ball = origin - waypoint
    b = directions @ to_ball
    disc = b * b - (to_ball @ to_ball - 0.12 * 0.12)
    t_ball = -b - np.sqrt(np.maximum(disc, 0.0))
    nearer = (disc > 0.0) & (t_ball > 0.0) & (t_ball < dist)
    dist = np.where(nearer, t_ball, dist)
    kind[nearer] = TARGET_KIND
    return fine.develop(origin, directions, dist, kind).reshape(deep, n, 3)


def _helper_main(address: str, centre) -> None:
    """What the helper process does: makes each picture it is asked for, and sends it back. Until it is told to stop."""
    from multiprocessing.connection import Client

    key = sys.stdin.buffer.read()  # (the window sends the key down a private pipe, where no other program can read it)
    pipe = Client(address, authkey=key)
    painter, fine = None, None
    while True:
        try:
            job = pipe.recv()
        except (EOFError, OSError):
            return  # the window has gone
        if job is None:
            return
        kind, slot, payload = job
        try:
            if kind == "drone":
                if painter is None:
                    painter = DronePainter(drone_model(), centre)
                result = painter.sprite(*payload)
            else:
                params, shot = payload
                if fine is None or fine.params != params:
                    fine = Camera(params)
                result = sharp_picture(fine, shot).tobytes()
        except Exception:  # a picture that cannot be made: the window is told so, and paints it itself
            result = False
        try:
            pipe.send((kind, slot, result))
        except (EOFError, OSError):
            return


class Helper:
    """A second Python process that makes pictures for the window, so that the game does not wait for them.

    Painting the drone (hundreds of small faces) and taking the sharp camera
    picture for the panel are the two slowest things in a frame, and neither
    has to be finished within the frame it was asked in: a picture of the
    drone as it was a sixtieth of a second ago looks the same. So the window
    hands those two jobs to this helper, which runs on another core of the
    processor, and carries on drawing. When an answer comes back it is used;
    until then the last one is.

    Each kind of job has numbered "slots" (the drone in the main view is one,
    the drone in the close-up another). A slot does one job at a time: asking
    again before the answer is back does nothing, so the helper never falls
    behind. Each job carries a ``tag``, handed back with the answer, to say
    which moment the answer is of.

    The helper takes a second or two to start. Until it has, and if it cannot
    be started, or stops, nothing is handed over and the window paints
    everything itself, as it does when there is no window at all.

    (It is started as an ordinary program, ``python -c ...``, and not with
    ``multiprocessing.Process``: on Windows that would run the script that
    opened the window a second time, inside the helper.)
    """

    def __init__(self, centre):
        import queue
        import secrets
        import subprocess
        import threading
        from multiprocessing.connection import Listener
        from pathlib import Path

        self.alive = True
        self._pipe = None  # the line to the helper, once it has rung in
        self._lock = threading.Lock()  # (the two dictionaries below are also written from the receiving thread)
        self._asked: dict[tuple, object] = {}  # (kind, slot) -> the tag of the job that is out
        self._answers: dict[tuple, tuple] = {}  # (kind, slot) -> (tag, result) of the last answer
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()  # jobs on their way to the helper
        self._key = key = secrets.token_bytes(32)
        self._listener = Listener(authkey=key)  # a named pipe on Windows, a local socket elsewhere: never the network
        self._address = self._listener.address
        code = "import sys; from env.rendering import _helper_main; _helper_main(sys.argv[1], [float(v) for v in sys.argv[2:5]])"
        quiet = dict(os.environ, PYGAME_HIDE_SUPPORT_PROMPT="1", SDL_VIDEODRIVER="dummy")  # it never opens a window
        self._process = subprocess.Popen(
            [sys.executable, "-c", code, str(self._listener.address), *(repr(float(v)) for v in centre)],
            cwd=str(Path(__file__).resolve().parent.parent), env=quiet, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
        self._process.stdin.write(key)
        self._process.stdin.close()
        self._threads = [threading.Thread(target=self._receive, daemon=True)]
        self._threads[0].start()

    # The window itself never touches the line to the helper: one thread sends the jobs down it and another
    # takes the answers off it. If the window did both, between frames, this could happen: the helper is half
    # way through sending a big picture back and cannot go on until the window takes it; the window is sending
    # the helper a big job and cannot go on until the helper takes that. Each waits for the other, for ever,
    # and the game freezes. (It needs a room of some 150 boxes for a job to be that big. It did happen.)
    def _receive(self) -> None:
        """Wait for the helper to ring in, then take its answers off the line as they come. (On a thread of its own.)"""
        import threading

        try:
            pipe = self._listener.accept()
        except Exception:
            self.alive = False
            return
        finally:
            self._listener.close()
        sender = threading.Thread(target=self._send, args=(pipe,), daemon=True)
        self._threads.append(sender)
        sender.start()
        self._pipe = pipe
        try:
            while True:
                kind, slot, result = pipe.recv()
                with self._lock:
                    self._answers[(kind, slot)] = (self._asked.pop((kind, slot), None), result)
        except Exception:  # the line has gone dead: the helper has stopped, or been stopped
            self.alive = False

    def _send(self, pipe) -> None:
        """Pass the jobs on to the helper, in the order they were asked for. (On a thread of its own.)"""
        try:
            while True:
                job = self._jobs.get()
                pipe.send(job)
                if job is None:  # that was "stop"
                    return
        except Exception:
            self.alive = False

    @property
    def ready(self) -> bool:
        """Has the helper started, and is it still there?"""
        if self.alive and self._process.poll() is not None:
            self.alive = False  # it has stopped
        return self.alive and self._pipe is not None

    def ask(self, kind: str, slot, tag, payload) -> bool:
        """Hand over a job, unless this slot's last one is still out. True if it was handed over. Never waits."""
        if not self.ready:
            return False
        with self._lock:
            if (kind, slot) in self._asked:
                return False
            self._asked[(kind, slot)] = tag
        self._jobs.put((kind, slot, payload))
        return True

    def answer(self, kind: str, slot):
        """The last answer for this slot, as ``(tag, result)``; None if there has been none. Never waits."""
        with self._lock:
            return self._answers.get((kind, slot))

    def close(self) -> None:
        """Tell the helper to stop, and do not come back until it has."""
        told = self.ready
        self.alive = False  # (nothing more is handed over)
        self._jobs.put(None)  # "stop": the sending thread passes it on, and stops too
        try:
            self._process.wait(timeout=3.0 if told else 0.0)
        except Exception:  # it did not go by itself (or was never told to: it had not started yet)
            self._process.terminate()
            try:
                self._process.wait(timeout=5.0)
            except Exception:
                pass
        if self._pipe is None:
            # It never rang in, so the receiving thread is still waiting for it to. Ring in ourselves and hang up:
            # the thread takes that for the helper, finds the line dead, and ends.
            try:
                from multiprocessing.connection import Client

                Client(self._address, authkey=self._key).close()
            except Exception:
                pass  # (the helper got there first after all, or the thread had already given up)
        for thread in list(self._threads):  # (with the helper gone the line is dead, and both threads see that and end)
            thread.join(timeout=2.0)
        for thread in list(self._threads):  # (the receiving thread starts the sending one: wait for that too)
            thread.join(timeout=2.0)
        if self._pipe is not None:
            self._pipe.close()


def view_yaw(had: float, m) -> float:
    """Which way the third-person viewer faces, given the way it faced a moment ago and the drone's axes.

    It faces the way the nose points on the map. Not while the drone is going over, though: half-way
    through a loop the nose points back the way it came, and a viewer that followed it would swing
    right round the drone and back again. So while the drone is on its side or its back the viewer
    takes whichever is nearer to where it was looking: the nose's way or the opposite. (And with the
    nose straight up or down, which is no way at all, it stays as it was.)
    """
    if m[0] * m[0] + m[3] * m[3] <= 0.05:
        return had
    nose = math.atan2(m[3], m[0])
    if m[8] > 0.3:  # the right way up (within about 70 degrees): the nose's way, as ever
        return nose
    off = math.atan2(math.sin(nose - had), math.cos(nose - had))
    return nose if abs(off) <= math.pi / 2 else math.atan2(-m[3], -m[0])


class Renderer:
    _open = 0  # how many renderers there are: they share pygame's display and its fonts

    def __init__(
        self, env, window: bool = True, title: str = "Quadcopter simulator", scale: float | None = None,
        helper: bool | None = None,
    ):  # fmt: skip
        """``scale`` is pixels per layout unit. Left out, a window is drawn at the display's own scale (1.5 where
        Windows is set to 150%: the size it always was, but every pixel drawn, none stretched), or smaller if
        that would not fit the desktop; and a picture that is only drawn in memory is made at 1.

        ``helper``: have a second process make the slow pictures (see ``Helper``). Left out, a window on
        the screen has one, and a picture that is only drawn in memory does not."""
        on_screen = window and os.environ.get("SDL_VIDEODRIVER") != "dummy"
        #: Windows' display scale (1.5 for "150%"); 1 anywhere else. A mouse moves this many times as many
        #: pixels for the same movement of the hand as it did before the window was drawn at the display's own pixels.
        self.system_scale = system_scale() if on_screen else 1.0
        pygame.display.init()
        pygame.font.init()
        Renderer._open += 1
        self._closed = False
        if scale is None:
            scale = 1.0
            if on_screen:
                try:
                    scale = window_scale(self.system_scale, pygame.display.get_desktop_sizes()[0])
                except (pygame.error, IndexError):
                    scale = window_scale(self.system_scale)
        self.scale = scale = max(0.5, float(scale))
        self.env = env
        self.window = window
        self.view_w, self.view_h, self.panel_w = self.u(VIEW_W), self.u(VIEW_H), self.u(PANEL_W)
        size = (self.view_w + self.panel_w, self.view_h)
        if window:
            self.screen = pygame.display.set_mode(size)
            pygame.display.set_caption(title)
        else:
            self.screen = pygame.Surface(size)
        self.view = self.screen.subsurface((0, 0, self.view_w, self.view_h))
        self.inset = self.view.subsurface((self.view_w - self.u(250), self.u(10), self.u(240), self.u(190)))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", self.u(15))
        self.small = pygame.font.SysFont("consolas", self.u(13))
        self.medium = pygame.font.SysFont("consolas", self.u(19), bold=True)
        self.big = pygame.font.SysFont("consolas", self.u(30), bold=True)

        self._labels: dict[tuple, pygame.Surface] = {}
        self.trail: deque = deque(maxlen=300)
        self.path: list = []  # the planned route, as (x, y, z) corners; drawn as a yellow line
        #: A Mapper (env/perception_mapper.py). When set, the map panel shows what the
        #: drone has discovered with its camera (and, as grey fog, where it has not looked
        #: yet), and the real obstacles only as faint outlines.
        self.mapper = None
        self.view_mode = ROOM  # where the viewer stands: ROOM, CHASE or FPV
        self.smooth = True  # anti-aliasing: edges that only partly cover a pixel only partly colour it
        self.sharp_camera = True  # the camera picture on the panel at FEED x FEED; off: the drone's own 32 x 32
        self._paints: list = []  # the colours of every box, sides and top (see _box_paints) ...
        self._paints_of = None  # ... and the boxes those are of
        self.keep_still = True  # room view: paint the room and its boxes once and keep the picture (see _draw_still)
        #: The faint grid lines on the floor, walls and ceiling drawn without smoothing, which takes a fifth off the
        #: time a frame takes. ``governor`` turns this on by itself when the computer is not keeping up with 60
        #: frames a second, and off again when it has time to spare. (Only a window on the screen has a governor.)
        self.thrifty = False
        self.governor = on_screen
        self._shown_at: float | None = None  # when the last frame was shown
        self._work: float | None = None  # how long a frame has been taking to make (s), smoothed
        self._still: pygame.Surface | None = None  # that picture ...
        self._still_of, self._still_key = None, None  # ... and what it is a picture of
        self._still_haze: list[float] = []
        self._still_spans: list = []  # the patch of the view each box covers
        self.show_frustum = False  # draw what the camera can see
        self.show_hud = False  # compass, speed and height drawn over the 3D view
        self.show_waypoint = True  # draw the green ball at the waypoint
        self.waypoint_name = "WAYPOINT"  # what the panel calls it
        self.direction_only = False  # the panel gives only which way the waypoint is, not how far (see below)
        #: Round markers painted on the floor: (x, y, radius, colour). A fifth number is the
        #: height of a marker that is up on top of a box.
        self.pads: list[tuple] = []
        #: The charging station, painted on the floor with a lightning bolt: (x, y, radius). None for no station.
        self.charger: tuple[float, float, float] | None = None
        #: (x, y) of a column of light, to show the pilot where to go, or (x, y, height) for
        #: one that stands on top of a box. None for no beacon.
        self.beacon: tuple | None = None
        #: Openings to light up (a race's gates): (x, y, z, facing, width, height, colour) each. ``facing`` is the
        #: way it is flown through: 0 east, 1 north, 2 west, 3 south.
        self.gates: list[tuple] = []
        #: What the compass marker and the panel's "TO ..." point at, when that is not the simulator's own
        #: waypoint: (x, y, z). Where the drone is, is taken from its own position fix, as ever.
        self.aim: tuple | None = None
        #: How strong the radio of somebody who is lost is, 0 to 1 (missions.py). Then there is nothing for the compass
        #: marker to point at: it is not drawn, and the panel shows the signal where it shows the way. None: as usual.
        self.signal: float | None = None
        self.parcels = 0  # how many parcels are slung under the drone
        self.azimuth = math.radians(-22.0)  # room view: where the viewer stands around the room
        self.elevation = math.radians(27.0)
        self._view_yaw = 0.0  # third person: the way the drone's nose points, on the map
        self.look_up = 0.0  # rad: first person looks this far up from the nose (a racing drone's camera is tilted so)
        self._frame = 0
        self._model = DronePainter(drone_model(), env.dyn.airframe.com)
        self._fine: Camera | None = None  # the camera that draws the panel's picture (never the drone's own)
        self._fine_like = None
        self._shot: tuple | None = None  # the sharp camera picture that is half made: when and where it is of ...
        self._feed_top: np.ndarray | None = None  # ... its top half ...
        self._feed: np.ndarray | None = None  # ... and the whole of it, once made, until the panel has shown it
        self._projection = self._make_projection()
        self._helper: Helper | None = None
        self._feed_of = None  # the boxes that the helper's last camera picture was taken of
        if on_screen if helper is None else helper:
            try:
                self._helper = Helper(env.dyn.airframe.com)
            except Exception:  # no second process to be had: the window does the work itself
                self._helper = None

        # A square with a round hole, to trim the artificial horizon into a circle. (It is made four
        # times too big and shrunk, which leaves the hole with a smooth edge.)
        self._horizon_radius = r = self.u(72)
        big = pygame.Surface((8 * r, 8 * r), pygame.SRCALPHA)
        big.fill((*PANEL_BG, 255))
        pygame.draw.circle(big, (0, 0, 0, 0), (4 * r, 4 * r), 4 * (r - 1))
        self._horizon_mask = pygame.transform.smoothscale(big, (2 * r, 2 * r))

    # ------------------------------------------------------------------ public
    def u(self, units: float) -> int:
        """Layout units -> whole pixels."""
        return int(round(units * self.scale))

    @property
    def chase(self) -> bool:
        """True when the viewer is travelling with the drone (third or first person)."""
        return self.view_mode != ROOM

    @chase.setter
    def chase(self, on: bool) -> None:
        self.view_mode = CHASE if on else ROOM

    def next_view(self) -> str:
        """Step to the next viewpoint: room -> third person -> first person -> room."""
        self.view_mode = {ROOM: CHASE, CHASE: FPV, FPV: ROOM}[self.view_mode]
        return self.view_mode

    def orbit(self, d_azimuth: float, d_elevation: float = 0.0) -> None:
        """Walk the viewer around the room (radians). Only the room view uses this."""
        self.azimuth += d_azimuth
        self.elevation = min(math.radians(85.0), max(math.radians(5.0), self.elevation + d_elevation))

    def ground_axes(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Which way "away from the viewer" and "to the viewer's right" point on the floor."""
        f = self._projection.forward
        n = math.hypot(f[0], f[1]) or 1.0
        fx, fy = f[0] / n, f[1] / n
        return (fx, fy), (fy, -fx)

    def pick(self, pixel, height: float) -> tuple[float, float] | None:
        """World (x, y) under a pixel of the 3D view, on the horizontal plane at ``height``."""
        if not (0 <= pixel[0] < self.view_w and 0 <= pixel[1] < self.view_h):
            return None
        proj = self._projection
        d = proj.ray(pixel)
        if abs(d[2]) < 1e-6:
            return None
        t = (height - proj.eye[2]) / d[2]
        if t <= 0.0:
            return None
        hit = proj.eye + t * d
        return float(hit[0]), float(hit[1])

    def clear_trail(self) -> None:
        self.trail.clear()

    def draw(
        self,
        hud=(),
        footer=(),
        banner: str | None = None,
        banner_colour=(255, 96, 96),
        note: str | None = None,
        status=(),
        note_colour=TEXT,
    ) -> None:
        """Paint one frame (without showing it yet).

        ``hud`` lines go top left, ``status`` lines top right, ``footer`` lines
        along the bottom, and ``banner`` (with a smaller ``note`` under it) is
        the big message across the middle.
        """
        dyn, u = self.env.dyn, self.u
        self.trail.append(dyn.position)
        self._projection = proj = self._make_projection()

        if self.view_mode == ROOM and self.keep_still and not self.env.world.movers:  # (boxes that move cannot be kept)
            self._draw_still(proj)
        else:
            self.view.fill(BACKGROUND)
            self._draw_room(proj)
            self._draw_things(proj)
        if self.view_mode == ROOM:
            self._draw_closeup(proj)
        elif self.show_hud:
            self._draw_hud(proj)

        if self.view_mode == ROOM:  # (the close-up is in the top right corner: a long line goes on to the next)
            hud = self._folded(hud, self.view_w - u(250) - u(12) - u(10))
        for i, line in enumerate(hud):
            self.view.blit(self._cached(line, self.font, TEXT), (u(12), u(10) + u(19) * i))
        top = u(210) if self.view_mode == ROOM else u(10)  # in the room view the close-up sits in this corner
        for i, line in enumerate(status):
            text = self._cached(line, self.medium, TEXT)
            self.view.blit(text, (self.view_w - u(14) - text.get_width(), top + u(24) * i))
        for i, line in enumerate(footer):
            self.view.blit(self._cached(line, self.small, DIM), (u(12), self.view_h - u(20) - u(16) * (len(footer) - 1 - i)))
        lower = u(19) * max(0, len(hud) - BANNER_CLEAR)  # the big message moves down to stay clear of the lines above it
        if banner:
            text = self._cached(banner, self.big, banner_colour)
            self.view.blit(text, text.get_rect(center=(self.view_w // 2, u(110) + lower)))
        if note:
            text = self._cached(note, self.font, note_colour)
            self.view.blit(text, text.get_rect(center=(self.view_w // 2, u(142) + lower)))
        # The panel is only repainted on every third frame (20 times a second).
        # Numbers that change 60 times a second are a blur anyway, and the old
        # picture simply stays on the screen in between. The two frames in
        # between each take half of the next sharp camera picture, so that no
        # frame has all the work to do and the game does not stutter. (The
        # picture is of one moment: the one at which its first half was begun.)
        phase = self._frame % 3
        helper = self._helper if self._helper is not None and self._helper.ready else None
        if helper is not None:
            # With a helper: it is asked for the next picture as each panel is painted, and the panel shows the
            # last one that has come back. (None yet, or the room has changed since: one is made on the spot.)
            got = helper.answer("feed", 0) if self.sharp_camera else None
            if got is not None and got[1] and got[0] is self.env.world.obstacles:
                self._feed = np.frombuffer(got[1], dtype=np.uint8).reshape(FEED, FEED, 3)
            elif self._feed_of is not self.env.world.obstacles:
                self._feed = None
            if phase == 0:
                self._draw_panel()
            elif phase == 1 and self.sharp_camera:
                room = self.env.world.obstacles
                if helper.ask("feed", 0, room, (self._fine_camera().params, self._camera_shot())):
                    self._feed_of = room
        elif phase == 0:
            self._draw_panel()
            self._feed = None  # shown: the next one is made afresh
        elif self.sharp_camera and phase == 1:
            self._shot, self._shot_of = self._camera_shot(), self.env.world.obstacles
            self._feed_top = self._camera_rows(self._shot, 0, FEED // 2)
        elif self.sharp_camera and self._shot is not None:
            # (The room's boxes are a new list whenever one is added or the room is rebuilt: a picture half made
            # of a room that has changed since is dropped, and the panel makes one on the spot.)
            if self._shot_of is self.env.world.obstacles:
                self._feed = np.concatenate((self._feed_top, self._camera_rows(self._shot, FEED // 2, FEED)))
            self._shot = None
        self._frame += 1

    def _folded(self, lines, width: int) -> list[str]:
        """``lines``, with any that is wider than ``width`` pixels carried on to a line of its own (indented)."""
        out = []
        for line in lines:
            while self.font.size(line)[0] > width:
                low, high = 0, len(line)  # how much of the line fits (found by halving: measuring words is slow)
                while high - low > 1:
                    middle = (low + high) // 2
                    low, high = (middle, high) if self.font.size(line[:middle])[0] <= width else (low, middle)
                # Break at the last gap that fits: between two remarks if there is one ("a   b"), else two words.
                fits = [i for i in range(1, low + 1) if line[i] == " " and line[i - 1] != " "]
                wide = [i for i in fits if line[i : i + 3] == "   " and i > len(line) // 4]
                if not fits or fits[-1] < 8:
                    break  # (one long word: it is left as it is)
                cut = wide[-1] if wide else fits[-1]
                out.append(line[:cut])
                line = "    " + line[cut:].lstrip()
            out.append(line)
        return out

    def present(self, fps: int = 60) -> None:
        if self.window:
            pygame.display.flip()
            if self.governor:
                self._govern(time.perf_counter())
            self.clock.tick(fps)
            self._shown_at = time.perf_counter()

    def _govern(self, now: float, allowed: float = 1.0 / 60.0) -> None:
        """Keep the frame rate up: if frames are taking too long to make, give up the smoothing of the grid lines.

        ``now`` is when this frame was finished. The time since the last one
        was shown is how long it took to make (the wait that keeps the game to
        60 frames a second comes after). Thrift starts when that has crept up
        to within a twentieth of the time allowed, and stops when it has fallen
        to 0.7 of it: far enough below that turning the smoothing back on does
        not bring it straight back up.
        """
        if self._shown_at is None:
            return
        work = min(now - self._shown_at, 3.0 * allowed)  # (one long hitch is not a trend)
        self._work = work if self._work is None else 0.95 * self._work + 0.05 * work
        if not self.thrifty and self._work > 0.95 * allowed:
            self.thrifty = True
        elif self.thrifty and self._work < 0.70 * allowed:
            self.thrifty = False

    def render(self):
        """Used by ``env.render()``."""
        dyn = self.env.dyn
        self.draw(hud=(f"t = {dyn.time:5.1f} s   {self.env.distance_to_waypoint():.2f} m from target",))
        if self.window:
            pygame.event.pump()
            self.present(self.env.metadata["render_fps"])
            return None
        return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2))

    def close(self) -> None:
        if self._helper is not None:
            self._helper.close()
            self._helper = None
        if self._closed:
            return
        self._closed = True
        Renderer._open -= 1
        if Renderer._open <= 0:  # the last one: another renderer's fonts would stop working if pygame's were shut down
            Renderer._open = 0
            pygame.display.quit()
            pygame.font.quit()

    # ------------------------------------------------------------------ the 3D view
    def _make_projection(self) -> _Projection:
        dyn, s = self.env.dyn, self.scale
        look = dict(px=s, smooth=self.smooth)
        if self.view_mode == FPV:
            # First person: the eye is at the camera lens and looks along the
            # drone's nose, so the picture leans and pitches with the drone.
            m = quat_to_matrix(dyn.quat)
            nose, up = np.array((m[0], m[3], m[6])), np.array((m[2], m[5], m[8]))
            if self.look_up:
                c, sn = math.cos(self.look_up), math.sin(self.look_up)
                nose, up = c * nose + sn * up, c * up - sn * nose
            eye = dyn.body_to_world(*dyn.airframe.camera_pos)
            return _Projection(self.view, eye, nose, focal=400.0 * s, near=0.04, up=up, **look)
        if self.view_mode == CHASE:
            # Third person: the viewer is bolted to the drone, always the same
            # distance behind its tail and above it, and turns exactly as the
            # drone turns. So the drone is always seen from the same side. (The
            # viewer does not lean when the drone leans: the room stays level.)
            self._view_yaw = view_yaw(self._view_yaw, quat_to_matrix(dyn.quat))
            c, sn = math.cos(self._view_yaw), math.sin(self._view_yaw)
            eye = (dyn.x - 1.6 * c, dyn.y - 1.6 * sn, dyn.z + 0.75)
            look_at = (dyn.x + 0.6 * c, dyn.y + 0.6 * sn, dyn.z)
            return _Projection(self.view, eye, np.subtract(look_at, eye), focal=500.0 * s, **look)
        w, d, h = self.env.world.size
        centre = np.array([w / 2, d / 2, 0.3 * h])
        ce = math.cos(self.elevation)
        offset = np.array([ce * math.sin(self.azimuth), -ce * math.cos(self.azimuth), math.sin(self.elevation)])
        # Far enough back to see the whole room: 12 m for the standard 8 x 6 x 4 m one, more for a bigger one.
        back = 12.0 * max(w / 8.0, d / 6.0, h / 4.0)
        return _Projection(self.view, centre + back * offset, -offset, focal=760.0 * s, **look)

    def _box_paints(self) -> list:
        """The colours of every box: ``(sides, top)`` each. (Looked up afresh only when the boxes change.)"""
        world = self.env.world
        if self._paints_of is not world.obstacles:
            self._paints = [paint(look, box) for look, box in zip(world.looks, world.obstacles.tolist())]
            self._paints_of = world.obstacles
        return self._paints

    def _draw_room(self, proj: _Projection, moving: bool = True) -> None:
        w, d, h = self.env.world.size
        tint = scene(self.env.world.scene)  # the room's own colours go with the kind of place it is
        ex, ey, ez = proj._eye
        # A wall is only painted when the viewer is on the room's side of it.
        # From outside, the near walls would hide everything; from inside,
        # every wall is seen from the room's side and all of them are painted.
        if ey > 0.0:
            self._draw_wall(proj, (0, 0, 0), (w, 0, 0), h, tint["WALL_NS"], tint["WALL_GRID"])
        if ey < d:
            self._draw_wall(proj, (0, d, 0), (w, d, 0), h, tint["WALL_NS"], tint["WALL_GRID"])
        if ex > 0.0:
            self._draw_wall(proj, (0, 0, 0), (0, d, 0), h, tint["WALL_EW"], tint["WALL_GRID"])
        if ex < w:
            self._draw_wall(proj, (w, 0, 0), (w, d, 0), h, tint["WALL_EW"], tint["WALL_GRID"])
        for level, colour, seen in ((h, tint["CEILING"], ez < h), (0.0, tint["FLOOR"], ez > 0.0)):
            if not seen:
                continue
            proj.polygon([(0, 0, level), (w, 0, level), (w, d, level), (0, d, level)], colour, edge=False)
            for x in range(int(w) + 1):
                proj.line((x, 0, level), (x, d, level), tint["GRID"], plain=self.thrifty)
            for y in range(int(d) + 1):
                proj.line((0, y, level), (w, y, level), tint["GRID"], plain=self.thrifty)

        # Shadows straight down onto the floor make heights readable. (Only of what hangs or stands above the
        # floor: a box that stands on the floor hides its own shadow, from wherever it is looked at.)
        for x0, y0, z0, x1, y1, _ in self.env.world.obstacles.tolist():
            if z0 > 0.0:
                proj.polygon([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], SHADOW)
        for pad in self.pads:
            if len(pad) < 5 or pad[4] <= 0.0:  # (a pad up on a box is painted with the box: see _draw_things)
                self._draw_pad(proj, pad, 0.0)
        if self.charger is not None:
            x, y, radius = self.charger
            proj.polygon(_UNIT_CIRCLE * radius + (x, y, 0.0), tuple(int(0.28 * c) for c in CHARGER), CHARGER)
            proj.polygon(_BOLT * (0.8 * radius) + (x, y, 0.0), CHARGER)
        dyn = self.env.dyn
        if moving and self.view_mode != FPV and self.env.world.top_under(dyn.x, dyn.y, dyn.z) <= 0.0:
            self._draw_shadow(proj, 0.0)  # (when it is over a box its shadow is painted with the box)
        if moving and self.show_waypoint:
            wx, wy, _ = self.env.waypoint
            proj.polygon(_UNIT_CIRCLE * 0.25 + (wx, wy, 0.0), None, TARGET)
        for x, y in ((0, 0), (w, 0), (w, d), (0, d)):
            proj.line((x, y, 0), (x, y, h), EDGE)
        proj.polygon([(0, 0, h), (w, 0, h), (w, d, h), (0, d, h)], None, EDGE)

    def _draw_shadow(self, proj: _Projection, height: float) -> None:
        """The drone's shadow on whatever is straight below it: its body and its four propellers."""
        dyn = self.env.dyn
        rotation = np.array(quat_to_matrix(dyn.quat)).reshape(3, 3)
        for x, y, radius in self._model.footprint(rotation, dyn.position):
            proj.polygon(_UNIT_CIRCLE[::2] * radius + (x, y, height), SHADOW)

    @staticmethod
    def _draw_pad(proj: _Projection, pad, height: float) -> None:
        x, y, radius, colour = pad[:4]
        dark = tuple(int(0.28 * c) for c in colour)
        proj.polygon(_UNIT_CIRCLE * radius + (x, y, height), dark, colour)
        proj.polygon(_UNIT_CIRCLE * (0.55 * radius) + (x, y, height), None, colour)

    def _draw_on_top(self, proj: _Projection, box, moving: bool = True) -> None:
        """What lies on top of a box: a landing pad, the drone's shadow. Painted straight after the box itself."""
        x0, y0, _, x1, y1, top = box
        if proj._eye[2] <= top:
            return  # the viewer is looking at the box from below its top
        for pad in self.pads:
            if len(pad) > 4 and abs(pad[4] - top) < 1e-6 and x0 <= pad[0] <= x1 and y0 <= pad[1] <= y1:
                self._draw_pad(proj, pad, top + 0.004)
        dyn = self.env.dyn
        if moving and self.view_mode != FPV and x0 <= dyn.x <= x1 and y0 <= dyn.y <= y1 and self.env.world.top_under(dyn.x, dyn.y, dyn.z) == top:
            self._draw_shadow(proj, top + 0.004)

    def _draw_wall(self, proj: _Projection, a, b, height: float, colour, lines=WALL_GRID) -> None:
        """One wall, standing on the floor line from ``a`` to ``b``, with a one-metre grid on it."""
        (ax, ay, _), (bx, by, _) = a, b
        proj.polygon([(ax, ay, 0.0), (bx, by, 0.0), (bx, by, height), (ax, ay, height)], colour, edge=False)
        plain = self.thrifty
        length = math.hypot(bx - ax, by - ay)
        for i in range(1, int(length)):
            x, y = ax + (bx - ax) * i / length, ay + (by - ay) * i / length
            proj.line((x, y, 0.0), (x, y, height), lines, plain=plain)
        for z in range(1, int(height)):
            proj.line((ax, ay, z), (bx, by, z), lines, plain=plain)
        proj.line((ax, ay, 0.0), (bx, by, 0.0), EDGE)

    def _things(self) -> list[tuple[int, tuple]]:
        """Everything that stands in the room, as (what it is, the box it fills): 0 an obstacle, 1 the target, 2 the drone, 3 the beacon."""
        env = self.env
        things = [(0, box) for box in env.world.obstacles.tolist()]
        if self.show_waypoint:
            wx, wy, wz = env.waypoint
            things.append((1, (wx - 0.12, wy - 0.12, wz - 0.12, wx + 0.12, wy + 0.12, wz + 0.12)))
        if self.view_mode != FPV:  # in first person you are inside the drone, so it is not drawn
            x, y, z = env.dyn.position
            # (A little smaller than the drone, so that standing on a roof it is wholly above the roof.)
            things.append((2, (x - 0.22, y - 0.22, z - 0.06, x + 0.22, y + 0.22, z + 0.08)))
        if self.beacon is not None:
            bx, by = self.beacon[:2]
            foot = self.beacon[2] if len(self.beacon) > 2 else 0.0
            things.append((3, (bx - 0.2, by - 0.2, foot, bx + 0.2, by + 0.2, foot + min(2.4, env.world.size[2] - foot))))
        for k, (gx, gy, gz, facing, width, height, _) in enumerate(self.gates):  # (4, 5, ...: the lit openings)
            deep, wide = (0.05, width / 2) if facing % 2 == 0 else (width / 2, 0.05)
            things.append((4 + k, (gx - deep, gy - wide, gz - height / 2, gx + deep, gy + wide, gz + height / 2)))
        return things

    def to_aim(self) -> tuple[float, float, float]:
        """From the drone to what the compass marker points at (m: east, north, up), by the drone's own position fix."""
        way = self.env.readings.to_waypoint
        if self.aim is None:
            return way
        return tuple(float(a - (w - t)) for a, w, t in zip(self.aim, self.env.waypoint, way))

    @staticmethod
    def _hazes(boxes: np.ndarray, eye) -> list[float]:
        """Far boxes are a little hazier than near ones: it helps to tell how far away each is."""
        if not len(boxes):
            return []
        away = np.linalg.norm(0.5 * (boxes[:, :3] + boxes[:, 3:]) - eye, axis=1)
        nearest, furthest = float(away.min()), float(away.max())
        if furthest - nearest <= 2.0:
            return [0.0] * len(boxes)
        return (0.30 * (away - nearest) / (furthest - nearest)).tolist()

    def _draw_moving(self, proj: _Projection, kind: int) -> None:
        """Paint one of the things that move: the target (1), the drone with its path and trail (2), the beacon (3)."""
        env = self.env
        if kind == 1:
            wx, wy, wz = env.waypoint
            proj.line((wx, wy, 0.0), (wx, wy, wz), (40, 130, 60))
            proj.ball(env.waypoint, 0.12, TARGET, (20, 90, 40))
        elif kind == 2:
            dyn = env.dyn
            if len(self.path) > 1:
                proj.polyline(list(self.path), PATH, 1.5)
                for corner in self.path[1:]:
                    proj.ball(corner, 0.04, PATH, PATH)
            if len(self.trail) > 1:
                proj.polyline(list(self.trail), TRAIL, 1.5)
            ground = env.world.top_under(dyn.x, dyn.y, dyn.z)
            proj.line((dyn.x, dyn.y, ground), dyn.position, (70, 84, 110))
            if self.show_frustum:
                self._draw_frustum(proj)
            self._draw_drone(proj)
        elif kind == 3:
            self._draw_beacon(proj)
        else:
            self._draw_gate(proj, self.gates[kind - 4])

    def _draw_things(self, proj: _Projection) -> None:
        """Obstacles, target, beacon and drone, painted far-to-near (see ``paint_order``)."""
        things = self._things()
        if not things:
            return
        haze = self._hazes(self.env.world.obstacles, proj.eye)
        surveyed = proj.survey(self.env.world.obstacles)
        paints, fade = self._box_paints(), scene(self.env.world.scene)["HAZE"]
        for i in paint_order(np.array([space for _, space in things]), proj.eye):
            kind, box = things[i]
            if kind == 0:
                proj.box(surveyed[i], paints[i][0], haze[i], paints[i][1], fade)
                self._draw_on_top(proj, box)
            else:
                self._draw_moving(proj, kind)

    # ------------------------------------------------------------------ the room view, where the viewer stands still
    def _span(self, proj: _Projection, points, margin: int = 6):
        """The patch of the view that these points of the world land in. None: none of it. (One behind the viewer: all of it.)"""
        whole = self.view.get_rect()
        cam = proj.camera(points)
        if cam[:, 2].min() < proj.near:
            return whole
        spots = proj._pixel_array(cam)
        left, top = np.floor(spots.min(axis=0)) - margin
        right, bottom = np.ceil(spots.max(axis=0)) + margin
        patch = pygame.Rect(int(left), int(top), int(right - left), int(bottom - top)).clip(whole)
        return patch if patch.width > 0 and patch.height > 0 else None

    def _draw_still(self, proj: _Projection) -> None:
        """The room view. The same picture as ``_draw_room`` then ``_draw_things`` paint, made with far less work.

        Seen from a viewer who is standing still, the room and its boxes look
        the same from one frame to the next: only the drone moves (and its
        shadow, its trail, the beacon's rings). So the room and the boxes are
        painted once and kept, and each frame begins as a copy of that. Then
        each moving thing is painted on top, and after it the boxes that
        should be in front of it are painted again, but only inside the patch
        of the picture that the moving thing covers. Everything is still
        painted in ``paint_order``'s order, so nothing ends up in front of
        what it should be behind.

        The picture is kept only once the viewer has stood still for a frame,
        so walking round the room (which changes everything) costs nothing extra.
        """
        env, view = self.env, self.view
        boxes = env.world.obstacles
        rows = boxes.tolist()
        key = (proj._eye, proj._rows, proj.focal, proj.smooth, self.thrifty, view.get_size(), tuple(self.pads), self.charger, tuple(env.world.size), env.world.scene)
        paints, fade = self._box_paints(), scene(env.world.scene)["HAZE"]
        same = self._still_of is boxes and self._still_key == key
        surveyed = proj.survey(boxes)
        if not same or self._still is None:
            # Paint what stands still, afresh.
            view.fill(BACKGROUND)
            self._draw_room(proj, moving=False)
            haze = self._hazes(boxes, proj.eye)
            for i in paint_order(boxes, proj.eye):
                proj.box(surveyed[i], paints[i][0], haze[i], paints[i][1], fade)
                self._draw_on_top(proj, rows[i], moving=False)
            if same:  # the second frame from here: worth keeping
                self._still = view.copy()
                self._still_haze = haze
                self._still_spans = [self._span(proj, _box_corners(*row), 3) for row in rows]
            else:
                self._still, self._still_of, self._still_key = None, boxes, key
                self._still_haze, self._still_spans = haze, [view.get_rect()] * len(rows)
        else:
            view.blit(self._still, (0, 0))
        haze, spans = self._still_haze, self._still_spans

        things = self._things()
        order = paint_order(np.array([space for _, space in things]), proj.eye) if things else []

        def again(patch, later) -> None:
            """Inside ``patch``, paint once more the boxes that come ``later`` in the order: they are in front."""
            if patch is None:
                return
            view.set_clip(patch)
            for i in later:
                if things[i][0] == 0 and spans[i] is not None and spans[i].colliderect(patch):
                    proj.box(surveyed[i], paints[i][0], haze[i], paints[i][1], fade)
                    self._draw_on_top(proj, rows[i], moving=False)
            view.set_clip(None)

        dyn = env.dyn
        rotation = np.array(quat_to_matrix(dyn.quat)).reshape(3, 3)
        circles = np.array(self._model.footprint(rotation, dyn.position))
        shadow_low, shadow_high = circles[:, :2].min(axis=0) - circles[:, 2].max(), circles[:, :2].max(axis=0) + circles[:, 2].max()
        under = env.world.top_under(dyn.x, dyn.y, dyn.z)  # the height of whatever is straight below the drone

        def shadow(height: float):
            self._draw_shadow(proj, height + (0.004 if height > 0.0 else 0.0))
            return self._span(proj, _box_corners(*shadow_low, height, *shadow_high, height + 0.01))

        # On the floor, under every box: the drone's shadow, and the ring under the target.
        if under <= 0.0:
            again(shadow(0.0), order)
        if self.show_waypoint:
            wx, wy, _ = env.waypoint
            proj.polygon(_UNIT_CIRCLE * 0.25 + (wx, wy, 0.0), None, TARGET)
            again(self._span(proj, _box_corners(wx - 0.25, wy - 0.25, 0.0, wx + 0.25, wy + 0.25, 0.01)), order)
        for place, i in enumerate(order):
            kind, space = things[i]
            if kind == 0:
                x0, y0, _, x1, y1, top = space
                if under > 0.0 and top == under and x0 <= dyn.x <= x1 and y0 <= dyn.y <= y1 and proj._eye[2] > top:
                    again(shadow(top), order[place + 1 :])  # the drone's shadow lies on this box
                continue
            if kind == 1:
                wx, wy, wz = env.waypoint
                patch = self._span(proj, _box_corners(wx - 0.14, wy - 0.14, 0.0, wx + 0.14, wy + 0.14, wz + 0.14))
            elif kind == 2:
                reach = [_box_corners(dyn.x - 0.4, dyn.y - 0.4, min(under, dyn.z - 0.4), dyn.x + 0.4, dyn.y + 0.4, dyn.z + 0.4)]
                reach += [np.array(line, dtype=float).reshape(-1, 3) for line in (self.path, self.trail) if len(line) > 1]
                patch = view.get_rect() if self.show_frustum else self._span(proj, np.concatenate(reach), 8)
            else:
                x0, y0, z0, x1, y1, z1 = space
                patch = self._span(proj, _box_corners(x0 - 0.2, y0 - 0.2, z0, x1 + 0.2, y1 + 0.2, z1 + 0.05))
            self._draw_moving(proj, kind)
            again(patch, order[place + 1 :])

    def _draw_gate(self, proj: _Projection, gate: tuple) -> None:
        """An opening lit up: a sheet of light across it with a bright rim, and arrowheads the way it is flown through."""
        x, y, z, facing, width, height, colour = gate
        left = (0.0, 1.0) if facing == 0 else (-1.0, 0.0) if facing == 1 else (0.0, -1.0) if facing == 2 else (1.0, 0.0)
        ahead = (left[1], -left[0])
        half, tall = width / 2 - 0.06, height / 2 - 0.06
        rim = [(x + s * half * left[0], y + s * half * left[1], z + t * tall) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        proj.glass(rim, colour, 46)
        for a, b in zip(rim, rim[1:] + rim[:1]):
            proj.line(a, b, colour, 3)
        # Arrowheads sliding through the opening, the way to fly.
        slide = (self.env.dyn.time * 1.5) % 1.0
        size = 0.18 * min(width, height)
        for k in (-1, 0):
            deep = (slide + k) * 0.5 * size * 3
            tip = (x + (deep + size) * ahead[0], y + (deep + size) * ahead[1], z)
            for s in (-1, 1):
                wing = (x + deep * ahead[0] + s * size * left[0], y + deep * ahead[1] + s * size * left[1], z)
                proj.line(wing, tip, colour, 2)

    def _draw_beacon(self, proj: _Projection) -> None:
        """A column of light with rings sliding down it: "land here". It has the colour of the pad it stands on."""
        x, y = self.beacon[:2]
        shade = next((pad[3] for pad in reversed(self.pads) if tuple(pad[:2]) == (x, y)), TARGET)
        foot = self.beacon[2] if len(self.beacon) > 2 else 0.0  # the beacon stands on the pad, which may be on a roof
        top = min(2.4, self.env.world.size[2] - foot)
        proj.line((x, y, foot), (x, y, foot + top), (40, 150, 70) if shade == TARGET else tuple(int(0.6 * c) for c in shade))
        slide = (self.env.dyn.time * 0.6) % 0.8
        for k in range(3):
            z = top - slide - 0.8 * k
            if z > 0.05:
                size = 0.12 + 0.10 * z
                proj.polygon(_UNIT_CIRCLE * size + (x, y, foot + z), None, shade)

    def _draw_closeup(self, main: _Projection) -> None:
        """A zoomed-in copy of the drone, seen from the same direction as the main view."""
        self.inset.fill((18, 23, 35))
        position = np.array(self.env.dyn.position)
        close = _Projection(self.inset, position - 1.25 * main.forward, main.forward, focal=440.0 * self.scale, px=self.scale, smooth=self.smooth)
        self._draw_drone(close)
        pygame.draw.rect(self.inset, FRAME, self.inset.get_rect(), 1)
        self.inset.blit(self._cached("close-up", self.small, DIM), (self.u(8), self.u(6)))

    def _draw_drone(self, proj: _Projection) -> None:
        """The drone, and whatever is slung under it: behind the drone from above, and in front of it from below."""
        dyn = self.env.dyn
        rotation = np.array(quat_to_matrix(dyn.quat)).reshape(3, 3)
        from_above = float((np.asarray(proj.eye) - dyn.position) @ rotation[:, 2]) > 0.0
        if self.parcels and from_above:
            self._draw_parcels(proj, rotation)
        self._draw_airframe(proj, rotation)
        if self.parcels and not from_above:
            self._draw_parcels(proj, rotation)

    def _draw_parcels(self, proj: _Projection, rotation) -> None:
        """The parcels a mission has put on board (missions.py): small boxes in a row under the body, tied up with tape."""
        dyn = self.env.dyn
        long, wide, top, low = PARCEL
        for k in range(self.parcels):
            x = (k - 0.5 * (self.parcels - 1)) * (long + 0.012)
            corners = np.array([(x + sx * long / 2, sy * wide / 2, z) for z in (low, top) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            corners = corners @ rotation.T + dyn.position
            for face in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                a, b, c = corners[face[0]], corners[face[1]], corners[face[2]]
                out = np.cross(b - a, c - b)
                if float((np.asarray(proj.eye) - a) @ out) <= 0.0:
                    continue  # (the far side of it)
                light = 0.55 + 0.45 * max(0.0, float(out @ LIGHT) / float(np.linalg.norm(out)))
                proj.polygon(corners[list(face)], tuple(int(v * light) for v in MATERIALS["crate"][0]), (90, 62, 34))

    def _draw_airframe(self, proj: _Projection, rotation) -> None:
        dyn = self.env.dyn
        helper = self._helper
        if helper is None or not helper.ready:
            self._model.paint(proj, rotation, dyn.position, dyn.n, dyn.time)
            return
        # With a helper: lay on the cut-out of the drone that it last made for this view, and ask it for the
        # next one, of the drone as it is now. The cut-out is of the drone a frame ago; it is put where the
        # drone is now. (The first few frames, while the helper is starting, the drone is painted here.)
        slot = 1 if proj.surface is self.inset else 0
        look = (self.view_mode, proj.focal, proj.smooth)  # a cut-out made for another view is of no use
        got = helper.answer("drone", slot)
        view = (proj.eye, proj.basis, proj.focal, proj.near, proj.cx, proj.cy, proj.smooth, proj.surface.get_size())
        helper.ask("drone", slot, (self._frame, look), (view, rotation, tuple(dyn.position), tuple(dyn.n), dyn.time))
        if got is None or got[0] is None or got[1] is False or got[0][1] != look or self._frame - got[0][0] > 6:
            # No cut-out yet, one the helper could not make, one for another view, or one too old to use.
            self._model.paint(proj, rotation, dyn.position, dyn.n, dyn.time)
            return
        ahead = proj.camera([dyn.position])[0]
        if got[1] is None or ahead[2] <= proj.near:
            return  # it was out of sight, or is now
        cut_out, size, (left, top), (was_x, was_y) = got[1]
        x, y = proj.cx + proj.focal * ahead[0] / ahead[2], proj.cy - proj.focal * ahead[1] / ahead[2]
        picture = pygame.image.frombuffer(cut_out, size, "RGBA")
        proj.surface.blit(picture, (left + round(x - was_x), top + round(y - was_y)), special_flags=pygame.BLEND_PREMULTIPLIED)

    def _draw_frustum(self, proj: _Projection) -> None:
        """Lines from the camera lens to the corners of what it currently sees."""
        env = self.env
        camera = env.sensors.camera
        lens, basis = env.sensors.camera_pose(env.dyn)
        n = camera.params.resolution
        corners = [0, n - 1, n * n - 1, n * (n - 1)]
        reach = np.minimum(camera.last_depth.reshape(-1)[corners], camera.params.max_range)
        hits = np.array(lens) + (camera.rays[corners] @ basis) * reach[:, None]
        for hit in hits:
            proj.line(lens, hit, (250, 220, 90))
        proj.polygon(hits, None, (250, 220, 90))

    # ------------------------------------------------------------------ head-up display (over the 3D view)
    def _draw_hud(self, proj: _Projection) -> None:
        """Compass, speed and height, drawn over the picture like a pilot's visor."""
        view, r, u, s = self.view, self.env.readings, self.u, self.scale
        roll, pitch, yaw = r.euler
        cx = self.view_w // 2
        thin = max(1, u(1))

        # Compass strip. Yaw is measured anticlockwise from east; a compass
        # heading is measured clockwise from north.
        heading = (90.0 - math.degrees(yaw)) % 360.0
        per_degree, half = 2.6 * s, 62.0
        top = u(14)
        pygame.draw.line(view, HUD, (cx - half * per_degree, top + u(22)), (cx + half * per_degree, top + u(22)), thin)
        for mark in range(0, 360, 15):
            offset = _wrap_degrees(mark - heading)
            if abs(offset) > half:
                continue
            x = cx + offset * per_degree
            tall = mark % 45 == 0
            pygame.draw.line(view, HUD, (x, top + u(12 if tall else 17)), (x, top + u(22)), thin)
            if tall:
                name = _COMPASS.get(mark, f"{mark:03d}")
                text = self._cached(name, self.small, HUD)
                view.blit(text, (x - text.get_width() / 2, top - u(4)))
        self._shape(view, TEXT, [(cx, top + u(24)), (cx - u(6), top + u(34)), (cx + u(6), top + u(34))])
        number = self.font.render(f"{heading:03.0f}", True, TEXT)
        view.blit(number, (cx - number.get_width() / 2, top + u(36)))

        # Which way the waypoint is (or whatever else is aimed for), as a green marker sliding along the compass.
        way = self.to_aim()
        flat = math.hypot(way[0], way[1])
        if flat > 0.3 and self.signal is None:
            bearing = (90.0 - math.degrees(math.atan2(way[1], way[0]))) % 360.0
            offset = max(-half, min(half, _wrap_degrees(bearing - heading)))
            x = cx + offset * per_degree
            self._shape(view, TARGET, [(x, top + u(22)), (x - u(7), top + u(8)), (x + u(7), top + u(8))])

        # Speed on the left, height and climb rate on the right.
        speed = math.sqrt(r.velocity[0] ** 2 + r.velocity[1] ** 2 + r.velocity[2] ** 2)
        height = self.env.waypoint[2] - r.to_waypoint[2]
        mid = self.view_h // 2
        self._hud_box(u(150), mid, "SPEED", f"{speed:4.1f}", "m/s")
        self._hud_box(self.view_w - u(150), mid, "HEIGHT", f"{max(0.0, height):4.2f}", "m")
        climb = self.font.render(f"climb {r.velocity[2]:+4.1f} m/s", True, HUD)
        view.blit(climb, (self.view_w - u(150) - climb.get_width() / 2, mid + u(34)))

        if self.view_mode != FPV:
            return
        # First person only: a fixed gun-sight in the middle, and a line showing
        # where the drone's attitude sensor thinks the horizon is.
        cy = self.view_h // 2
        self._stroke(view, HUD, (cx - u(28), cy), (cx - u(9), cy), 2)
        self._stroke(view, HUD, (cx + u(9), cy), (cx + u(28), cy), 2)
        self._dot(view, HUD, (cx, cy), 2 * s)
        along = (math.cos(roll), -math.sin(roll))
        down = (math.sin(roll), math.cos(roll))
        limit = 300.0 * s
        shift = max(-limit, min(limit, -math.tan(pitch) * proj.focal))  # nose down: the horizon climbs
        mx, my = cx + down[0] * shift, cy + down[1] * shift
        for sign in (-1, 1):
            a = (mx + sign * 70 * s * along[0], my + sign * 70 * s * along[1])
            b = (mx + sign * 200 * s * along[0], my + sign * 200 * s * along[1])
            self._stroke(view, HUD, a, b, 1)

    def _hud_box(self, x: int, y: int, name: str, value: str, unit: str) -> None:
        view, u = self.view, self.u
        label = self._cached(name, self.small, HUD)
        view.blit(label, (x - label.get_width() / 2, y - u(34)))
        number = self.medium.render(value, True, TEXT)
        box = pygame.Rect(0, 0, u(76), u(30))
        box.center = (x, y)
        pygame.draw.rect(view, (10, 16, 22), box)
        pygame.draw.rect(view, HUD, box, max(1, u(1)))
        view.blit(number, number.get_rect(center=(x, y + u(1))))
        view.blit(self._cached(unit, self.small, HUD), (box.right + u(5), y - u(6)))

    # --- drawing on the screen itself (the panel and the visor), smooth or not ---
    def _stroke(self, surface, colour, a, b, width: float = 1) -> None:
        pixels = max(1, int(round(width * self.scale)))
        if self.smooth:
            pygame.draw.aaline(surface, colour, a, b, pixels)
        else:
            pygame.draw.line(surface, colour, a, b, pixels)

    def _dot(self, surface, colour, centre, radius: float, rim: int = 0) -> None:
        if self.smooth:
            pygame.draw.aacircle(surface, colour, centre, radius, rim)
        else:
            pygame.draw.circle(surface, colour, centre, radius, rim)

    def _shape(self, surface, colour, spots) -> None:
        pygame.draw.polygon(surface, colour, spots)
        if self.smooth:
            pygame.draw.aalines(surface, colour, True, spots)

    # ------------------------------------------------------------------ the instrument panel
    def camera_picture(self) -> np.ndarray:
        """The picture for the panel: what the drone's camera sees, at ``FEED`` x ``FEED``.

        The drone's own picture is 32 x 32, and that is the one its autopilot
        and the networks are given. This one is taken through the same lens,
        from the same place, at the same moment, with more pixels, and nothing
        in the simulator ever reads it. With ``sharp_camera`` off, the panel
        shows the drone's own copy instead.

        It is the picture ``Camera.render`` would take at this resolution, made
        a quicker way (``sharp_picture``): sixteen times the pixels would
        otherwise cost sixteen times the work, twenty times a second.
        """
        env = self.env
        if not self.sharp_camera:
            own = env.readings.camera
            return own if own is not None else np.zeros((1, 1, 3), dtype=np.uint8)  # (the camera is turned off)
        return self._camera_rows(self._camera_shot(), 0, FEED)

    def _camera_shot(self) -> tuple:
        """Everything a picture depends on, as it is at this moment: the boxes, the room, where the lens is, which way it points, the target."""
        env = self.env
        lens, basis = env.sensors.camera_pose(env.dyn)
        room = tuple(float(v) for v in env.world.size)
        boxes = env.world.obstacles.copy() if env.world.movers else env.world.obstacles  # (as they are now: some move on)
        return boxes, room, np.array(lens, dtype=np.float64), np.array(basis, dtype=np.float64), np.array(env.waypoint, dtype=np.float64)

    def _camera_rows(self, shot: tuple, top: int, bottom: int) -> np.ndarray:
        """Rows ``top`` to ``bottom`` of the sharp camera picture taken at ``shot``: ``(bottom - top, FEED, 3)``."""
        return sharp_picture(self._fine_camera(), shot, top, bottom)

    def _fine_camera(self) -> Camera:
        """The drone's camera with ``FEED`` x ``FEED`` pixels: it draws the panel's picture, never the drone's own."""
        params = self.env.sensors.camera.params
        if self._fine is None or self._fine_like is not params:
            self._fine, self._fine_like = Camera(replace(params, resolution=FEED)), params
        return self._fine

    def _draw_panel(self) -> None:
        env, screen, u, s = self.env, self.screen, self.u, self.scale
        r, dyn = env.readings, env.dyn
        left = self.view_w + u(16)
        right = left + u(172)
        pygame.draw.rect(screen, PANEL_BG, (self.view_w, 0, self.panel_w, self.view_h))
        pygame.draw.line(screen, FRAME, (self.view_w, 0), (self.view_w, self.view_h))

        # --- camera feed -------------------------------------------------------
        picture = self._feed if self.sharp_camera and self._feed is not None else self.camera_picture()
        side = u(152)
        self._label(f"CAMERA  {picture.shape[1]}x{picture.shape[0]} depth", left, u(8))
        feed = pygame.surfarray.make_surface(picture.swapaxes(0, 1))
        if picture.shape[0] > 40:  # (the drone's own 32 x 32 is shown as it is: squares, not a smear)
            feed = pygame.transform.smoothscale(feed, (side, side))
        else:
            feed = pygame.transform.scale(feed, (side, side))
        screen.blit(feed, (left, u(27)))
        pygame.draw.rect(screen, FRAME, (left - 1, u(27) - 1, side + 2, side + 2), 1)

        # --- attitude ---------------------------------------------------------
        roll, pitch, yaw = r.euler
        self._label("ATTITUDE  (AHRS)", right, u(8))
        self._draw_horizon(right + u(6), u(31), roll, pitch)
        angles = f"roll {math.degrees(roll):+6.1f}   pitch {math.degrees(pitch):+6.1f}   yaw {math.degrees(yaw):+6.1f}"
        self._text(angles, left, u(186))

        # --- rotors, seen from above with the nose pointing up the screen --------
        self._label("ROTOR POWER  (%)", left, u(212))
        box = pygame.Rect(left, u(230), u(160), u(136))
        cx, cy = box.center
        pygame.draw.rect(screen, WELL, box)
        pygame.draw.rect(screen, FRAME, box, 1)
        spots = []
        for i, rotor in enumerate(dyn.airframe.rotors):
            sx = cx - math.copysign(u(46), rotor.y)  # the drone's left is the screen's left
            sy = cy - math.copysign(u(37), rotor.x)  # the nose is up the screen
            self._stroke(screen, FRAME, (cx, cy), (sx, sy), 3)
            spots.append((i, rotor, sx, sy))
        self._shape(screen, NOSE, [(cx, cy - u(15)), (cx - u(7), cy - u(3)), (cx + u(7), cy - u(3))])
        full = 27.0 * s
        for i, rotor, sx, sy in spots:
            colour = CCW if rotor.spin > 0 else CW
            self._dot(screen, (34, 40, 56), (sx, sy), full)
            self._dot(screen, colour, (sx, sy), max(2.0, full * r.motors[i]))  # disc = actual speed
            self._dot(screen, TEXT, (sx, sy), max(2.0, full * dyn.cmd[i]), 1)  # ring = commanded
            self._dot(screen, FRAME, (sx, sy), full, 1)
            ink = (10, 12, 18) if r.motors[i] > 0.42 else TEXT
            label = self.font.render(f"{100 * r.motors[i]:.0f}", True, ink)
            screen.blit(label, label.get_rect(center=(sx, sy)))
            corner = self._cached(str(i + 1), self.small, DIM)
            screen.blit(corner, (sx - math.copysign(u(31), rotor.y) - u(3), sy - math.copysign(u(22), rotor.x) - u(7)))
        screen.blit(self._cached("ccw", self.small, CCW), (left, u(370)))
        screen.blit(self._cached("cw", self.small, CW), (left + u(30), u(370)))
        self._label("ring = command", left + u(54), u(370))

        # --- gyroscope and accelerometer: bars that grow from the middle -----------
        self._label("GYROSCOPE  (deg/s)", right, u(212))
        for k, name in enumerate(("roll", "pitch", "yaw")):
            self._bar(right, u(232) + u(19) * k, name, math.degrees(r.gyro[k]), 200.0, "{:+5.0f}")
        self._label("ACCELEROMETER  (g)", right, u(296))
        for k, name in enumerate(("fwd", "left", "up")):
            self._bar(right, u(316) + u(19) * k, name, r.accel[k] / 9.81, 1.5, "{:+5.2f}")

        # --- map: the room seen from above ---------------------------------------
        self._label("MAP  (north is up)", left, u(394))
        self._draw_map(left, u(412), u(160), u(120))

        # --- flight data ---------------------------------------------------------
        way = self.to_aim()
        speed = math.sqrt(r.velocity[0] ** 2 + r.velocity[1] ** 2 + r.velocity[2] ** 2)
        self._label("FLIGHT DATA", right, u(394))
        rows = (
            ("height", f"{max(0.0, env.waypoint[2] - r.to_waypoint[2]):5.2f} m"),
            ("speed", f"{speed:5.2f} m/s"),
            ("climb", f"{r.velocity[2]:+5.2f} m/s"),
            ("heading", f"{(90.0 - math.degrees(yaw)) % 360.0:5.0f} deg"),
            ("thrust", f"{sum(dyn.thrust):5.1f} N"),
            ("power", f"{dyn.power:5.0f} W"),
        )
        for k, (name, value) in enumerate(rows):
            self._label(name, right, u(414) + u(19) * k)
            self._text(value, right + u(58), u(412) + u(19) * k)

        # --- numbers ---------------------------------------------------------
        y = u(544)
        self._label("OPTICAL FLOW  (m/s)", left, y)
        self._text(f"east {r.velocity[0]:+5.2f}  north {r.velocity[1]:+5.2f}  up {r.velocity[2]:+5.2f}", left, y + u(17))
        y += u(42)
        if self.signal is not None:
            self._label("RADIO SIGNAL  (somebody is lost)", left, y)
            gauge = pygame.Rect(left, y + u(20), u(150), u(14))
            pygame.draw.rect(screen, WELL, gauge)
            pygame.draw.rect(screen, TARGET, (gauge.x, gauge.y, int(gauge.width * self.signal), gauge.height))
            pygame.draw.rect(screen, FRAME, gauge, 1)
            self._text(f"{100 * self.signal:3.0f}%", left + u(160), y + u(18))
        elif self.direction_only:
            # Whoever is flying is told which way it is and nothing else, so that is all the panel says.
            bearing = (90.0 - math.degrees(math.atan2(way[1], way[0]))) % 360.0  # clockwise from north, like the compass
            slope = math.degrees(math.atan2(way[2], math.hypot(way[0], way[1])))
            self._label(f"WHICH WAY TO {self.waypoint_name}", left, y)
            self._text(f"bearing {bearing:03.0f}  {'up' if slope >= 0.0 else 'down'} {abs(slope):2.0f} deg  no distance", left, y + u(17))
        else:
            self._label(f"TO {self.waypoint_name}  (m)", left, y)
            self._text(f"east {way[0]:+5.2f}  north {way[1]:+5.2f}  up {way[2]:+5.2f}", left, y + u(17))
        y += u(42)
        self._label("BATTERY", left, y)
        gauge = pygame.Rect(left, y + u(20), u(150), u(14))
        pygame.draw.rect(screen, WELL, gauge)
        colour = (90, 220, 120) if r.battery > 0.3 else (240, 110, 80)
        pygame.draw.rect(screen, colour, (gauge.x, gauge.y, int(gauge.width * r.battery), gauge.height))
        pygame.draw.rect(screen, FRAME, gauge, 1)
        self._text(f"{100 * r.battery:3.0f}%  {r.voltage:4.1f} V  {dyn.current:4.1f} A", left + u(160), y + u(18))

    def _bar(self, x: int, y: int, name: str, value: float, full: float, fmt: str) -> None:
        """A gauge for a number that can be positive or negative: the bar grows left or right from the middle."""
        screen, u = self.screen, self.u
        self._label(name, x, y)
        track = pygame.Rect(x + u(38), y + u(1), u(72), u(11))
        length = int(max(-1.0, min(1.0, value / full)) * 0.5 * track.width)
        pygame.draw.rect(screen, WELL, track)
        if length:
            colour = NOSE if abs(value) < full else (240, 110, 80)  # red once it is off the scale
            pygame.draw.rect(screen, colour, (track.centerx + min(0, length), track.y, abs(length), track.height))
        pygame.draw.rect(screen, FRAME, track, 1)
        pygame.draw.line(screen, DIM, (track.centerx, track.y - u(2)), (track.centerx, track.bottom + u(1)))
        self._text(fmt.format(value), x + u(114), y - u(1), TEXT, self.small)

    def _draw_map(self, x: int, y: int, width: int, height: int) -> None:
        """The room from above: obstacles, landing pads, and where the drone thinks it is."""
        env, screen, u = self.env, self.screen, self.u
        w, d, _ = env.world.size
        scale = min(width / w, height / d)
        ox, oy = x + (width - w * scale) / 2, y + (height + d * scale) / 2  # pixel position of the room's (0, 0)
        thin = max(1, u(1))

        def spot(px: float, py: float) -> tuple[float, float]:
            return ox + px * scale, oy - py * scale  # north (y) is up the screen

        pygame.draw.rect(screen, WELL, (x, y, width, height))
        top = env.world.size[2]
        if self.mapper is not None:
            heights, cell = self.mapper.plan_view(), self.mapper.course.cell
            # Fog: the parts of the room the camera has not looked at yet, at any height.
            for i, j in np.argwhere(~self.mapper.seen.any(axis=2)).tolist():
                rect = pygame.Rect(*spot(i * cell, (j + 1) * cell), cell * scale + 1, cell * scale + 1)
                pygame.draw.rect(screen, FOG, rect)
            for i, j in np.argwhere(heights > 0.0).tolist():
                shade = 0.35 + 0.65 * min(1.0, heights[i, j] / top)
                rect = pygame.Rect(*spot(i * cell, (j + 1) * cell), cell * scale + 1, cell * scale + 1)
                pygame.draw.rect(screen, (int(170 * shade), int(80 * shade), int(38 * shade)), rect)
        for (x0, y0, z0, x1, y1, z1), (_, colour) in sorted(zip(env.world.obstacles.tolist(), self._box_paints()), key=lambda pair: pair[0][5]):
            rect = pygame.Rect(*spot(x0, y1), (x1 - x0) * scale + 1, (y1 - y0) * scale + 1)
            if self.mapper is not None:  # what is really there, faintly: the drone has to find it for itself
                pygame.draw.rect(screen, (70, 60, 60), rect, 1)
                continue
            if z0 <= 0.0:  # stands on the floor: solid, and brighter the taller it is (so hills read like a map)
                shade = 0.72 * (0.35 + 0.65 * min(1.0, z1 / top))
                pygame.draw.rect(screen, tuple(int(c * shade) for c in colour), rect)
            if z0 > 0.0 or z1 >= top:  # hanging, floating, or floor to ceiling: outlined
                pygame.draw.rect(screen, colour, rect, 1)
        if len(self.path) > 1:
            route = [spot(px, py) for px, py, _ in self.path]
            if self.smooth:
                pygame.draw.aalines(screen, PATH, False, route)
            else:
                pygame.draw.lines(screen, PATH, False, route, 1)
        for px, py, radius, colour in (pad[:4] for pad in self.pads):
            self._dot(screen, colour, spot(px, py), max(3.0 * self.scale, radius * scale), 2 * thin)
        if self.charger is not None:
            px, py, radius = self.charger
            self._dot(screen, CHARGER, spot(px, py), max(3.0 * self.scale, radius * scale), 2 * thin)
            self._shape(screen, CHARGER, [spot(px + 0.8 * radius * bx, py + 0.8 * radius * by) for bx, by, _ in _BOLT])
        for gx, gy, _, facing, wide, _, colour in self.gates:  # a lit opening: a bar across it
            ax, ay = (0.0, wide / 2) if facing % 2 == 0 else (wide / 2, 0.0)
            pygame.draw.line(screen, colour, spot(gx - ax, gy - ay), spot(gx + ax, gy + ay), max(2, u(3)))
        way = env.readings.to_waypoint
        wx, wy, _ = env.waypoint
        if self.show_waypoint:
            self._dot(screen, TARGET, spot(wx, wy), 3.0 * self.scale)
        # The drone, from its own position fix and compass: an arrow pointing where the nose points.
        px, py = spot(wx - way[0], wy - way[1])
        yaw = env.readings.euler[2]
        c, sn = math.cos(yaw), math.sin(yaw)
        k = self.scale
        tail_x, tail_y = px - 5 * k * c, py + 5 * k * sn
        arrow = [(px + 8 * k * c, py - 8 * k * sn), (tail_x - 5 * k * sn, tail_y - 5 * k * c), (tail_x + 5 * k * sn, tail_y + 5 * k * c)]
        self._shape(screen, TEXT, arrow)
        pygame.draw.rect(screen, FRAME, (x, y, width, height), 1)

    def _draw_horizon(self, x: int, y: int, roll: float, pitch: float) -> None:
        """Artificial horizon: the view of sky and ground as seen from the cockpit."""
        r, u = self._horizon_radius, self.u
        dial = pygame.Surface((2 * r, 2 * r))
        dial.fill(SKY)
        # Leaning right tips the horizon's right end up; nose down slides it up.
        along = (math.cos(roll), -math.sin(roll))
        down = (math.sin(roll), math.cos(roll))
        shift = -pitch * r / math.radians(60.0)  # the rim of the dial is 60 degrees of pitch
        mx, my = r + down[0] * shift, r + down[1] * shift
        far = 4 * r
        a = (mx - along[0] * far, my - along[1] * far)
        b = (mx + along[0] * far, my + along[1] * far)
        below_b = (b[0] + down[0] * far, b[1] + down[1] * far)
        below_a = (a[0] + down[0] * far, a[1] + down[1] * far)
        pygame.draw.polygon(dial, GROUND, [a, b, below_b, below_a])
        self._stroke(dial, TEXT, a, b, 2)
        self._stroke(dial, NOSE, (r - u(30), r), (r - u(10), r), 3)  # the little fixed aeroplane
        self._stroke(dial, NOSE, (r + u(10), r), (r + u(30), r), 3)
        self._dot(dial, NOSE, (r, r), 3.0 * self.scale)
        dial.blit(self._horizon_mask, (0, 0))
        self._dot(dial, FRAME, (r, r), r - 1, 1)
        self.screen.blit(dial, (x, y))

    def _cached(self, text: str, font, colour) -> pygame.Surface:
        """Words that never change are only turned into a picture once."""
        key = (text, id(font), colour)
        if key not in self._labels:
            if len(self._labels) > 400:  # plenty for every label; stops it growing for ever
                self._labels.clear()
            self._labels[key] = font.render(text, True, colour)
        return self._labels[key]

    def _label(self, text: str, x: int, y: int) -> None:
        self.screen.blit(self._cached(text, self.small, DIM), (x, y))

    def _text(self, text: str, x: int, y: int, colour=TEXT, font=None) -> None:
        self.screen.blit((font or self.font).render(text, True, colour), (x, y))
