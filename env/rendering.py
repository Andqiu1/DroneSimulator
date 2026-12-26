"""3D viewer and instrument panel (pygame).

The left side is a 3D view of the room: you are looking at the *true* state of
the world. There are three places to watch from:

    "room"   outside the room, looking in (you can walk around it)
    "chase"  third person: fixed just behind and above the drone, turning with it
    "fpv"    first person: through the drone's nose, tilting as it tilts

The right side is the instrument panel. Nearly everything on it comes from the
drone's *sensors*, so that is what the drone itself knows. (The exceptions are
the obstacle outlines on the map and the thrust, power and current figures,
which are read straight from the simulator.)

There is no 3D graphics library here. Each corner of each shape is projected
onto the screen by hand (`_Projection`), and shapes are painted far-to-near so
that near things cover far things (the "painter's algorithm").
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pygame

from .rotations import quat_to_matrix

VIEW_W, VIEW_H = 880, 680
PANEL_W = 360

ROOM, CHASE, FPV = "room", "chase", "fpv"
VIEW_NAMES = {ROOM: "room view", CHASE: "third person", FPV: "first person"}

BACKGROUND = (13, 17, 26)
FLOOR = (24, 31, 46)
WALL_NS, WALL_EW, CEILING = (32, 41, 61), (39, 49, 72), (17, 21, 32)
GRID = (42, 53, 76)
WALL_GRID = (60, 74, 106)
EDGE = (66, 80, 110)
SHADOW = (12, 15, 23)
OBSTACLE = (236, 104, 44)
TARGET = (70, 255, 100)
TRAIL = (90, 200, 255)
PATH = (255, 214, 90)
CHARGER = (255, 228, 64)  # the charging station
FOG = (44, 50, 66)  # on the map: parts of the room an exploring drone has not looked at yet
BODY = (206, 212, 224)
FRONT_ROTOR = (255, 128, 64)
REAR_ROTOR = (150, 190, 255)
THRUST = (120, 240, 255)
NOSE = (255, 226, 80)
PANEL_BG = (20, 24, 34)
WELL = (26, 31, 44)  # the dark background of a gauge
FRAME = (86, 98, 124)
TEXT = (222, 228, 238)
DIM = (136, 148, 170)
HUD = (130, 255, 180)
SKY, GROUND = (58, 128, 214), (134, 92, 52)
CCW, CW = (64, 214, 190), (240, 110, 190)
LIGHT = (0.30, -0.45, 0.84)  # direction the light comes from (a unit vector)

# Corners of a box are numbered by bits (1 = +x, 2 = +y, 4 = +z); each face
# lists its corners anticlockwise as seen from outside.
# A lightning bolt, drawn flat on the floor inside a circle of radius 1.
_BOLT = np.array(
    [(0.10, 0.80, 0.0), (-0.42, -0.10, 0.0), (-0.06, -0.10, 0.0), (-0.16, -0.80, 0.0), (0.42, 0.12, 0.0), (0.06, 0.12, 0.0)]
)
_BOX_FACES = ([0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6])
_UNIT_CIRCLE = np.array([(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)])
_COMPASS = {0: "N", 90: "E", 180: "S", 270: "W"}


def _box_corners(x0, y0, z0, x1, y1, z1) -> np.ndarray:
    return np.array([(x1 if i & 1 else x0, y1 if i & 2 else y0, z1 if i & 4 else z0) for i in range(8)])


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


class _Projection:
    """A pinhole camera for the viewer: turns 3D points (metres) into pixels.

    Single points are handled with plain Python numbers and whole shapes with
    one numpy call each; both are much quicker than many tiny numpy calls.
    """

    def __init__(self, surface: pygame.Surface, eye, forward, focal: float, near: float = 0.25, up=(0.0, 0.0, 1.0)):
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

    # --- drawing -------------------------------------------------------------
    def line(self, a, b, colour, width: int = 1) -> None:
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
        pygame.draw.line(self.surface, colour, (x0, y0), (x1, y1), width)

    def polyline(self, points, colour, width: int = 1) -> None:
        """A path through many points. Stretches that pass behind the viewer are simply left out."""
        cam = self.camera(points)
        ahead = cam[:, 2] >= self.near
        if not ahead.any():
            return
        cam[~ahead, 2] = 1.0  # any harmless distance: these points are not drawn
        spots = self._pixel_array(cam)
        usable = ahead & (np.abs(spots).max(axis=1) < self._reach)
        # Where does each unbroken run of usable points begin and end?
        change = np.flatnonzero(np.diff(np.concatenate(([False], usable, [False])).astype(np.int8)))
        for start, stop in zip(change[::2].tolist(), change[1::2].tolist()):
            if stop - start >= 2:
                pygame.draw.lines(self.surface, colour, False, spots[start:stop].tolist(), width)

    def polygon(self, points, colour, outline=None) -> None:
        cam = self._clip(self.camera(points))
        if cam is not None:
            self._fill(self.pixels(cam), colour, outline)

    def ball(self, centre, radius: float, colour, outline=None) -> None:
        x, y, z = self._point(centre)
        if z < self.near + radius:
            return
        scale = self.focal / z
        spot = (self.cx + x * scale, self.cy - y * scale)
        if abs(spot[0]) > self._reach or abs(spot[1]) > self._reach:
            return
        size = max(2, int(scale * radius))
        pygame.draw.circle(self.surface, colour, spot, size)
        if outline is not None:
            pygame.draw.circle(self.surface, outline, spot, size, 1)

    def box(self, corners: np.ndarray, colour) -> None:
        """A solid box from its 8 corners: paint only the faces turned toward the viewer."""
        cam = self.camera(corners)
        z = cam[:, 2]
        if z.max() < self.near:
            return  # all of it is behind the viewer
        tx, ty = self._spread
        whole = z.min() >= self.near and (np.abs(cam[:, 0]) <= tx * z).all() and (np.abs(cam[:, 1]) <= ty * z).all()
        spots = self.pixels(cam) if whole else None  # all in view: every corner's pixel, worked out once
        c = corners.tolist()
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
            shade = (int(colour[0] * light), int(colour[1] * light), int(colour[2] * light))
            edge = (int(shade[0] * 0.55), int(shade[1] * 0.55), int(shade[2] * 0.55))
            self._fill(outline, shade, edge)

    def _fill(self, spots: list, colour, outline) -> None:
        if colour is not None:
            pygame.draw.polygon(self.surface, colour, spots)
        if outline is not None:
            pygame.draw.polygon(self.surface, outline, spots, 1)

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


class Renderer:
    def __init__(self, env, window: bool = True, title: str = "Quadcopter simulator"):
        pygame.display.init()
        pygame.font.init()
        self.env = env
        self.window = window
        size = (VIEW_W + PANEL_W, VIEW_H)
        if window:
            self.screen = pygame.display.set_mode(size)
            pygame.display.set_caption(title)
        else:
            self.screen = pygame.Surface(size)
        self.view = self.screen.subsurface((0, 0, VIEW_W, VIEW_H))
        self.inset = self.view.subsurface((VIEW_W - 250, 10, 240, 190))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 15)
        self.small = pygame.font.SysFont("consolas", 13)
        self.medium = pygame.font.SysFont("consolas", 19, bold=True)
        self.big = pygame.font.SysFont("consolas", 30, bold=True)

        self._labels: dict[tuple, pygame.Surface] = {}
        self.trail: deque = deque(maxlen=300)
        self.path: list = []  # the planned route, as (x, y, z) corners; drawn as a yellow line
        #: A Mapper (env/perception_mapper.py). When set, the map panel shows what the
        #: drone has discovered with its camera (and, as grey fog, where it has not looked
        #: yet), and the real obstacles only as faint outlines.
        self.mapper = None
        self.view_mode = ROOM  # where the viewer stands: ROOM, CHASE or FPV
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
        self.azimuth = math.radians(-22.0)  # room view: where the viewer stands around the room
        self.elevation = math.radians(27.0)
        self._view_yaw = 0.0  # third person: the way the drone's nose points, on the map
        self._frame = 0
        self._model = self._build_model()
        self._projection = self._make_projection()

        # A square with a round hole, to trim the artificial horizon into a circle.
        self._horizon_radius = 72
        r = self._horizon_radius
        self._horizon_mask = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
        self._horizon_mask.fill((*PANEL_BG, 255))
        pygame.draw.circle(self._horizon_mask, (0, 0, 0, 0), (r, r), r - 1)

    # ------------------------------------------------------------------ public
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
        if not (0 <= pixel[0] < VIEW_W and 0 <= pixel[1] < VIEW_H):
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
        dyn = self.env.dyn
        self.trail.append(dyn.position)
        self._projection = proj = self._make_projection()

        self.view.fill(BACKGROUND)
        self._draw_room(proj)
        self._draw_things(proj)
        if self.view_mode == ROOM:
            self._draw_closeup(proj)
        elif self.show_hud:
            self._draw_hud(proj)

        for i, line in enumerate(hud):
            self.view.blit(self._cached(line, self.font, TEXT), (12, 10 + 19 * i))
        top = 210 if self.view_mode == ROOM else 10  # in the room view the close-up sits in this corner
        for i, line in enumerate(status):
            text = self._cached(line, self.medium, TEXT)
            self.view.blit(text, (VIEW_W - 14 - text.get_width(), top + 24 * i))
        for i, line in enumerate(footer):
            self.view.blit(self._cached(line, self.small, DIM), (12, VIEW_H - 20 - 16 * (len(footer) - 1 - i)))
        if banner:
            text = self._cached(banner, self.big, banner_colour)
            self.view.blit(text, text.get_rect(center=(VIEW_W // 2, 110)))
        if note:
            text = self._cached(note, self.font, note_colour)
            self.view.blit(text, text.get_rect(center=(VIEW_W // 2, 142)))
        # The panel is only repainted on every third frame (20 times a second).
        # Numbers that change 60 times a second are a blur anyway, and the old
        # picture simply stays on the screen in between.
        if self._frame % 3 == 0:
            self._draw_panel()
        self._frame += 1

    def present(self, fps: int = 60) -> None:
        if self.window:
            pygame.display.flip()
            self.clock.tick(fps)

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
        pygame.display.quit()
        pygame.font.quit()

    # ------------------------------------------------------------------ the 3D view
    def _make_projection(self) -> _Projection:
        dyn = self.env.dyn
        if self.view_mode == FPV:
            # First person: the eye is at the camera lens and looks along the
            # drone's nose, so the picture leans and pitches with the drone.
            m = quat_to_matrix(dyn.quat)
            nose, up = (m[0], m[3], m[6]), (m[2], m[5], m[8])
            eye = dyn.body_to_world(*dyn.airframe.camera_pos)
            return _Projection(self.view, eye, nose, focal=400.0, near=0.04, up=up)
        if self.view_mode == CHASE:
            # Third person: the viewer is bolted to the drone, always the same
            # distance behind its tail and above it, and turns exactly as the
            # drone turns. So the drone is always seen from the same side. (The
            # viewer does not lean when the drone leans: the room stays level.)
            m = quat_to_matrix(dyn.quat)
            if m[0] * m[0] + m[3] * m[3] > 0.05:  # (unless the nose points straight up or down)
                self._view_yaw = math.atan2(m[3], m[0])
            c, s = math.cos(self._view_yaw), math.sin(self._view_yaw)
            eye = (dyn.x - 1.6 * c, dyn.y - 1.6 * s, dyn.z + 0.75)
            look_at = (dyn.x + 0.6 * c, dyn.y + 0.6 * s, dyn.z)
            return _Projection(self.view, eye, np.subtract(look_at, eye), focal=500.0)
        w, d, h = self.env.world.size
        centre = np.array([w / 2, d / 2, 0.3 * h])
        ce = math.cos(self.elevation)
        offset = np.array([ce * math.sin(self.azimuth), -ce * math.cos(self.azimuth), math.sin(self.elevation)])
        # Far enough back to see the whole room: 12 m for the standard 8 x 6 x 4 m one, more for a bigger one.
        back = 12.0 * max(w / 8.0, d / 6.0, h / 4.0)
        return _Projection(self.view, centre + back * offset, -offset, focal=760.0)

    def _draw_room(self, proj: _Projection) -> None:
        w, d, h = self.env.world.size
        ex, ey, ez = proj._eye
        # A wall is only painted when the viewer is on the room's side of it.
        # From outside, the near walls would hide everything; from inside,
        # every wall is seen from the room's side and all of them are painted.
        if ey > 0.0:
            self._draw_wall(proj, (0, 0, 0), (w, 0, 0), h, WALL_NS)
        if ey < d:
            self._draw_wall(proj, (0, d, 0), (w, d, 0), h, WALL_NS)
        if ex > 0.0:
            self._draw_wall(proj, (0, 0, 0), (0, d, 0), h, WALL_EW)
        if ex < w:
            self._draw_wall(proj, (w, 0, 0), (w, d, 0), h, WALL_EW)
        for level, colour, seen in ((h, CEILING, ez < h), (0.0, FLOOR, ez > 0.0)):
            if not seen:
                continue
            proj.polygon([(0, 0, level), (w, 0, level), (w, d, level), (0, d, level)], colour)
            for x in range(int(w) + 1):
                proj.line((x, 0, level), (x, d, level), GRID)
            for y in range(int(d) + 1):
                proj.line((0, y, level), (w, y, level), GRID)

        # Shadows straight down onto the floor make heights readable.
        for x0, y0, _, x1, y1, _ in self.env.world.obstacles.tolist():
            proj.polygon([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], SHADOW)
        for pad in self.pads:
            if len(pad) < 5 or pad[4] <= 0.0:  # (a pad up on a box is painted with the box: see _draw_things)
                self._draw_pad(proj, pad, 0.0)
        if self.charger is not None:
            x, y, radius = self.charger
            proj.polygon(_UNIT_CIRCLE * radius + (x, y, 0.0), tuple(int(0.28 * c) for c in CHARGER), CHARGER)
            proj.polygon(_BOLT * (0.8 * radius) + (x, y, 0.0), CHARGER)
        dyn = self.env.dyn
        if self.env.world.top_under(dyn.x, dyn.y, dyn.z) <= 0.0:  # (likewise the drone's shadow, when it is over a box)
            proj.polygon(_UNIT_CIRCLE * 0.2 + (dyn.x, dyn.y, 0.0), SHADOW)
        if self.show_waypoint:
            wx, wy, _ = self.env.waypoint
            proj.polygon(_UNIT_CIRCLE * 0.25 + (wx, wy, 0.0), None, TARGET)
        for x, y in ((0, 0), (w, 0), (w, d), (0, d)):
            proj.line((x, y, 0), (x, y, h), EDGE)
        proj.polygon([(0, 0, h), (w, 0, h), (w, d, h), (0, d, h)], None, EDGE)

    @staticmethod
    def _draw_pad(proj: _Projection, pad, height: float) -> None:
        x, y, radius, colour = pad[:4]
        dark = tuple(int(0.28 * c) for c in colour)
        proj.polygon(_UNIT_CIRCLE * radius + (x, y, height), dark, colour)
        proj.polygon(_UNIT_CIRCLE * (0.55 * radius) + (x, y, height), None, colour)

    def _draw_on_top(self, proj: _Projection, box) -> None:
        """What lies on top of a box: a landing pad, the drone's shadow. Painted straight after the box itself."""
        x0, y0, _, x1, y1, top = box
        if proj._eye[2] <= top:
            return  # the viewer is looking at the box from below its top
        for pad in self.pads:
            if len(pad) > 4 and abs(pad[4] - top) < 1e-6 and x0 <= pad[0] <= x1 and y0 <= pad[1] <= y1:
                self._draw_pad(proj, pad, top + 0.004)
        dyn = self.env.dyn
        if x0 <= dyn.x <= x1 and y0 <= dyn.y <= y1 and self.env.world.top_under(dyn.x, dyn.y, dyn.z) == top:
            proj.polygon(_UNIT_CIRCLE * 0.2 + (dyn.x, dyn.y, top + 0.004), SHADOW)

    def _draw_wall(self, proj: _Projection, a, b, height: float, colour) -> None:
        """One wall, standing on the floor line from ``a`` to ``b``, with a one-metre grid on it."""
        (ax, ay, _), (bx, by, _) = a, b
        proj.polygon([(ax, ay, 0.0), (bx, by, 0.0), (bx, by, height), (ax, ay, height)], colour)
        length = math.hypot(bx - ax, by - ay)
        for i in range(1, int(length)):
            x, y = ax + (bx - ax) * i / length, ay + (by - ay) * i / length
            proj.line((x, y, 0.0), (x, y, height), WALL_GRID)
        for z in range(1, int(height)):
            proj.line((ax, ay, z), (bx, by, z), WALL_GRID)
        proj.line((ax, ay, 0.0), (bx, by, 0.0), EDGE)

    def _draw_things(self, proj: _Projection) -> None:
        """Obstacles, target, beacon and drone, painted far-to-near."""
        env = self.env
        things = []
        for box in env.world.obstacles.tolist():
            centre = (0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]))
            things.append((proj.depth(centre), 0, box))
        if self.show_waypoint:
            things.append((proj.depth(env.waypoint), 1, None))
        if self.view_mode != FPV:  # in first person you are inside the drone, so it is not drawn
            things.append((proj.depth(env.dyn.position), 2, None))
        if self.beacon is not None:
            foot = self.beacon[2] if len(self.beacon) > 2 else 0.0
            things.append((proj.depth((self.beacon[0], self.beacon[1], foot + 1.0)), 3, None))
        for _, kind, box in sorted(things, key=lambda t: -t[0]):
            if kind == 0:
                proj.box(_box_corners(*box), OBSTACLE)
                self._draw_on_top(proj, box)
            elif kind == 1:
                wx, wy, wz = env.waypoint
                proj.line((wx, wy, 0.0), (wx, wy, wz), (40, 130, 60))
                proj.ball(env.waypoint, 0.12, TARGET, (20, 90, 40))
            elif kind == 2:
                dyn = env.dyn
                if len(self.path) > 1:
                    proj.polyline(list(self.path), PATH)
                    for corner in self.path[1:]:
                        proj.ball(corner, 0.04, PATH, PATH)
                if len(self.trail) > 1:
                    proj.polyline(list(self.trail), TRAIL)
                ground = env.world.top_under(dyn.x, dyn.y, dyn.z)
                proj.line((dyn.x, dyn.y, ground), dyn.position, (70, 84, 110))
                if self.show_frustum:
                    self._draw_frustum(proj)
                self._draw_drone(proj, thick=self.view_mode == CHASE)
            else:
                self._draw_beacon(proj)

    def _draw_beacon(self, proj: _Projection) -> None:
        """A column of light with rings sliding down it: "land here"."""
        x, y = self.beacon[:2]
        foot = self.beacon[2] if len(self.beacon) > 2 else 0.0  # the beacon stands on the pad, which may be on a roof
        top = min(2.4, self.env.world.size[2] - foot)
        proj.line((x, y, foot), (x, y, foot + top), (40, 150, 70))
        slide = (self.env.dyn.time * 0.6) % 0.8
        for k in range(3):
            z = top - slide - 0.8 * k
            if z > 0.05:
                size = 0.12 + 0.10 * z
                proj.polygon(_UNIT_CIRCLE * size + (x, y, foot + z), None, TARGET)

    def _draw_closeup(self, main: _Projection) -> None:
        """A zoomed-in copy of the drone, seen from the same direction as the main view."""
        self.inset.fill((18, 23, 35))
        position = np.array(self.env.dyn.position)
        close = _Projection(self.inset, position - 1.25 * main.forward, main.forward, focal=440.0)
        self._draw_drone(close, thick=True)
        pygame.draw.rect(self.inset, FRAME, self.inset.get_rect(), 1)
        self.inset.blit(self._cached("close-up", self.small, DIM), (8, 6))

    def _build_model(self) -> np.ndarray:
        """Every point used to draw the drone, in its own axes, measured from the centre of mass.

        Layout: 8 skid points, 8 body corners, 2 nose points, then for each of
        the four rotors: arm root, arm tip, hub, 2 blade ends and 16 rim points.
        """
        af = self.env.dyn.airframe
        points = []
        for side in (0.07, -0.07):  # landing skids: the bottom rail is what stands on the floor
            points += [(-0.09, side, -0.068), (0.09, side, -0.068)]
            points += [(0.04, side * 0.6, -0.03), (-0.04, side * 0.6, -0.03)]  # where the two struts meet the body
        points += _box_corners(-0.06, -0.04, -0.045, 0.06, 0.04, 0.03).tolist()
        points += [(0.06, 0.0, -0.01), (0.125, 0.0, -0.02)]
        for rotor in af.rotors:
            lean = 0.7 * af.rotor_radius * rotor.spin
            points += [(0.0, 0.0, 0.0), (rotor.x, rotor.y, 0.0), (rotor.x, rotor.y, rotor.z)]
            points += [(rotor.x - lean, rotor.y - lean, rotor.z), (rotor.x + lean, rotor.y + lean, rotor.z)]
            points += (_UNIT_CIRCLE * af.rotor_radius + (rotor.x, rotor.y, rotor.z)).tolist()
        return np.array(points) - np.array(af.com)

    def _draw_drone(self, proj: _Projection, thick: bool) -> None:
        dyn = self.env.dyn
        rotation = np.array(quat_to_matrix(dyn.quat)).reshape(3, 3)
        origin = np.array(dyn.position)
        points = self._model @ rotation.T + origin  # the whole model, turned and moved into the world
        p = points.tolist()
        up = rotation[:, 2].tolist()
        wide = 3 if thick else 2
        parts = []  # (distance from viewer, function that paints it)

        def body():
            for k in (0, 4):
                proj.line(p[k], p[k + 1], DIM, wide)
                proj.line(p[k + 1], p[k + 2], DIM)
                proj.line(p[k], p[k + 3], DIM)
            proj.box(points[8:16], BODY)
            proj.line(p[16], p[17], NOSE, wide + 1)  # the camera: this end is the front

        parts.append((proj.depth(origin), body))
        for i, rotor in enumerate(dyn.airframe.rotors):
            first = 18 + 21 * i
            colour = FRONT_ROTOR if rotor.x > 0 else REAR_ROTOR

            def paint(first=first, colour=colour, thrust=dyn.thrust[i], speed=dyn.n[i]):
                hub = p[first + 2]
                proj.line(p[first], p[first + 1], (120, 130, 150), wide + 1)  # arm
                proj.line(p[first + 1], hub, (90, 98, 116), wide + 1)  # motor
                if speed < 0.03:  # stopped: you can see the two blades
                    proj.line(p[first + 3], p[first + 4], colour, wide)
                    return
                rim = points[first + 5 : first + 21]
                proj.polygon(rim, tuple(int(0.45 * c) for c in colour), colour)  # spinning propeller: a blur
                reach = 0.05 * thrust  # a line showing how hard it is pushing
                tip = (hub[0] + up[0] * reach, hub[1] + up[1] * reach, hub[2] + up[2] * reach)
                proj.line(hub, tip, THRUST, wide - 1)

            parts.append((proj.depth(p[first + 2]), paint))
        for _, paint in sorted(parts, key=lambda part: -part[0]):
            paint()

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
        view, r = self.view, self.env.readings
        roll, pitch, yaw = r.euler
        cx = VIEW_W // 2

        # Compass strip. Yaw is measured anticlockwise from east; a compass
        # heading is measured clockwise from north.
        heading = (90.0 - math.degrees(yaw)) % 360.0
        per_degree, half = 2.6, 62.0
        top = 14
        pygame.draw.line(view, HUD, (cx - half * per_degree, top + 22), (cx + half * per_degree, top + 22))
        for mark in range(0, 360, 15):
            offset = _wrap_degrees(mark - heading)
            if abs(offset) > half:
                continue
            x = cx + offset * per_degree
            tall = mark % 45 == 0
            pygame.draw.line(view, HUD, (x, top + (12 if tall else 17)), (x, top + 22))
            if tall:
                name = _COMPASS.get(mark, f"{mark:03d}")
                text = self._cached(name, self.small, HUD)
                view.blit(text, (x - text.get_width() / 2, top - 4))
        pygame.draw.polygon(view, TEXT, [(cx, top + 24), (cx - 6, top + 34), (cx + 6, top + 34)])
        number = self.font.render(f"{heading:03.0f}", True, TEXT)
        view.blit(number, (cx - number.get_width() / 2, top + 36))

        # Which way the waypoint is, as a green marker sliding along the compass.
        way = r.to_waypoint
        flat = math.hypot(way[0], way[1])
        if flat > 0.3:
            bearing = (90.0 - math.degrees(math.atan2(way[1], way[0]))) % 360.0
            offset = max(-half, min(half, _wrap_degrees(bearing - heading)))
            x = cx + offset * per_degree
            pygame.draw.polygon(view, TARGET, [(x, top + 22), (x - 7, top + 8), (x + 7, top + 8)])

        # Speed on the left, height and climb rate on the right.
        speed = math.sqrt(r.velocity[0] ** 2 + r.velocity[1] ** 2 + r.velocity[2] ** 2)
        height = self.env.waypoint[2] - way[2]
        mid = VIEW_H // 2
        self._hud_box(150, mid, "SPEED", f"{speed:4.1f}", "m/s")
        self._hud_box(VIEW_W - 150, mid, "HEIGHT", f"{max(0.0, height):4.2f}", "m")
        climb = self.font.render(f"climb {r.velocity[2]:+4.1f} m/s", True, HUD)
        view.blit(climb, (VIEW_W - 150 - climb.get_width() / 2, mid + 34))

        if self.view_mode != FPV:
            return
        # First person only: a fixed gun-sight in the middle, and a line showing
        # where the drone's attitude sensor thinks the horizon is.
        cy = VIEW_H // 2
        pygame.draw.line(view, HUD, (cx - 28, cy), (cx - 9, cy), 2)
        pygame.draw.line(view, HUD, (cx + 9, cy), (cx + 28, cy), 2)
        pygame.draw.circle(view, HUD, (cx, cy), 2)
        along = (math.cos(roll), -math.sin(roll))
        down = (math.sin(roll), math.cos(roll))
        shift = max(-300.0, min(300.0, -math.tan(pitch) * proj.focal))  # nose down: the horizon climbs
        mx, my = cx + down[0] * shift, cy + down[1] * shift
        for sign in (-1, 1):
            a = (mx + sign * 70 * along[0], my + sign * 70 * along[1])
            b = (mx + sign * 200 * along[0], my + sign * 200 * along[1])
            pygame.draw.line(view, HUD, a, b, 1)

    def _hud_box(self, x: int, y: int, name: str, value: str, unit: str) -> None:
        view = self.view
        label = self._cached(name, self.small, HUD)
        view.blit(label, (x - label.get_width() / 2, y - 34))
        number = self.medium.render(value, True, TEXT)
        box = pygame.Rect(0, 0, 76, 30)
        box.center = (x, y)
        pygame.draw.rect(view, (10, 16, 22), box)
        pygame.draw.rect(view, HUD, box, 1)
        view.blit(number, number.get_rect(center=(x, y + 1)))
        view.blit(self._cached(unit, self.small, HUD), (box.right + 5, y - 6))

    # ------------------------------------------------------------------ the instrument panel
    def _draw_panel(self) -> None:
        env, screen = self.env, self.screen
        r, dyn = env.readings, env.dyn
        left = VIEW_W + 16
        right = left + 172
        pygame.draw.rect(screen, PANEL_BG, (VIEW_W, 0, PANEL_W, VIEW_H))
        pygame.draw.line(screen, FRAME, (VIEW_W, 0), (VIEW_W, VIEW_H))

        # --- camera feed -------------------------------------------------------
        self._label("CAMERA  32x32 depth", left, 8)
        feed = pygame.transform.scale(pygame.surfarray.make_surface(r.camera.swapaxes(0, 1)), (152, 152))
        screen.blit(feed, (left, 27))
        pygame.draw.rect(screen, FRAME, (left - 1, 26, 154, 154), 1)

        # --- attitude ---------------------------------------------------------
        roll, pitch, yaw = r.euler
        self._label("ATTITUDE  (AHRS)", right, 8)
        self._draw_horizon(right + 6, 31, roll, pitch)
        angles = f"roll {math.degrees(roll):+6.1f}   pitch {math.degrees(pitch):+6.1f}   yaw {math.degrees(yaw):+6.1f}"
        self._text(angles, left, 186)

        # --- rotors, seen from above with the nose pointing up the screen --------
        self._label("ROTOR POWER  (%)", left, 212)
        box = pygame.Rect(left, 230, 160, 136)
        cx, cy = box.center
        pygame.draw.rect(screen, WELL, box)
        pygame.draw.rect(screen, FRAME, box, 1)
        spots = []
        for i, rotor in enumerate(dyn.airframe.rotors):
            sx = cx - math.copysign(46, rotor.y)  # the drone's left is the screen's left
            sy = cy - math.copysign(37, rotor.x)  # the nose is up the screen
            pygame.draw.line(screen, FRAME, (cx, cy), (sx, sy), 3)
            spots.append((i, rotor, sx, sy))
        pygame.draw.polygon(screen, NOSE, [(cx, cy - 15), (cx - 7, cy - 3), (cx + 7, cy - 3)])
        for i, rotor, sx, sy in spots:
            colour = CCW if rotor.spin > 0 else CW
            pygame.draw.circle(screen, (34, 40, 56), (sx, sy), 27)
            pygame.draw.circle(screen, colour, (sx, sy), max(2, int(27 * r.motors[i])))  # disc = actual speed
            pygame.draw.circle(screen, TEXT, (sx, sy), max(2, int(27 * dyn.cmd[i])), 1)  # ring = commanded
            pygame.draw.circle(screen, FRAME, (sx, sy), 27, 1)
            ink = (10, 12, 18) if r.motors[i] > 0.42 else TEXT
            label = self.font.render(f"{100 * r.motors[i]:.0f}", True, ink)
            screen.blit(label, label.get_rect(center=(sx, sy)))
            corner = self._cached(str(i + 1), self.small, DIM)
            screen.blit(corner, (sx - math.copysign(31, rotor.y) - 3, sy - math.copysign(22, rotor.x) - 7))
        screen.blit(self._cached("ccw", self.small, CCW), (left, 370))
        screen.blit(self._cached("cw", self.small, CW), (left + 30, 370))
        self._label("ring = command", left + 54, 370)

        # --- gyroscope and accelerometer: bars that grow from the middle -----------
        self._label("GYROSCOPE  (deg/s)", right, 212)
        for k, name in enumerate(("roll", "pitch", "yaw")):
            self._bar(right, 232 + 19 * k, name, math.degrees(r.gyro[k]), 200.0, "{:+5.0f}")
        self._label("ACCELEROMETER  (g)", right, 296)
        for k, name in enumerate(("fwd", "left", "up")):
            self._bar(right, 316 + 19 * k, name, r.accel[k] / 9.81, 1.5, "{:+5.2f}")

        # --- map: the room seen from above ---------------------------------------
        self._label("MAP  (north is up)", left, 394)
        self._draw_map(left, 412, 160, 120)

        # --- flight data ---------------------------------------------------------
        way = r.to_waypoint
        speed = math.sqrt(r.velocity[0] ** 2 + r.velocity[1] ** 2 + r.velocity[2] ** 2)
        self._label("FLIGHT DATA", right, 394)
        rows = (
            ("height", f"{max(0.0, env.waypoint[2] - way[2]):5.2f} m"),
            ("speed", f"{speed:5.2f} m/s"),
            ("climb", f"{r.velocity[2]:+5.2f} m/s"),
            ("heading", f"{(90.0 - math.degrees(yaw)) % 360.0:5.0f} deg"),
            ("thrust", f"{sum(dyn.thrust):5.1f} N"),
            ("power", f"{dyn.power:5.0f} W"),
        )
        for k, (name, value) in enumerate(rows):
            self._label(name, right, 414 + 19 * k)
            self._text(value, right + 58, 412 + 19 * k)

        # --- numbers ---------------------------------------------------------
        y = 544
        self._label("OPTICAL FLOW  (m/s)", left, y)
        self._text(f"east {r.velocity[0]:+5.2f}  north {r.velocity[1]:+5.2f}  up {r.velocity[2]:+5.2f}", left, y + 17)
        y += 42
        if self.direction_only:
            # Whoever is flying is told which way it is and nothing else, so that is all the panel says.
            bearing = (90.0 - math.degrees(math.atan2(way[1], way[0]))) % 360.0  # clockwise from north, like the compass
            slope = math.degrees(math.atan2(way[2], math.hypot(way[0], way[1])))
            self._label(f"WHICH WAY TO {self.waypoint_name}", left, y)
            self._text(f"bearing {bearing:03.0f}  {'up' if slope >= 0.0 else 'down'} {abs(slope):2.0f} deg  no distance", left, y + 17)
        else:
            self._label(f"TO {self.waypoint_name}  (m)", left, y)
            self._text(f"east {way[0]:+5.2f}  north {way[1]:+5.2f}  up {way[2]:+5.2f}", left, y + 17)
        y += 42
        self._label("BATTERY", left, y)
        pygame.draw.rect(screen, WELL, (left, y + 20, 150, 14))
        colour = (90, 220, 120) if r.battery > 0.3 else (240, 110, 80)
        pygame.draw.rect(screen, colour, (left, y + 20, int(150 * r.battery), 14))
        pygame.draw.rect(screen, FRAME, (left, y + 20, 150, 14), 1)
        self._text(f"{100 * r.battery:3.0f}%  {r.voltage:4.1f} V  {dyn.current:4.1f} A", left + 160, y + 18)

    def _bar(self, x: int, y: int, name: str, value: float, full: float, fmt: str) -> None:
        """A gauge for a number that can be positive or negative: the bar grows left or right from the middle."""
        screen = self.screen
        self._label(name, x, y)
        track = pygame.Rect(x + 38, y + 1, 72, 11)
        pygame.draw.rect(screen, WELL, track)
        length = int(max(-1.0, min(1.0, value / full)) * 36)
        if length:
            colour = NOSE if abs(value) < full else (240, 110, 80)  # red once it is off the scale
            pygame.draw.rect(screen, colour, (track.centerx + min(0, length), track.y, abs(length), track.height))
        pygame.draw.rect(screen, FRAME, track, 1)
        pygame.draw.line(screen, DIM, (track.centerx, track.y - 2), (track.centerx, track.bottom + 1))
        self._text(fmt.format(value), x + 114, y - 1, TEXT, self.small)

    def _draw_map(self, x: int, y: int, width: int, height: int) -> None:
        """The room from above: obstacles, landing pads, and where the drone thinks it is."""
        env, screen = self.env, self.screen
        w, d, _ = env.world.size
        scale = min(width / w, height / d)
        ox, oy = x + (width - w * scale) / 2, y + (height + d * scale) / 2  # pixel position of the room's (0, 0)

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
        for x0, y0, z0, x1, y1, z1 in sorted(env.world.obstacles.tolist(), key=lambda box: box[5]):
            rect = pygame.Rect(*spot(x0, y1), (x1 - x0) * scale + 1, (y1 - y0) * scale + 1)
            if self.mapper is not None:  # what is really there, faintly: the drone has to find it for itself
                pygame.draw.rect(screen, (70, 60, 60), rect, 1)
                continue
            if z0 <= 0.0:  # stands on the floor: solid, and brighter the taller it is (so hills read like a map)
                shade = 0.35 + 0.65 * min(1.0, z1 / top)
                pygame.draw.rect(screen, (int(170 * shade), int(80 * shade), int(38 * shade)), rect)
            if z0 > 0.0 or z1 >= top:  # hanging, floating, or floor to ceiling: outlined
                pygame.draw.rect(screen, OBSTACLE, rect, 1)
        if len(self.path) > 1:
            pygame.draw.lines(screen, PATH, False, [spot(px, py) for px, py, _ in self.path], 1)
        for px, py, radius, colour in (pad[:4] for pad in self.pads):
            pygame.draw.circle(screen, colour, spot(px, py), max(3, radius * scale), 2)
        if self.charger is not None:
            px, py, radius = self.charger
            pygame.draw.circle(screen, CHARGER, spot(px, py), max(3, radius * scale), 2)
            pygame.draw.polygon(screen, CHARGER, [spot(px + 0.8 * radius * bx, py + 0.8 * radius * by) for bx, by, _ in _BOLT])
        way = env.readings.to_waypoint
        wx, wy, _ = env.waypoint
        if self.show_waypoint:
            pygame.draw.circle(screen, TARGET, spot(wx, wy), 3)
        # The drone, from its own position fix and compass: an arrow pointing where the nose points.
        px, py = spot(wx - way[0], wy - way[1])
        yaw = env.readings.euler[2]
        c, s = math.cos(yaw), math.sin(yaw)
        tail_x, tail_y = px - 5 * c, py + 5 * s
        arrow = [(px + 8 * c, py - 8 * s), (tail_x - 5 * s, tail_y - 5 * c), (tail_x + 5 * s, tail_y + 5 * c)]
        pygame.draw.polygon(screen, TEXT, arrow)
        pygame.draw.rect(screen, FRAME, (x, y, width, height), 1)

    def _draw_horizon(self, x: int, y: int, roll: float, pitch: float) -> None:
        """Artificial horizon: the view of sky and ground as seen from the cockpit."""
        r = self._horizon_radius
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
        pygame.draw.line(dial, TEXT, a, b, 2)
        pygame.draw.line(dial, NOSE, (r - 30, r), (r - 10, r), 3)  # the little fixed aeroplane
        pygame.draw.line(dial, NOSE, (r + 10, r), (r + 30, r), 3)
        pygame.draw.circle(dial, NOSE, (r, r), 3)
        dial.blit(self._horizon_mask, (0, 0))
        pygame.draw.circle(dial, FRAME, (r, r), r - 1, 1)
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
