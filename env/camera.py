"""The drone's forward/downward camera.

A 32x32 pinhole camera bolted under the nose, looking 30 degrees below
straight ahead. When the drone tilts or turns, the view tilts and turns.

It is a *depth* camera, like the ones real drones use to avoid obstacles. One
ray is fired through each pixel and the pixel records what the ray hit and how
far away it was:

    colour      what it is       orange = obstacle, pale blue-grey = wall or ceiling,
                                 blue tiles = floor, green = the waypoint beacon
    brightness  how far it is    bright = close, dim = far, black = beyond 6 m

Because a ray stops at the first thing it hits, the camera cannot see through
or behind obstacles.

Colours are the only thing the camera reports. `Camera.decode` shows how to
turn a picture back into distances; with the camera's position and direction
that is enough to place every pixel in the world. A map built later has to
come from exactly this and nothing else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .rotations import Quat, quat_to_matrix
from .world import FLOOR, NOTHING, OBSTACLE, TARGET, WALL, World

# Colour of each kind of surface at zero distance (the brightest channel is 1).
# Index 4 is the second floor-tile colour.
_PALETTE = np.array(
    [
        (1.00, 0.42, 0.16),  # OBSTACLE
        (0.70, 0.78, 1.00),  # WALL
        (0.14, 0.44, 1.00),  # FLOOR (dark tile)
        (0.25, 1.00, 0.35),  # TARGET
        (0.14, 0.62, 1.00),  # FLOOR (light tile)
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class CameraParams:
    resolution: int = 32  # pixels per side
    fov: float = math.radians(100.0)  # field of view, side to side and top to bottom
    max_range: float = 6.0  # m, anything farther is black
    min_brightness: float = 0.15  # brightness of a surface right at maximum range
    floor_tile: float = 0.5  # m, size of the checkerboard tiles on the floor
    every: int = 2  # take a picture every this many control steps (60 Hz / 2 = 30 fps)


class Camera:
    def __init__(self, params: CameraParams | None = None):
        self.params = p = params or CameraParams()
        n = p.resolution
        focal = (n / 2.0) / math.tan(p.fov / 2.0)  # in pixels
        offset = (np.arange(n) + 0.5 - n / 2.0) / focal
        right, down = np.meshgrid(offset, offset)  # right varies along a row, down along a column
        rays = np.stack([np.ones_like(right), right, down], axis=-1).reshape(-1, 3)
        #: unit ray through each pixel, as (forward, right, down) components in the camera's own frame
        self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        #: distance seen by each pixel in the latest picture, exact (m) up to the camera's range and some
        #: longer distance beyond it; for debugging and drawing
        self.last_depth = np.full((n, n), p.max_range)

    @staticmethod
    def basis(quat: Quat, tilt: float) -> np.ndarray:
        """Camera axes in the world frame for a drone attitude: rows are forward, right, down."""
        m = np.array(quat_to_matrix(quat)).reshape(3, 3)
        c, s = math.cos(tilt), math.sin(tilt)
        body = np.array([[c, 0.0, -s], [0.0, -1.0, 0.0], [-s, 0.0, -c]])  # in body axes (x nose, y left, z up)
        return body @ m.T

    def ray_directions(self, basis: np.ndarray) -> np.ndarray:
        """World-frame unit direction of every pixel's ray, shape ``(n*n, 3)``, row by row."""
        return self.rays @ basis

    def render(
        self,
        world: World,
        position,
        basis: np.ndarray,
        target: tuple[float, float, float] | None = None,
        rng: np.random.Generator | None = None,
        noise_std: float = 0.0,
        grain: np.ndarray | None = None,
    ) -> np.ndarray:
        """Take a picture. Returns ``(n, n, 3)`` uint8.

        ``grain`` is the noise to put on it, if that has been drawn already
        (``grain_for``): the picture is then the very one that would have been
        taken when it was drawn.
        """
        n = self.params.resolution
        origin = np.asarray(position, dtype=np.float64)
        directions = self.rays @ basis
        # (Boxes out of range, or behind the lens, are not in the picture: they are left out before any ray is cast.)
        dist, kind = world.raycast(origin, directions, target, within=self.params.max_range, ahead=basis[0])
        self.last_depth = dist.reshape(n, n)
        return self.develop(origin, directions, dist, kind, rng, noise_std, grain).reshape(n, n, 3)

    def grain_for(self, rng: np.random.Generator | None = None, noise_std: float = 0.0) -> np.ndarray | None:
        """The random numbers ``render`` would draw for one picture's noise, drawn now and handed back.

        A picture that is not taken straight away (``SensorSuite.camera_on``)
        still uses up its share of the random numbers, so every other sensor
        reads exactly what it would have read, and the picture can be made
        later, grain and all, if it turns out to be wanted.
        """
        if rng is None or noise_std <= 0.0:
            return None
        n = self.params.resolution
        return rng.standard_normal((n * n, 3), dtype=np.float32)

    def develop(
        self,
        origin: np.ndarray,
        directions: np.ndarray,
        dist: np.ndarray,
        kind: np.ndarray,
        rng: np.random.Generator | None = None,
        noise_std: float = 0.0,
        grain: np.ndarray | None = None,
    ) -> np.ndarray:
        """Turn what each ray hit into its pixel: ``(rays, 3)`` uint8.

        ``dist`` is how far each ray went and ``kind`` what it met there. This
        is the second half of ``render``, on its own so that a picture can be
        made from rays that were cast some other way (the game's panel shows a
        sharper picture, and casts its rays a quicker way: ``env/rendering.py``).
        """
        p = self.params
        # Floor tiles: alternate two shades so the floor has visible texture.
        colour = kind.astype(np.intp)
        floor = kind == FLOOR
        if floor.any():
            hit = origin[:2] + dist[floor, None] * directions[floor, :2]
            tiles = np.floor(hit / p.floor_tile).astype(np.int64).sum(axis=1)
            colour[np.flatnonzero(floor)[tiles % 2 == 1]] = 4

        # Brightness falls off linearly with distance, and is zero beyond range.
        seen = dist <= p.max_range
        brightness = np.where(seen, 1.0 - (1.0 - p.min_brightness) * dist / p.max_range, 0.0).astype(np.float32)
        pixels = _PALETTE[colour] * (255.0 * brightness[:, None])
        if grain is None and rng is not None and noise_std > 0.0:
            grain = rng.standard_normal(pixels.shape, dtype=np.float32)
        if grain is not None and noise_std > 0.0:
            pixels += noise_std * grain * seen[:, None]
        return np.clip(pixels, 0.0, 255.0).astype(np.uint8)

    def decode(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Read a picture back into ``(distance, kind)`` per pixel.

        ``distance`` is in metres (``inf`` where the pixel is black) and
        ``kind`` is one of ``OBSTACLE``, ``WALL``, ``FLOOR``, ``TARGET`` or
        ``NOTHING``. This uses only the image, so it is fair game for a mapper.
        """
        p = self.params
        rgb = image.astype(np.float32) / 255.0
        brightness = rgb.max(axis=2)
        seen = brightness > 0.5 * p.min_brightness
        distance = np.where(seen, (1.0 - brightness) / (1.0 - p.min_brightness) * p.max_range, np.inf)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        kind = np.full(image.shape[:2], NOTHING, dtype=np.int8)
        kind[seen & (r >= g) & (r >= b)] = OBSTACLE
        kind[seen & (g > r) & (g >= b)] = TARGET
        blue = seen & (b > r) & (b > g)
        kind[blue & (r > 0.42 * b)] = WALL
        kind[blue & (r <= 0.42 * b)] = FLOOR
        return distance, kind
