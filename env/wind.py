"""Wind: a steady breeze plus random gusts.

The default configuration is all zeros: still air, and this module does
nothing. The physics computes drag from the drone's speed relative to the air,
so wind is simply air that moves.

``DroneEnv.set_wind_strength(4)`` gives every episode a steady wind of up to
4 m/s from a random direction, with gusts 30% as strong along each of the
three axes (so about half as strong, taken all together). Training raises that
number gradually (``train.py --max-wind 4``).

Gusts are an Ornstein-Uhlenbeck process: random, but smooth in time, and
always pulled back toward zero. That is the usual cheap stand-in for real
turbulence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindConfig:
    steady: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s, world frame
    turbulence: float = 0.0  # RMS gust speed along each axis, m/s (all three together: 1.7 times this)
    torque_turbulence: float = 0.0  # RMS disturbance torque, N*m
    gust_time: float = 1.5  # s, how long a gust lasts

    @property
    def still(self) -> bool:
        return self.steady == (0.0, 0.0, 0.0) and self.turbulence == 0.0 and self.torque_turbulence == 0.0


class WindModel:
    def __init__(self, config: WindConfig | None = None):
        self.config = config or WindConfig()
        self.gust = [0.0, 0.0, 0.0]
        self.torque = (0.0, 0.0, 0.0)

    def reset(self, config: WindConfig | None = None) -> None:
        if config is not None:
            self.config = config
        self.gust = [0.0, 0.0, 0.0]
        self.torque = (0.0, 0.0, 0.0)

    @property
    def velocity(self) -> tuple[float, float, float]:
        """Air velocity at the drone right now (m/s, world frame)."""
        s, g = self.config.steady, self.gust
        return s[0] + g[0], s[1] + g[1], s[2] + g[2]

    def kick(self, dvx: float, dvy: float, dvz: float = 0.0) -> None:
        """Inject a sudden gust; it then dies away on its own."""
        self.gust[0] += dvx
        self.gust[1] += dvy
        self.gust[2] += dvz

    def step(self, dt: float, rng: np.random.Generator) -> None:
        cfg = self.config
        if cfg.still and self.gust == [0.0, 0.0, 0.0]:
            return  # still air: nothing to do, and no random numbers consumed
        decay = dt / cfg.gust_time
        drive = math.sqrt(2.0 * decay)
        noise = rng.standard_normal(6).tolist()
        for i in range(3):
            self.gust[i] += -self.gust[i] * decay + cfg.turbulence * drive * noise[i]
        self.torque = tuple(
            self.torque[i] * (1.0 - decay) + cfg.torque_turbulence * drive * noise[3 + i] for i in range(3)
        )
