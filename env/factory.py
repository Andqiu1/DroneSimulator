"""How the neural network is plugged into the environment.

The drone takes four throttles in 0..1. The network instead speaks in
*corrections around hover*: four numbers in -1..1, where 0 means "just enough
throttle to carry the drone's weight". So a brand-new network, whose outputs
are all near zero, floats roughly in place instead of dropping like a stone,
and it can start learning the interesting part (staying level and on target)
straight away.

This file is the one place that translates between the two. Training and
evaluation both use it, so they can never disagree.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .drone_env import DroneEnv, EnvConfig
from .dynamics import DroneDynamics
from .race_env import RaceEnv


def hover_throttle(dyn) -> float:
    """Throttle that roughly carries the drone's weight, worked out from its spec sheet.

    Thrust goes with throttle squared, so it is the square root of
    (weight) / (thrust of four motors at full throttle). About 0.61.
    """
    return math.sqrt(dyn.mass * dyn.gravity / (4.0 * dyn.motor.max_thrust))


def to_throttle(action, hover: float) -> np.ndarray:
    """Network output (-1..1, 0 = hover) -> motor throttles (0..1)."""
    return np.clip(hover + 0.5 * np.asarray(action, dtype=np.float32), 0.0, 1.0)


def to_action(throttle, hover: float) -> np.ndarray:
    """Motor throttles (0..1) -> what the network would have to say to ask for them (-1..1)."""
    return np.clip((np.asarray(throttle, dtype=np.float32) - hover) / 0.5, -1.0, 1.0)


_BOOST: tuple[np.ndarray, np.ndarray] | None = None  # worked out the first time it is asked for


def battery_boost(charge):
    """How many times more throttle a hover takes on a battery this full than on a full one.

    As a battery empties its voltage falls, and the same throttle turns the
    propellers with less force. To get the same lift the throttle has to go
    up: by 10% at 60% charge, 22% at 20% and 27% at 5%. The numbers come from
    the drone's own physics (``DroneDynamics.hover_trim``). ``charge`` is
    0..1: one number, or an array of them.
    """
    global _BOOST
    if _BOOST is None:
        charges = np.linspace(0.0, 1.0, 41)
        needs = []
        for level in charges:
            dyn = DroneDynamics()
            dyn.reset(position=(0.0, 0.0, 1.0), charge=max(float(level), 1e-3))  # (a flat battery lifts nothing at all)
            needs.append(float(np.mean(dyn.hover_trim())))
        _BOOST = (charges, np.array(needs) / needs[-1])
    return np.interp(charge, *_BOOST)


class HoverCentredActions(gym.ActionWrapper):
    """Lets the agent act in -1..1 around hover throttle (see the top of this file)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.hover = hover_throttle(env.unwrapped.dyn)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def action(self, action):
        return to_throttle(action, self.hover)


def make_env(config: EnvConfig | None = None, render_mode: str | None = None) -> gym.Env:
    """The environment as the network sees it."""
    return HoverCentredActions(DroneEnv(config, render_mode))


def make_race_env(config: EnvConfig | None = None, render_mode: str | None = None) -> gym.Env:
    """The race (env/race_env.py) as the network sees it."""
    return HoverCentredActions(RaceEnv(config, render_mode))
