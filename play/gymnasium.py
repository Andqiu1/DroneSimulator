"""A stand-in for Gymnasium, for the web page only.

The simulator's environment (env/drone_env.py) is a Gymnasium environment, which is what lets Stable-Baselines3
train a network on it. The game needs none of that, and Gymnasium is not part of the Python that runs in a
browser. This file supplies the few names the environment uses, and nothing else. It is only ever loaded by
play/play.js: on a computer, the real Gymnasium is used.

The random numbers are made exactly as Gymnasium makes them, so a course number builds the same room in the
browser as it does on a computer (tests/test_web.py checks it).
"""

import numpy as np


class Env:
    metadata: dict = {}
    render_mode = None
    _np_random = None

    @property
    def np_random(self):
        if self._np_random is None:
            self._np_random = np.random.Generator(np.random.PCG64(np.random.SeedSequence()))
        return self._np_random

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._np_random = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))

    def close(self):
        pass


class spaces:  # noqa: N801  (it stands in for a module: `from gymnasium import spaces`)
    class Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low, self.high, self.shape, self.dtype = low, high, tuple(shape or ()), dtype

    class Dict(dict):
        def __init__(self, spaces=None, **more):
            super().__init__(spaces or {}, **more)
            self.spaces = self
