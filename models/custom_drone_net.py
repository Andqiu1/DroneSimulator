"""The drone's neural network "front end": turns raw sensor data into features.

The observation has two very different parts, so the network has two branches:

    camera (3 x 32 x 32 picture)  ->  CNN  ->  64 numbers describing what it sees
    telemetry (25 numbers)        ->  MLP  ->  64 numbers describing how it is moving

The two are glued together ("fusion") and mixed by one more layer into a single
128-number summary. PPO's actor (which chooses the four throttles) and critic
(which judges how well things are going) both read that summary.

    camera ----> conv -> conv -> linear ----------\\
                                                    >-- concat -> linear -> features
    telemetry -> linear -> linear -----------------/
"""

from __future__ import annotations

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class DroneFeatureExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: spaces.Dict,
        cnn_dim: int = 64,
        mlp_dim: int = 64,
        features_dim: int = 128,
    ):
        super().__init__(observation_space, features_dim)
        # Stable-Baselines3 hands images over channels-first, already scaled to 0..1.
        channels = observation_space["camera"].shape[0]
        telemetry = observation_space["telemetry"].shape[0]

        # CNN branch. The first layer cuts the picture into 4x4-pixel patches
        # (32 -> 8 across), the second looks for patterns across neighbouring
        # patches (8 -> 4). It is deliberately small: it has to train on a
        # laptop CPU, and a 32x32 picture does not hold much detail anyway.
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=4, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            sample = torch.as_tensor(observation_space["camera"].sample()[None]).float()
            flat = self.cnn(sample).shape[1]
        self.cnn_head = nn.Sequential(nn.Linear(flat, cnn_dim), nn.ReLU())

        # MLP branch: the IMU, motors, battery, velocity and waypoint vector.
        self.mlp = nn.Sequential(
            nn.Linear(telemetry, 64),
            nn.ReLU(),
            nn.Linear(64, mlp_dim),
            nn.ReLU(),
        )

        # Fusion: one shared description of "what I see" + "how I am moving".
        self.fusion = nn.Sequential(nn.Linear(cnn_dim + mlp_dim, features_dim), nn.ReLU())

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        seen = self.cnn_head(self.cnn(observations["camera"]))
        felt = self.mlp(observations["telemetry"])
        return self.fusion(torch.cat([seen, felt], dim=1))
