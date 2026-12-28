"""Predict the rover's change in pose from commands and a local height scan."""

import torch
from torch import nn

from . import HORIZON
from .jepa_wms.vit import ViTPredictor


class RoverWorldModel(nn.Module):
    def __init__(self, use_terrain):
        super().__init__()
        self.use_terrain = use_terrain
        self.register_buffer("scale", torch.ones(3))
        self.register_buffer("command_scale", torch.tensor([0.7, 0.35]))
        self.command = nn.Linear(2, 32)
        self.scan = nn.Linear(81, 32, bias=False)
        self.predictor = ViTPredictor(
            num_frames=HORIZON + 1, num_patches=1, dim=32, depth=2,
            heads=2, dim_head=16, mlp_dim=64,
        )
        self.pose = nn.Linear(32, 3)

    def forward(self, commands, heights):
        tokens = self.command(commands / self.command_scale)
        if self.use_terrain:
            tokens = tokens + self.scan(heights)[:, None]
        return self.pose(self.predictor(tokens)[:, -1]) * self.scale
