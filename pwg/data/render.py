"""Render arbitrary Push-T poses with gym-pusht's own renderer (no physics step)."""

from __future__ import annotations

import numpy as np

from pwg.data.env_utils import make_env


class PoseRenderer:
    def __init__(self, size: int = 96):
        self.env = make_env("state", observation_width=size, observation_height=size)
        self.env.reset(seed=0)
        self.u = self.env.unwrapped

    def render(self, agent_xy, block_xy, block_theta) -> np.ndarray:
        u = self.u
        u.block.angle = float(block_theta)
        u.block.position = (float(block_xy[0]), float(block_xy[1]))
        u.agent.position = (float(agent_xy[0]), float(agent_xy[1]))
        u.space.reindex_shapes_for_body(u.block)
        u.space.reindex_shapes_for_body(u.agent)
        return u._render()

    def close(self):
        self.env.close()
