"""Small helpers around gym-pusht 0.1.8 (see docs/environment.md)."""

from __future__ import annotations

import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
import gymnasium as gym
import numpy as np

from pwg.reader.coverage import T_COG

ENV_ID = "gym_pusht/PushT-v0"


def make_env(obs_type: str = "pixels_agent_pos", seed: int | None = None, max_episode_steps: int = 300, **kwargs):
    """gym.make the Push-T env (TimeLimit=max_episode_steps)."""
    env = gym.make(ENV_ID, obs_type=obs_type, max_episode_steps=max_episode_steps, **kwargs)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def get_state(env) -> dict:
    """Read the true simulator state directly from the pymunk bodies."""
    u = env.unwrapped
    return {
        "agent_xy": np.array(u.agent.position, dtype=np.float64),
        "block_xy": np.array(u.block.position, dtype=np.float64),
        "block_theta": float(u.block.angle),
        "coverage": float(u._get_coverage()),
    }


def reset_to_state_vector(agent_xy, block_xy, block_theta) -> np.ndarray:
    """Vector to pass as ``options={"reset_to_state": v}`` so that the block body ORIGIN ends at block_xy."""
    th = float(block_theta)
    c, s = np.cos(th), np.sin(th)
    rot_cog = np.array([c * T_COG[0] - s * T_COG[1], s * T_COG[0] + c * T_COG[1]])
    p = np.asarray(block_xy, dtype=np.float64) - T_COG + rot_cog
    return np.array([agent_xy[0], agent_xy[1], p[0], p[1], th], dtype=np.float64)


def set_state(env, state: dict):
    """Reset the env into a given state (dict as returned by get_state; coverage ignored)."""
    v = reset_to_state_vector(state["agent_xy"], state["block_xy"], state["block_theta"])
    return env.reset(options={"reset_to_state": v})
