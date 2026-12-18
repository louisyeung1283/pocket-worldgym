"""Analytic Push-T coverage / success and 96x96 frame <-> pose mapping."""

from __future__ import annotations

import numpy as np
import shapely

GOAL = np.array([256.0, 256.0, np.pi / 4])
SUCCESS_THRESHOLD = 0.95
WORLD_SIZE = 512.0
OBS_SIZE = 96

T_SCALE = 30.0
T_LENGTH = 4.0
T_PIECES = np.array(
    [
        [(-60.0, 0.0), (60.0, 0.0), (60.0, 30.0), (-60.0, 30.0)],
        [(-15.0, 30.0), (-15.0, 120.0), (15.0, 120.0), (15.0, 30.0)],
    ]
)
T_AREA = 3600.0 + 2700.0
T_COG = np.array([0.0, 45.0])


def t_world_vertices(xy, theta) -> np.ndarray:
    """World vertices of the T pieces."""
    xy = np.asarray(xy, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    v = np.einsum("...ij,pkj->...pki", R, T_PIECES)
    return v + xy[..., None, None, :]


def _polys(verts: np.ndarray) -> np.ndarray:
    closed = np.concatenate([verts, verts[:, :1]], axis=1)
    return shapely.polygons(closed)


def coverage_from_pose(block_xy, block_theta, goal_pose=GOAL) -> np.ndarray | float:
    """Fraction of the goal T covered by the block T (same as env info["coverage"])."""
    block_xy = np.asarray(block_xy, dtype=np.float64)
    block_theta = np.asarray(block_theta, dtype=np.float64)
    scalar = block_xy.ndim == 1
    block_xy = block_xy.reshape(-1, 2)
    block_theta = np.broadcast_to(block_theta.reshape(-1), (block_xy.shape[0],))
    goal_pose = np.asarray(goal_pose, dtype=np.float64)

    gv = t_world_vertices(goal_pose[:2], goal_pose[2])
    goal_polys = _polys(gv)
    bv = t_world_vertices(block_xy, block_theta)
    n = bv.shape[0]
    b0 = _polys(bv[:, 0])
    b1 = _polys(bv[:, 1])
    inter = np.zeros(n)
    for g in goal_polys:
        inter += shapely.area(shapely.intersection(g, b0))
        inter += shapely.area(shapely.intersection(g, b1))
    goal_area = shapely.area(goal_polys).sum()
    cov = inter / goal_area
    return float(cov[0]) if scalar else cov


def success_from_coverage(coverage, threshold: float = SUCCESS_THRESHOLD):
    """gym-pusht success / termination rule: coverage > threshold (strict)."""
    return np.asarray(coverage) > threshold


def reward_from_coverage(coverage, threshold: float = SUCCESS_THRESHOLD):
    """gym-pusht step reward: clip(coverage / threshold, 0, 1)."""
    return np.clip(np.asarray(coverage) / threshold, 0.0, 1.0)


def cog_from_origin(block_xy, block_theta) -> np.ndarray:
    """World position of the block centre of gravity given origin pose."""
    block_xy = np.asarray(block_xy, dtype=np.float64)
    theta = np.asarray(block_theta, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    off = np.stack([c * T_COG[0] - s * T_COG[1], s * T_COG[0] + c * T_COG[1]], -1)
    return block_xy + off


def pose_to_pixels(xy, size: int = OBS_SIZE, world: float = WORLD_SIZE) -> np.ndarray:
    """World coords (512 canvas, y down) -> continuous pixel coords (col, row) in a size x size frame."""
    xy = np.asarray(xy, dtype=np.float64)
    return xy * (size / world) - 0.5


def pixels_to_pose(uv, size: int = OBS_SIZE, world: float = WORLD_SIZE) -> np.ndarray:
    """Inverse of pose_to_pixels: continuous (col, row) -> world (x, y)."""
    uv = np.asarray(uv, dtype=np.float64)
    return (uv + 0.5) * (world / size)
