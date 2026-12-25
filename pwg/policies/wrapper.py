"""Batched wrapper around LeRobot 0.7.1 pretrained PushT policies (diffusion, VQ-BeT)."""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def _rel(p: str) -> str:
    q = Path(p)
    return q.relative_to(ROOT).as_posix() if q.is_absolute() and q.is_relative_to(ROOT) else str(p)


@dataclass
class PolicyConfig:
    name: str
    repo_id: str
    revision: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    noise_seed: int = 0
    action_noise_sigma: float = 0.0
    description: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> PolicyConfig:
        import yaml

        p = Path(path)
        if not p.exists() and not p.is_absolute():
            p = ROOT / path
        d = yaml.safe_load(p.read_text()) or {}
        d.setdefault("name", p.stem)
        return cls(**d)


def episode_noise_seed(noise_seed: int, episode_seed: int) -> int:
    """Deterministic 63-bit seed for one episode's policy noise."""
    return int(
        np.random.SeedSequence([int(noise_seed) & 0xFFFFFFFF, int(episode_seed) & 0xFFFFFFFF]).generate_state(
            2, np.uint64
        )[0]
        >> np.uint64(1)
    )


def _multinomial_from_generators(gens: list[torch.Generator]):

    def sample(probs: torch.Tensor, num_samples: int = 1, replacement: bool = False, *, generator=None, out=None):
        assert num_samples == 1 and out is None, "only multinomial(probs, 1) is supported"
        R, C = probs.shape
        B = len(gens)
        assert R % B == 0, f"rows {R} not divisible by n envs {B}"
        k = R // B
        u = torch.cat([torch.rand(k, generator=g, dtype=torch.float64) for g in gens]).to(probs.device)
        cdf = probs.double().cumsum(-1)
        u = u.unsqueeze(1) * cdf[:, -1:]
        idx = torch.searchsorted(cdf, u, right=True).clamp_(max=C - 1)
        return idx.long()

    return sample


class PolicyWrapper:
    def __init__(self, policy, preprocessor, postprocessor, cfg: PolicyConfig, device: str):
        self.policy = policy
        self.pre = preprocessor
        self.post = postprocessor
        self.cfg = cfg
        self.device = device
        self.type = policy.config.type if hasattr(policy.config, "type") else policy.name
        self._gens: list[torch.Generator] | None = None
        self._act_gens: list[torch.Generator] | None = None
        self.n_chunks = 0
        if self.type == "diffusion":
            self._patch_diffusion()

    @property
    def config(self):
        return self.policy.config

    def describe(self) -> dict:
        c = self.policy.config
        d = {
            "name": self.cfg.name,
            "repo_id": _rel(self.cfg.repo_id),
            "type": self.type,
            "device": self.device,
            "n_obs_steps": c.n_obs_steps,
            "overrides": self.cfg.overrides,
            "noise_seed": self.cfg.noise_seed,
            "action_noise_sigma": self.cfg.action_noise_sigma,
        }
        if self.type == "diffusion":
            dm = self.policy.diffusion
            d.update(
                horizon=c.horizon,
                n_action_steps=c.n_action_steps,
                scheduler=type(dm.noise_scheduler).__name__,
                num_inference_steps=dm.num_inference_steps,
            )
        elif self.type == "vqbet":
            d.update(
                action_chunk_size=c.action_chunk_size,
                n_action_pred_token=c.n_action_pred_token,
                bet_softmax_temperature=c.bet_softmax_temperature,
            )
        return d

    def _patch_diffusion(self):
        dm = self.policy.diffusion
        original = dm.conditional_sample

        @functools.wraps(original)
        def conditional_sample(batch_size, global_cond=None, generator=None, noise=None):
            self.n_chunks += 1
            gens = self._gens
            if gens is None or noise is not None or generator is not None:
                return original(batch_size, global_cond=global_cond, generator=generator, noise=noise)
            assert len(gens) == batch_size, f"{len(gens)} generators for batch {batch_size}"
            shape = (1, dm.config.horizon, dm.config.action_feature.shape[0])
            x_T = torch.cat([torch.randn(shape, generator=g) for g in gens])
            return original(batch_size, global_cond=global_cond, generator=list(gens), noise=x_T)

        dm.conditional_sample = conditional_sample

    @contextlib.contextmanager
    def _vqbet_rng(self):
        if self._gens is None:
            yield
            return
        orig = torch.multinomial
        torch.multinomial = _multinomial_from_generators(self._gens)
        try:
            yield
        finally:
            torch.multinomial = orig

    def reset(self, episode_seeds: list[int] | None = None) -> None:
        """Clear queues/processors."""
        self.policy.reset()
        self.pre.reset()
        self.post.reset()
        self.n_chunks = 0
        if episode_seeds is None:
            self._gens = None
            self._act_gens = None
        else:
            self._gens = [
                torch.Generator(device="cpu").manual_seed(episode_noise_seed(self.cfg.noise_seed, s))
                for s in episode_seeds
            ]
            self._act_gens = [
                torch.Generator(device="cpu").manual_seed(episode_noise_seed(self.cfg.noise_seed + 0x5EED, s))
                for s in episode_seeds
            ]

    def obs_to_batch(self, obs: dict) -> dict:
        """gym-pusht vector obs {'pixels': [B,H,W,3] uint8, 'agent_pos': [B,2]} -> LeRobot keys (CPU tensors)."""
        from lerobot.envs import preprocess_observation

        batch = preprocess_observation(obs)
        n = next(iter(batch.values())).shape[0]
        batch["task"] = [""] * n
        return batch

    @torch.inference_mode()
    def act(self, obs: dict) -> np.ndarray:
        """One action per env, [B, 2] float32 in env (pixel) coordinates."""
        batch = self.pre(self.obs_to_batch(obs))
        ctx = self._vqbet_rng() if self.type == "vqbet" else contextlib.nullcontext()
        with ctx:
            if self.type == "vqbet" and len(self.policy._queues["action"]) == 0:
                self.n_chunks += 1
            action = self.policy.select_action(batch)
        action = self.post(action).to("cpu").numpy().astype(np.float32)
        if self.cfg.action_noise_sigma > 0:
            if self._act_gens is None:
                z = np.random.standard_normal(action.shape).astype(np.float32)
            else:
                z = torch.stack([torch.randn(action.shape[1], generator=g) for g in self._act_gens]).numpy()
            action = np.clip(action + self.cfg.action_noise_sigma * z, 0.0, 512.0).astype(np.float32)
        return action

    def to(self, device: str) -> PolicyWrapper:
        """Move the policy and its preprocessor device step to ``device``."""
        self.policy.to(device)
        self.device = device
        for step in getattr(self.pre, "steps", ()):
            if hasattr(step, "device"):
                step.device = device
        return self


def load_policy(cfg: PolicyConfig | str | Path | dict, device: str = "cuda") -> PolicyWrapper:
    """Load a pretrained LeRobot policy + its pre/post processor pipelines, with config overrides."""
    if isinstance(cfg, (str, Path)):
        cfg = PolicyConfig.from_yaml(cfg)
    elif isinstance(cfg, dict):
        cfg = PolicyConfig(**cfg)
    if (ROOT / cfg.repo_id).is_dir():
        cfg = PolicyConfig(**{**cfg.__dict__, "repo_id": str(ROOT / cfg.repo_id)})

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class

    pcfg = PreTrainedConfig.from_pretrained(cfg.repo_id, revision=cfg.revision)
    for k, v in (cfg.overrides or {}).items():
        if not hasattr(pcfg, k):
            raise KeyError(f"{type(pcfg).__name__} has no field {k!r}")
        setattr(pcfg, k, v)
    pcfg.device = device
    pcfg.pretrained_path = cfg.repo_id
    policy = get_policy_class(pcfg.type).from_pretrained(cfg.repo_id, config=pcfg, revision=cfg.revision)
    policy.eval()
    pre, post = make_pre_post_processors(
        pcfg,
        pretrained_path=cfg.repo_id,
        pretrained_revision=cfg.revision,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return PolicyWrapper(policy, pre, post, cfg, device)
