"""Vectorised real-environment rollouts of a policy, one episode per seed."""

import time

import numpy as np


def make_env_fn(max_steps: int):
    def _make():
        import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
        import gymnasium as gym

        return gym.make(
            "gym_pusht/PushT-v0",
            obs_type="pixels_agent_pos",
            render_mode="rgb_array",
            max_episode_steps=max_steps,
            disable_env_checker=True,
        )

    return _make


def make_vec_env(n: int, max_steps: int, mode: str):
    import gymnasium as gym
    from gymnasium.vector import AutoresetMode

    fns = [make_env_fn(max_steps) for _ in range(n)]
    kw = dict(autoreset_mode=AutoresetMode.NEXT_STEP)
    if mode in ("async", "auto") and n > 1:
        try:
            env = gym.vector.AsyncVectorEnv(fns, context="spawn", **kw)
            return env, "async"
        except Exception as e:  # noqa: BLE001
            if mode == "async":
                raise
            print(f"AsyncVectorEnv failed ({e!r}); falling back to SyncVectorEnv")
    return gym.vector.SyncVectorEnv(fns, **kw), "sync"


def run_batch(env, pol, seeds: list[int], n_env: int, max_steps: int, timers: dict):
    """Roll out len(seeds) <= n_env episodes in lockstep. Returns coverage [b, T], success [b], done_step [b]."""
    b = len(seeds)
    env_seeds = list(seeds) + [seeds[-1] + 10_000_000 + j for j in range(n_env - b)]
    obs, _ = env.reset(seed=env_seeds)
    pol.reset(episode_seeds=env_seeds)
    cov = np.zeros((n_env, max_steps), dtype=np.float32)
    success = np.zeros(n_env, dtype=bool)
    done = np.zeros(n_env, dtype=bool)
    done_step = np.full(n_env, max_steps, dtype=np.int32)
    last_cov = np.zeros(n_env, dtype=np.float32)
    for t in range(max_steps):
        t0 = time.perf_counter()
        act = pol.act(obs)
        t1 = time.perf_counter()
        obs, _rew, term, trunc, info = env.step(act)
        t2 = time.perf_counter()
        timers["policy"] += t1 - t0
        timers["env"] += t2 - t1
        timers["steps"] += 1
        c = np.asarray(info["coverage"], dtype=np.float32)
        s = np.asarray(info["is_success"], dtype=bool)
        live = ~done
        last_cov[live] = c[live]
        cov[:, t] = last_cov
        success[live] |= s[live]
        ended = live & (np.asarray(term) | np.asarray(trunc) | (t + 1 == max_steps))
        done_step[ended & (done_step == max_steps)] = t + 1
        done |= ended
        if done.all():
            cov[:, t + 1 :] = last_cov[:, None]
            break
    return cov[:b], success[:b], done_step[:b], pol.n_chunks
