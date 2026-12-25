"""Play Push-T inside the world model: the mouse position is the action (PD target), frames come from the WM."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class WMStepper:
    def __init__(self, model, dev, K=2, seed=0):
        self.m, self.dev, self.K = model, dev, K
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def reset(self, frame, agent_xy):
        from pwg.wm.sampler import frames_to_tensor, norm_xy

        n = self.m.cfg.num_steps_conditioning
        x = frames_to_tensor(frame[None], self.dev)
        self.win = x.repeat(1, n, 1, 1)
        self.acts = torch.from_numpy(norm_xy(np.repeat(np.asarray(agent_xy, np.float32)[None, None], n, 1))).to(
            self.dev
        )
        self.frame = frame
        self.agent = np.asarray(agent_xy, np.float32)

    @torch.no_grad()
    def step(self, action_xy):
        from pwg.wm.model import sample_next
        from pwg.wm.sampler import denorm_xy, norm_xy, tensor_to_frames

        a = torch.from_numpy(norm_xy(np.asarray(action_xy, np.float32)[None, None])).to(self.dev)
        self.acts = torch.cat([self.acts[:, 1:], a], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            x, s = sample_next(self.m, self.win, self.acts, steps=self.K, generator=self.g)
        x = x.float()
        self.win = torch.cat([self.win[:, 3:], x], 1)
        self.frame = tensor_to_frames(x)[0]
        if s is not None:
            self.agent = denorm_xy(s.float().cpu().numpy())[0]
        return self.frame


def env_starts(n, seed=0):
    from pwg.data.env_utils import make_env

    env = make_env(obs_type="pixels_agent_pos")
    out = []
    for i in range(n):
        obs, _ = env.reset(seed=seed * 1000 + i)
        out.append((obs["pixels"].copy(), np.asarray(obs["agent_pos"], np.float32), i))
    env.close()
    return out


def load_starts(root, split, n, seed=0):
    if not (ROOT / root / "steps.npz").exists():
        return env_starts(n, seed)
    from pwg.eval.wm_quality import agent_block_distance

    st = np.load(ROOT / root / "steps.npz")
    ep = np.load(ROOT / root / "episodes.npz")
    eps = json.loads((ROOT / root / "splits.json").read_text())["episodes"][split]
    rows = np.concatenate([ep["obs_from"][e] + np.arange(ep["length"][e]) for e in eps])
    d = agent_block_distance(st["agent_pos"][rows], st["block_pose"][rows])
    ok = rows[(d > 20) & (d < 80)]
    pick = np.random.default_rng(seed).choice(ok, n, replace=False)
    fr = np.memmap(ROOT / root / "frames.u8", np.uint8, "r").reshape(-1, 96, 96, 3)
    return [(np.array(fr[r]), st["agent_pos"][r].astype(np.float32), int(r)) for r in pick]


def scripted_mouse(t, agent0, n):
    c = np.array([256.0, 256.0])
    k = min(t / max(n // 3, 1), 1.0)
    p = (1 - k) * agent0 + k * (c + [120, 0])
    if t > n // 3:
        ph = (t - n // 3) * 2 * np.pi / 60
        p = c + 120 * np.array([np.cos(ph), np.sin(ph)])
    return np.clip(p, 0, 512)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/wm_v2/ema_0100000.pt"))
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dataset", default="data/pusht_pert_v2_policy")
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, default=2, help="Euler steps per frame")
    ap.add_argument("--hz", type=float, default=10.0, help="frame rate cap (0 = uncapped)")
    ap.add_argument("--scale", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--gif", default="", help="headless: save the generated frames to this GIF")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame

    from pwg.eval import wm_quality as Q

    dev = Q.setup_device(a.device)
    Q.cpu_threads(a.threads or None)
    model, _ = Q.load_wm(a.ckpt, dev)
    starts = load_starts(a.dataset, a.split, 8, a.seed)
    si = 0
    wm = WMStepper(model, dev, a.k, a.seed)
    wm.reset(starts[si][0], starts[si][1])
    pygame.init()
    W = 96 * a.scale
    screen = pygame.display.set_mode((W, W + 28))
    pygame.display.set_caption("Pocket WorldGym: world model play")
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()
    step_ms, frames, t, paused, run = [], [], 0, False, True
    loop_t0 = time.perf_counter()
    while run:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                run = False
            elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_r, pygame.K_n):
                si = (si + 1) % len(starts) if ev.key == pygame.K_n else si
                wm.reset(starts[si][0], starts[si][1])
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                paused = not paused
        if a.headless:
            act = scripted_mouse(t, starts[si][1], a.steps)
        else:
            mx, my = pygame.mouse.get_pos()
            act = np.clip(np.array([mx, my], np.float32) / W * 512.0, 0, 512)
        if not paused:
            t0 = time.perf_counter()
            fr = wm.step(act)
            step_ms.append((time.perf_counter() - t0) * 1e3)
            if a.gif:
                frames.append(fr)
        img = np.repeat(np.repeat(wm.frame, a.scale, 0), a.scale, 1)
        screen.fill((20, 20, 20))
        screen.blit(pygame.surfarray.make_surface(img.transpose(1, 0, 2)), (0, 0))
        pygame.draw.circle(screen, (230, 60, 60), (int(act[0] / 512 * W), int(act[1] / 512 * W)), 5, 1)
        ms = np.mean(step_ms[-20:]) if step_ms else 0.0
        txt = f"fps {clock.get_fps():4.1f}  model {ms:5.1f} ms  K={a.k}  {dev.type}  start row {starts[si][2]}"
        screen.blit(font.render(txt + ("  [paused]" if paused else ""), True, (230, 230, 230)), (6, W + 6))
        pygame.display.flip()
        clock.tick(a.hz if a.hz > 0 else 0)
        t += 1
        if a.headless and t >= a.steps:
            run = False
    wall = time.perf_counter() - loop_t0
    pygame.quit()
    sm = np.array(step_ms[3:] if len(step_ms) > 6 else step_ms, dtype=np.float64)
    mean_ms = float(sm.mean()) if sm.size else None
    p95_ms = float(np.quantile(sm, 0.95)) if sm.size else None
    rep = {
        "steps": t,
        "device": dev.type,
        "K": a.k,
        "hz_cap": a.hz,
        "loop_fps": t / max(wall, 1e-9),
        "model_ms_mean": mean_ms,
        "model_ms_p95": p95_ms,
        "model_only_fps": float(1e3 / mean_ms) if mean_ms else None,
        "meets_10hz": bool(1e3 / p95_ms >= 10) if p95_ms else False,
        "peak_vram_gb": Q.peak_vram_gb(dev),
    }
    print(json.dumps(rep))
    if a.gif and frames:
        Q.save_gif(a.gif, Q.upscale(np.stack(frames), 3))
    if a.headless:
        od = Q.out_dir(a.ckpt)
        (od / f"play_headless_{dev.type}_K{a.k}_hz{a.hz:g}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
