"""Train the PPO policy for PushCube on CPU physics: ``python -m faultline_maniskill.train``.

A compact PPO in the style of CleanRL, with the settings ManiSkill's PPO baseline uses for state-based
PushCube. The drift bench wants a policy that still fails sometimes, so training keeps the checkpoint
whose success rate, with its sampling noise, is closest to ``--target``.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from faultline_maniskill import ACTION_DIM, CONTROL_MODE, MAX_STEPS, OBS_DIM, TASK
from faultline_maniskill.env import MOLTENVK
from faultline_maniskill.policy import CHECKPOINT, HIDDEN, make_actor


def _make_env() -> Any:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper

    env = gym.make(
        TASK,
        obs_mode="state",
        control_mode=CONTROL_MODE,
        num_envs=1,
        sim_backend="physx_cpu",
        reward_mode="normalized_dense",
        max_episode_steps=MAX_STEPS,
    )
    return CPUGymWrapper(env)


def _critic() -> Any:
    from torch import nn

    return nn.Sequential(
        nn.Linear(OBS_DIM, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, 1),
    )


def evaluate(actor: Any, logstd: Any, episodes: int, seed: int) -> float:
    """Success rate with the sampling noise on, as FaultLine runs the policy."""
    import torch

    env = _make_env()
    generator = torch.Generator().manual_seed(seed)
    wins = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        for _ in range(MAX_STEPS):
            with torch.no_grad():
                mean = actor(torch.as_tensor(obs, dtype=torch.float32)[None])
                noise = torch.randn((1, ACTION_DIM), generator=generator)
                action = (mean + logstd.exp() * noise).clamp(-1, 1)[0].numpy()
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                wins += bool(info["success"])
                break
    env.close()
    return wins / episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1_500_000, help="environment steps in all")
    parser.add_argument("--target", type=float, default=0.6, help="success rate to keep")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    if platform.system() == "Darwin" and MOLTENVK.exists():
        os.environ.setdefault("VK_ICD_FILENAMES", str(MOLTENVK))
        os.environ.setdefault("MVK_CONFIG_LOG_LEVEL", "0")
    import gymnasium as gym
    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    envs = gym.vector.SyncVectorEnv(
        [_make_env for _ in range(args.envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    actor, critic = make_actor(), _critic()
    logstd = nn.Parameter(torch.full((1, ACTION_DIM), -0.5))
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters(), logstd], lr=3e-4)

    horizon, epochs, minibatches = 50, 4, 8
    gamma, lam, clip, target_kl = 0.8, 0.9, 0.2, 0.1
    n = args.envs
    obs_buf = torch.zeros((horizon, n, OBS_DIM))
    act_buf = torch.zeros((horizon, n, ACTION_DIM))
    logp_buf, rew_buf, done_buf, val_buf = (torch.zeros((horizon, n)) for _ in range(4))

    obs, _ = envs.reset(seed=args.seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    best: tuple[float, float] | None = None  # (distance to target, success)
    started, step = time.time(), 0
    updates = args.steps // (horizon * n)
    for update in range(1, updates + 1):
        for t in range(horizon):
            with torch.no_grad():
                mean, value = actor(obs), critic(obs)[:, 0]
                dist = torch.distributions.Normal(mean, logstd.exp())
                action = dist.sample()
            obs_buf[t], act_buf[t], val_buf[t] = obs, action, value
            logp_buf[t] = dist.log_prob(action).sum(1)
            next_obs, reward, terminated, truncated, _ = envs.step(action.clamp(-1, 1).numpy())
            rew_buf[t] = torch.as_tensor(reward, dtype=torch.float32)
            done_buf[t] = torch.as_tensor(np.logical_or(terminated, truncated), dtype=torch.float32)
            obs = torch.as_tensor(next_obs, dtype=torch.float32)
            step += n
        with torch.no_grad():
            next_value = critic(obs)[:, 0]
            advantages = torch.zeros_like(rew_buf)
            last = torch.zeros(n)
            for t in reversed(range(horizon)):
                following = next_value if t == horizon - 1 else val_buf[t + 1]
                alive = 1.0 - done_buf[t]
                delta = rew_buf[t] + gamma * following * alive - val_buf[t]
                last = delta + gamma * lam * alive * last
                advantages[t] = last
            returns = advantages + val_buf
        b_obs, b_act = obs_buf.reshape(-1, OBS_DIM), act_buf.reshape(-1, ACTION_DIM)
        b_logp, b_adv, b_ret = logp_buf.reshape(-1), advantages.reshape(-1), returns.reshape(-1)
        size = b_obs.shape[0] // minibatches
        for _ in range(epochs):
            order = torch.randperm(b_obs.shape[0])
            kl = 0.0
            for start in range(0, b_obs.shape[0], size):
                idx = order[start : start + size]
                dist = torch.distributions.Normal(actor(b_obs[idx]), logstd.exp())
                logp = dist.log_prob(b_act[idx]).sum(1)
                ratio = (logp - b_logp[idx]).exp()
                adv = (b_adv[idx] - b_adv[idx].mean()) / (b_adv[idx].std() + 1e-8)
                policy_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                value_loss = 0.5 * (critic(b_obs[idx])[:, 0] - b_ret[idx]).pow(2).mean()
                optimizer.zero_grad()
                (policy_loss + 0.5 * value_loss).backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                optimizer.step()
                kl = float(((ratio - 1) - (logp - b_logp[idx])).mean())
            if kl > target_kl:
                break
        if update % 25 == 0 or update == updates:
            success = evaluate(actor, logstd.detach(), episodes=50, seed=10_000 + update)
            print(
                f"[train] {step} steps, success {success:.0%}, "
                f"std {logstd.exp().mean():.2f}, {time.time() - started:.0f}s",
                flush=True,
            )
            distance = abs(success - args.target)
            if best is None or distance < best[0]:
                best = (distance, success)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "actor_mean": actor.state_dict(),
                        "actor_logstd": logstd.detach().clone(),
                        "steps": step,
                        "success": success,
                    },
                    args.out,
                )
    envs.close()
    print(f"kept the checkpoint with success {best[1] if best else 0:.0%} at {args.out}")


if __name__ == "__main__":
    main()
