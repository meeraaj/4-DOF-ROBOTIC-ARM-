"""Week 2A — State-Based SAC Reinforcement Learning Reaching Lab.

Trains a Soft Actor-Critic (SAC) policy from scratch (ZERO inverse kinematics!)
to move the 4-DOF gripper tip directly onto randomized red/blue cubes in MuJoCo.

Usage:
  Train + evaluate + save learning curve:
    uv run python rl\\train_reach.py --timesteps 35000

  Watch the trained RL neural network reach cubes LIVE in MuJoCo 3D viewer:
    uv run python rl\\train_reach.py --eval-only --viewer
    (Press R inside the viewer to spawn a new random cube layout!)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco.viewer
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
import torch

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from rl.reach_env import ReachCube4DOFEnv

DEFAULT_MODEL_PATH = REPO_ROOT / "checkpoints" / "sac_reach_4dof.zip"
DEFAULT_PLOT_PATH = REPO_ROOT / "outputs" / "rl_reach_curve.png"


class ReachMetricsCallback(BaseCallback):
    """Records per-episode return and final tip-to-cube distance during SAC training."""

    def __init__(self, print_every_episodes: int = 25) -> None:
        super().__init__()
        self.print_every = print_every_episodes
        self.ep_timesteps: list[int] = []
        self.ep_rewards: list[float] = []
        self.ep_final_dist_cm: list[float] = []
        self.ep_success: list[float] = []
        self._running_reward = 0.0

    def _on_step(self) -> bool:
        self._running_reward += float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        if done:
            info = self.locals["infos"][0]
            dist_cm = float(info["dist_m"]) * 100.0
            success = 1.0 if info["is_success"] else 0.0

            self.ep_timesteps.append(self.num_timesteps)
            self.ep_rewards.append(self._running_reward)
            self.ep_final_dist_cm.append(dist_cm)
            self.ep_success.append(success)
            self._running_reward = 0.0

            n_ep = len(self.ep_rewards)
            if n_ep % self.print_every == 0:
                recent_r = float(np.mean(self.ep_rewards[-20:]))
                recent_d = float(np.mean(self.ep_final_dist_cm[-20:]))
                recent_s = float(np.mean(self.ep_success[-20:])) * 100.0
                print(
                    f"  [Step {self.num_timesteps:6d} | Ep {n_ep:4d}] "
                    f"avg_reward={recent_r:+7.1f} | final_err={recent_d:4.2f} cm | success(<2cm)={recent_s:5.1f}%",
                    flush=True,
                )
        return True


def save_learning_curve(cb: ReachMetricsCallback, out_path: Path) -> None:
    if not cb.ep_timesteps:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.array(cb.ep_timesteps)
    rewards = np.array(cb.ep_rewards)
    dists = np.array(cb.ep_final_dist_cm)

    def smooth(arr: np.ndarray, window: int = 15) -> np.ndarray:
        if len(arr) < window:
            return arr
        kernel = np.ones(window) / window
        return np.convolve(arr, kernel, mode="same")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    axes[0].plot(steps, rewards, alpha=0.25, color="#2563eb", label="Episode reward")
    axes[0].plot(steps, smooth(rewards), color="#1d4ed8", linewidth=2.2, label="Moving avg (15 ep)")
    axes[0].set_title("SAC Training Reward (No IK Math)")
    axes[0].set_xlabel("Environment Timesteps")
    axes[0].set_ylabel("Episode Return")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(steps, dists, alpha=0.25, color="#dc2626", label="Final tip error")
    axes[1].plot(steps, smooth(dists), color="#b91c1c", linewidth=2.2, label="Moving avg (15 ep)")
    axes[1].axhline(2.0, color="#16a34a", linestyle="--", linewidth=1.5, label="Success threshold (2.0 cm)")
    axes[1].set_title("Final Gripper-to-Cube Error (cm)")
    axes[1].set_xlabel("Environment Timesteps")
    axes[1].set_ylabel("Distance (cm)")
    axes[1].set_ylim(bottom=0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved RL learning curve to: {out_path}")


def evaluate_policy(
    model: SAC,
    n_episodes: int = 20,
    viewer: bool = False,
) -> tuple[float, float]:
    env = ReachCube4DOFEnv()
    try:
        if not viewer:
            final_dists_cm: list[float] = []
            successes: list[bool] = []
            for ep in range(n_episodes):
                obs, info = env.reset(seed=1000 + ep)
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                final_dists_cm.append(info["dist_m"] * 100.0)
                successes.append(bool(info["is_success"]))
            mean_cm = float(np.mean(final_dists_cm))
            sr = float(np.mean(successes)) * 100.0
            print(
                f"\n[EVAL {n_episodes} unseen episodes] "
                f"mean_final_error = {mean_cm:.2f} cm | success(<2cm) = {sr:.1f}%"
            )
            return mean_cm, sr

        # Live interactive 3D MuJoCo viewer mode
        state = {"reset": True, "seed": 2000}

        def on_key(keycode: int) -> None:
            if keycode in (ord("R"), ord("r")):
                state["seed"] += 1
                state["reset"] = True
                print("\n[Key R] Spawning new random cubes...")

        print("\nLaunching live MuJoCo 3D viewer for trained SAC RL policy...")
        print("  Hotkeys: [R] New random cube layout   [Close window] Exit")
        with mujoco.viewer.launch_passive(env.base_env.model, env.base_env.data, key_callback=on_key) as v_handle:
            v_handle.cam.azimuth = -90.0
            v_handle.cam.elevation = -32.0
            v_handle.cam.distance = 0.58
            v_handle.cam.lookat[:] = [0.0, 0.10, 0.06]

            while v_handle.is_running():
                if state["reset"]:
                    state["reset"] = False
                    obs, info = env.reset(seed=state["seed"])
                    print(f"Episode seed={state['seed']} | {info['task']}")
                    v_handle.sync()
                    time.sleep(0.35)

                    for _ in range(env.max_episode_steps):
                        if not v_handle.is_running() or state["reset"]:
                            break
                        t0 = time.perf_counter()
                        action, _ = model.predict(obs, deterministic=True)
                        obs, _, terminated, truncated, info = env.step(action)
                        v_handle.sync()
                        sleep_s = env.base_env.control_dt - (time.perf_counter() - t0)
                        if sleep_s > 0:
                            time.sleep(sleep_s)
                        if terminated or truncated:
                            break
                    print(
                        f"  Final tip error: {info['dist_m'] * 100.0:.2f} cm "
                        f"| success(<2cm)={info['is_success']}"
                    )
                else:
                    v_handle.sync()
                    time.sleep(0.05)
        return 0.0, 0.0
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate SAC RL reaching on the 4-DOF MuJoCo arm.")
    parser.add_argument("--timesteps", type=int, default=25000, help="Total RL training steps.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device (CPU is faster for small MLPs).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Checkpoint path.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and load existing checkpoint.")
    parser.add_argument("--viewer", action="store_true", help="Watch trained policy live in 3D MuJoCo viewer.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Note: Stable-Baselines3 recommends CPU for small [256, 256] MlpPolicy networks because
    # per-step CUDA kernel launch latency exceeds actual compute time on tiny MLPs.
    # (SmolVLA's 450M Vision-Language Transformer in Week 3 will fully saturate your RTX 5070 Ti!)
    device = args.device
    print("=" * 60, flush=True)
    print(f"Week 2A — SAC RL Reaching Lab (device={device})", flush=True)
    print("=" * 60, flush=True)

    if args.eval_only:
        assert args.model_path.exists(), f"No checkpoint found at {args.model_path}. Train first!"
        model = SAC.load(str(args.model_path), device=device)
        evaluate_policy(model, n_episodes=20, viewer=args.viewer)
        return

    env = ReachCube4DOFEnv()
    callback = ReachMetricsCallback(print_every_episodes=25)
    t0 = time.perf_counter()
    try:
        model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=1_000,
            batch_size=256,
            tau=0.005,
            gamma=0.98,
            train_freq=2,
            gradient_steps=1,
            policy_kwargs={"net_arch": [256, 256]},
            seed=args.seed,
            device=device,
            verbose=0,
        )
        print(f"Training SAC for {args.timesteps:,} steps (~{args.timesteps // 80} episodes) with ZERO IK math...", flush=True)
        model.learn(total_timesteps=args.timesteps, callback=callback)
        elapsed = time.perf_counter() - t0
        print(f"\nTraining finished in {elapsed:.1f} s ({args.timesteps / elapsed:.0f} steps/s)")

        args.model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.model_path))
        print(f"Saved SAC checkpoint to: {args.model_path}")
        save_learning_curve(callback, DEFAULT_PLOT_PATH)
    finally:
        env.close()

    evaluate_policy(model, n_episodes=20, viewer=args.viewer)


if __name__ == "__main__":
    main()
