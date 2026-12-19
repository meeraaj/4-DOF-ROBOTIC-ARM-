"""Week 3 — Closed-Loop Pixel + Language Evaluation of Fine-Tuned SmolVLA in MuJoCo.

STRICTLY BLINDFOLDED EVALUATION:
  - ZERO calls to `env.get_cube_pos()` or `inverse_kinematics()`!
  - SmolVLA sees ONLY:
      1. Raw 320x240 RGB webcam pixels (`observation.images.webcam`)
      2. Current 4-DOF joint angles (`observation.state`)
      3. Natural-language instruction ("pick the red cube..." / "pick the blue cube...")
  - Outputs continuous 4-DOF servo targets via Flow-Matching action chunking.

Usage:
  Headless benchmark across 20 unseen randomized layouts (10 red + 10 blue):
    uv run python -u vla\\eval_sim.py --episodes 20

  Watch your fine-tuned SmolVLA sort cubes LIVE in 3D MuJoCo:
    uv run python -u vla\\eval_sim.py --viewer
    (Hotkeys: [1] Sort Red   [2] Sort Blue   [R] New random layout)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import mujoco.viewer
import numpy as np
import torch

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from sim.env import ColorSort4DOFEnv

DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "checkpoints" / "smolvla_4dof_v3"
DEFAULT_STORYBOARD_PATH = REPO_ROOT / "outputs" / "smolvla_eval_storyboard.png"


def load_smolvla_bundle(checkpoint_dir: Path, n_action_steps: int | None, device: str):
    """Load fine-tuned SmolVLA policy + saved normalization pre/post-processors."""
    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir)
    if n_action_steps is not None:
        policy.config.n_action_steps = n_action_steps
    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=checkpoint_dir,
    )
    return policy, preprocessor, postprocessor


def obs_to_smolvla_frame(obs: dict[str, np.ndarray], task_prompt: str) -> dict:
    """Convert Gymnasium obs dict into a single LeRobot observation dict (CHW float [0,1])."""
    img_hwc = obs["image"]  # (240, 320, 3) uint8 RGB
    img_chw = torch.from_numpy(img_hwc).permute(2, 0, 1).float().div_(255.0)
    state = torch.from_numpy(obs["state"]).float()
    return {
        "observation.images.webcam": img_chw,
        "observation.state": state,
        "task": task_prompt,
    }


def save_eval_storyboard(
    red_frames: list[np.ndarray],
    blue_frames: list[np.ndarray],
    red_ok: bool,
    blue_ok: bool,
    out_path: Path,
) -> None:
    if not red_frames or not blue_frames:
        return

    def make_row(frames: list[np.ndarray], color: str, ok: bool) -> np.ndarray:
        n = len(frames)
        indices = [0, int(n * 0.33), int(n * 0.66), n - 1]
        status = "PASS" if ok else "MISS"
        tiles = []
        for k, idx in enumerate(indices, start=1):
            bgr = cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR)
            bar_color = (22, 101, 52) if ok else (127, 29, 29)
            cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 24), bar_color, -1)
            cv2.putText(
                bgr,
                f"SmolVLA {color} ({status}) | t={idx}",
                (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (245, 248, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(bgr)
        return np.hstack(tiles)

    grid = np.vstack([make_row(red_frames, "RED", red_ok), make_row(blue_frames, "BLUE", blue_ok)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Saved SmolVLA closed-loop storyboard to: {out_path}", flush=True)


@torch.no_grad()
def predict_next_action(
    policy,
    preprocessor,
    postprocessor,
    obs: dict,
    task_prompt: str,
    zero_noise: bool = True,
) -> tuple[np.ndarray, float]:
    """Run SmolVLA closed-loop step (triggers Flow-Matching replanning when action queue empties)."""
    t0 = time.perf_counter()
    raw_frame = obs_to_smolvla_frame(obs, task_prompt)
    batch = preprocessor(raw_frame)
    noise = None
    if zero_noise:
        noise = torch.zeros(
            (1, policy.config.chunk_size, policy.config.max_action_dim),
            device=batch["observation.state"].device,
            dtype=torch.float32,
        )
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        norm_action = policy.select_action(batch, noise=noise)
    action_tensor = postprocessor(norm_action)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return action_tensor.squeeze(0).numpy().astype(np.float32), dt_ms


def run_headless_eval(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, preprocessor, postprocessor = load_smolvla_bundle(
        args.checkpoint_dir, args.n_action_steps, device
    )
    env = ColorSort4DOFEnv(
        render_images=True,
        control_hz=20,
        max_episode_steps=args.max_steps,
    )

    red_results: list[bool] = []
    blue_results: list[bool] = []
    step_latencies_ms: list[float] = []
    sample_red: tuple[list[np.ndarray], bool] | None = None
    sample_blue: tuple[list[np.ndarray], bool] | None = None

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print("=" * 68, flush=True)
    print(f"Week 3B — SmolVLA Blindfolded Pixel+Text Evaluation ({args.episodes} unseen episodes)", flush=True)
    print(f"Checkpoint: {args.checkpoint_dir} | n_action_steps={policy.config.n_action_steps}", flush=True)
    print("=" * 68, flush=True)

    try:
        for ep in range(args.episodes):
            color = "red" if ep % 2 == 0 else "blue"
            ep_seed = args.seed + ep * 31
            obs, info = env.reset(
                seed=ep_seed,
                options={"target_color": color, "randomize_cubes": True},
            )
            policy.reset()
            task_prompt = info["task"]

            frames: list[np.ndarray] = [obs["image"]]
            succeeded = False

            for step in range(args.max_steps):
                action, dt_ms = predict_next_action(
                    policy, preprocessor, postprocessor, obs, task_prompt, zero_noise=not args.stochastic
                )
                step_latencies_ms.append(dt_ms)
                obs, _, terminated, truncated, info = env.step(action)
                frames.append(obs["image"])
                if info["is_success"]:
                    succeeded = True
                    # Capture 3 extra settled frames for the storyboard
                    for _ in range(3):
                        obs, _, _, _, info = env.step(action)
                        frames.append(obs["image"])
                    break
                if terminated or truncated:
                    break

            if color == "red":
                red_results.append(succeeded)
                if sample_red is None or (succeeded and not sample_red[1]):
                    sample_red = (frames, succeeded)
            else:
                blue_results.append(succeeded)
                if sample_blue is None or (succeeded and not sample_blue[1]):
                    sample_blue = (frames, succeeded)

            status = "PASS" if succeeded else "FAIL"
            print(
                f"  [Ep {ep + 1:2d}/{args.episodes}] {color.upper():<4s} (seed={ep_seed}) "
                f"| {status} in {len(frames):3d} steps "
                f"| cube_to_box={info['dist_cube_to_box'] * 100:4.1f} cm",
                flush=True,
            )
    finally:
        env.close()

    red_sr = 100.0 * float(np.mean(red_results)) if red_results else 0.0
    blue_sr = 100.0 * float(np.mean(blue_results)) if blue_results else 0.0
    overall_sr = 100.0 * float(np.mean(red_results + blue_results))
    mean_ms = float(np.mean(step_latencies_ms))
    p95_ms = float(np.percentile(step_latencies_ms, 95))
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0

    print("\n" + "=" * 68, flush=True)
    print(f"RED  Success : {sum(red_results)}/{len(red_results)} ({red_sr:.1f}%)", flush=True)
    print(f"BLUE Success : {sum(blue_results)}/{len(blue_results)} ({blue_sr:.1f}%)", flush=True)
    print(f"OVERALL      : {sum(red_results) + sum(blue_results)}/{args.episodes} ({overall_sr:.1f}%)", flush=True)
    print(f"Avg step ms  : {mean_ms:.2f} ms (effective {1000.0 / max(mean_ms, 1e-3):.1f} Hz) | p95(replan)={p95_ms:.1f} ms", flush=True)
    print(f"Peak VRAM    : {peak_vram_gb:.2f} GB", flush=True)
    print("=" * 68, flush=True)

    if sample_red and sample_blue:
        save_eval_storyboard(sample_red[0], sample_blue[0], sample_red[1], sample_blue[1], DEFAULT_STORYBOARD_PATH)

    summary = {
        "episodes": args.episodes,
        "red_success": sum(red_results),
        "red_total": len(red_results),
        "blue_success": sum(blue_results),
        "blue_total": len(blue_results),
        "overall_success_pct": round(overall_sr, 1),
        "avg_step_ms": round(mean_ms, 2),
        "p95_replan_ms": round(p95_ms, 2),
        "effective_hz": round(1000.0 / max(mean_ms, 1e-3), 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "n_action_steps": policy.config.n_action_steps,
    }
    (args.checkpoint_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2))


def run_live_viewer(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, preprocessor, postprocessor = load_smolvla_bundle(
        args.checkpoint_dir, args.n_action_steps, device
    )
    env = ColorSort4DOFEnv(render_images=True, control_hz=20, max_episode_steps=args.max_steps)

    control = {"rerun": True, "color": args.color, "seed": args.seed}
    abort_flag = [False]

    def on_key(keycode: int) -> None:
        if keycode in (ord("R"), ord("r")):
            control["seed"] += 1
            control["rerun"] = True
            abort_flag[0] = True
            print("\n[Key R] New random cube layout...", flush=True)
        elif keycode == ord("1"):
            control["color"] = "red"
            control["seed"] += 1
            control["rerun"] = True
            abort_flag[0] = True
            print("\n[Key 1] Prompt -> 'pick the red cube and place it in the red box'", flush=True)
        elif keycode == ord("2"):
            control["color"] = "blue"
            control["seed"] += 1
            control["rerun"] = True
            abort_flag[0] = True
            print("\n[Key 2] Prompt -> 'pick the blue cube and place it in the blue box'", flush=True)

    print("\nLaunching LIVE 3D MuJoCo Viewer controlled purely by SmolVLA (pixels + text)!", flush=True)
    print("  Hotkeys: [R] Reset   [1] Sort Red   [2] Sort Blue   [Close window] Exit", flush=True)
    try:
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as v_handle:
            v_handle.cam.azimuth = -90.0
            v_handle.cam.elevation = -32.0
            v_handle.cam.distance = 0.58
            v_handle.cam.lookat[:] = [0.0, 0.10, 0.06]

            while v_handle.is_running():
                if control["rerun"]:
                    control["rerun"] = False
                    abort_flag[0] = False
                    obs, info = env.reset(
                        seed=control["seed"],
                        options={"target_color": control["color"], "randomize_cubes": True},
                    )
                    policy.reset()
                    task_prompt = info["task"]
                    print(f"\n[SmolVLA] Prompt: {task_prompt!r} (seed={control['seed']})", flush=True)
                    v_handle.sync()
                    time.sleep(0.35)

                    for step in range(args.max_steps):
                        if not v_handle.is_running() or abort_flag[0]:
                            break
                        t0 = time.perf_counter()
                        action, _ = predict_next_action(
                            policy, preprocessor, postprocessor, obs, task_prompt, zero_noise=not args.stochastic
                        )
                        obs, _, terminated, truncated, info = env.step(action)
                        v_handle.sync()
                        sleep_s = env.control_dt - (time.perf_counter() - t0)
                        if sleep_s > 0:
                            time.sleep(sleep_s)
                        if info["is_success"] or terminated or truncated:
                            break
                    print(f"  Result: success={info['is_success']} in {step + 1} steps", flush=True)
                else:
                    v_handle.sync()
                    time.sleep(0.05)
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop MuJoCo evaluation for fine-tuned SmolVLA.")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--episodes", type=int, default=20, help="Number of unseen eval episodes.")
    parser.add_argument("--max-steps", type=int, default=140, help="Max 20 Hz steps per episode.")
    parser.add_argument("--n-action-steps", type=int, default=12, help="Actions executed before replanning.")
    parser.add_argument("--stochastic", action="store_true", help="Use random Gaussian noise instead of deterministic zero-noise ODE.")
    parser.add_argument("--color", choices=["red", "blue"], default="red", help="Initial viewer prompt color.")
    parser.add_argument("--seed", type=int, default=9001, help="Base seed (strictly disjoint from training).")
    parser.add_argument("--viewer", action="store_true", help="Watch SmolVLA sort live in 3D MuJoCo viewer.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.viewer:
        run_live_viewer(args)
    else:
        run_headless_eval(args)
