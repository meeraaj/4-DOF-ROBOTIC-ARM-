"""Week 2B — Automated 200-Episode LeRobotDataset Factory for SmolVLA.

Runs the privileged-state IK Teacher (`data/scripted_expert.py`) across
randomized red/blue cube layouts in MuJoCo and records ONLY student-visible
modalities into Hugging Face LeRobotDataset v3.0 format (Parquet + MP4):

  - `observation.images.webcam` : (240, 320, 3) RGB video @ 20 FPS
  - `observation.state`         : (4,) float32 [base_yaw, shoulder_pitch, elbow_pitch, gripper]
  - `action`                    : (4,) float32 next-step joint target
  - `task`                      : natural-language instruction string
                                  ("pick the red cube and place it in the red box"
                                   / "pick the blue cube and place it in the blue box")

Failed episodes (if any) are automatically discarded so the dataset stays 100%
clean demonstrations. Also exports a visual contact sheet (`outputs/dataset_samples.png`)
and verifies reloadability via `LeRobotDataset`.

Usage:
  uv run python data\\collect_dataset.py --num-episodes 200
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from data.scripted_expert import ScriptedColorSortExpert
from sim.env import ColorSort4DOFEnv

DEFAULT_REPO_ID = "meeraaj/adeept-4dof-color-sort"
DEFAULT_DATASET_DIR = REPO_ROOT / "datasets" / "adeept_4dof_color_sort"
DEFAULT_PREVIEW_PATH = REPO_ROOT / "outputs" / "dataset_samples.png"

JOINT_NAMES = ["base_yaw", "shoulder_pitch", "elbow_pitch", "gripper"]


def build_features(height: int, width: int) -> dict:
    """Define LeRobotDataset v3.0 schema compatible with SmolVLA."""
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (4,),
            "names": JOINT_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (4,),
            "names": JOINT_NAMES,
        },
        "observation.images.webcam": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
    }


def save_sample_contact_sheet(
    red_frames: list[np.ndarray],
    blue_frames: list[np.ndarray],
    out_path: Path,
) -> None:
    """Save a 2x4 storyboard showing start -> grasp -> transit -> drop for red & blue."""
    if not red_frames or not blue_frames:
        return

    def pick_four(frames: list[np.ndarray], label: str) -> np.ndarray:
        n = len(frames)
        indices = [0, int(n * 0.35), int(n * 0.70), n - 1]
        stage_names = ["1. Start", "2. Grasp", "3. Transit", "4. Sorted"]
        tiles = []
        for idx, sname in zip(indices, stage_names):
            bgr = cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 24), (18, 22, 32), -1)
            cv2.putText(
                bgr,
                f"{label} | {sname} (t={idx})",
                (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (240, 244, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(bgr)
        return np.hstack(tiles)

    grid = np.vstack([pick_four(red_frames, "RED"), pick_four(blue_frames, "BLUE")])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Saved dataset storyboard preview to: {out_path}", flush=True)


def collect_dataset(
    num_episodes: int,
    repo_id: str,
    root_dir: Path,
    fps: int = 20,
    image_height: int = 240,
    image_width: int = 320,
    seed: int = 2026,
    overwrite: bool = True,
) -> Path:
    if root_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{root_dir} already exists. Pass --overwrite to rebuild.")
        shutil.rmtree(root_dir)
    root_dir.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 64, flush=True)
    print(f"Week 2B — LeRobotDataset Factory ({num_episodes} episodes @ {fps} FPS)", flush=True)
    print(f"Output dir : {root_dir}", flush=True)
    print("=" * 64, flush=True)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=build_features(image_height, image_width),
        root=root_dir,
        robot_type="adeept_4dof",
        use_videos=True,
        video_backend="pyav",
        batch_encoding_size=1,
    )

    env = ColorSort4DOFEnv(
        render_images=True,
        image_height=image_height,
        image_width=image_width,
        control_hz=fps,
        max_episode_steps=160,
    )
    expert = ScriptedColorSortExpert()
    rng = np.random.default_rng(seed)

    saved_episodes = 0
    attempts = 0
    red_count = 0
    blue_count = 0
    total_frames = 0
    ep_lengths: list[int] = []
    sample_red_frames: list[np.ndarray] = []
    sample_blue_frames: list[np.ndarray] = []

    t_start = time.perf_counter()
    try:
        while saved_episodes < num_episodes:
            # Strict 50/50 class balance between red and blue language tasks
            target_color = "red" if saved_episodes % 2 == 0 else "blue"
            ep_seed = seed + attempts * 17
            attempts += 1

            obs, info = env.reset(
                seed=ep_seed,
                options={"target_color": target_color, "randomize_cubes": True},
            )
            expert.reset(env, rng=rng)
            task_prompt = info["task"]

            # Buffer frames in memory first so failed attempts are never written to disk
            ep_buffer: list[dict] = []
            succeeded = False
            post_success_frames = 0

            for _ in range(env.max_episode_steps):
                action = expert.act(env)
                # Record (observation_t, action_t) BEFORE stepping so action_t leads to state_{t+1}
                ep_buffer.append(
                    {
                        "observation.images.webcam": obs["image"],
                        "observation.state": obs["state"],
                        "action": action,
                        "task": task_prompt,
                    }
                )
                obs, _, terminated, truncated, info = env.step(action)

                if info["is_success"]:
                    succeeded = True
                    post_success_frames += 1
                    # Keep 4 extra settled frames so SmolVLA sees the cube cleanly inside the box
                    if post_success_frames >= 4:
                        break
                elif terminated or truncated:
                    break

            if not succeeded:
                continue

            for frame in ep_buffer:
                dataset.add_frame(frame)
            dataset.save_episode()

            saved_episodes += 1
            total_frames += len(ep_buffer)
            ep_lengths.append(len(ep_buffer))
            if target_color == "red":
                red_count += 1
                if not sample_red_frames:
                    sample_red_frames = [f["observation.images.webcam"] for f in ep_buffer]
            else:
                blue_count += 1
                if not sample_blue_frames:
                    sample_blue_frames = [f["observation.images.webcam"] for f in ep_buffer]

            if saved_episodes % 20 == 0 or saved_episodes == num_episodes:
                elapsed = time.perf_counter() - t_start
                eps_per_sec = saved_episodes / max(elapsed, 1e-6)
                print(
                    f"  [{saved_episodes:3d}/{num_episodes}] "
                    f"red={red_count:3d} blue={blue_count:3d} | "
                    f"frames={total_frames:6d} | "
                    f"teacher_sr={saved_episodes / attempts * 100:5.1f}% | "
                    f"{eps_per_sec:.1f} ep/s ({elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        env.close()

    # Mandatory in LeRobotDataset v3.0: flush video/parquet footers and compute normalization stats
    print("Finalizing LeRobotDataset (writing footers & normalization stats)...", flush=True)
    dataset.finalize()

    total_time = time.perf_counter() - t_start
    disk_mb = sum(p.stat().st_size for p in root_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print("\n" + "=" * 64, flush=True)
    print(f"Dataset ready in {total_time:.1f}s!", flush=True)
    print(
        f"  Episodes : {saved_episodes} (red={red_count}, blue={blue_count}, "
        f"teacher_success={saved_episodes}/{attempts} = {saved_episodes / attempts * 100:.1f}%)",
        flush=True,
    )
    print(
        f"  Frames   : {total_frames} "
        f"(len min={min(ep_lengths)}, mean={np.mean(ep_lengths):.1f}, max={max(ep_lengths)})",
        flush=True,
    )
    print(f"  Disk size: {disk_mb:.2f} MB (MP4 + Parquet)", flush=True)
    print("=" * 64, flush=True)

    save_sample_contact_sheet(sample_red_frames, sample_blue_frames, DEFAULT_PREVIEW_PATH)

    # Verification pass: reload from disk as SmolVLA's DataLoader will
    print("Verifying reload via LeRobotDataset(video_backend='pyav')...", flush=True)
    reloaded = LeRobotDataset(repo_id=repo_id, root=root_dir, video_backend="pyav")
    sample = reloaded[0]
    assert len(reloaded) == total_frames, f"Expected {total_frames} frames, got {len(reloaded)}"
    assert reloaded.num_episodes == saved_episodes
    print(
        f"[PASS] Reload verified! len={len(reloaded)}, num_episodes={reloaded.num_episodes}, "
        f"image={tuple(sample['observation.images.webcam'].shape)}, "
        f"state={tuple(sample['observation.state'].shape)}, "
        f"action={tuple(sample['action'].shape)}, task={sample['task']!r}",
        flush=True,
    )
    return root_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LeRobotDataset episodes via scripted IK Teacher.")
    parser.add_argument("--num-episodes", type=int, default=200, help="Number of successful episodes to collect.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID, help="LeRobot dataset repo ID.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASET_DIR, help="Local dataset output root.")
    parser.add_argument("--fps", type=int, default=20, help="Control & recording frame rate.")
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed.")
    parser.add_argument("--no-overwrite", action="store_true", help="Fail if output directory already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collect_dataset(
        num_episodes=args.num_episodes,
        repo_id=args.repo_id,
        root_dir=args.output_dir,
        fps=args.fps,
        seed=args.seed,
        overwrite=not args.no_overwrite,
    )


if __name__ == "__main__":
    main()
