"""Week 3B — SmolVLA Fine-Tuning on the 4-DOF Color-Sorting Dataset (RTX 5070 Ti 12 GB).

Fine-tunes Hugging Face's pretrained `lerobot/smolvla_base` (~450M params) in BF16:
  - Supports `--unfreeze-vlm` (unfreezes modality connector + 15 SmolLM2 layers + Action Expert)
    with differential learning rates (`--vlm-lr` vs. `--lr`)
  - Supports `--cache-ram` to sequentially decode all MP4 episodes into compact uint8 RAM once,
    eliminating per-step CPU AV1 decode overhead & Windows DataLoader multiprocessing hangs
  - Supports `--eval-every` to run blindfolded MuJoCo unseen-layout checks mid-training and
    automatically retain the highest-scoring checkpoint.

Usage:
  Stage 3B full unfrozen-VLM training (300 tightly-framed episodes):
    uv run python -u vla\\train_smolvla.py --steps 5000 --batch-size 32 --grad-accum 1 \\
      --lr 2.0e-4 --vlm-lr 8.0e-5 --unfreeze-vlm --cache-ram --eval-every 1000 \\
      --output-dir checkpoints\\smolvla_4dof_v2
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path
import sys
import time

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features

from sim.env import ColorSort4DOFEnv

DEFAULT_REPO_ID = "meeraaj/adeept-4dof-color-sort"
DEFAULT_DATASET_DIR = REPO_ROOT / "datasets" / "adeept_4dof_color_sort"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "checkpoints" / "smolvla_4dof"
DEFAULT_PLOT_PATH = REPO_ROOT / "outputs" / "smolvla_loss_curve.png"


def _set_windows_keep_awake(enable: bool) -> None:
    """Prevent Windows idle sleep from stalling long GPU training runs."""
    if sys.platform != "win32":
        return
    try:
        es_continuous = 0x80000000
        es_system_required = 0x00000001
        flags = (es_continuous | es_system_required) if enable else es_continuous
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


class InMemoryLeRobotDataset(Dataset):
    """RAM-cached LeRobotDataset v3.0 reader for maximum RTX 5070 Ti GPU throughput.

    Sequentially decodes all MP4 video chunks into a single compact uint8 tensor
    (N, 3, H, W) once (~4 GB for 18.7k frames @ 320x240), and precomputes episode
    action chunks + padding masks directly from Parquet. Enables `num_workers=0`
    at full GPU speed with zero Windows multiprocessing overhead.
    """

    def __init__(
        self,
        root_dir: Path,
        ds_meta: LeRobotDatasetMetadata,
        chunk_size: int = 50,
        max_episodes: int = 0,
    ) -> None:
        t0 = time.perf_counter()
        self.chunk_size = chunk_size

        # 1. Load task string lookup (task_index -> prompt)
        tasks_df = pq.read_table(root_dir / "meta" / "tasks.parquet").to_pandas()
        if "task_index" in tasks_df.columns:
            self._task_by_idx = {int(row["task_index"]): str(idx) for idx, row in tasks_df.iterrows()}
        else:
            self._task_by_idx = {int(i): str(idx) for i, idx in enumerate(tasks_df.index)}

        # 2. Load all state/action/index rows from data Parquet files in sorted order
        data_files = sorted((root_dir / "data").rglob("*.parquet"))
        tables = [pq.read_table(p) for p in data_files]
        all_states = np.concatenate(
            [np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)) for t in tables],
            axis=0,
        ).astype(np.float32)
        all_actions = np.concatenate(
            [np.stack(t.column("action").to_numpy(zero_copy_only=False)) for t in tables],
            axis=0,
        ).astype(np.float32)
        all_ep_idx = np.concatenate([t.column("episode_index").to_numpy() for t in tables], axis=0).astype(np.int64)
        all_task_idx = np.concatenate([t.column("task_index").to_numpy() for t in tables], axis=0).astype(np.int64)

        # Restrict to first `max_episodes` if running an overfit sanity check
        if max_episodes > 0:
            keep = all_ep_idx < max_episodes
            n_keep = int(keep.sum())
            all_states = all_states[:n_keep]
            all_actions = all_actions[:n_keep]
            all_ep_idx = all_ep_idx[:n_keep]
            all_task_idx = all_task_idx[:n_keep]

        n_total = len(all_states)
        self.num_episodes = int(all_ep_idx.max()) + 1

        # 3. Sequentially decode MP4 video chunks via PyAV (100x faster than random seeks!)
        video_files = sorted((root_dir / "videos" / "observation.images.webcam").rglob("*.mp4"))
        h, w, _ = ds_meta.features["observation.images.webcam"]["shape"]
        images = np.empty((n_total, 3, h, w), dtype=np.uint8)
        cursor = 0
        for vf in video_files:
            if cursor >= n_total:
                break
            with av.open(str(vf)) as container:
                for frame in container.decode(video=0):
                    if cursor >= n_total:
                        break
                    rgb = frame.to_ndarray(format="rgb24")  # (H, W, 3) uint8
                    images[cursor] = np.transpose(rgb, (2, 0, 1))
                    cursor += 1
        assert cursor == n_total, f"Video frame count mismatch: decoded {cursor} vs {n_total} parquet rows!"

        # 4. Precompute episode boundaries for O(1) action-chunk slicing & tail padding
        ep_ends = np.empty(self.num_episodes, dtype=np.int64)
        for ep in range(self.num_episodes):
            # Last index belonging to episode `ep`
            ep_ends[ep] = int(np.searchsorted(all_ep_idx, ep, side="right")) - 1

        self.images = images
        self.states = torch.from_numpy(all_states)
        self.actions = torch.from_numpy(all_actions)
        self.ep_idx = all_ep_idx
        self.ep_ends = ep_ends
        self.tasks = [self._task_by_idx[int(ti)] for ti in all_task_idx]

        ram_gb = images.nbytes / (1024**3)
        print(
            f"[RAM Cache] Loaded {self.num_episodes} episodes / {n_total} frames "
            f"({ram_gb:.2f} GB uint8 RAM) in {time.perf_counter() - t0:.1f}s!",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> dict:
        ep = int(self.ep_idx[idx])
        ep_end = int(self.ep_ends[ep])
        offsets = np.arange(self.chunk_size, dtype=np.int64)
        raw_indices = idx + offsets
        is_pad = raw_indices > ep_end
        clamped = np.minimum(raw_indices, ep_end)

        # Convert uint8 (3, H, W) -> float32 [0, 1] on the fly (instant memcpy/cast)
        img = torch.from_numpy(self.images[idx]).to(dtype=torch.float32).div_(255.0)
        return {
            "observation.images.webcam": img,
            "observation.state": self.states[idx],
            "action": self.actions[clamped],
            "action_is_pad": torch.from_numpy(is_pad),
            "task": self.tasks[idx],
        }


def make_cosine_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.05):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def save_loss_curve(
    steps: list[int],
    losses: list[float],
    eval_points: list[tuple[int, float]],
    out_path: Path,
) -> None:
    if not steps:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.array(steps)
    y = np.array(losses)

    fig, ax1 = plt.subplots(figsize=(9.0, 4.3), dpi=140)
    ax1.plot(x, y, alpha=0.25, color="#2563eb", label="Batch Flow-Matching Loss")
    if len(y) >= 15:
        w = min(35, max(5, len(y) // 15))
        kernel = np.ones(w) / w
        smoothed = np.convolve(y, kernel, mode="valid")
        ax1.plot(x[w - 1 :], smoothed, color="#1d4ed8", linewidth=2.3, label=f"Moving Avg ({w} steps)")
    ax1.set_title("SmolVLA Stage 3B Training Loss & Blindfolded Eval Success")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Flow-Matching MSE Loss (log)", color="#1d4ed8")
    ax1.set_yscale("log")
    ax1.grid(True, which="both", alpha=0.3)

    if eval_points:
        ax2 = ax1.twinx()
        ex, ey = zip(*eval_points)
        ax2.plot(ex, ey, color="#0f766e", marker="o", linewidth=2.4, markersize=7, label="Unseen Eval Success (%)")
        ax2.axhline(80.0, color="#16a34a", linestyle="--", linewidth=1.4, label="Target (80%)")
        ax2.set_ylabel("Unseen Pixel+Text Success (%)", color="#0f766e")
        ax2.set_ylim(-5, 108)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)
    else:
        ax1.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved training loss curve to: {out_path}", flush=True)


def build_policy_and_processors(
    ds_meta: LeRobotDatasetMetadata,
    pretrained_model_id: str,
    chunk_size: int,
    n_action_steps: int,
    device: str,
    freeze_vision_encoder: bool = True,
    train_expert_only: bool = True,
):
    """Configure SmolVLA for our 4-DOF dataset features and load pretrained base weights."""
    all_features = dataset_to_policy_features(ds_meta.features)
    output_features = {k: v for k, v in all_features.items() if v.type is FeatureType.ACTION}
    input_features = {k: v for k, v in all_features.items() if k not in output_features}

    policy_cfg = SmolVLAConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        empty_cameras=0,
        freeze_vision_encoder=freeze_vision_encoder,
        train_expert_only=train_expert_only,
        train_state_proj=True,
        device=device,
    )

    print(
        f"Loading pretrained weights from '{pretrained_model_id}' "
        f"(freeze_vision={freeze_vision_encoder}, train_expert_only={train_expert_only})...",
        flush=True,
    )
    policy = SmolVLAPolicy.from_pretrained(
        pretrained_model_id,
        config=policy_cfg,
        strict=False,
    )
    policy.to(device)

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg,
        dataset_stats=ds_meta.stats,
    )
    return policy, policy_cfg, preprocessor, postprocessor


@torch.no_grad()
def quick_sim_eval(
    policy: SmolVLAPolicy,
    preprocessor,
    postprocessor,
    n_episodes: int = 10,
    n_action_steps: int = 15,
    base_seed: int = 9001,
) -> float:
    """Run a fast blindfolded MuJoCo evaluation on unseen layouts mid-training."""
    was_training = policy.training
    prev_nas = policy.config.n_action_steps
    policy.config.n_action_steps = n_action_steps
    policy.eval()

    env = ColorSort4DOFEnv(render_images=True, control_hz=20, max_episode_steps=110)
    passed = 0
    try:
        for ep in range(n_episodes):
            color = "red" if ep % 2 == 0 else "blue"
            obs, info = env.reset(
                seed=base_seed + ep * 31,
                options={"target_color": color, "randomize_cubes": True},
            )
            policy.reset()
            task = info["task"]
            for _ in range(110):
                img_chw = torch.from_numpy(obs["image"]).permute(2, 0, 1).float().div_(255.0)
                raw = {
                    "observation.images.webcam": img_chw,
                    "observation.state": torch.from_numpy(obs["state"]).float(),
                    "task": task,
                }
                batch = preprocessor(raw)
                noise = torch.zeros(
                    (1, policy.config.chunk_size, policy.config.max_action_dim),
                    device=batch["observation.state"].device,
                    dtype=torch.float32,
                )
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    norm_act = policy.select_action(batch, noise=noise)
                act = postprocessor(norm_act).squeeze(0).numpy().astype(np.float32)
                obs, _, term, trunc, info = env.step(act)
                if info["is_success"]:
                    passed += 1
                    break
                if term or trunc:
                    break
    finally:
        env.close()
        policy.config.n_action_steps = prev_nas
        if was_training:
            policy.train()

    return 100.0 * passed / float(max(1, n_episodes))


def train(args: argparse.Namespace) -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for SmolVLA fine-tuning!"
    _set_windows_keep_awake(True)
    try:
        _train_inner(args)
    finally:
        _set_windows_keep_awake(False)


def _train_inner(args: argparse.Namespace) -> None:
    device = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("=" * 68, flush=True)
    print("Week 3B — SmolVLA Fine-Tuning on RTX 5070 Ti (BF16 Tensor Cores)", flush=True)
    print("=" * 68, flush=True)
    print(f"GPU            : {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Dataset root   : {args.dataset_dir}", flush=True)
    print(f"Checkpoint dir : {args.output_dir}", flush=True)

    ds_meta = LeRobotDatasetMetadata(repo_id=args.repo_id, root=args.dataset_dir)
    fps = ds_meta.fps

    if args.cache_ram:
        dataset: Dataset = InMemoryLeRobotDataset(
            root_dir=args.dataset_dir,
            ds_meta=ds_meta,
            chunk_size=args.chunk_size,
            max_episodes=args.overfit_episodes,
        )
        n_episodes = dataset.num_episodes
        num_workers = 0
    else:
        delta_timestamps = {"action": [i / fps for i in range(args.chunk_size)]}
        episodes = list(range(args.overfit_episodes)) if args.overfit_episodes > 0 else None
        dataset = LeRobotDataset(
            repo_id=args.repo_id,
            root=args.dataset_dir,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            video_backend="pyav",
        )
        n_episodes = dataset.num_episodes
        num_workers = args.num_workers

    print(
        f"Loaded dataset : {n_episodes} episodes | {len(dataset)} frames "
        f"| fps={fps} | chunk_size={args.chunk_size} | cache_ram={args.cache_ram}",
        flush=True,
    )

    source_model = str(args.output_dir) if args.resume else args.pretrained_id
    policy, policy_cfg, preprocessor, postprocessor = build_policy_and_processors(
        ds_meta=ds_meta,
        pretrained_model_id=source_model,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        device=device,
        freeze_vision_encoder=not args.unfreeze_vision,
        train_expert_only=not args.unfreeze_vlm,
    )

    total_params = sum(p.numel() for p in policy.parameters())
    vlm_params: list[torch.nn.Parameter] = []
    expert_params: list[torch.nn.Parameter] = []
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if ".vlm." in name or "vlm_with_expert.vlm" in name:
            vlm_params.append(p)
        else:
            expert_params.append(p)

    trainable_params = vlm_params + expert_params
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"Parameters     : {n_trainable / 1e6:.1f}M trainable / {total_params / 1e6:.1f}M total "
        f"({100.0 * n_trainable / total_params:.1f}%) "
        f"[vlm={sum(p.numel() for p in vlm_params) / 1e6:.1f}M @ lr={args.vlm_lr:.1e}, "
        f"expert={sum(p.numel() for p in expert_params) / 1e6:.1f}M @ lr={args.lr:.1e}]",
        flush=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )

    param_groups = [{"params": expert_params, "lr": args.lr}]
    if vlm_params:
        param_groups.append({"params": vlm_params, "lr": args.vlm_lr})

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        weight_decay=1e-10,
    )
    warmup = min(args.warmup_steps, max(1, args.steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_cosine_lr_lambda(warmup, args.steps, min_lr_ratio=0.05),
    )

    policy.train()
    torch.cuda.reset_peak_memory_stats()

    step_history: list[int] = []
    loss_history: list[float] = []
    eval_points: list[tuple[int, float]] = []
    best_eval_sr = -1.0
    data_iter = iter(dataloader)

    print(
        f"\nStarting training: {args.steps} optimizer steps "
        f"(batch_size={args.batch_size} x grad_accum={args.grad_accum} = "
        f"effective_bs={args.batch_size * args.grad_accum}, lr={args.lr:.1e})...",
        flush=True,
    )
    t_start = time.perf_counter()

    def save_bundle() -> None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(args.output_dir)
        preprocessor.save_pretrained(args.output_dir)
        postprocessor.save_pretrained(args.output_dir)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum):
            try:
                raw_batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                raw_batch = next(data_iter)

            batch = preprocessor(raw_batch)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, _ = policy.forward(batch)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            accum_loss += float(loss.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=10.0)
        optimizer.step()
        scheduler.step()

        step_history.append(step)
        loss_history.append(accum_loss)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t_start
            steps_per_s = step / max(elapsed, 1e-6)
            eta_s = (args.steps - step) / max(steps_per_s, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  [Step {step:5d}/{args.steps}] loss={accum_loss:.4f} | lr={cur_lr:.2e} "
                f"| vram_peak={peak_gb:.2f} GB | {steps_per_s:.2f} step/s | ETA {eta_s / 60:.1f}m",
                flush=True,
            )

        if args.eval_every > 0 and step % args.eval_every == 0:
            sr = quick_sim_eval(
                policy,
                preprocessor,
                postprocessor,
                n_episodes=args.eval_episodes,
                n_action_steps=args.n_action_steps,
            )
            eval_points.append((step, sr))
            print(
                f"  >>> [Mid-Eval @ Step {step}] Unseen Pixel+Text Success = {sr:.1f}% "
                f"({int(round(sr * args.eval_episodes / 100))}/{args.eval_episodes})",
                flush=True,
            )
            if sr >= best_eval_sr:
                best_eval_sr = sr
                save_bundle()
                print(f"  >>> [New Best Checkpoint Saved: {sr:.1f}%] -> {args.output_dir}", flush=True)
            save_loss_curve(step_history, loss_history, eval_points, DEFAULT_PLOT_PATH)
            if args.target_sr > 0 and sr >= args.target_sr:
                print(f"  >>> Hit target {sr:.1f}% >= {args.target_sr:.1f}% — stopping early!", flush=True)
                break
        elif args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            if best_eval_sr < 0:
                save_bundle()
                print(f"  [Checkpoint saved at step {step}] -> {args.output_dir}", flush=True)
            save_loss_curve(step_history, loss_history, eval_points, DEFAULT_PLOT_PATH)

    total_time = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    # Save final checkpoint if no mid-eval outscored it
    if best_eval_sr < 0:
        save_bundle()

    metrics = {
        "steps_completed": len(step_history),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "vlm_lr": args.vlm_lr,
        "unfreeze_vlm": args.unfreeze_vlm,
        "unfreeze_vision": args.unfreeze_vision,
        "cache_ram": args.cache_ram,
        "chunk_size": args.chunk_size,
        "n_action_steps": args.n_action_steps,
        "episodes_used": n_episodes,
        "frames_used": len(dataset),
        "trainable_params": n_trainable,
        "total_params": total_params,
        "initial_loss": loss_history[0],
        "final_loss": float(np.mean(loss_history[-min(25, len(loss_history)) :])),
        "best_mid_eval_sr": best_eval_sr if best_eval_sr >= 0 else None,
        "eval_history": eval_points,
        "peak_vram_gb": round(peak_gb, 3),
        "train_seconds": round(total_time, 1),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    save_loss_curve(step_history, loss_history, eval_points, DEFAULT_PLOT_PATH)

    print("\n" + "=" * 68, flush=True)
    print(f"SmolVLA fine-tuning complete in {total_time / 60:.1f} min!", flush=True)
    print(f"  Loss       : {metrics['initial_loss']:.4f} -> {metrics['final_loss']:.4f}", flush=True)
    if best_eval_sr >= 0:
        print(f"  Best Eval  : {best_eval_sr:.1f}%", flush=True)
    print(f"  Peak VRAM  : {peak_gb:.2f} GB / 11.94 GB", flush=True)
    print(f"  Saved to   : {args.output_dir}", flush=True)
    print("=" * 68, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SmolVLA on the 4-DOF color-sorting dataset.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pretrained-id", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--steps", type=int, default=4000, help="Total optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=32, help="Micro-batch size per GPU step.")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate for Action Expert.")
    parser.add_argument("--vlm-lr", type=float, default=8e-5, help="Differential LR for unfrozen VLM layers.")
    parser.add_argument("--unfreeze-vlm", action="store_true", help="Unfreeze VLM transformer + modality connector.")
    parser.add_argument("--unfreeze-vision", action="store_true", help="Also unfreeze SigLIP vision encoder.")
    parser.add_argument("--cache-ram", action="store_true", help="Cache decoded uint8 frames in RAM for max speed.")
    parser.add_argument("--warmup-steps", type=int, default=150, help="Linear warmup steps.")
    parser.add_argument("--chunk-size", type=int, default=50, help="Flow-matching action chunk horizon.")
    parser.add_argument("--n-action-steps", type=int, default=15, help="Actions executed per chunk at eval.")
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader worker count.")
    parser.add_argument("--overfit-episodes", type=int, default=0, help="If >0, restrict to first N episodes.")
    parser.add_argument("--log-every", type=int, default=50, help="Print progress every N steps.")
    parser.add_argument("--save-every", type=int, default=500, help="Save intermediate checkpoint every N steps.")
    parser.add_argument("--eval-every", type=int, default=0, help="Run mid-training MuJoCo eval every N steps.")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Number of episodes per mid-eval.")
    parser.add_argument("--target-sr", type=float, default=0.0, help="Early-stop if mid-eval hits >= target %.")
    parser.add_argument("--resume", action="store_true", help="Resume fine-tuning from existing output-dir checkpoint.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
