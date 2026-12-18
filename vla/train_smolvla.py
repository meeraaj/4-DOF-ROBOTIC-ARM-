"""Week 3A — SmolVLA Fine-Tuning on the 4-DOF Color-Sorting Dataset (RTX 5070 Ti 12 GB).

Fine-tunes Hugging Face's pretrained `lerobot/smolvla_base` (~450M params):
  - Freezes the SigLIP vision encoder & SmolLM2 VLM backbone
  - Trains the Flow-Matching Action Expert + state projector (~100M params) in BF16
  - Uses LeRobotDataset v3.0 `delta_timestamps` to predict 50-step action chunks
    from a single RGB webcam frame, 4-DOF joint state, and language prompt.

Usage:
  Fast 20-step VRAM & speed check:
    uv run python -u vla\\train_smolvla.py --steps 20 --batch-size 8

  Full fine-tuning on all 200 episodes:
    uv run python -u vla\\train_smolvla.py --steps 2500 --batch-size 8 --grad-accum 2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features

DEFAULT_REPO_ID = "meeraaj/adeept-4dof-color-sort"
DEFAULT_DATASET_DIR = REPO_ROOT / "datasets" / "adeept_4dof_color_sort"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "checkpoints" / "smolvla_4dof"
DEFAULT_PLOT_PATH = REPO_ROOT / "outputs" / "smolvla_loss_curve.png"


def make_cosine_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.05):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def save_loss_curve(steps: list[int], losses: list[float], out_path: Path) -> None:
    if not steps:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.array(steps)
    y = np.array(losses)

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=140)
    ax.plot(x, y, alpha=0.28, color="#2563eb", label="Batch Flow-Matching Loss")
    if len(y) >= 15:
        w = min(25, max(5, len(y) // 10))
        kernel = np.ones(w) / w
        smoothed = np.convolve(y, kernel, mode="valid")
        ax.plot(x[w - 1 :], smoothed, color="#1d4ed8", linewidth=2.4, label=f"Moving Avg ({w} steps)")
    ax.set_title("SmolVLA Flow-Matching Training Loss (4-DOF Color Sorting)")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Flow-Matching MSE Loss")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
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
        freeze_vision_encoder=True,
        train_expert_only=True,
        train_state_proj=True,
        device=device,
    )

    print(f"Loading pretrained base weights from '{pretrained_model_id}'...", flush=True)
    policy = SmolVLAPolicy.from_pretrained(
        pretrained_model_id,
        config=policy_cfg,
        strict=False,
    )
    policy.to(device)

    # Build official LeRobot pre/post-processors wired to our dataset's mean/std stats
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg,
        dataset_stats=ds_meta.stats,
    )
    return policy, policy_cfg, preprocessor, postprocessor


def train(args: argparse.Namespace) -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for SmolVLA fine-tuning!"
    device = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("=" * 68, flush=True)
    print("Week 3A — SmolVLA Fine-Tuning on RTX 5070 Ti (BF16 Tensor Cores)", flush=True)
    print("=" * 68, flush=True)
    print(f"GPU            : {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Dataset root   : {args.dataset_dir}", flush=True)
    print(f"Checkpoint dir : {args.output_dir}", flush=True)

    ds_meta = LeRobotDatasetMetadata(repo_id=args.repo_id, root=args.dataset_dir)
    fps = ds_meta.fps

    # delta_timestamps tells LeRobotDataset to slice a 50-step future action chunk per sample
    delta_timestamps = {
        "action": [i / fps for i in range(args.chunk_size)],
    }
    episodes = list(range(args.overfit_episodes)) if args.overfit_episodes > 0 else None

    dataset = LeRobotDataset(
        repo_id=args.repo_id,
        root=args.dataset_dir,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )
    print(
        f"Loaded dataset : {dataset.num_episodes} episodes | {len(dataset)} frames "
        f"| fps={fps} | chunk_size={args.chunk_size}",
        flush=True,
    )

    source_model = str(args.output_dir) if args.resume else args.pretrained_id
    policy, policy_cfg, preprocessor, postprocessor = build_policy_and_processors(
        ds_meta=ds_meta,
        pretrained_model_id=source_model,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        device=device,
    )

    total_params = sum(p.numel() for p in policy.parameters())
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"Parameters     : {n_trainable / 1e6:.1f}M trainable / {total_params / 1e6:.1f}M total "
        f"({100.0 * n_trainable / total_params:.1f}%)",
        flush=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=1e-4,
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
    data_iter = iter(dataloader)

    print(
        f"\nStarting training: {args.steps} optimizer steps "
        f"(batch_size={args.batch_size} x grad_accum={args.grad_accum} = "
        f"effective_bs={args.batch_size * args.grad_accum}, lr={args.lr:.1e})...",
        flush=True,
    )
    t_start = time.perf_counter()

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

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            policy.save_pretrained(args.output_dir)
            preprocessor.save_pretrained(args.output_dir)
            postprocessor.save_pretrained(args.output_dir)
            save_loss_curve(step_history, loss_history, DEFAULT_PLOT_PATH)
            print(f"  [Checkpoint saved at step {step}] -> {args.output_dir}", flush=True)

    total_time = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    # Save policy + preprocessor + postprocessor + training metrics
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.output_dir)
    preprocessor.save_pretrained(args.output_dir)
    postprocessor.save_pretrained(args.output_dir)

    metrics = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "chunk_size": args.chunk_size,
        "n_action_steps": args.n_action_steps,
        "episodes_used": dataset.num_episodes,
        "frames_used": len(dataset),
        "trainable_params": n_trainable,
        "total_params": total_params,
        "initial_loss": loss_history[0],
        "final_loss": float(np.mean(loss_history[-min(20, len(loss_history)) :])),
        "peak_vram_gb": round(peak_gb, 3),
        "train_seconds": round(total_time, 1),
    }
    (args.output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    save_loss_curve(step_history, loss_history, DEFAULT_PLOT_PATH)

    print("\n" + "=" * 68, flush=True)
    print(f"SmolVLA fine-tuning complete in {total_time / 60:.1f} min!", flush=True)
    print(f"  Loss       : {metrics['initial_loss']:.4f} -> {metrics['final_loss']:.4f}", flush=True)
    print(f"  Peak VRAM  : {peak_gb:.2f} GB / 11.94 GB", flush=True)
    print(f"  Saved to   : {args.output_dir}", flush=True)
    print("=" * 68, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SmolVLA on the 4-DOF color-sorting dataset.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pretrained-id", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--steps", type=int, default=2000, help="Total optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size per GPU step.")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate.")
    parser.add_argument("--warmup-steps", type=int, default=150, help="Linear warmup steps.")
    parser.add_argument("--chunk-size", type=int, default=50, help="Flow-matching action chunk horizon.")
    parser.add_argument("--n-action-steps", type=int, default=15, help="Actions executed per chunk at eval.")
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader worker count.")
    parser.add_argument("--overfit-episodes", type=int, default=0, help="If >0, restrict to first N episodes.")
    parser.add_argument("--log-every", type=int, default=25, help="Print progress every N steps.")
    parser.add_argument("--save-every", type=int, default=500, help="Save intermediate checkpoint every N steps.")
    parser.add_argument("--resume", action="store_true", help="Resume fine-tuning from existing output-dir checkpoint.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
