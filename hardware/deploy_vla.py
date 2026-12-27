"""Week 4 — Closed-Loop Real-World SmolVLA Deployment on the Physical Adeept 4-DOF Arm.

Runs your fine-tuned SmolVLA policy live on your RTX 5070 Ti (BF16 + deterministic
zero-noise Flow-Matching ODE) using ONLY:
  1. Live USB webcam RGB frames (OpenCV BGR -> RGB, 320x240)
  2. Current rate-limited 4-DOF servo state from the Adeept Arm Drive Board
  3. Natural-language prompt ("pick the red cube..." / "pick the blue cube...")

Safety-First Design:
  - Always starts PAUSED at the calibrated HOME pose so you can visually verify
    camera framing & predicted servo targets before enabling physical motion!
  - Software + hardware joint clamping and slew-rate limiting prevent acrylic collisions.
  - Instant Software E-STOP via [Space] or [H] (return Home) or [Q]/[Esc] (safe exit).

Live Controls (OpenCV window):
  [Space]  Toggle LIVE MOTION <-> PAUSED (Software E-STOP)
  [1]      Prompt -> "pick the red cube and place it in the red box"
  [2]      Prompt -> "pick the blue cube and place it in the blue box"
  [H]      Pause motion & smoothly return arm to HOME pose
  [Q]/Esc  Safely return HOME and exit

Usage:
  Deploy on physical Adeept 4-DOF arm + external USB webcam:
    uv run python -u hardware\\deploy_vla.py --camera 1 --checkpoint-dir checkpoints\\smolvla_4dof_real

  Verify real RTX 5070 Ti SmolVLA inference + serial loop in mock mode (30 steps):
    uv run python -u hardware\\deploy_vla.py --mock --dry-run-steps 30
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from hardware.arm_interface import AdeeptArmInterface, ArmCalibration, DEFAULT_CALIBRATION_PATH
from hardware.teleop_record import TASK_PROMPTS, capture_rgb_320x240, open_webcam
from vla.eval_sim import load_smolvla_bundle, predict_next_action

REAL_CHECKPOINT_DIR = REPO_ROOT / "checkpoints" / "smolvla_4dof_real"
SIM_CHECKPOINT_DIR = REPO_ROOT / "checkpoints" / "smolvla_4dof_v3"


def resolve_default_checkpoint() -> Path:
    return REAL_CHECKPOINT_DIR if REAL_CHECKPOINT_DIR.exists() else SIM_CHECKPOINT_DIR


def draw_deploy_hud(
    rgb: np.ndarray,
    color: str,
    live: bool,
    cur_deg: np.ndarray,
    pred_deg: np.ndarray,
    hz: float,
    step_ms: float,
) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis = cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_NEAREST)

    if live:
        bar_col = (24, 130, 45)
        status = f"LIVE VLA CONTROL  |  {hz:4.1f} Hz ({step_ms:4.1f} ms)  |  [Space]=E-STOP"
    else:
        bar_col = (25, 95, 195)
        status = f"PAUSED (SAFE)  |  {hz:4.1f} Hz ({step_ms:4.1f} ms)  |  [Space]=ENABLE"

    cv2.rectangle(vis, (0, 0), (640, 34), bar_col, -1)
    cv2.putText(vis, status, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    prompt_col = (40, 50, 220) if color == "red" else (220, 95, 35)
    cv2.rectangle(vis, (0, 404), (640, 480), (18, 23, 36), -1)
    cv2.putText(
        vis,
        f"PROMPT [{color.upper()}]: {TASK_PROMPTS[color]}",
        (12, 426),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        prompt_col,
        2,
        cv2.LINE_AA,
    )
    cur_s = " ".join(f"{x:5.1f}" for x in cur_deg)
    pred_s = " ".join(f"{x:5.1f}" for x in pred_deg)
    cv2.putText(
        vis,
        f"CUR deg : [{cur_s}]   PRED deg: [{pred_s}]",
        (12, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 230, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "Hotkeys: [Space] Live/Pause  |  [1] Red  |  [2] Blue  |  [H] Home  |  [Q] Quit",
        (12, 472),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (160, 175, 200),
        1,
        cv2.LINE_AA,
    )
    return vis


def run_dry_run_benchmark(args: argparse.Namespace, calib: ArmCalibration) -> None:
    """Headless closed-loop test running real SmolVLA on RTX 5070 Ti against mock Arduino + synthetic frames."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, preprocessor, postprocessor = load_smolvla_bundle(
        args.checkpoint_dir, args.n_action_steps, device
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    with AdeeptArmInterface(calibration=calib, mock=True) as arm:
        arm.set_mode("serial")
        arm.go_home()
        policy.reset()
        prompt = TASK_PROMPTS[args.color]
        print("=" * 68, flush=True)
        print(f"Week 4 — SmolVLA Hardware Deploy Dry-Run ({args.dry_run_steps} steps @ {calib.control_hz} Hz)", flush=True)
        print(f"Checkpoint: {args.checkpoint_dir} | device={device} | zero_noise={not args.stochastic}", flush=True)
        print("=" * 68, flush=True)

        for step in range(args.dry_run_steps):
            q_rad, q_deg, _ = arm.read_state()
            rgb = capture_rgb_320x240(None, calib.camera_width, calib.camera_height, step, args.color)
            obs = {"image": rgb, "state": q_rad}
            pred_rad, dt_ms = predict_next_action(
                policy, preprocessor, postprocessor, obs, prompt, zero_noise=not args.stochastic
            )
            latencies_ms.append(dt_ms)
            applied_rad = arm.send_joint_radians(pred_rad, rate_limit=True)
            if step == 0 or (step + 1) % 10 == 0 or step == args.dry_run_steps - 1:
                print(
                    f"  [Step {step + 1:2d}/{args.dry_run_steps}] {dt_ms:6.2f} ms | "
                    f"pred_deg={np.round(calib.rad_to_deg(pred_rad), 1)} -> "
                    f"sent_deg={np.round(calib.rad_to_deg(applied_rad), 1)}",
                    flush=True,
                )

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
    print("=" * 68, flush=True)
    print(
        f"Dry-Run PASS | avg={mean_ms:.2f} ms ({1000.0 / max(mean_ms, 1e-3):.1f} Hz) | "
        f"p95(replan)={p95_ms:.1f} ms | Peak VRAM={peak_vram_gb:.2f} GB",
        flush=True,
    )
    print("=" * 68, flush=True)


def run_live_deploy(args: argparse.Namespace, calib: ArmCalibration) -> None:
    """Interactive closed-loop SmolVLA deployment on the physical Adeept 4-DOF arm."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, preprocessor, postprocessor = load_smolvla_bundle(
        args.checkpoint_dir, args.n_action_steps, device
    )
    cap = open_webcam(args.camera, mock=args.mock)
    dt = 1.0 / float(calib.control_hz)
    color = args.color
    live = False  # Always start PAUSED for hardware safety!

    print("\n" + "=" * 68)
    print("Week 4 — Live Real-World SmolVLA Deployment (Adeept 4-DOF Arm)")
    print(f"Checkpoint : {args.checkpoint_dir}")
    print("SAFETY     : Starting PAUSED at HOME. Press [Space] when workspace is clear!")
    print("=" * 68, flush=True)

    try:
        with AdeeptArmInterface(port=args.port, calibration=calib, mock=args.mock) as arm:
            arm.set_mode("serial")
            arm.go_home()
            policy.reset()
            step_idx = 0
            ema_ms = 35.0

            while True:
                t0 = time.perf_counter()
                q_rad, q_deg, _ = arm.read_state()
                rgb = capture_rgb_320x240(cap, calib.camera_width, calib.camera_height, step_idx, color)
                step_idx += 1

                obs = {"image": rgb, "state": q_rad}
                pred_rad, dt_ms = predict_next_action(
                    policy, preprocessor, postprocessor, obs, TASK_PROMPTS[color], zero_noise=not args.stochastic
                )
                ema_ms = 0.2 * dt_ms + 0.8 * ema_ms
                pred_deg = calib.rad_to_deg(pred_rad)

                if live:
                    arm.send_joint_radians(pred_rad, rate_limit=True)

                hud = draw_deploy_hud(
                    rgb, color, live, q_deg, pred_deg, 1000.0 / max(ema_ms, 1e-3), dt_ms
                )
                cv2.imshow("SmolVLA Live Hardware Control", hud)
                key = cv2.waitKey(1) & 0xFF

                if key == ord(" "):
                    live = not live
                    policy.reset()
                    print(f"[STATE] Motion -> {'LIVE' if live else 'PAUSED (E-STOP)'}", flush=True)
                elif key == ord("1"):
                    color = "red"
                    policy.reset()
                    print(f"[PROMPT] -> {TASK_PROMPTS[color]!r}", flush=True)
                elif key == ord("2"):
                    color = "blue"
                    policy.reset()
                    print(f"[PROMPT] -> {TASK_PROMPTS[color]!r}", flush=True)
                elif key in (ord("h"), ord("H")):
                    live = False
                    policy.reset()
                    arm.go_home()
                    print("[HOME] Paused and returned safely to HOME.", flush=True)
                elif key in (ord("q"), ord("Q"), 27):
                    break

                sleep_s = dt - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop real-world SmolVLA deployment for Adeept 4-DOF arm.")
    parser.add_argument("--port", type=str, default=None, help="Arduino COM port (auto-detects if omitted).")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (0=built-in, 1=external USB).")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--checkpoint-dir", type=Path, default=resolve_default_checkpoint())
    parser.add_argument("--n-action-steps", type=int, default=12, help="Actions executed per Flow-Matching chunk.")
    parser.add_argument("--stochastic", action="store_true", help="Use random noise instead of deterministic zero-noise ODE.")
    parser.add_argument("--color", choices=["red", "blue"], default="red", help="Initial language prompt color.")
    parser.add_argument("--mock", action="store_true", help="Run without physical hardware plugged in.")
    parser.add_argument("--dry-run-steps", type=int, default=0, help="Headless mock benchmark for N steps.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    calib = ArmCalibration(args.calibration)
    if args.mock and args.dry_run_steps > 0:
        run_dry_run_benchmark(args, calib)
    else:
        run_live_deploy(args, calib)
