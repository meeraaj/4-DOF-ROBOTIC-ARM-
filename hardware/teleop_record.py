"""Week 4 — Real-World Teleoperation Recorder (USB Webcam + Onboard Potentiometers -> LeRobotDataset v3.0).

Records real human demonstrations using the Adeept Arm Drive Board's built-in
potentiometer knobs (A0, A1, A2, A3) + your external USB webcam into the EXACT
same LeRobotDataset v3.0 schema used in MuJoCo simulation (`datasets/real_adeept_4dof_color_sort`):
  - `observation.images.webcam` : (240, 320, 3) RGB AV1 MP4 @ 20 FPS
  - `observation.state`         : (4,) float32 [base_yaw, shoulder_pitch, elbow_pitch, gripper]
  - `action`                    : (4,) float32 next-step target joint angles
  - `task`                      : "pick the red cube and place it in the red box" / "...blue..."

Because the schema is 100% identical to simulation, `vla/train_smolvla.py` can
fine-tune SmolVLA on these real demos with ZERO code changes!

Live Teleop Controls (OpenCV window):
  [Space]  Start / Stop recording an episode
  [S]      Save stopped episode & auto-alternate RED <-> BLUE prompt
  [D]      Discard bad episode (e.g. slipped cube)
  [1]      Switch prompt to RED cube
  [2]      Switch prompt to BLUE cube
  [H]      Smoothly return arm to HOME pose (temporarily pauses teleop)
  [Q]      Finalize dataset safely & quit

Usage:
  Record 40 real demos (20 red + 20 blue) with your physical arm & USB webcam:
    uv run python hardware\\teleop_record.py --camera 1 --target-episodes 40

  End-to-end mock dry-run (verifies LeRobotDataset v3.0 creation + reload without hardware):
    uv run python hardware\\teleop_record.py --mock --mock-episodes 4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from hardware.arm_interface import AdeeptArmInterface, ArmCalibration, DEFAULT_CALIBRATION_PATH

DEFAULT_REAL_REPO_ID = "meeraaj/adeept-4dof-real-color-sort"
DEFAULT_REAL_DATASET_DIR = REPO_ROOT / "datasets" / "real_adeept_4dof_color_sort"

TASK_PROMPTS = {
    "red": "pick the red cube and place it in the red box",
    "blue": "pick the blue cube and place it in the blue box",
}


def build_features(width: int = 320, height: int = 240) -> dict:
    """Exact same LeRobotDataset v3.0 feature schema as our MuJoCo dataset factory."""
    return {
        "observation.images.webcam": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (4,),
            "names": ["base_yaw", "shoulder_pitch", "elbow_pitch", "gripper"],
        },
        "action": {
            "dtype": "float32",
            "shape": (4,),
            "names": ["base_yaw", "shoulder_pitch", "elbow_pitch", "gripper"],
        },
    }


def open_webcam(camera_index: int, mock: bool) -> cv2.VideoCapture | None:
    if mock:
        return None
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {camera_index}! "
            "Try `--camera 0` or `--camera 1` after plugging in your USB webcam."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def capture_rgb_320x240(cap: cv2.VideoCapture | None, width: int, height: int, step_idx: int, color: str) -> np.ndarray:
    """Capture a live USB webcam frame (BGR->RGB) or generate a synthetic test frame in mock mode."""
    if cap is None:
        img = np.full((height, width, 3), 210, dtype=np.uint8)
        # Draw synthetic red/blue boxes & moving marker so AV1 video encoding is genuinely tested
        cv2.rectangle(img, (20, 70), (95, 145), (210, 40, 40), -1)
        cv2.rectangle(img, (225, 70), (300, 145), (40, 95, 225), -1)
        cx = int(160 + 55 * np.sin(step_idx * 0.15))
        cy = int(155 - 25 * np.cos(step_idx * 0.15))
        cube_rgb = (225, 35, 35) if color == "red" else (30, 90, 230)
        cv2.rectangle(img, (cx - 12, cy - 12), (cx + 12, cy + 12), cube_rgb, -1)
        return img

    ok, bgr = cap.read()
    if not ok or bgr is None:
        raise RuntimeError("Webcam returned empty frame! Check USB cable connection.")
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def draw_teleop_hud(
    rgb: np.ndarray,
    color: str,
    recording: bool,
    pending_save: bool,
    saved_count: int,
    target_episodes: int,
    buf_len: int,
    q_deg: np.ndarray,
) -> np.ndarray:
    """Render an enlarged 640x480 live operator HUD for OpenCV preview."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis = cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_NEAREST)

    if recording:
        banner_col = (24, 24, 195)
        status = f"REC ●  ({buf_len} frames @ 20 Hz)  [Space]=Stop"
    elif pending_save:
        banner_col = (20, 120, 180)
        status = f"STOPPED ({buf_len} frames)  [S]=Save   [D]=Discard"
    else:
        banner_col = (35, 55, 90)
        status = f"READY  ({saved_count}/{target_episodes} eps)  [Space]=Start Rec"

    cv2.rectangle(vis, (0, 0), (640, 34), banner_col, -1)
    cv2.putText(vis, status, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    prompt_col = (40, 50, 220) if color == "red" else (220, 95, 35)
    cv2.rectangle(vis, (0, 424), (640, 480), (20, 25, 38), -1)
    cv2.putText(
        vis,
        f"PROMPT [{color.upper()}]: {TASK_PROMPTS[color]}",
        (12, 446),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        prompt_col,
        2,
        cv2.LINE_AA,
    )
    deg_str = "  ".join(f"J{i}:{q_deg[i]:5.1f}d" for i in range(4))
    cv2.putText(
        vis,
        f"{deg_str}   |  [1]Red [2]Blue [H]Home [Q]Quit",
        (12, 470),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (215, 225, 240),
        1,
        cv2.LINE_AA,
    )
    return vis


def commit_episode_to_dataset(dataset: LeRobotDataset, frames_rgb: list[np.ndarray], states: list[np.ndarray], color: str) -> int:
    """Write buffered frames into LeRobotDataset using next-step state as supervised action target."""
    n = len(states)
    if n < 5:
        print(f"[Teleop] Episode too short ({n} frames < 5) — skipped.", flush=True)
        return 0
    prompt = TASK_PROMPTS[color]
    # Action at timestep t is the commanded joint target at t+1 (clamped at final frame)
    for t in range(n):
        act = states[min(t + 1, n - 1)]
        dataset.add_frame(
            {
                "observation.images.webcam": frames_rgb[t],
                "observation.state": states[t].astype(np.float32),
                "action": act.astype(np.float32),
                "task": prompt,
            }
        )
    dataset.save_episode()
    return n


def run_mock_recording(args: argparse.Namespace, calib: ArmCalibration) -> None:
    """Headless mock recording & reload verification (no physical arm or webcam needed)."""
    out_dir = args.dataset_dir
    if args.overwrite and out_dir.exists():
        shutil.rmtree(out_dir)

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=calib.control_hz,
        root=out_dir,
        robot_type="adeept_4dof_real",
        features=build_features(calib.camera_width, calib.camera_height),
        use_videos=True,
        batch_encoding_size=1,
    )
    with AdeeptArmInterface(calibration=calib, mock=True) as arm:
        arm.set_mode("teleop")
        for ep in range(args.mock_episodes):
            color = "red" if ep % 2 == 0 else "blue"
            frames_rgb: list[np.ndarray] = []
            states: list[np.ndarray] = []
            for t in range(30):
                q_rad, _, _ = arm.read_state()
                rgb = capture_rgb_320x240(None, calib.camera_width, calib.camera_height, t, color)
                frames_rgb.append(rgb)
                states.append(q_rad)
            n = commit_episode_to_dataset(ds, frames_rgb, states, color)
            print(f"[Mock Teleop] Saved episode {ep + 1}/{args.mock_episodes} ({color.upper()}, {n} frames)", flush=True)
    ds.finalize()

    # Reload verification via PyAV
    reloaded = LeRobotDataset(repo_id=args.repo_id, root=out_dir, video_backend="pyav")
    sample = reloaded[0]
    img_t = sample["observation.images.webcam"]
    print(
        f"[Mock Teleop] Reload PASS: {reloaded.num_episodes} eps | {len(reloaded)} frames | "
        f"img={tuple(img_t.shape)} {img_t.dtype} | state={tuple(sample['observation.state'].shape)} | "
        f"task={sample['task']!r}",
        flush=True,
    )


def run_live_teleop(args: argparse.Namespace, calib: ArmCalibration) -> None:
    """Interactive 20 Hz real-world demonstration recorder using onboard pot knobs + USB webcam."""
    out_dir = args.dataset_dir
    if args.overwrite and out_dir.exists():
        shutil.rmtree(out_dir)

    if out_dir.exists():
        print(f"[Teleop] Resuming existing dataset at {out_dir}...", flush=True)
        ds = LeRobotDataset(repo_id=args.repo_id, root=out_dir, video_backend="pyav")
    else:
        ds = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=calib.control_hz,
            root=out_dir,
            robot_type="adeept_4dof_real",
            features=build_features(calib.camera_width, calib.camera_height),
            use_videos=True,
            batch_encoding_size=1,
        )

    cap = open_webcam(args.camera, mock=args.mock)
    dt = 1.0 / float(calib.control_hz)
    color = args.start_color
    recording = False
    pending_save = False
    frames_rgb: list[np.ndarray] = []
    states: list[np.ndarray] = []
    saved_count = ds.num_episodes

    print("\n" + "=" * 68)
    print("Week 4 — Real Adeept 4-DOF Teleoperation Recorder (Pot Knobs A0-A3)")
    print(f"Dataset: {out_dir} | Existing episodes: {saved_count} | Target: {args.target_episodes}")
    print("Controls: [Space] Rec/Stop | [S] Save | [D] Discard | [1] Red | [2] Blue | [H] Home | [Q] Quit")
    print("=" * 68, flush=True)

    try:
        with AdeeptArmInterface(port=args.port, calibration=calib, mock=args.mock) as arm:
            arm.set_mode("teleop")
            step_idx = 0
            while True:
                t0 = time.perf_counter()
                q_rad, q_deg, _ = arm.read_state()
                rgb = capture_rgb_320x240(cap, calib.camera_width, calib.camera_height, step_idx, color)
                step_idx += 1

                if recording:
                    frames_rgb.append(rgb)
                    states.append(q_rad)

                hud = draw_teleop_hud(
                    rgb, color, recording, pending_save, saved_count, args.target_episodes, len(states), q_deg
                )
                cv2.imshow("Adeept 4-DOF Teleop Recorder", hud)
                key = cv2.waitKey(1) & 0xFF

                if key == ord(" "):
                    if not recording and not pending_save:
                        frames_rgb.clear()
                        states.clear()
                        recording = True
                        print(f"\n[REC] Recording {color.upper()} episode #{saved_count + 1}...", flush=True)
                    elif recording:
                        recording = False
                        pending_save = True
                        print(f"[STOP] Captured {len(states)} frames. Press [S] to save or [D] to discard.", flush=True)
                elif key in (ord("s"), ord("S")) and pending_save:
                    n = commit_episode_to_dataset(ds, frames_rgb, states, color)
                    if n > 0:
                        saved_count += 1
                        print(f"[SAVED] Episode {saved_count}/{args.target_episodes} ({color.upper()}, {n} frames)", flush=True)
                        color = "blue" if color == "red" else "red"
                    frames_rgb.clear()
                    states.clear()
                    pending_save = False
                elif key in (ord("d"), ord("D")) and (recording or pending_save):
                    recording = False
                    pending_save = False
                    frames_rgb.clear()
                    states.clear()
                    print("[DISCARD] Cleared buffered episode.", flush=True)
                elif key == ord("1"):
                    color = "red"
                    print("[PROMPT] Switched to RED cube.", flush=True)
                elif key == ord("2"):
                    color = "blue"
                    print("[PROMPT] Switched to BLUE cube.", flush=True)
                elif key in (ord("h"), ord("H")):
                    recording = False
                    arm.go_home()
                    time.sleep(0.5)
                    arm.set_mode("teleop")
                elif key in (ord("q"), ord("Q"), 27):
                    break

                sleep_s = dt - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        ds.finalize()
        print(f"\n[Teleop] Finalized dataset at {out_dir} ({ds.num_episodes} total episodes).", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record real Adeept 4-DOF teleop demos into LeRobotDataset v3.0.")
    parser.add_argument("--port", type=str, default=None, help="Arduino COM port (auto-detects if omitted).")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (0=built-in, 1=external USB).")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REAL_REPO_ID)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_REAL_DATASET_DIR)
    parser.add_argument("--target-episodes", type=int, default=40, help="Target demo count (e.g. 20 red + 20 blue).")
    parser.add_argument("--start-color", choices=["red", "blue"], default="red")
    parser.add_argument("--overwrite", action="store_true", help="Delete existing real dataset directory first.")
    parser.add_argument("--mock", action="store_true", help="Run without physical hardware plugged in.")
    parser.add_argument("--mock-episodes", type=int, default=0, help="If >0 with --mock, run headless N-episode verification.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    calib = ArmCalibration(args.calibration)
    if args.mock and args.mock_episodes > 0:
        run_mock_recording(args, calib)
    else:
        run_live_teleop(args, calib)
