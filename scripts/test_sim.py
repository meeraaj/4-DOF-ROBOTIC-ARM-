"""Week 1, Step 2 — Verification & Live 3D Demo of the 4-DOF Arm Digital Twin.

Usage:
  Headless check + save 4-panel preview PNG:
    uv run python scripts\\test_sim.py
    uv run python scripts\\test_sim.py --color blue --randomize --seed 42

  Watch the 4-DOF arm pick & sort LIVE in MuJoCo's 3D viewer:
    uv run python scripts\\test_sim.py --viewer
    uv run python scripts\\test_sim.py --viewer --color blue --randomize
    uv run python scripts\\test_sim.py --viewer --loop --randomize
  (Inside the viewer: press R to reset & rerun, 1 for Red cube, 2 for Blue cube.)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np

# Ensure repo root is on sys.path whether run as `python scripts/test_sim.py` or `-m`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.env import ColorSort4DOFEnv
from sim.kinematics import DEFAULT_GEOMETRY, forward_kinematics, inverse_kinematics


def verify_fk_ik_against_mujoco(env: ColorSort4DOFEnv) -> None:
    print("=" * 60)
    print("1. Analytical FK & IK vs. MuJoCo Physics Cross-Check")
    print("=" * 60)

    # Use a scratch MjData copy so we never disturb the live episode!
    scratch = mujoco.MjData(env.model)
    rng = np.random.default_rng(42)

    fk_errors = []
    for _ in range(25):
        yaw = rng.uniform(-1.2, 1.2)
        q1 = rng.uniform(-0.2, 1.1)
        q2 = rng.uniform(0.4, 2.0)
        wrist = (np.pi / 2.0) - q1 - q2

        scratch.qpos[:] = 0.0
        scratch.qpos[0] = yaw
        scratch.qpos[1] = q1
        scratch.qpos[2] = q2
        scratch.qpos[3] = wrist
        mujoco.mj_forward(env.model, scratch)

        mj_tip = scratch.site_xpos[env._tip_site_id].copy()
        fk_tip = forward_kinematics([yaw, q1, q2], DEFAULT_GEOMETRY)
        fk_errors.append(np.linalg.norm(mj_tip - fk_tip))

    max_fk_err_mm = max(fk_errors) * 1000.0
    print(f"Max FK error vs MuJoCo (25 random poses): {max_fk_err_mm:.4f} mm")
    assert max_fk_err_mm < 0.5, f"FK mismatch too high: {max_fk_err_mm:.3f} mm"

    test_targets = [
        ("Red cube grasp", np.array([-0.045, 0.165, 0.014])),
        ("Blue cube grasp", np.array([0.045, 0.165, 0.014])),
        ("Red box drop", np.array([-0.135, 0.105, 0.065])),
        ("Blue box drop", np.array([0.135, 0.105, 0.065])),
        ("Far front cube", np.array([0.000, 0.200, 0.014])),
    ]
    for label, target in test_targets:
        q_arm, reachable = inverse_kinematics(target, DEFAULT_GEOMETRY)
        reconstructed = forward_kinematics(q_arm, DEFAULT_GEOMETRY)
        err_mm = np.linalg.norm(reconstructed - target) * 1000.0
        print(
            f"  {label:<16s} | reachable={str(reachable):<5s} "
            f"| q=[{q_arm[0]:+.2f}, {q_arm[1]:+.2f}, {q_arm[2]:+.2f}] rad | err={err_mm:.4f} mm"
        )
        assert reachable, f"Target {label} {target} should be reachable!"
        assert err_mm < 0.5, f"IK round-trip error too high for {label}: {err_mm:.3f} mm"

    print("[PASS] FK and IK match MuJoCo to sub-millimeter precision!\n")


def run_pick_and_sort_smoke_test(
    env: ColorSort4DOFEnv,
    target_color: str = "red",
    randomize: bool = False,
    seed: int = 7,
    viewer: bool = False,
    loop: bool = False,
) -> list[tuple[str, np.ndarray]]:
    print("=" * 60)
    print(f"2. Gymnasium Env & {target_color.upper()} Cube Pick-and-Sort Test")
    print("=" * 60)

    def build_waypoints(color: str) -> list[tuple[str, np.ndarray, float, int]]:
        cube_pos = env.get_cube_pos(color)
        box_pos = env.get_box_target_pos(color)
        print(f"{color.capitalize()} cube at : {np.round(cube_pos, 4)}")
        print(f"{color.capitalize()} box at  : {np.round(box_pos, 4)}")
        open_grip = 0.025
        close_grip = 0.000
        return [
            (f"Hover {color} cube", cube_pos + [0.0, 0.0, 0.065], open_grip, 25),
            ("Descend to cube", cube_pos + [0.0, 0.0, 0.002], open_grip, 25),
            ("Close gripper", cube_pos + [0.0, 0.0, 0.002], close_grip, 18),
            ("Lift cube", cube_pos + [0.0, 0.0, 0.085], close_grip, 25),
            (f"Move to {color} box", box_pos + [0.0, 0.0, 0.060], close_grip, 35),
            ("Lower over box", box_pos + [0.0, 0.0, 0.025], close_grip, 20),
            ("Release cube", box_pos + [0.0, 0.0, 0.025], open_grip, 25),
        ]

    def execute_episode(
        color: str,
        ep_seed: int,
        ep_randomize: bool,
        v_handle: mujoco.viewer.Handle | None = None,
        abort_flag: list[bool] | None = None,
    ) -> tuple[dict, list[tuple[str, np.ndarray]]]:
        obs, last_info = env.reset(
            seed=ep_seed,
            options={"target_color": color, "randomize_cubes": ep_randomize},
        )
        assert env.observation_space.contains(obs), "Observation failed space check!"
        print(f"\nTask prompt : {last_info['task']} (seed={ep_seed})")

        ep_views: list[tuple[str, np.ndarray]] = []
        if v_handle is None:
            ep_views = [
                ("webcam (VLA input)", env.render_camera("webcam")),
                ("overhead", env.render_camera("overhead")),
                ("side_cam", env.render_camera("side_cam")),
            ]
        else:
            v_handle.sync()
            time.sleep(0.4)

        for stage_name, xyz, grip, steps in build_waypoints(color):
            q_arm, ok = inverse_kinematics(xyz, DEFAULT_GEOMETRY)
            assert ok, f"Waypoint '{stage_name}' {xyz} unreachable!"
            action = np.array([q_arm[0], q_arm[1], q_arm[2], grip], dtype=np.float32)
            for _ in range(steps):
                if abort_flag is not None and abort_flag[0]:
                    return last_info, ep_views
                t0 = time.perf_counter()
                _, _, terminated, _, last_info = env.step(action)
                if v_handle is not None:
                    if not v_handle.is_running():
                        return last_info, ep_views
                    v_handle.sync()
                    sleep_s = env.control_dt - (time.perf_counter() - t0)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                if terminated:
                    break
            tip_err_mm = np.linalg.norm(env.get_gripper_tip_pos() - xyz) * 1000.0
            print(
                f"  Stage: {stage_name:<18s} | tip_err={tip_err_mm:5.1f} mm "
                f"| cube_z={env.get_cube_pos(color)[2]:.3f} m | success={last_info['is_success']}"
            )
            if last_info["is_success"]:
                break

        if v_handle is None:
            ep_views.append((f"after {color} sort", env.render_camera("webcam")))
        return last_info, ep_views

    if not viewer:
        final_info, views = execute_episode(target_color, seed, randomize, None, None)
        assert final_info["is_success"], f"{target_color} cube did not land inside {target_color} box!"
        print(f"[PASS] 4-DOF arm picked the {target_color} cube and dropped it into the {target_color} box!\n")
        return views

    # Interactive viewer mode with R (reset/rerun) and 1/2 (red/blue) hotkeys
    # Note: we avoid 'C' because MuJoCo's viewer uses 'C' to toggle Contact Point overlays!
    control = {"rerun": True, "color": target_color, "seed": seed, "randomize": randomize}
    abort_flag = [False]

    def on_key(keycode: int) -> None:
        if keycode in (ord("R"), ord("r")):
            control["seed"] += 1
            control["rerun"] = True
            abort_flag[0] = True
            print("\n[Key R] Resetting and rerunning...")
        elif keycode == ord("1"):
            control["color"] = "red"
            control["seed"] += 1
            control["rerun"] = True
            abort_flag[0] = True
            print("\n[Key 1] Target set to RED — rerunning...")
        elif keycode == ord("2"):
            control["color"] = "blue"
            control["seed"] += 1
            control["rerun"] = True
            abort_flag[0] = True
            print("\n[Key 2] Target set to BLUE — rerunning...")

    print("Launching live MuJoCo 3D viewer...")
    print("  Hotkeys: [R] Reset & rerun   [1] Sort Red   [2] Sort Blue   [Close window] Exit")
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as v_handle:
        v_handle.cam.azimuth = -90.0
        v_handle.cam.elevation = -32.0
        v_handle.cam.distance = 0.58
        v_handle.cam.lookat[:] = [0.0, 0.10, 0.06]

        while v_handle.is_running():
            if control["rerun"]:
                control["rerun"] = False
                abort_flag[0] = False
                execute_episode(
                    control["color"],
                    control["seed"],
                    control["randomize"],
                    v_handle,
                    abort_flag,
                )
                if loop and v_handle.is_running() and not abort_flag[0]:
                    time.sleep(1.2)
                    control["color"] = "blue" if control["color"] == "red" else "red"
                    control["seed"] += 1
                    control["randomize"] = True
                    control["rerun"] = True
            else:
                v_handle.sync()
                time.sleep(0.05)

    return []


def save_views_grid(views: list[tuple[str, np.ndarray]]) -> Path:
    annotated = []
    for title, rgb in views:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 24), (20, 20, 24), -1)
        cv2.putText(bgr, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
        annotated.append(bgr)

    top = np.hstack(annotated[:2])
    bot = np.hstack(annotated[2:4])
    grid = np.vstack([top, bot])

    out_path = Path(__file__).resolve().parent.parent / "outputs" / "step2_arena_views.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Saved 4-panel visual check to: {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify & visualize the 4-DOF MuJoCo digital twin.")
    parser.add_argument("--color", choices=["red", "blue"], default="red", help="Target cube color to sort.")
    parser.add_argument("--randomize", action="store_true", help="Randomize cube spawn positions.")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed for cube spawning.")
    parser.add_argument("--viewer", action="store_true", help="Animate live in MuJoCo's 3D viewer.")
    parser.add_argument("--loop", action="store_true", help="Continuously loop randomized red/blue sorts in viewer.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = ColorSort4DOFEnv(render_images=not args.viewer)
    try:
        verify_fk_ik_against_mujoco(env)
        views = run_pick_and_sort_smoke_test(
            env,
            target_color=args.color,
            randomize=args.randomize,
            seed=args.seed,
            viewer=args.viewer,
            loop=args.loop,
        )
        if views:
            save_views_grid(views)
    finally:
        env.close()
    print("ALL STEP 2 CHECKS PASSED!")


if __name__ == "__main__":
    main()
