"""Week 1, Step 1 — Environment Verification Script.

Verifies:
1. PyTorch CUDA 12.8+ native execution on NVIDIA RTX 5070 Ti (Blackwell sm_120).
2. MuJoCo physics simulation (MjModel vs MjData) and offscreen RGB camera rendering.
3. Gymnasium, OpenCV, and PySerial availability.
"""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import gymnasium as gym
import mujoco
import numpy as np
import serial.tools.list_ports
import torch


# Minimal MuJoCo MJCF scene: a table/floor, red & blue cubes, and an angled camera.
# We will replace this with your full 4-DOF robotic arm MJCF model in Step 2!
DEMO_MJCF = """
<mujoco model="verify_color_cubes">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.88 0.88 0.90" rgb2="0.78 0.78 0.82"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" reflectance="0.05"/>
  </asset>

  <worldbody>
    <light pos="0.3 -0.4 1.2" dir="-0.2 0.3 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="table" type="plane" size="0.6 0.6 0.05" material="table_mat"/>

    <!-- Fixed angled camera previewing a tabletop webcam view -->
    <camera name="webcam" pos="0.0 -0.42 0.32" xyaxes="1 0 0 0 0.62 0.78" fovy="50"/>

    <!-- Red cube dropped from z=0.18m so gravity is visibly tested -->
    <body name="red_cube" pos="-0.08 0.0 0.18">
      <freejoint/>
      <geom name="red_cube_geom" type="box" size="0.025 0.025 0.025"
            rgba="0.88 0.16 0.16 1.0" mass="0.04"/>
    </body>

    <!-- Blue cube dropped from z=0.12m -->
    <body name="blue_cube" pos="0.08 0.02 0.12">
      <freejoint/>
      <geom name="blue_cube_geom" type="box" size="0.025 0.025 0.025"
            rgba="0.14 0.36 0.88 1.0" mass="0.04"/>
    </body>
  </worldbody>
</mujoco>
"""


def verify_pytorch_blackwell() -> None:
    print("=" * 60)
    print("1. PyTorch & Blackwell GPU (sm_120) Check")
    print("=" * 60)
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA runtime    : {torch.version.cuda}")
    assert torch.cuda.is_available(), "CUDA is NOT available! Check PyTorch cu128 installation."

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    major, minor = torch.cuda.get_device_capability(device)
    total_gb = props.total_memory / (1024**3)

    print(f"GPU Name        : {props.name}")
    print(f"Compute Cap     : sm_{major}{minor} ({major}.{minor})")
    print(f"Total VRAM      : {total_gb:.2f} GB")

    # Run a real BF16 GEMM benchmark to prove native sm_120 kernels execute cleanly
    size = 4096
    a = torch.randn((size, size), device=device, dtype=torch.bfloat16)
    b = torch.randn((size, size), device=device, dtype=torch.bfloat16)

    # Warmup
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iters = 20
    start.record()
    for _ in range(iters):
        c = a @ b
    end.record()
    torch.cuda.synchronize()

    avg_ms = start.elapsed_time(end) / iters
    tflops = (2 * (size**3)) / (avg_ms * 1e-3) / 1e12
    assert torch.isfinite(c).all(), "Non-finite values in CUDA matmul output!"

    print(f"BF16 4096x4096  : {avg_ms:.2f} ms/iter (~{tflops:.1f} TFLOPS)")
    print("[PASS] Native CUDA kernels executed cleanly!\n")


def verify_mujoco() -> Path:
    print("=" * 60)
    print("2. MuJoCo Physics & Offscreen Camera Rendering Check")
    print("=" * 60)
    print(f"MuJoCo version  : {mujoco.__version__}")

    # MjModel holds static physics constants (masses, geoms, joints, camera intrinsics).
    # MjData holds dynamic state (qpos, qvel, forces, sensor readings) at time t.
    model = mujoco.MjModel.from_xml_string(DEMO_MJCF)
    data = mujoco.MjData(model)

    red_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    blue_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "blue_cube")

    mujoco.mj_forward(model, data)
    z0_red = data.xpos[red_id][2]

    # Step 250 steps (250 * 0.002s = 0.5s simulated time) so both cubes fall & settle
    t0 = time.perf_counter()
    for _ in range(250):
        mujoco.mj_step(model, data)
    sim_wall_ms = (time.perf_counter() - t0) * 1000.0

    z1_red = data.xpos[red_id][2]
    z1_blue = data.xpos[blue_id][2]
    print(f"Red cube z      : {z0_red:.3f} m -> {z1_red:.3f} m (expected ~0.025 m)")
    print(f"Blue cube z     : {z1_blue:.3f} m (expected ~0.025 m)")
    print(f"250 physics steps took {sim_wall_ms:.2f} ms wall time")
    assert 0.020 <= z1_red <= 0.032, f"Unexpected red cube height: {z1_red}"
    assert 0.020 <= z1_blue <= 0.032, f"Unexpected blue cube height: {z1_blue}"

    # Render an RGB frame from the simulated 'webcam' camera
    renderer = mujoco.Renderer(model, height=240, width=320)
    renderer.update_scene(data, camera="webcam")
    rgb = renderer.render()
    renderer.close()

    assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
    assert rgb.mean() > 10.0, "Rendered image looks completely black!"

    out_path = Path(__file__).resolve().parent.parent / "outputs" / "verify_mujoco.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV expects BGR when writing PNGs
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    print(f"Rendered frame  : shape={rgb.shape}, dtype={rgb.dtype}, mean_px={rgb.mean():.1f}")
    print(f"Saved preview   : {out_path}")
    print("[PASS] MuJoCo physics + offscreen RGB rendering verified!\n")
    return out_path


def verify_robotics_utils() -> None:
    print("=" * 60)
    print("3. Gymnasium, OpenCV & PySerial Check")
    print("=" * 60)
    print(f"Gymnasium       : {gym.__version__}")
    print(f"OpenCV          : {cv2.__version__}")
    ports = [f"{p.device} ({p.description})" for p in serial.tools.list_ports.comports()]
    print(f"Serial ports    : {ports if ports else 'None detected right now (OK for sim)'}")
    print("[PASS] Core utilities ready!\n")


def main() -> None:
    verify_pytorch_blackwell()
    verify_mujoco()
    verify_robotics_utils()
    print("ALL STEP 1 ENVIRONMENT CHECKS PASSED!")


if __name__ == "__main__":
    main()
