"""Gymnasium Environment for the 4-DOF Adeept Robotic Arm Color-Sorting Task.

This single environment supports every phase of the project:
  - Week 1: Interactive simulation, kinematics, and camera verification
  - Week 2: State-based RL baseline (`render_images=False`) & scripted IK dataset collection
  - Week 3: Closed-loop SmolVLA / OpenVLA evaluation from RGB pixels + language prompt
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from sim.kinematics import ArmGeometry, DEFAULT_GEOMETRY

ASSET_PATH = Path(__file__).resolve().parent / "assets" / "arm_4dof.xml"

TASK_PROMPTS: dict[str, str] = {
    "red": "pick the red cube and place it in the red box",
    "blue": "pick the blue cube and place it in the blue box",
}


class ColorSort4DOFEnv(gym.Env):
    """Language-conditioned red/blue cube color-sorting environment for a 4-DOF arm."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode: str | None = "rgb_array",
        image_height: int = 240,
        image_width: int = 320,
        camera_name: str = "webcam",
        control_hz: int = 20,
        max_episode_steps: int = 200,
        render_images: bool = True,
        geom: ArmGeometry = DEFAULT_GEOMETRY,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.image_height = image_height
        self.image_width = image_width
        self.camera_name = camera_name
        self.control_hz = control_hz
        self.max_episode_steps = max_episode_steps
        self.render_images = render_images
        self.geom = geom

        # Load static physics blueprint (MjModel) and live state container (MjData)
        self.model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        self.data = mujoco.MjData(self.model)

        # Compute physics substeps per control step (e.g. 1/20s / 0.002s = 25 substeps)
        self.control_dt = 1.0 / float(control_hz)
        self.n_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))

        # Cache MuJoCo object IDs for fast lookup during rollouts
        self._home_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self._tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tip")
        self._red_cube_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        self._blue_cube_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue_cube")
        self._red_box_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "red_box_target")
        self._blue_box_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "blue_box_target")

        self._red_cube_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_joint")
        self._blue_cube_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blue_cube_joint")
        self._red_cube_qadr = int(self.model.jnt_qposadr[self._red_cube_jnt])
        self._blue_cube_qadr = int(self.model.jnt_qposadr[self._blue_cube_jnt])

        # Active joint indices in qpos: [base_yaw, shoulder_pitch, elbow_pitch, left_finger_slide]
        self._arm_qpos_idx = np.array(
            [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
                for name in ("base_yaw", "shoulder_pitch", "elbow_pitch", "left_finger_slide")
            ],
            dtype=np.int32,
        )

        # Realistic max slew rate per control step (models open-loop AD002 servo speed)
        self._max_delta_per_step = np.array([2.8, 2.5, 2.8, 0.18], dtype=np.float64) * self.control_dt

        # Action space: target 4-DOF joint positions [base_yaw, shoulder, elbow, gripper]
        self.action_space = spaces.Box(
            low=self.geom.action_low,
            high=self.geom.action_high,
            dtype=np.float32,
        )

        # Observation space
        obs_dict: dict[str, spaces.Space] = {
            "state": spaces.Box(
                low=self.geom.action_low - 0.1,
                high=self.geom.action_high + 0.1,
                dtype=np.float32,
            ),
            "privileged_state": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(13,),
                dtype=np.float32,
            ),
        }
        if self.render_images:
            obs_dict["image"] = spaces.Box(
                low=0,
                high=255,
                shape=(self.image_height, self.image_width, 3),
                dtype=np.uint8,
            )
        self.observation_space = spaces.Dict(obs_dict)

        self._renderer: mujoco.Renderer | None = None
        if self.render_images:
            self._renderer = mujoco.Renderer(self.model, height=self.image_height, width=self.image_width)

        self.target_color: str = "red"
        self.task_prompt: str = TASK_PROMPTS["red"]
        self._step_count: int = 0
        self._commanded_q = np.zeros(4, dtype=np.float64)

    def _spawn_cubes(self, randomize: bool = True) -> None:
        """Place red and blue cubes on the workspace tabletop without overlap."""
        cube_z = 0.0145  # Half-size (0.014m) + tiny drop clearance
        if not randomize:
            red_xy = np.array([-0.045, 0.165])
            blue_xy = np.array([0.045, 0.165])
        else:
            # Sample two non-overlapping positions inside comfortable arm reach
            # with safe gripper clearance from both sorting boxes and from each other.
            for _ in range(200):
                red_xy = self.np_random.uniform(low=[-0.055, 0.152], high=[0.055, 0.202])
                blue_xy = self.np_random.uniform(low=[-0.055, 0.152], high=[0.055, 0.202])
                if np.linalg.norm(red_xy - blue_xy) >= 0.068:
                    break

        self.data.qpos[self._red_cube_qadr : self._red_cube_qadr + 3] = [red_xy[0], red_xy[1], cube_z]
        self.data.qpos[self._red_cube_qadr + 3 : self._red_cube_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        self.data.qpos[self._blue_cube_qadr : self._blue_cube_qadr + 3] = [blue_xy[0], blue_xy[1], cube_z]
        self.data.qpos[self._blue_cube_qadr + 3 : self._blue_cube_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

    def get_joint_state(self) -> np.ndarray:
        """Return current 4-DOF joint positions [base_yaw, shoulder, elbow, gripper]."""
        return self.data.qpos[self._arm_qpos_idx].astype(np.float32)

    def get_gripper_tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._tip_site_id].copy()

    def get_cube_pos(self, color: str) -> np.ndarray:
        body_id = self._red_cube_body if color == "red" else self._blue_cube_body
        return self.data.xpos[body_id].copy()

    def get_box_target_pos(self, color: str) -> np.ndarray:
        site_id = self._red_box_site if color == "red" else self._blue_box_site
        return self.data.site_xpos[site_id].copy()

    def is_cube_in_box(self, color: str) -> bool:
        """Check whether the given cube has landed inside its matching sorting box."""
        cube_pos = self.get_cube_pos(color)
        box_pos = self.get_box_target_pos(color)
        in_xy = abs(cube_pos[0] - box_pos[0]) < 0.034 and abs(cube_pos[1] - box_pos[1]) < 0.034
        resting_low = 0.008 <= cube_pos[2] <= 0.035
        return bool(in_xy and resting_low)

    def render_camera(self, camera_name: str | None = None) -> np.ndarray:
        """Render an RGB image (H, W, 3) uint8 from the specified camera."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.image_height, width=self.image_width)
        self._renderer.update_scene(self.data, camera=camera_name or self.camera_name)
        return self._renderer.render().copy()

    def _get_obs(self) -> dict[str, np.ndarray]:
        state = self.get_joint_state()
        tip = self.get_gripper_tip_pos().astype(np.float32)
        red_pos = self.get_cube_pos("red").astype(np.float32)
        blue_pos = self.get_cube_pos("blue").astype(np.float32)
        privileged = np.concatenate([state, tip, red_pos, blue_pos], axis=0)

        obs: dict[str, np.ndarray] = {
            "state": state,
            "privileged_state": privileged,
        }
        if self.render_images:
            obs["image"] = self.render_camera()
        return obs

    def _get_info(self) -> dict[str, Any]:
        target_cube = self.get_cube_pos(self.target_color)
        target_box = self.get_box_target_pos(self.target_color)
        tip = self.get_gripper_tip_pos()
        success = self.is_cube_in_box(self.target_color)
        return {
            "target_color": self.target_color,
            "task": self.task_prompt,
            "is_success": success,
            "dist_tip_to_cube": float(np.linalg.norm(tip - target_cube)),
            "dist_cube_to_box": float(np.linalg.norm(target_cube[:2] - target_box[:2])),
            "commanded_state": self._commanded_q.astype(np.float32).copy(),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        # Reset MjData back to the neutral 'home' keyframe
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)

        # Select target color ("red" or "blue")
        target_color = options.get("target_color")
        if target_color not in ("red", "blue"):
            target_color = "red" if self.np_random.random() < 0.5 else "blue"
        self.target_color = target_color
        self.task_prompt = TASK_PROMPTS[target_color]

        # Spawn cubes and let physics settle cleanly for 40 substeps
        randomize = bool(options.get("randomize_cubes", True))
        self._spawn_cubes(randomize=randomize)
        self._commanded_q = self.data.ctrl.copy()
        mujoco.mj_forward(self.model, self.data)
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)

        self._step_count = 0
        return self._get_obs(), self._get_info()

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        target_q = np.clip(np.asarray(action, dtype=np.float64), self.geom.action_low, self.geom.action_high)

        # Rate-limit joint targets to mimic AD002 servo speed and keep trajectories smooth
        delta = np.clip(target_q - self._commanded_q, -self._max_delta_per_step, self._max_delta_per_step)
        self._commanded_q = np.clip(self._commanded_q + delta, self.geom.action_low, self.geom.action_high)
        self.data.ctrl[:] = self._commanded_q

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        obs = self._get_obs()
        info = self._get_info()

        # Dense shaping reward (used for RL lab in Week 2) + completion bonus
        reward = -2.0 * info["dist_tip_to_cube"] - 3.0 * info["dist_cube_to_box"]
        if info["is_success"]:
            reward += 10.0

        terminated = bool(info["is_success"])
        truncated = self._step_count >= self.max_episode_steps
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return self.render_camera()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
