"""State-based Gymnasium Wrapper for 4-DOF Cube Reaching (Week 2A RL Lab).

Reuses `ColorSort4DOFEnv(render_images=False)` so MuJoCo runs at 1,000+ steps/sec.
Notice what this wrapper changes vs. the full VLA environment:
  - Observation: flat 13-D vector [q_arm(3), tip_xyz(3), target_xyz(3), delta_xyz(3), dist(1)]
                 (NO camera pixels — pure privileged state!)
  - Action:      normalized 3-D vector in [-1, +1] mapped to [base_yaw, shoulder, elbow]
                 (SAC uses tanh-squashed Gaussians, so [-1, +1] action spaces train much better!)
  - Reward:      dense negative distance to target + precision hold bonuses.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from sim.env import ColorSort4DOFEnv


class ReachCube4DOFEnv(gym.Env):
    """Continuous-control reaching task for SAC/PPO without any IK math."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        max_episode_steps: int = 80,
        success_radius_m: float = 0.020,
        hover_offset_z: float = 0.022,
    ) -> None:
        super().__init__()
        self.base_env = ColorSort4DOFEnv(
            render_images=False,
            max_episode_steps=max_episode_steps,
        )
        self.max_episode_steps = max_episode_steps
        self.success_radius_m = success_radius_m
        self.hover_offset_z = hover_offset_z

        # Joint limits for the 3 arm positioning servos [base_yaw, shoulder, elbow]
        self._q_low = self.base_env.geom.action_low[:3].astype(np.float32)
        self._q_high = self.base_env.geom.action_high[:3].astype(np.float32)
        self._q_mid = 0.5 * (self._q_low + self._q_high)
        self._q_half = 0.5 * (self._q_high - self._q_low)
        self._open_grip = np.float32(0.025)

        # Normalized action space [-1, 1]^3 -> rescaled to full joint ranges
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # 13-D flat observation: [q_arm(3), tip_xyz(3), target_xyz(3), delta_xyz(3), dist(1)]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(13,),
            dtype=np.float32,
        )

        self._target_xyz = np.zeros(3, dtype=np.float32)
        self._prev_action = np.zeros(3, dtype=np.float32)
        self._step_count = 0

    def _compute_obs_and_dist(self) -> tuple[np.ndarray, float]:
        q_arm = self.base_env.get_joint_state()[:3]
        tip = self.base_env.get_gripper_tip_pos().astype(np.float32)
        # Re-read live cube position in case the gripper nudges the cube
        cube = self.base_env.get_cube_pos(self.base_env.target_color).astype(np.float32)
        self._target_xyz = cube + np.array([0.0, 0.0, self.hover_offset_z], dtype=np.float32)

        delta = self._target_xyz - tip
        dist = float(np.linalg.norm(delta))
        obs = np.concatenate(
            [q_arm, tip, self._target_xyz, delta, np.array([dist], dtype=np.float32)],
            axis=0,
        ).astype(np.float32)
        return obs, dist

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = dict(options or {})
        opts.setdefault("randomize_cubes", True)
        _, base_info = self.base_env.reset(seed=seed, options=opts)
        self._prev_action = np.zeros(3, dtype=np.float32)
        self._step_count = 0

        obs, dist = self._compute_obs_and_dist()
        info = {
            "target_color": base_info["target_color"],
            "task": f"reach the {base_info['target_color']} cube",
            "dist_m": dist,
            "is_success": dist < self.success_radius_m,
        }
        return obs, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        q_target = self._q_mid + act * self._q_half
        full_action = np.array([q_target[0], q_target[1], q_target[2], self._open_grip], dtype=np.float32)

        self.base_env.step(full_action)
        self._step_count += 1

        obs, dist = self._compute_obs_and_dist()
        smooth_penalty = 0.05 * float(np.sum((act - self._prev_action) ** 2))
        self._prev_action = act

        # Dense distance shaping + precision hold bonuses (no early termination so agent learns to hold steady!)
        reward = -6.0 * dist - smooth_penalty
        if dist < 0.030:
            reward += 0.5
        if dist < self.success_radius_m:
            reward += 1.5
        if dist < 0.010:
            reward += 2.0

        terminated = False
        truncated = self._step_count >= self.max_episode_steps
        info = {
            "target_color": self.base_env.target_color,
            "dist_m": dist,
            "is_success": dist < self.success_radius_m,
        }
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        self.base_env.close()
