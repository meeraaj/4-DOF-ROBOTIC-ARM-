"""Closed-Loop Scripted IK Teacher Expert for 4-DOF Color Sorting (Week 2B).

Acts as the "Privileged-State Teacher" in our Teacher -> Student VLA pipeline:
  - Reads ground-truth cube & box XYZ coordinates from MuJoCo (`MjData`)
  - Solves analytical elbow-up IK (`sim/kinematics.py`) through a 7-stage FSM
  - Outputs smooth, dynamically feasible 20 Hz joint-target actions ideal for
    SmolVLA's Flow-Matching action chunking (50-step trajectory chunks).

During dataset collection (`data/collect_dataset.py`), the Teacher controls the
arm while we record ONLY what the VLA Student is allowed to see:
  `observation.images.webcam` + `observation.state` + `task` prompt -> `action`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from sim.env import ColorSort4DOFEnv
from sim.kinematics import DEFAULT_GEOMETRY, inverse_kinematics


class Stage(IntEnum):
    HOVER_CUBE = 0
    DESCEND_CUBE = 1
    GRASP = 2
    LIFT = 3
    MOVE_TO_BOX = 4
    LOWER_BOX = 5
    RELEASE = 6
    DONE = 7


@dataclass
class ExpertConfig:
    open_grip: float = 0.025
    close_grip: float = 0.000
    hover_z_offset: float = 0.068
    grasp_z_offset: float = 0.002
    lift_z_offset: float = 0.088
    box_transit_z_offset: float = 0.065
    box_drop_z_offset: float = 0.026
    grasp_hold_steps: int = 10
    release_hold_steps: int = 12
    pos_tol_m: float = 0.009
    max_stage_steps: int = 45
    speed_scale: float = 0.85  # Fraction of env max slew rate for smooth action chunks


class ScriptedColorSortExpert:
    """7-stage closed-loop analytical IK expert for red/blue cube sorting."""

    def __init__(self, config: ExpertConfig | None = None) -> None:
        self.cfg = config or ExpertConfig()
        self.stage: Stage = Stage.HOVER_CUBE
        self._stage_steps: int = 0
        self._cube_grasp_xyz = np.zeros(3, dtype=np.float64)
        self._box_xyz = np.zeros(3, dtype=np.float64)
        self._hover_jitter_z: float = 0.0

    def reset(self, env: ColorSort4DOFEnv, rng: np.random.Generator | None = None) -> None:
        """Initialize the FSM for a newly reset episode."""
        self.stage = Stage.HOVER_CUBE
        self._stage_steps = 0
        color = env.target_color
        self._cube_grasp_xyz = env.get_cube_pos(color).copy()
        self._box_xyz = env.get_box_target_pos(color).copy()
        # Subtle vertical clearance jitter adds natural trajectory diversity for SmolVLA
        self._hover_jitter_z = float(rng.uniform(-0.006, 0.008)) if rng is not None else 0.0

    def _stage_target(self, env: ColorSort4DOFEnv) -> tuple[np.ndarray, float]:
        """Return desired (gripper_tip_xyz, gripper_width) for the active stage."""
        c = self.cfg
        # Re-read live cube XYZ while approaching (before closing) so tiny settling shifts are tracked
        if self.stage in (Stage.HOVER_CUBE, Stage.DESCEND_CUBE):
            self._cube_grasp_xyz = env.get_cube_pos(env.target_color).copy()

        if self.stage == Stage.HOVER_CUBE:
            return self._cube_grasp_xyz + [0.0, 0.0, c.hover_z_offset + self._hover_jitter_z], c.open_grip
        if self.stage == Stage.DESCEND_CUBE:
            return self._cube_grasp_xyz + [0.0, 0.0, c.grasp_z_offset], c.open_grip
        if self.stage == Stage.GRASP:
            return self._cube_grasp_xyz + [0.0, 0.0, c.grasp_z_offset], c.close_grip
        if self.stage == Stage.LIFT:
            return self._cube_grasp_xyz + [0.0, 0.0, c.lift_z_offset + self._hover_jitter_z], c.close_grip
        if self.stage == Stage.MOVE_TO_BOX:
            return self._box_xyz + [0.0, 0.0, c.box_transit_z_offset + self._hover_jitter_z], c.close_grip
        if self.stage == Stage.LOWER_BOX:
            return self._box_xyz + [0.0, 0.0, c.box_drop_z_offset], c.close_grip
        # RELEASE or DONE
        return self._box_xyz + [0.0, 0.0, c.box_drop_z_offset], c.open_grip

    def _maybe_advance_stage(self, env: ColorSort4DOFEnv, target_xyz: np.ndarray) -> None:
        self._stage_steps += 1
        tip_err = float(np.linalg.norm(env.get_gripper_tip_pos() - target_xyz))

        if self.stage == Stage.GRASP:
            if self._stage_steps >= self.cfg.grasp_hold_steps:
                self.stage = Stage.LIFT
                self._stage_steps = 0
        elif self.stage == Stage.RELEASE:
            if self._stage_steps >= self.cfg.release_hold_steps:
                self.stage = Stage.DONE
                self._stage_steps = 0
        elif self.stage != Stage.DONE:
            if tip_err <= self.cfg.pos_tol_m or self._stage_steps >= self.cfg.max_stage_steps:
                self.stage = Stage(int(self.stage) + 1)
                self._stage_steps = 0

    def act(self, env: ColorSort4DOFEnv) -> np.ndarray:
        """Compute smooth next-step 4-DOF joint target action [yaw, shoulder, elbow, gripper]."""
        target_xyz, target_grip = self._stage_target(env)
        q_arm, _ = inverse_kinematics(target_xyz, DEFAULT_GEOMETRY, clamp=True)
        q_goal = np.array([q_arm[0], q_arm[1], q_arm[2], target_grip], dtype=np.float64)

        # Smoothly slew from current commanded joint target so recorded actions form clean trajectories
        current_cmd = env._commanded_q.copy()
        max_step = env._max_delta_per_step * self.cfg.speed_scale
        step_delta = np.clip(q_goal - current_cmd, -max_step, max_step)
        action = np.clip(current_cmd + step_delta, env.geom.action_low, env.geom.action_high)

        self._maybe_advance_stage(env, target_xyz)
        return action.astype(np.float32)
