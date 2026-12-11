"""Analytical Forward & Inverse Kinematics for the 4-DOF Adeept Robotic Arm.

Geometry & Frame Convention (matches `sim/assets/arm_4dof.xml`):
  +X : Right (toward Blue Box)
  +Y : Forward (arm facing cubes when base_yaw = 0)
  +Z : Up

Joint angles:
  q[0] = base_yaw       (rad) around +Z;  0 faces +Y, +pi/2 faces -X (left / Red Box), -pi/2 faces +X (right / Blue Box)
  q[1] = shoulder_pitch (rad) around -X;  0 = upper arm vertical (+Z), +pi/2 = horizontal (+Y)
  q[2] = elbow_pitch    (rad) around -X;  relative to upper arm (elbow-up means q[2] > 0)
  (The passive 4-bar parallel linkage enforces shoulder + elbow + wrist_level = pi/2,
   so the gripper pinch point stays at fixed radial/vertical offsets from the wrist pivot.)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ArmGeometry:
    """Physical link dimensions (in meters) and joint limits (in radians / meters).

    Update these values once you measure your physical Adeept 4-DOF arm so that
    both the MuJoCo digital twin and analytical IK match your real hardware.
    """

    base_height: float = 0.095        # Table surface (z=0) to shoulder pivot
    upper_arm_len: float = 0.110      # Shoulder pivot to elbow pivot (L1)
    forearm_len: float = 0.115        # Elbow pivot to wrist pivot (L2)
    tip_radial_offset: float = 0.020  # Wrist pivot forward to gripper pinch center
    tip_z_offset: float = -0.055      # Wrist pivot vertically to gripper pinch center (downward)

    # Joint limits matching arm_4dof.xml ctrlrange
    yaw_limits: tuple[float, float] = (-math.pi / 2, math.pi / 2)
    shoulder_limits: tuple[float, float] = (-0.55, 1.45)
    elbow_limits: tuple[float, float] = (0.15, 2.50)
    gripper_limits: tuple[float, float] = (0.0, 0.026)

    @property
    def action_low(self) -> np.ndarray:
        return np.array(
            [
                self.yaw_limits[0],
                self.shoulder_limits[0],
                self.elbow_limits[0],
                self.gripper_limits[0],
            ],
            dtype=np.float32,
        )

    @property
    def action_high(self) -> np.ndarray:
        return np.array(
            [
                self.yaw_limits[1],
                self.shoulder_limits[1],
                self.elbow_limits[1],
                self.gripper_limits[1],
            ],
            dtype=np.float32,
        )


DEFAULT_GEOMETRY = ArmGeometry()


def forward_kinematics(
    q: np.ndarray | tuple[float, float, float],
    geom: ArmGeometry = DEFAULT_GEOMETRY,
) -> np.ndarray:
    """Compute world-frame (x, y, z) of the gripper pinch tip from joint angles.

    Args:
        q: At least 3 joint angles [base_yaw, shoulder_pitch, elbow_pitch] in radians.
        geom: Physical link geometry.

    Returns:
        np.ndarray of shape (3,) containing [x, y, z] in meters.
    """
    yaw = float(q[0])
    q1 = float(q[1])
    q2 = float(q[2])

    # Planar (radial, vertical) coordinates of the wrist pivot
    r_wrist = geom.upper_arm_len * math.sin(q1) + geom.forearm_len * math.sin(q1 + q2)
    z_wrist = (
        geom.base_height
        + geom.upper_arm_len * math.cos(q1)
        + geom.forearm_len * math.cos(q1 + q2)
    )

    # Parallel linkage keeps gripper upright, adding constant radial & vertical offsets
    r_tip = r_wrist + geom.tip_radial_offset
    z_tip = z_wrist + geom.tip_z_offset

    # Rotate radial vector along +Y by base_yaw around +Z:
    #   (0, r, 0) rotated by yaw around +Z -> (-r * sin(yaw), r * cos(yaw), 0)
    x_tip = -r_tip * math.sin(yaw)
    y_tip = r_tip * math.cos(yaw)
    return np.array([x_tip, y_tip, z_tip], dtype=np.float64)


def inverse_kinematics(
    target_xyz: np.ndarray | tuple[float, float, float],
    geom: ArmGeometry = DEFAULT_GEOMETRY,
    clamp: bool = True,
) -> tuple[np.ndarray, bool]:
    """Solve analytical elbow-up IK for a target gripper tip position (x, y, z).

    Uses 2-link planar Law of Cosines in the vertical slice defined by base_yaw.

    Args:
        target_xyz: Desired gripper pinch center [x, y, z] in meters.
        geom: Physical link geometry.
        clamp: If True, clamp unreachable targets / joint limits to nearest valid pose.

    Returns:
        (q_arm, reachable):
            q_arm: np.ndarray of shape (3,) = [base_yaw, shoulder_pitch, elbow_pitch]
            reachable: True if target is strictly within geometric reach & joint limits.
    """
    x, y, z = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])

    # Step 1: Base yaw aligns arm's +Y plane with (x, y).
    # Because x = -r*sin(yaw) and y = r*cos(yaw), yaw = atan2(-x, y).
    yaw = math.atan2(-x, y)
    r_tip = math.hypot(x, y)

    # Step 2: Subtract constant parallel-linkage gripper offsets to find desired wrist pivot
    r_wrist = r_tip - geom.tip_radial_offset
    z_wrist = z - geom.tip_z_offset

    # Coordinates of wrist relative to shoulder pivot (0, base_height)
    dr = r_wrist
    dz = z_wrist - geom.base_height

    l1 = geom.upper_arm_len
    l2 = geom.forearm_len
    dist_sq = dr * dr + dz * dz
    dist = math.sqrt(dist_sq)

    max_reach = l1 + l2 - 1e-4
    min_reach = abs(l1 - l2) + 1e-4
    reachable = (min_reach <= dist <= max_reach) and (r_wrist > 0.0)

    if not reachable:
        if not clamp:
            raise ValueError(
                f"Target {target_xyz} is outside workspace (wrist dist={dist:.4f} m, "
                f"valid=[{min_reach:.4f}, {max_reach:.4f}] m)."
            )
        # Project wrist target radially onto the reachable shell
        clamped_dist = min(max(dist, min_reach), max_reach)
        if dist > 1e-8:
            scale = clamped_dist / dist
            dr *= scale
            dz *= scale
            dist = clamped_dist
            dist_sq = dist * dist

    # Step 3: Law of Cosines for elbow angle q2 (choose q2 > 0 for elbow-up!)
    cos_q2 = (dist_sq - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    q2 = math.acos(cos_q2)  # Positive q2 bends forearm downward -> elbow arches UP

    # Step 4: Shoulder pitch q1 measured from +Z toward +r (forward)
    # Angle of shoulder-to-wrist vector from +Z toward +r:
    phi = math.atan2(dr, dz)
    # Internal triangle angle between L1 and the shoulder-to-wrist vector:
    psi = math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    q1 = phi - psi

    # Step 5: Check and optionally clamp against physical servo limits
    yaw_clamped = max(geom.yaw_limits[0], min(geom.yaw_limits[1], yaw))
    q1_clamped = max(geom.shoulder_limits[0], min(geom.shoulder_limits[1], q1))
    q2_clamped = max(geom.elbow_limits[0], min(geom.elbow_limits[1], q2))

    in_limits = (
        abs(yaw - yaw_clamped) < 1e-6
        and abs(q1 - q1_clamped) < 1e-6
        and abs(q2 - q2_clamped) < 1e-6
    )
    reachable = reachable and in_limits

    if clamp:
        q_arm = np.array([yaw_clamped, q1_clamped, q2_clamped], dtype=np.float64)
    else:
        q_arm = np.array([yaw, q1, q2], dtype=np.float64)

    return q_arm, reachable
