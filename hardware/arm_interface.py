"""Week 4 — Python USB Serial Bridge & Servo Calibration for the Adeept 4-DOF Arm.

Connects Python (teleoperation recorder & closed-loop SmolVLA deployer) to the
Adeept Arm Drive Board running `hardware/firmware/adeept_4dof_bridge/adeept_4dof_bridge.ino`.

Key Safety & Sim-to-Real Features:
  - Bijective `rad_to_deg()` / `deg_to_rad()` mapping backed by `hardware/calibration.json`
    so real joint observations/actions share the exact same unit space as MuJoCo & SmolVLA.
  - Double-layer protection: software rate-limiting + joint clamping in Python, plus
    hardware slew-rate limiting + degree clamping on the Arduino ATmega328P.
  - Auto COM-port detection (ignores Windows Bluetooth serial ports).
  - `--mock` mode for full end-to-end verification without hardware plugged in.

Usage:
  Verify serial/calibration round-trip in mock mode:
    uv run python hardware\\arm_interface.py --mock

  Auto-detect Arduino & run interactive 4-servo calibration wizard:
    uv run python hardware\\arm_interface.py --calibrate

  Test ping & home pose on a specific COM port:
    uv run python hardware\\arm_interface.py --port COM7
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
import serial
import serial.tools.list_ports

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CALIBRATION_PATH = REPO_ROOT / "hardware" / "calibration.json"


@dataclass
class JointSpec:
    name: str
    pin: str
    pot_pin: str
    deg_min: float
    deg_max: float
    deg_home: float
    rad_min: float
    rad_max: float
    rad_home: float
    invert: bool = False
    max_step_rad: float = 0.12

    def rad_to_deg(self, rad: float) -> float:
        """Map policy/MuJoCo joint unit (rad or gripper m) -> physical servo degrees."""
        clamped = float(np.clip(rad, self.rad_min, self.rad_max))
        frac = (clamped - self.rad_min) / max(self.rad_max - self.rad_min, 1e-8)
        if self.invert:
            frac = 1.0 - frac
        deg = self.deg_min + frac * (self.deg_max - self.deg_min)
        return float(np.clip(deg, self.deg_min, self.deg_max))

    def deg_to_rad(self, deg: float) -> float:
        """Map physical servo degrees -> policy/MuJoCo joint unit (rad or gripper m)."""
        clamped = float(np.clip(deg, self.deg_min, self.deg_max))
        frac = (clamped - self.deg_min) / max(self.deg_max - self.deg_min, 1e-8)
        if self.invert:
            frac = 1.0 - frac
        rad = self.rad_min + frac * (self.rad_max - self.rad_min)
        return float(np.clip(rad, self.rad_min, self.rad_max))


class ArmCalibration:
    """Loads, validates, and converts joint states using `hardware/calibration.json`."""

    def __init__(self, path: Path = DEFAULT_CALIBRATION_PATH) -> None:
        self.path = path
        self.raw = json.loads(path.read_text(encoding="utf-8"))
        self.baud: int = int(self.raw.get("serial_baud", 115200))
        self.control_hz: int = int(self.raw.get("control_hz", 20))
        self.camera_index: int = int(self.raw.get("camera_index", 0))
        self.camera_width: int = int(self.raw.get("camera_width", 320))
        self.camera_height: int = int(self.raw.get("camera_height", 240))
        self.joints: list[JointSpec] = [JointSpec(**j) for j in self.raw["joints"]]
        assert len(self.joints) == 4, f"Expected 4 joints in {path}, got {len(self.joints)}"

    @property
    def home_rad(self) -> np.ndarray:
        return np.array([j.rad_home for j in self.joints], dtype=np.float32)

    @property
    def home_deg(self) -> np.ndarray:
        return np.array([j.deg_home for j in self.joints], dtype=np.float32)

    @property
    def max_step_rad(self) -> np.ndarray:
        return np.array([j.max_step_rad for j in self.joints], dtype=np.float32)

    @property
    def rad_low(self) -> np.ndarray:
        return np.array([j.rad_min for j in self.joints], dtype=np.float32)

    @property
    def rad_high(self) -> np.ndarray:
        return np.array([j.rad_max for j in self.joints], dtype=np.float32)

    def rad_to_deg(self, q_rad: np.ndarray) -> np.ndarray:
        return np.array(
            [j.rad_to_deg(float(q_rad[i])) for i, j in enumerate(self.joints)],
            dtype=np.float32,
        )

    def deg_to_rad(self, q_deg: np.ndarray) -> np.ndarray:
        return np.array(
            [j.deg_to_rad(float(q_deg[i])) for i, j in enumerate(self.joints)],
            dtype=np.float32,
        )

    def save(self) -> None:
        self.raw["joints"] = [j.__dict__ for j in self.joints]
        self.path.write_text(json.dumps(self.raw, indent=2) + "\n", encoding="utf-8")
        print(f"[Calibration] Saved updated calibration to {self.path}", flush=True)


def auto_detect_arduino_port() -> str | None:
    """Find the first USB serial COM port matching Arduino UNO / CH340 / CP210x / FTDI."""
    usb_keywords = ("arduino", "ch340", "usb-serial", "usb serial", "cp210", "ftdi", "uno")
    candidates: list[tuple[int, str, str]] = []
    for port in serial.tools.list_ports.comports():
        desc = (port.description or "").lower()
        hwid = (port.hwid or "").lower()
        if "bluetooth" in desc or "bthenum" in hwid:
            continue
        score = 2 if any(k in desc for k in usb_keywords) else (1 if "usb" in hwid else 0)
        if score > 0:
            candidates.append((score, port.device, port.description or ""))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1] if candidates else None


class AdeeptArmInterface:
    """Safe, rate-limited USB Serial controller for the physical Adeept 4-DOF arm."""

    def __init__(
        self,
        port: str | None = None,
        calibration: ArmCalibration | None = None,
        mock: bool = False,
        timeout: float = 0.25,
    ) -> None:
        self.calib = calibration or ArmCalibration()
        self.mock = mock
        self.port = port
        self.timeout = timeout
        self._ser: serial.Serial | None = None
        self._mode: str = "serial"
        self._cur_deg = self.calib.home_deg.copy()
        self._cur_rad = self.calib.deg_to_rad(self._cur_deg)
        self._last_pots = np.array([512, 512, 512, 512], dtype=np.int32)
        self._mock_t = 0.0

    def connect(self) -> None:
        if self.mock:
            print("[ArmInterface] Connected in MOCK mode (no physical Arduino required).", flush=True)
            return

        port = self.port or auto_detect_arduino_port()
        if not port:
            avail = [(p.device, p.description) for p in serial.tools.list_ports.comports()]
            raise RuntimeError(
                "Could not auto-detect an Arduino USB serial port! "
                "Plug in the Adeept Arm Drive Board via Micro-USB, flash "
                "`hardware/firmware/adeept_4dof_bridge/adeept_4dof_bridge.ino`, "
                f"or pass `--port COMx`. Visible ports: {avail}"
            )
        self.port = port
        self._ser = serial.Serial(port=self.port, baudrate=self.calib.baud, timeout=self.timeout)
        # Opening USB serial resets Arduino UNO; wait for bootloader + READY banner
        time.sleep(2.1)
        self._ser.reset_input_buffer()
        resp = self._send_raw("P")
        if not resp.startswith("PONG"):
            raise RuntimeError(
                f"Arduino on {self.port} did not answer Ping (got {resp!r}). "
                "Make sure `adeept_4dof_bridge.ino` is flashed at 115200 baud."
            )
        print(f"[ArmInterface] Connected to Adeept 4-DOF Arm on {self.port} ({resp})", flush=True)
        self.read_state()

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            try:
                self.go_home()
                time.sleep(0.3)
            except Exception:
                pass
            self._ser.close()
            self._ser = None
            print(f"[ArmInterface] Closed serial connection on {self.port}.", flush=True)

    def __enter__(self) -> "AdeeptArmInterface":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _send_raw(self, cmd: str) -> str:
        if self.mock:
            return self._mock_handle(cmd)
        assert self._ser is not None, "Call connect() before sending commands!"
        self._ser.write((cmd.strip() + "\n").encode("ascii"))
        self._ser.flush()
        return self._ser.readline().decode("ascii", errors="ignore").strip()

    def _mock_handle(self, cmd: str) -> str:
        if cmd == "P":
            return "PONG,ADEEPT4DOF"
        if cmd == "H":
            self._mode = "serial"
            self._cur_deg = self.calib.home_deg.copy()
            self._cur_rad = self.calib.deg_to_rad(self._cur_deg)
            return "OK,HOME"
        if cmd == "M,T":
            self._mode = "teleop"
            return "OK,MODE,TELEOP"
        if cmd == "M,S":
            self._mode = "serial"
            return "OK,MODE,SERIAL"
        if cmd.startswith("G,"):
            vals = [float(x) for x in cmd[2:].split(",")]
            self._cur_deg = np.array(
                [np.clip(vals[i], j.deg_min, j.deg_max) for i, j in enumerate(self.calib.joints)],
                dtype=np.float32,
            )
            self._cur_rad = self.calib.deg_to_rad(self._cur_deg)
        elif cmd == "Q" and self._mode == "teleop":
            # Gentle synthetic sinusoidal pot motion so mock teleop tests record realistic curves
            self._mock_t += 0.12
            target_rad = self.calib.home_rad + np.array(
                [
                    0.35 * np.sin(self._mock_t),
                    0.20 * np.sin(self._mock_t * 0.7),
                    0.18 * np.cos(self._mock_t * 0.8),
                    -0.010 * (0.5 + 0.5 * np.sin(self._mock_t * 1.3)),
                ],
                dtype=np.float32,
            )
            self._cur_deg = self.calib.rad_to_deg(target_rad)
            self._cur_rad = self.calib.deg_to_rad(self._cur_deg)
            self._last_pots = np.clip((self._cur_deg / 180.0) * 1023.0, 0, 1023).astype(np.int32)
        c = ",".join(f"{x:.2f}" for x in self._cur_deg)
        p = ",".join(str(int(x)) for x in self._last_pots)
        return f"S,{c},{p}"

    def _parse_state_reply(self, line: str) -> tuple[np.ndarray, np.ndarray]:
        parts = line.split(",")
        if len(parts) >= 5 and parts[0] == "S":
            deg = np.array([float(parts[1 + i]) for i in range(4)], dtype=np.float32)
            self._cur_deg = deg
            self._cur_rad = self.calib.deg_to_rad(deg)
            if len(parts) >= 9:
                self._last_pots = np.array([int(float(parts[5 + i])) for i in range(4)], dtype=np.int32)
        return self._cur_rad.copy(), self._cur_deg.copy()

    def set_mode(self, mode: str) -> str:
        assert mode in ("serial", "teleop"), f"Invalid mode: {mode}"
        self._mode = mode
        return self._send_raw("M,T" if mode == "teleop" else "M,S")

    def go_home(self) -> np.ndarray:
        """Smoothly command all 4 servos back to calibrated home pose."""
        home_deg = self.calib.home_deg
        cmd = "G," + ",".join(f"{x:.2f}" for x in home_deg)
        resp = self._send_raw(cmd)
        rad, _ = self._parse_state_reply(resp)
        return rad

    def read_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Query current servo pose (rad, deg, raw_pots[0..1023])."""
        resp = self._send_raw("Q")
        rad, deg = self._parse_state_reply(resp)
        return rad, deg, self._last_pots.copy()

    def send_joint_radians(self, target_rad: np.ndarray, rate_limit: bool = True) -> np.ndarray:
        """Clamp + rate-limit a 4-DOF policy action (rad/m) and send over USB Serial."""
        clipped = np.clip(np.asarray(target_rad, dtype=np.float32), self.calib.rad_low, self.calib.rad_high)
        if rate_limit:
            delta = np.clip(clipped - self._cur_rad, -self.calib.max_step_rad, self.calib.max_step_rad)
            next_rad = self._cur_rad + delta
        else:
            next_rad = clipped
        target_deg = self.calib.rad_to_deg(next_rad)
        cmd = "G," + ",".join(f"{x:.2f}" for x in target_deg)
        resp = self._send_raw(cmd)
        rad, _ = self._parse_state_reply(resp)
        return rad

    def send_joint_degrees(self, target_deg: np.ndarray) -> np.ndarray:
        """Directly command servo angles in degrees (used during interactive calibration)."""
        clamped = np.array(
            [np.clip(float(target_deg[i]), 5.0, 175.0) for i in range(4)],
            dtype=np.float32,
        )
        cmd = "G," + ",".join(f"{x:.2f}" for x in clamped)
        resp = self._send_raw(cmd)
        _, deg = self._parse_state_reply(resp)
        return deg


def run_calibration_wizard(arm: AdeeptArmInterface) -> None:
    """Interactive CLI wizard to verify joint directions and safe min/max/home degrees."""
    print("\n" + "=" * 68)
    print("Adeept 4-DOF Arm — Interactive Servo Calibration Wizard")
    print("=" * 68)
    print("Keep one hand near the board power switch while testing each servo.\n")

    arm.set_mode("serial")
    cur_deg = arm.calib.home_deg.copy()
    arm.send_joint_degrees(cur_deg)

    direction_prompts = [
        "Did the BASE rotate LEFT (counter-clockwise, toward the Red Box)?",
        "Did the SHOULDER pitch FORWARD (toward the cubes)?",
        "Did the ELBOW pitch DOWNWARD/FORWARD?",
        "Did the GRIPPER OPEN wider?",
    ]

    for idx, j in enumerate(arm.calib.joints):
        print(f"\n--- Joint {idx}: {j.name} (Pin {j.pin}, Pot {j.pot_pin}) ---")
        print(f"Current config: min={j.deg_min:.1f}°, home={j.deg_home:.1f}°, max={j.deg_max:.1f}°, invert={j.invert}")
        ans = input("Nudge +8 deg from home to verify direction? [Y/n]: ").strip().lower()
        if ans != "n":
            test_deg = cur_deg.copy()
            test_deg[idx] = min(170.0, j.deg_home + 8.0)
            arm.send_joint_degrees(test_deg)
            time.sleep(0.5)
            d_ans = input(f"  {direction_prompts[idx]} [y/n/skip]: ").strip().lower()
            if d_ans == "n":
                j.invert = not j.invert
                print(f"  -> Flipped invert={j.invert} for {j.name}!")
            arm.send_joint_degrees(cur_deg)

        for field_name in ("deg_home", "deg_min", "deg_max"):
            val_str = input(f"  Enter {field_name} (blank to keep {getattr(j, field_name):.1f}): ").strip()
            if val_str:
                setattr(j, field_name, float(val_str))
        cur_deg[idx] = j.deg_home
        arm.send_joint_degrees(cur_deg)

    save_ans = input("\nSave updated calibration to hardware/calibration.json? [Y/n]: ").strip().lower()
    if save_ans != "n":
        arm.calib.save()


def run_self_test(port: str | None, mock: bool) -> None:
    """Verify calibration math + serial round-trip cleanly."""
    calib = ArmCalibration()
    test_rad = np.array([0.45, 0.35, 1.40, 0.018], dtype=np.float32)
    deg = calib.rad_to_deg(test_rad)
    roundtrip = calib.deg_to_rad(deg)
    max_err = float(np.max(np.abs(test_rad - roundtrip)))
    assert max_err < 1e-5, f"Calibration roundtrip error too high: {max_err}"
    print(f"[Self-Test] Calibration rad<->deg roundtrip error: {max_err:.2e} (PASS)")

    with AdeeptArmInterface(port=port, calibration=calib, mock=mock) as arm:
        rad0, deg0, pots0 = arm.read_state()
        print(f"[Self-Test] Home state -> rad={np.round(rad0, 3)} | deg={np.round(deg0, 1)} | pots={pots0}")
        step_rad = arm.send_joint_radians(test_rad, rate_limit=True)
        print(f"[Self-Test] Rate-limited 1-step move -> rad={np.round(step_rad, 3)} (delta clamped safely!)")
        arm.set_mode("teleop")
        rad_t, deg_t, pots_t = arm.read_state()
        print(f"[Self-Test] Teleop read -> rad={np.round(rad_t, 3)} | deg={np.round(deg_t, 1)} | pots={pots_t}")
        arm.set_mode("serial")
        arm.go_home()
        print("[Self-Test] Returned safely to HOME. All checks PASSED!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adeept 4-DOF USB Serial Interface & Calibration Tool.")
    parser.add_argument("--port", type=str, default=None, help="COM port (e.g. COM7). Auto-detects if omitted.")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--calibrate", action="store_true", help="Launch interactive 4-servo calibration wizard.")
    parser.add_argument("--mock", action="store_true", help="Run without physical Arduino plugged in.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.calibrate:
        with AdeeptArmInterface(port=args.port, calibration=ArmCalibration(args.calibration), mock=args.mock) as arm:
            run_calibration_wizard(arm)
    else:
        run_self_test(port=args.port, mock=args.mock)
