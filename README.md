# 4-DOF Robotic Arm — Vision-Language-Action (VLA) Color Sorting

An end-to-end robotics and embodied AI project to build a **MuJoCo digital twin**, explore **RL vs. Imitation Learning**, train a **Vision-Language-Action (VLA)** policy, and deploy it on a physical **Adeept 4-DOF Robotic Arm** to perform language-conditioned color sorting (*pick the red cube into the red box; pick the blue cube into the blue box*) using an external USB webcam.

> **Project Sprint:** December 5 – December 31, 2026
> **Compute Target:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM, Blackwell `sm_120`)

---

## 1. Project Objectives

1. **Simulation & Physics (`MuJoCo` + `Gymnasium`):** Build a kinematic and visual digital twin of the 4-DOF arm with randomized red/blue cubes, sorting bins, and a virtual camera matching the real webcam perspective.
2. **RL Policy Foundations:** Train a lightweight state-based RL policy (SAC/PPO) on a reaching sub-task to build intuition for rewards, exploration, and why visuomotor manipulation relies heavily on imitation learning.
3. **VLA Architecture & Fine-Tuning (`SmolVLA` + `OpenVLA`):**
   - **Primary Trainable Policy — SmolVLA (~450M via Hugging Face `lerobot`):** Fine-tune a flow-matching VLA on 4-DOF joint-space demonstrations locally on 12 GB VRAM.
   - **Comparative Study — OpenVLA-7B (4-bit NF4):** Benchmark and dissect an autoregressive discrete-token VLA against SmolVLA's continuous flow-matching action expert.
4. **Sim-to-Real Deployment:** Bridge the trained policy to the physical Adeept 4-DOF arm over USB Serial + OpenCV webcam, using onboard potentiometer teleoperation to collect real-world fine-tuning demonstrations.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Sim["MuJoCo Digital Twin (Weeks 1–2)"]
        ENV["4-DOF Arm + Cubes/Bins<br/>(Gymnasium Env)"]
        IK["Scripted IK Expert /<br/>RL Policy Lab"]
        ENV --> IK
    end

    subgraph Data["LeRobotDataset Pipeline"]
        DS["Synchronized Episodes<br/>(RGB Frames + 4-DoF State +<br/>Actions + Language Prompt)"]
    end

    subgraph VLA["VLA Training & Comparison (Week 3, RTX 5070 Ti 12GB)"]
        SMOL["SmolVLA (~450M)<br/>Flow-Matching Action Chunks<br/>(Primary Policy)"]
        OPEN["OpenVLA-7B (4-bit NF4)<br/>Discrete Action Tokens<br/>(Architecture Study)"]
    end

    subgraph Real["Physical Hardware (Week 4)"]
        CAM["USB Webcam<br/>(RGB Observation)"]
        BOARD["Adeept Arm Drive Board<br/>(Arduino UNO / USB Serial)"]
        POTS["Onboard Potentiometers<br/>(A0–A3 Hardware Teleop)"]
        ARM["4-DOF Acrylic Arm<br/>(AD002 Micro Servos)"]
        POTS --> BOARD --> ARM
    end

    IK -->|"150–300 Sim Episodes"| DS
    POTS -.->|"30–50 Real Teleop Episodes"| DS
    CAM -.-> DS
    DS --> SMOL
    DS -.-> OPEN
    SMOL -->|"Closed-Loop Joint Actions"| BOARD
    CAM -->|"Live RGB"| SMOL
```

---

## 3. Hardware Specifications

Extracted from the Adeept hardware manuals (`_2 Packing List.pdf` and `_3 Introduction of Adeept Arm Drive Board .pdf`):

| Component | Specification | Engineering Note |
|---|---|---|
| **Robot Kit** | Adeept 4-DOF Acrylic Robotic Arm | Parallel-linkage acrylic frame, square bearing turntable base, geared 2-finger claw gripper (`A16`/`A17`). |
| **Controller Board** | Adeept Arm Drive Board | Arduino UNO–compatible MCU (ATmega328P), programmed via Arduino IDE, **Micro USB** serial interface, onboard I2C OLED header. |
| **Power Supply** | 2× 18650 Li-ion cells (`Vin` 6–24 V) | Dedicated power switch and regulator for servo rail. |
| **Actuators** | Adeept **AD002 Micro Servos** (3-wire PWM) | Standard **open-loop** hobby servos (no encoder angle readback). Servo headers: `D9 (Servo1)`, `D6 (Servo2)`, `D5 (Servo3)`, `D3 (Servo4)` (+ optional `D11`/`D10`). |
| **Teleop Controls** | 5× Onboard Potentiometer Knobs (`A0, A1, A2, A3, A6`) | Built-in analog knobs on the drive board — repurposed as a low-cost hardware teleoperation console streaming joint commands to Python over USB Serial. |
| **Vision** | External USB Webcam | Fixed overhead/angled RGB view capturing workspace, cubes, and sorting bins. |
| **Compute** | RTX 5070 Ti Laptop GPU (12 GB VRAM) | Blackwell (`sm_120`); requires PyTorch built for **CUDA 12.8+ (`cu128`)**. |

### Key Hardware Constraints & Design Choices
- **Open-Loop Servos (No Joint Encoders):** Because AD002 micro servos do not report real-time joint angles back to the MCU, `observation.state` tracks rate-limited commanded joint positions. The MuJoCo model mirrors this using position-controlled actuators with realistic velocity limits so sim and real dynamics stay aligned.
- **Why SmolVLA Primary + OpenVLA Study:**
  - **OpenVLA-7B** is pretrained on 7-DoF end-effector delta poses (`dx, dy, dz, droll, dpitch, dyaw, gripper`) and requires 4-bit quantization + QLoRA just to fit in 12 GB VRAM.
  - **SmolVLA (~450M)** natively supports arbitrary **4-DOF joint-space actions**, runs inference in **~2 GB VRAM** (leaving headroom for MuJoCo rendering), and fine-tunes cleanly in **~9–11 GB VRAM** on the RTX 5070 Ti.

---

## 4. Planned Repository Structure

```text
4-DOF-ROBOTIC-ARM-/
├── README.md
├── pyproject.toml              # uv environment (PyTorch cu128, MuJoCo, Gymnasium, LeRobot)
├── docs/
│   ├── manuals/                # Adeept hardware manuals & wiring references
│   └── notes/                  # Learning logs (kinematics, RL vs IL, Flow Matching, OpenVLA)
├── sim/
│   ├── assets/                 # MuJoCo MJCF XML model of the 4-DOF arm + cubes/bins
│   └── env.py                  # Gymnasium color-sorting environment
├── rl/
│   └── train_reach.py          # State-based RL baseline (SAC/PPO) on 4-DOF reaching
├── data/
│   ├── scripted_expert.py      # Analytical/IK color-sorting expert in MuJoCo
│   └── collect_dataset.py      # Records episodes into Hugging Face LeRobotDataset format
├── vla/
│   ├── train_smolvla.py        # SmolVLA fine-tuning entrypoint (RTX 5070 Ti 12GB config)
│   ├── eval_sim.py             # Closed-loop language-conditioned evaluation in MuJoCo
│   └── openvla_study.py        # OpenVLA-7B (4-bit NF4) tokenization & inference benchmark
└── hardware/
    ├── firmware/               # Arduino sketch (serial protocol + potentiometer teleop stream)
    ├── arm_interface.py        # Python USB Serial driver + rate-limited joint controller
    ├── teleop_record.py        # Real-world webcam + potentiometer LeRobot episode recorder
    └── deploy_vla.py           # Closed-loop SmolVLA inference on the physical 4-DOF arm
```

---

## 5. Four-Week Execution Roadmap (Dec 2026)

### Week 1 (Dec 5 – Dec 11): Environment & MuJoCo 4-DOF Digital Twin
- [ ] Set up isolated `uv` environment with Blackwell-compatible PyTorch (`cu128`, `sm_120` verified) + `mujoco` + `gymnasium` + `lerobot`.
- [ ] Measure/document physical link lengths, servo directions, and joint limits of the Adeept 4-DOF arm.
- [ ] Build the MuJoCo MJCF model (`4-DOF arm`, red/blue cubes, red/blue bins, fixed RGB camera).
- [ ] Wrap the scene in a standard `Gymnasium` environment and verify FK/IK control + live camera rendering.

### Week 2 (Dec 12 – Dec 18): RL Foundations & Automated Dataset Factory
- [ ] Train a state-based RL policy (SAC/PPO via Stable-Baselines3) on a 4-DOF cube-reaching task to understand reward shaping and RL sample complexity.
- [ ] Build an IK/scripted expert that achieves >95% pick-and-sort success across randomized cube positions.
- [ ] Generate **150–300 labeled simulation episodes** with language prompts (`"pick the red cube and place it in the red box"`, `"pick the blue cube and place it in the blue box"`) in `LeRobotDataset` format.

### Week 3 (Dec 19 – Dec 25): VLA Deep Dive — SmolVLA Training & OpenVLA Study
- [ ] Overfit sanity test on 1–5 episodes, then fine-tune **SmolVLA** on the full simulation dataset.
- [ ] Run closed-loop MuJoCo evaluations on unseen cube layouts; log success rate, control frequency (Hz), and VRAM usage.
- [ ] Run the **OpenVLA-7B (4-bit NF4)** comparison lab to inspect action tokenization, vision-language fusion, and latency trade-offs vs. SmolVLA.

### Week 4 (Dec 26 – Dec 31): Real-World Hardware Bridge & Deployment
- [ ] Flash Arduino serial + potentiometer streaming firmware to the Adeept Arm Drive Board and verify safe joint limits in Python.
- [ ] Collect **30–50 real-world demonstrations** with the USB webcam and onboard potentiometer knobs.
- [ ] Fine-tune SmolVLA on real demonstrations and run live closed-loop red/blue cube sorting on the physical arm.
- [ ] Document final results, failure modes, and demo videos.

---

## 6. Environment Notes (RTX 5070 Ti / Blackwell)

> **Important:** Standard `cu124` PyTorch wheels do not include `sm_120` kernels for RTX 50-series GPUs. This repository uses `uv` with **CUDA 12.8+ (`cu128`)** PyTorch wheels. Full setup instructions and `pyproject.toml` will be added in Week 1.

---

## 7. References & Frameworks

- [Hugging Face LeRobot](https://github.com/huggingface/lerobot) — Robotics datasets, policies, and **SmolVLA**
- [OpenVLA](https://github.com/openvla/openvla) — Open-source 7B Vision-Language-Action model
- [MuJoCo](https://mujoco.org/) — Physics engine for robotic manipulation simulation
- [Gymnasium](https://gymnasium.farama.org/) — Standard RL & robotics environment API
