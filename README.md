# 4-DOF Robotic Arm — Vision-Language-Action (VLA) Color Sorting

An end-to-end robotics and embodied AI system featuring a **MuJoCo digital twin**, **Vision-Language-Action (VLA)** policy training, and real-world deployment on an **Adeept 4-DOF Robotic Arm** for language-conditioned color sorting (*pick the red cube into the red box; pick the blue cube into the blue box*) using an external USB webcam.

---

## Overview

- **Task:** Language-conditioned pick-and-place color sorting from RGB camera input and natural-language prompts.
- **Simulation:** Kinematic and visual digital twin of the 4-DOF arm built in **MuJoCo** and wrapped with the **Gymnasium** API, including an analytical IK expert for automated demonstration generation and a state-based RL reaching baseline.
- **VLA Policy Stack:**
  - **SmolVLA (~450M, Hugging Face `lerobot`):** Primary trainable policy using continuous flow-matching action chunks over 4-DOF joint actions, running inference and fine-tuning locally on a 12 GB GPU.
  - **OpenVLA-7B (4-bit NF4):** Comparative study contrasting autoregressive discrete action tokenization against continuous flow-matching action experts.
- **Hardware Deployment:** Closed-loop USB Serial control of the physical 4-DOF arm paired with live OpenCV webcam observations and onboard potentiometer teleoperation for real-world demonstration collection.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sim["MuJoCo Digital Twin"]
        ENV["4-DOF Arm + Cubes/Bins<br/>(Gymnasium Env)"]
        IK["Scripted IK Expert /<br/>RL Baseline"]
        ENV --> IK
    end

    subgraph Data["LeRobotDataset Pipeline"]
        DS["Synchronized Episodes<br/>(RGB Frames + 4-DoF State +<br/>Actions + Language Prompt)"]
    end

    subgraph VLA["VLA Models"]
        SMOL["SmolVLA (~450M)<br/>Flow-Matching Action Chunks"]
        OPEN["OpenVLA-7B (4-bit NF4)<br/>Discrete Action Tokens"]
    end

    subgraph Real["Physical Hardware"]
        CAM["USB Webcam<br/>(RGB Observation)"]
        BOARD["Adeept Arm Drive Board<br/>(Arduino UNO / USB Serial)"]
        POTS["Onboard Potentiometers<br/>(A0–A3 Teleop)"]
        ARM["4-DOF Acrylic Arm<br/>(AD002 Micro Servos)"]
        POTS --> BOARD --> ARM
    end

    IK -->|"Sim Demonstrations"| DS
    POTS -.->|"Real Teleop Demonstrations"| DS
    CAM -.-> DS
    DS --> SMOL
    DS -.-> OPEN
    SMOL -->|"Closed-Loop Joint Actions"| BOARD
    CAM -->|"Live RGB"| SMOL
```

---

## Requirements

### Hardware Requirements
| Component | Specification | Notes |
|---|---|---|
| **Robot Manipulator** | Adeept 4-DOF Acrylic Robotic Arm | Parallel-linkage acrylic frame, square bearing turntable base, geared 2-finger claw gripper. |
| **Controller Board** | Adeept Arm Drive Board | Arduino UNO–compatible ATmega328P MCU, Micro USB serial interface, I2C OLED header, 5× onboard potentiometer knobs (`A0, A1, A2, A3, A6`). |
| **Actuators** | 4× Adeept AD002 Micro Servos | 3-wire open-loop PWM servos connected to `D9`, `D6`, `D5`, `D3` (no joint encoders; state tracks rate-limited commanded joint angles). |
| **Power Supply** | 2× 18650 Li-ion Batteries (`Vin` 6–24 V) | Powers the servo rail via the drive board switch. |
| **Camera** | External USB Webcam | Fixed overhead/angled workspace view (OpenCV compatible). |
| **Host GPU** | NVIDIA GPU with ≥12 GB VRAM | Developed on **RTX 5070 Ti Laptop GPU (12 GB, Blackwell `sm_120`)**. |

### Software Requirements
- **OS:** Windows 11 (native) or Linux
- **Python:** 3.12+ managed with [`uv`](https://docs.astral.sh/uv/)
- **Deep Learning:** PyTorch with **CUDA 12.8+ (`cu128`)** *(required for NVIDIA Blackwell `sm_120` GPUs; `cu124` wheels do not include `sm_120` kernels)*
- **Simulation & RL:** `mujoco`, `gymnasium`, `stable-baselines3`
- **VLA & Datasets:** Hugging Face `lerobot` (SmolVLA extras), `transformers`, `bitsandbytes` (for OpenVLA-7B 4-bit evaluation)
- **Hardware Bridge:** `opencv-python`, `pyserial`, Arduino IDE (for flashing the Adeept Arm Drive Board)

---

## Repository Structure

```text
4-DOF-ROBOTIC-ARM-/
├── README.md
├── pyproject.toml              # Python environment & dependencies (uv)
├── sim/
│   ├── assets/                 # MuJoCo MJCF XML model (4-DOF arm, cubes, bins, camera)
│   └── env.py                  # Gymnasium color-sorting environment
├── rl/
│   └── train_reach.py          # State-based RL reaching baseline (SAC/PPO)
├── data/
│   ├── scripted_expert.py      # Analytical/IK color-sorting expert in MuJoCo
│   └── collect_dataset.py      # LeRobotDataset episode recorder
├── vla/
│   ├── train_smolvla.py        # SmolVLA fine-tuning script (12 GB VRAM config)
│   ├── eval_sim.py             # Closed-loop language-conditioned sim evaluation
│   └── openvla_study.py        # OpenVLA-7B (4-bit NF4) inference & tokenization benchmark
└── hardware/
    ├── firmware/               # Arduino serial control & potentiometer teleop firmware
    ├── arm_interface.py        # Python USB Serial rate-limited joint controller
    ├── teleop_record.py        # Real-world webcam + potentiometer episode recorder
    └── deploy_vla.py           # Closed-loop SmolVLA deployment on the physical arm
```

---

## References

- [Hugging Face LeRobot](https://github.com/huggingface/lerobot) — Robotics datasets, policies, and **SmolVLA**
- [OpenVLA](https://github.com/openvla/openvla) — Open-source 7B Vision-Language-Action model
- [MuJoCo](https://mujoco.org/) — Physics engine for robotic manipulation simulation
- [Gymnasium](https://gymnasium.farama.org/) — Standard RL and robotics environment interface
