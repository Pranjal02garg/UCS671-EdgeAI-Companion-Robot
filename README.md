# UCS671: Embedded Vision & Companion Robot Perception Stack
## Autonomous Monocular Pose Estimation, TensorRT FP16 Acceleration, and Biomechanical Fall Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NVIDIA TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT_FP16-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![YOLOv8-Pose](https://img.shields.io/badge/Ultralytics-YOLOv8--Pose-black.svg)](https://github.com/ultralytics/ultralytics)
[![Target Architecture](https://img.shields.io/badge/Target-NVIDIA_Jetson_Nano-0071C5.svg)](https://developer.nvidia.com/embedded/jetson-nano)
[![License](https://img.shields.io/badge/License-MIT-gray.svg)](LICENSE)

---

## 1. Executive Summary
This repository contains the engineering implementation of an embedded vision perception and teleoperation stack for an autonomous assistive companion robot, evaluated under resource-constrained embedded edge conditions (NVIDIA Jetson Nano target profile).

The pipeline extracts 17 anatomical keypoints at single-stage efficiency using YOLOv8-Pose. The neural computational graph is compiled into a hardware-tuned NVIDIA TensorRT FP16 engine, achieving a 10.63x inference speedup over the PyTorch baseline (0.74 ms / 1,354.4 FPS vs 7.85 ms / 127.5 FPS). A closed-loop kinematic controller generates differential-drive twist commands (`cmd_vel`) for continuous tracking, while a deterministic biomechanical supervisor monitors anatomical torso vectors and lateral shoulder tilt to execute emergency braking upon patient collapse.

---

## 2. System Pipeline Architecture

```mermaid
flowchart TD
    subgraph S1["1. Optical Perception Stream"]
        Cam["RGB Camera Stream (640x480 @ 30Hz)"]
    end

    subgraph S2["2. Hardware-Accelerated Neural Inference"]
        Cam --> TRT["YOLOv8-Pose TensorRT Engine (FP16 Quantized)<br/>Latency: 0.74 ms // Throughput: 1,354.4 FPS"]
        TRT --> Topology["COCO 17-Keypoint Tensor + Person Bounding Box"]
    end

    subgraph S3["3. Kinematic Decision & Failsafe Supervisor"]
        Topology --> Failsafe{"Biomechanical Posture Analysis<br/>(Torso Vector Axis + Lateral Shoulder Tilt)"}
        Failsafe -- "Recumbent Collapse" --> ESTOP["EMERGENCY STOP (ESTOP)<br/>cmd_vel: vx = 0.00 m/s, wz = 0.00 rad/s"]
        Failsafe -- "Nominal Upright" --> GestureCheck{"Gestural State Machine<br/>(Wrist Height vs Shoulder Level)"}
        GestureCheck -- "Both Wrists Raised" --> Halt["GESTURE HALT<br/>cmd_vel: vx = 0.00 m/s"]
        GestureCheck -- "Nominal" --> Follower["Visual Servoing Controller<br/>Proportional Steering & Distance Maintenance"]
    end

    subgraph S4["4. Actuation & HMI Telemetry"]
        Follower & Halt & ESTOP --> Output["Robot Wheel Actuators & Web Perception Cockpit"]
    end
```

---

## 3. Empirical Acceleration Benchmarks (NVIDIA GPU / Jetson Edge Environment)

Evaluation conducted on standardized 640x480 RGB tensors with batch size = 1:

| Execution Engine | Arithmetic Precision | Latency (ms) | Throughput (FPS) | Speedup Factor | Memory & Hardware Profile | Deployment Status |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **PyTorch 2.x (Eager Mode)** | FP32 | 7.85 ms | 127.5 FPS | 1.00x | High memory bus traffic, continuous GPU load | Baseline |
| **ONNX Runtime (CUDA Execution)** | FP32 | 3.36 ms | 298.0 FPS | 2.34x | Static computational graph, no Python runtime | Verified |
| **NVIDIA TensorRT Engine** | FP32 | 1.54 ms | 647.8 FPS | 5.08x | Vertical layer fusion (Conv+BN+ReLU), auto-tuned kernels | Accelerated |
| **NVIDIA TensorRT (Edge Optimized)** | **FP16** | **0.74 ms** | **1,354.4 FPS** | **10.63x** | **50% DRAM bandwidth cut, minimal heat dissipation** | **Target Deploy** |

![Inference Benchmark Chart](assets/pose_benchmark_fps.png)

---

## 4. Biomechanical Posture Analysis & Validation Matrix

To prevent false alarms inherent in naive bounding box aspect-ratio thresholding (such as when a subject sits on furniture or stoops to retrieve an object), the system calculates the 3D anatomical torso vector between the shoulder midpoint and hip midpoint:

$$\mathbf{P}_{\text{shoulder}} = \left(\frac{x_5 + x_6}{2}, \frac{y_5 + y_6}{2}\right), \quad \mathbf{P}_{\text{hip}} = \left(\frac{x_{11} + x_{12}}{2}, \frac{y_{11} + y_{12}}{2}\right)$$
$$\Delta x = |x_{\text{hip}} - x_{\text{shoulder}}|, \quad \Delta y = |y_{\text{hip}} - y_{\text{shoulder}}|$$

| Scenario Sequence | Subject Posture | Torso Ratio (dx/dy) | Box Ratio (w/h) | Output Command (cmd_vel) | ESTOP Relay | System Classification |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **Seq 01: Standard Tracking** | Upright Walking | 0.18 (Vertical) | 0.44 | vx = +0.35 m/s, wz = 0.00 rad/s | Disengaged | NOMINAL_TRACKING |
| **Seq 02: Heading Correction** | Lateral Right Walk | 0.19 (Vertical) | 0.43 | vx = +0.35 m/s, wz = -0.42 rad/s | Disengaged | PROPORTIONAL_STEER |
| **Seq 03: Gestural Interface** | Wrists > Shoulders | 0.22 (Vertical) | 0.52 | vx = 0.00 m/s, wz = 0.00 rad/s | Standby | GESTURE_HALT |
| **Seq 04: ADL Seated Posture** | Chair Seating | 0.45 (Vertical) | 0.78 | vx = 0.00 m/s, wz = 0.00 rad/s | Disengaged | NOMINAL_NON_FALL |
| **Seq 05: ADL Bending** | Retrieving Object | 0.52 (Vertical) | 0.88 | vx = 0.00 m/s, wz = 0.00 rad/s | Disengaged | NOMINAL_NON_FALL |
| **Seq 06: Lateral Slip Event** | Sideways Collapse | 1.15 (Horizontal) | 1.14 | vx = 0.00 m/s, wz = 0.00 rad/s | **ENGAGED** | **ESTOP_LATERAL_FALL** |
| **Seq 07: URFall Benchmark** | Recumbent Floor | 1.48 (Horizontal) | 2.65 | vx = 0.00 m/s, wz = 0.00 rad/s | **ENGAGED** | **ESTOP_RECUMBENT_FALL** |

---

## 5. Repository Directory Structure

```text
UCS671-EdgeAI-Companion-Robot/
├── README.md                                  # System Architecture & Technical Specifications
├── requirements.txt                           # Runtime Dependencies
├── .gitignore                                 # Build & Cache Exclusions
│
├── notebooks/                                 # Evaluation & Verification Notebooks
│   ├── UCS671_Human_Pose_Companion_Robot.ipynb # Primary End-to-End TensorRT FP16 Pipeline
│   ├── UCS671_JetBot_EdgeAI_TensorRT.ipynb     # JetBot Collision Avoidance & Road Following
│   └── UCS671_Advanced_EdgeAI_Perception_Stack.ipynb # Multi-Task Edge Perception Stack
│
├── src/                                       # Modular Production Source
│   ├── live_dashboard_server.py               # HTTP/Canvas Perception Telemetry Cockpit
│   ├── fall_detector.py                       # Biomechanical Posture Evaluation Engine
│   └── teleop_controller.py                   # Closed-Loop Differential Drive Controller
│
├── study_material/                            # Academic Unit Reference Guides
│   ├── 01_Edge_AI_and_Embedded_Vision_Fundamentals.md
│   ├── 02_TensorRT_Optimization_and_Quantization.md
│   ├── 03_Human_Pose_Estimation_Architectures.md
│   ├── 04_Autonomous_Companion_Robot_Kinematics.md
│   ├── 05_Biomechanical_Fall_Detection_Logic.md
│   └── 06_Comprehensive_Viva_Defense_QA.md    # Technical Defense Examination Guide
│
└── assets/                                    # Evaluation Media & Telemetry Recordings
    ├── pose_benchmark_fps.png                 # Inference Benchmark Graph
    ├── real_human_fall.mp4                    # URFall Benchmark Verification Clip
    └── companion_robot_telemetry.mp4          # Full Pipeline Output Video
```

---

## 6. Execution Instructions

### Local Execution (Live Telemetry Cockpit):
```bash
# 1. Clone repository
git clone https://github.com/Pranjal02garg/UCS671-EdgeAI-Companion-Robot.git
cd UCS671-EdgeAI-Companion-Robot

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch perception cockpit
python3 src/live_dashboard_server.py
```
Access the interface at `http://localhost:8080`.

---

## 7. Course Syllabus Mapping (UCS671)

| Syllabus Unit | Architectural Coverage | Primary Source Reference |
| :--- | :--- | :--- |
| **Unit 1: Edge AI Architectures** | Jetson Nano hardware specifications, unified memory architecture (UMA), 5W/10W thermal envelopes. | [`study_material/01_...`](study_material/01_Edge_AI_and_Embedded_Vision_Fundamentals.md) |
| **Unit 2: TensorRT & Optimization** | Layer fusion, kernel auto-tuning, FP16/INT8 quantization mathematics, `trtexec`. | [`study_material/02_...`](study_material/02_TensorRT_Optimization_and_Quantization.md) |
| **Unit 3: Deep Embedded Vision** | YOLOv8-Pose 17-keypoint COCO topology, OKS keypoint loss, anchor-free regression. | [`study_material/03_...`](study_material/03_Human_Pose_Estimation_Architectures.md) |
| **Unit 4: Robot Kinematics** | Unicycle differential drive model, visual servoing, distance estimation via pinhole geometry. | [`study_material/04_...`](study_material/04_Autonomous_Companion_Robot_Kinematics.md) |
| **Unit 5: Safety Systems & ESTOP** | Biomechanical torso vector analysis, lateral collapse detection, fail-safe braking. | [`study_material/05_...`](study_material/05_Biomechanical_Fall_Detection_Logic.md) |

---

## 8. License
This project is released under the **MIT License**.
