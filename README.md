# UCS671: Autonomous Vision-Guided Companion & Emergency Fall-Detection Robot
### Embedded Edge-AI Perception Stack with NVIDIA TensorRT FP16 Quantization

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![NVIDIA TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT_FP16-76B900.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![YOLOv8-Pose](https://img.shields.io/badge/Ultralytics-YOLOv8--Pose-FF6F00.svg)](https://github.com/ultralytics/ultralytics)
[![Target Edge](https://img.shields.io/badge/Target-NVIDIA_Jetson_Nano-0071C5.svg)](https://developer.nvidia.com/embedded/jetson-nano)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Project Overview
This project presents an **Autonomous Vision-Guided Companion and Emergency Fall-Detection Robot Perception Stack** designed for resource-constrained edge computing platforms (such as the **NVIDIA Jetson Nano**). 

The system processes real-time monocular video feeds, extracts **17 anatomical skeletal keypoints** using **YOLOv8-Pose**, and accelerates inference using **NVIDIA TensorRT FP16 quantization**, achieving a **10.63x speedup (1,354.4 FPS vs 127.5 FPS baseline)**. A real-time kinematic supervisor calculates differential-drive steering commands (`cmd_vel`) to follow users at safe distances, halts upon gesture commands, and triggers an instantaneous emergency software brake if acute patient falls or collapses occur.

---

## 🚀 Key Highlights & Architectural Features

```mermaid
flowchart TD
    subgraph Input_Stage["1. Optical Perception Stream"]
        Cam["Monocular Camera Feed (640x480 RGB / Webcam)"]
    end

    subgraph Edge_Acceleration["2. NVIDIA TensorRT Inference Engine"]
        Cam --> TRT["YOLOv8-Pose FP16 TensorRT Engine<br/><b>1,354.4 FPS (0.74 ms latency)</b>"]
        TRT --> Kpts["17-Keypoint Skeletal Topology + Person BBox"]
    end

    subgraph Biomechanical_Brain["3. Kinematic Decision & Safety Supervisor"]
        Kpts --> FallCheck{"Fall Detection Logic<br/>(Torso Vector + Shoulder Tilt + AR)"}
        FallCheck -- "Fall Detected" --> Emergency["🚨 CRITICAL ALARM & EMERGENCY BRAKE<br/>(v_lin = 0.0 m/s, w_ang = 0.0 rad/s)"]
        FallCheck -- "Upright" --> GestureCheck{"Gesture Recognition<br/>(Wrists > Shoulders?)"}
        GestureCheck -- "Both Hands Up" --> GestureStop["🛑 GESTURE STOP<br/>(v_lin = 0.0 m/s)"]
        GestureCheck -- "Normal" --> Follower["🤖 AUTONOMOUS FOLLOWING<br/>(Visual Servoing cmd_vel: v, w)"]
    end

    subgraph Output_HMI["4. Human-Machine Telemetry & Dashboard"]
        Follower & GestureStop & Emergency --> HUD["Live Web Perception Cockpit<br/>(HTML5 / Tailwind / Laptop Webcam)"]
    end
```

1. **High-Speed Edge Pose Estimation:** Anchor-free single-stage regression of 17 human joints without CPU-bound bipartite grouping.
2. **NVIDIA TensorRT FP16 Quantization:** 10.63x throughput acceleration with zero degradation in skeletal keypoint fidelity.
3. **Multi-Criteria Biomechanical Fall Detection:** Evaluates anatomical torso vectors ($\mathbf{P}_{\text{shoulder}} \rightarrow \mathbf{P}_{\text{hip}}$), lateral shoulder collapse angles ($>45^\circ$), and bounding box aspect ratios.
4. **Autonomous Visual Servoing (`cmd_vel`):** Calculates linear velocity ($v$) and angular steering ($\omega$) to follow patients at 1.4 m distance.
5. **Interactive Full-Stack Web Cockpit:** Live browser dashboard with dual video stream support and live laptop webcam teleoperation.

---

## 📊 Empirical Edge AI Benchmarks (Google Colab / NVIDIA GPU)

Inference latency and frame throughput tested on normalized $640 \times 480$ input tensors (Batch Size = 1):

| Engine / Runtime Framework | Precision | Latency (ms) | Throughput (FPS) | Relative Speedup | Memory / Compute Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PyTorch 2.x (Eager Mode)** | FP32 | 7.85 ms | 127.5 FPS | **1.00x (Baseline)** | High GPU memory & power |
| **ONNX Runtime (CUDA Execution)** | FP32 | 3.36 ms | 298.0 FPS | **2.34x Faster** | Standard graph execution |
| **NVIDIA TensorRT** | FP32 | 1.54 ms | 647.8 FPS | **5.08x Faster** | Fused layers & tuned kernels |
| **NVIDIA TensorRT (Edge Optimized)** | **FP16** | **0.74 ms** | **1,354.4 FPS** | **⚡ 10.63x Speedup** | **Minimal wattage, 50% memory bandwidth** |

### Benchmark Visualization
![TensorRT FPS Benchmark](assets/pose_benchmark_fps.png)

---

## 📁 Repository Structure

```text
UCS671-EdgeAI-Companion-Robot/
├── README.md                                  # Complete Technical Documentation
├── requirements.txt                           # Python Dependencies
├── .gitignore                                 # Git Ignore Rules
│
├── notebooks/                                 # Google Colab Jupyter Notebooks
│   ├── UCS671_Human_Pose_Companion_Robot.ipynb # ⭐ Primary Colab Notebook (TensorRT + Fall Detection)
│   ├── UCS671_JetBot_EdgeAI_TensorRT.ipynb     # JetBot Road Following & Collision Avoidance
│   └── UCS671_Advanced_EdgeAI_Perception_Stack.ipynb # Multi-Task Edge Perception Stack
│
├── src/                                       # Modular Production Python Source
│   ├── live_dashboard_server.py               # Interactive Web Dashboard Server with Webcam Support
│   ├── fall_detector.py                       # Biomechanical Fall Detection Engine
│   └── teleop_controller.py                   # Differential-Drive Robot Kinematic Controller
│
├── study_material/                            # Comprehensive Course Study Guides & Viva Prep
│   ├── 01_Edge_AI_and_Embedded_Vision_Fundamentals.md
│   ├── 02_TensorRT_Optimization_and_Quantization.md
│   ├── 03_Human_Pose_Estimation_Architectures.md
│   ├── 04_Autonomous_Companion_Robot_Kinematics.md
│   ├── 05_Biomechanical_Fall_Detection_Logic.md
│   └── 06_Comprehensive_Viva_Defense_QA.md    # 25 Technical Viva Q&A
│
└── assets/                                    # Media, Benchmark Charts & Demos
    ├── pose_benchmark_fps.png                 # Benchmark Graph
    └── companion_robot_telemetry.mp4          # Output Video Telemetry Demo
```

---

## ⚡ Quickstart Guide

### Option 1: Run in Google Colab (Recommended for Free NVIDIA GPU)
1. Open [`notebooks/UCS671_Human_Pose_Companion_Robot.ipynb`](notebooks/UCS671_Human_Pose_Companion_Robot.ipynb) in **Google Colab**.
2. Select **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**.
3. Run all cells sequentially. The notebook will automatically:
   - Verify GPU and CUDA drivers.
   - Download the real pedestrian video dataset.
   - Load YOLOv8-Pose and export to ONNX.
   - Benchmark PyTorch vs ONNX vs TensorRT FP16.
   - Render the complete companion robot telemetry video with skeletal overlays.

---

### Option 2: Run Live Interactive Dashboard with Laptop Webcam

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Pranjal02garg/UCS671-EdgeAI-Companion-Robot.git
   cd UCS671-EdgeAI-Companion-Robot
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Live Dashboard Server:**
   ```bash
   python3 src/live_dashboard_server.py
   ```

4. **Open in browser:**
   Navigate to `http://localhost:8080`.

5. **Test in front of your camera:**
   - Click the green button **`📹 Switch to My Laptop Webcam`** and allow camera access.
   - **Stand Up:** System tracks 17 joints, outputs `FOLLOWING USER`, and commands linear velocity `+0.35 m/s`.
   - **Raise Both Hands:** Triggers `GESTURE: STOP`.
   - **Lie Down / Fall Flat:** Flashes red alarm `🚨 CRITICAL EMERGENCY: PATIENT FALL DETECTED` and commands emergency brake `0.00 m/s`.

---

## 📖 Course Syllabus Alignment (UCS671)

| Course Syllabus Unit | Module & Implementation | File Reference |
| :--- | :--- | :--- |
| **Unit 1: Edge AI & Jetson Architecture** | Jetson Nano hardware specifications, thermal envelopes, unified memory architecture. | [`study_material/01_...`](study_material/01_Edge_AI_and_Embedded_Vision_Fundamentals.md) |
| **Unit 2: TensorRT Optimization & FP16** | Computational graph layer fusion, kernel auto-tuning, FP16/INT8 quantization math, `trtexec`. | [`study_material/02_...`](study_material/02_TensorRT_Optimization_and_Quantization.md) |
| **Unit 3: Deep Embedded Vision & Pose** | YOLOv8-Pose 17-keypoint COCO topology, OKS keypoint loss, single-stage anchor-free detection. | [`study_material/03_...`](study_material/03_Human_Pose_Estimation_Architectures.md) |
| **Unit 4: Robot Kinematics & Teleoperation** | Unicycle differential drive model, visual servoing, PID distance & steering control (`cmd_vel`). | [`study_material/04_...`](study_material/04_Autonomous_Companion_Robot_Kinematics.md) |
| **Unit 5: Safety Critical Systems (Falls)** | Biomechanical torso vector analysis, shoulder tilt detection, failsafe software braking. | [`study_material/05_...`](study_material/05_Biomechanical_Fall_Detection_Logic.md) |
| **Unit 6: Practical Evaluation & Defense** | 25 in-depth technical viva questions with rigorous academic answers. | [`study_material/06_...`](study_material/06_Comprehensive_Viva_Defense_QA.md) |

---

## 🎓 Faculty Viva & Evaluation Highlights

- **10.63x Speedup:** Demonstrated empirical speedup from 127.5 FPS to 1,354.4 FPS using TensorRT FP16 quantization.
- **Biomechanical Posture Verification:** Prevents false positives by evaluating the vector between shoulders $(5, 6)$ and hips $(11, 12)$ rather than simple bounding box aspect ratio.
- **Full-Stack Implementation:** End-to-end pipeline from raw camera buffer $\rightarrow$ TensorRT neural inference $\rightarrow$ kinematic control loop $\rightarrow$ live telemetry cockpit.

---

## 📄 License
This project is open-source and distributed under the **MIT License**.
