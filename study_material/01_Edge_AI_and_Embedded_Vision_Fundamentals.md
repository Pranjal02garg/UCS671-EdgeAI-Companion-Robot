# Unit 1: Foundations of Edge AI & Embedded Vision

## 1. Edge Computing vs. Cloud Computing in Autonomous Robotics
In safety-critical robotics (e.g., companion care robots, assistive exoskeletons, autonomous vehicles), processing perception streams on remote cloud servers introduces severe drawbacks:
- **Unbounded Network Latency:** Cloud round-trip latency ($\Delta t_{RTT}$) fluctuates between 40 ms to 300+ ms depending on wireless network congestion, jitter, and packet drop. For a robot moving at $v = 1.0\text{ m/s}$, a 200 ms latency window translates to 20 cm of blind motion before obstacle braking.
- **Intermittent Connectivity:** Healthcare facilities and home environments often have Wi-Fi dead zones. Loss of carrier signal must never incapacitate life-critical emergency fall detection.
- **Privacy Compliance (HIPAA / GDPR):** Streaming unencrypted, continuous video feeds of private living rooms to third-party cloud data centers poses critical privacy violations. Edge AI processes raw video directly on the local SoC frame buffer and discards raw pixels immediately after extracting mathematical keypoint coordinates.

---

## 2. NVIDIA Jetson Nano Architecture & Hardware Specifications
The NVIDIA Jetson Nano is the quintessential embedded edge vision target:
- **GPU Architecture:** NVIDIA Maxwell™ architecture with 128 NVIDIA CUDA® cores (capable of 472 GFLOPS of FP16 computation).
- **CPU Subsystem:** Quad-Core ARM® Cortex®-A57 MPCore processor @ 1.43 GHz.
- **Unified Memory Architecture (UMA):** 4 GB 64-bit LPDDR4 @ 1600 MHz (25.6 GB/s bandwidth). The CPU and GPU share the same physical memory space via unified zero-copy memory pointers, eliminating host-to-device PCIe serialization overhead.
- **Thermal & Power Envelope:** Selectable dual-mode power profile:
  - `5W Mode (MAXN_LOW)`: Throttles CPU/GPU clocks for battery-powered longevity.
  - `10W Mode (MAXN)`: Maximum throughput for multi-neural network inference.

---

## 3. Real-Time Vision Bottlenecks on Embedded Edge SoCs
Running deep convolutional neural networks at high frame rates (>30 FPS) on embedded hardware faces three fundamental physical bottlenecks:
1. **Memory Bandwidth Bottleneck:** Modern CNNs perform millions of weight accesses per frame. If weights exceed the L2/L1 cache size, memory thrashing on the 25.6 GB/s LPDDR4 bus starves the CUDA execution units.
2. **Thermal Throttling:** Small mobile robot enclosures limit heat dissipation. Sustained 100% GPU utilization without active cooling triggers dynamic frequency scaling (DFS), dropping clock rates from 921 MHz down to 76 MHz.
3. **Host-to-Device Memory Transfers:** In naive PyTorch workflows, copying frames from CPU system memory to GPU CUDA memory via standard buffers introduces CPU stalls. Zero-copy unified memory buffers (`cudaHostAllocMapped`) are required.
