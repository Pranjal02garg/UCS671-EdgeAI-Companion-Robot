# Unit 6: Comprehensive Faculty Evaluation & Viva Defense Cheatsheet

Here are 25 high-frequency technical questions asked in university viva evaluations for Embedded Vision & Robotics, complete with precise answers:

---

### Q1: What is the primary difference between training a CNN and deploying it with TensorRT?
**Answer:** Training frameworks (e.g. PyTorch) preserve computational graphs, dynamic backward autograd buffers, and high precision (FP32) to compute parameter gradients. TensorRT strips all gradient tracking, freezes model topology, fuses adjacent operations (e.g. Conv+BN+ReLU), optimizes memory access patterns, and performs hardware-specific kernel auto-tuning for low-latency forward-pass inference.

---

### Q2: Why did you choose YOLOv8-Pose over OpenPose for an edge robot?
**Answer:** OpenPose is a bottom-up detector relying on Part Affinity Fields (PAFs) and Hungarian bipartite matching on the CPU, causing heavy latency spikes on ARM processors. YOLOv8-Pose is an anchor-free single-stage top-down/direct regression model that outputs bounding boxes and 17 keypoints in a single GPU forward pass, running at 1,354 FPS on TensorRT FP16.

---

### Q3: What is quantization, and why does FP16 provide ~10.6x speedup over PyTorch FP32?
**Answer:** Quantization reduces numerical bit-width. FP16 halves weight and activation bit sizes (from 32 to 16 bits), cutting memory bandwidth demand by 50% and allowing GPU Tensor Cores to execute FP16 fused multiply-add (FMA) instructions at double rate. Coupled with TensorRT's layer fusion and memory reuse, the overall system throughput increases from 127.5 FPS to 1,354.4 FPS (a 10.63x gain).

---

### Q4: What is Object Keypoint Similarity (OKS)?
**Answer:** OKS is the pose estimation equivalent of Intersection-over-Union (IoU). It calculates the Euclidean distance between predicted and ground-truth keypoints normalized by the scale of the person ($s$) and a per-keypoint standard deviation constant ($\sigma_i$). It penalizes prediction errors while accounting for natural anatomical annotation variance.

---

### Q5: How does your robot estimate distance to the patient from a monocular 2D camera without LiDAR?
**Answer:** Through the pinhole perspective camera projection model ($d \approx \frac{f \cdot H_{\text{real}}}{h_{\text{bbox}}}$). By knowing the camera focal length $f$ and assuming average adult standing torso height $H_{\text{real}}$, the pixel height of the bounding box is inversely proportional to physical distance.

---

### Q6: How do you avoid false positive fall alarms when a person sits or ties their shoes?
**Answer:** We reject naive bounding box aspect ratio checks and compute the anatomical torso vector between the shoulders midpoint and hips midpoint ($\mathbf{P}_{\text{shoulder}}$ and $\mathbf{P}_{\text{hip}}$). In sitting or bending, the torso remains predominantly vertical ($\Delta y > \Delta x$). A fall is only declared when the torso vector becomes horizontal ($\Delta x > 1.05 \cdot \Delta y$) or severe lateral collapse occurs.

---

### Q7: What are the inputs and outputs of your teleoperation controller?
**Answer:**
- **Inputs:** Person bounding box $(x_1, y_1, x_2, y_2)$, 17 keypoint coordinates, `is_fall` flag, and `gesture` status.
- **Outputs:** ROS-compatible `cmd_vel` geometry twist commands: Linear velocity $v$ (m/s) and angular steering velocity $\omega$ (rad/s).

---

### Q8: What happens if the patient raises both hands?
**Answer:** When both wrist keypoints (9 and 10) are detected at a vertical $y$-coordinate above the shoulder keypoints (5 and 6), the state machine enters `TELEOP: GESTURE STOP`, zeroing motor velocities immediately.

---

### Q9: What is the Jetson Nano memory architecture, and why does it matter for vision?
**Answer:** The Jetson Nano features Unified Memory Architecture (UMA) where the ARM CPU and Maxwell GPU share the same 4 GB 64-bit LPDDR4 physical DRAM. This enables zero-copy buffer sharing between OpenCV camera capture buffers and CUDA neural networks without PCIe bus serialization penalties.

---

### Q10: What is layer fusion in TensorRT?
**Answer:** In standard frameworks, a Convolution, Batch Normalization, and ReLU activation require three separate CUDA kernel launches and intermediate DRAM read/writes. TensorRT fuses them into a single compound kernel that computes all three in GPU on-chip shared memory / registers in one pass.

---

### Q11: How do you handle frame drops or missing keypoints due to partial occlusion?
**Answer:** YOLOv8-Pose outputs per-joint visibility confidence scores ($k_i^c$). If hip joints are occluded by furniture, the detector falls back to shoulder lateral tilt and bounding box geometry. If the target is fully lost, the controller enters `SEARCHING FOR PATIENT...` and commands stationary zero velocity.

---

### Q12: What is the significance of the 10.63x speedup on edge hardware?
**Answer:** Running at 127 FPS (PyTorch) consumes high GPU wattage and leaves minimal compute headroom for path planning, SLAM, and localization. Running at 1,354 FPS under TensorRT FP16 means a 640x480 frame takes only 0.74 ms, allowing the GPU to idle 90% of the time, dramatically reducing power consumption and thermal throttling on mobile robot batteries.

---

### Q13: What loss function is used for keypoint regression in YOLOv8-Pose?
**Answer:** OKS Loss ($\mathcal{L}_{\text{kpt}}$) combined with Binary Cross Entropy ($\mathcal{L}_{\text{kpt\_conf}}$) for joint visibility classification and Complete IoU ($\mathcal{L}_{\text{CIoU}}$) for bounding boxes.

---

### Q14: What is the unicycle kinematic model for differential drive robots?
**Answer:**
$$\dot{x} = v \cos\theta, \quad \dot{y} = v \sin\theta, \quad \dot{\theta} = \omega$$
Where $v$ is linear velocity and $\omega$ is angular velocity.

---

### Q15: How are wheel speeds calculated from linear and angular velocity?
**Answer:**
$$v_L = v - \frac{\omega \cdot L}{2}, \quad v_R = v + \frac{\omega \cdot L}{2}$$
Where $L$ is the track width between left and right wheels.

---

### Q16: How does the system handle lighting variations?
**Answer:** YOLOv8 features Mosaic and MixUp augmentations during training and HSV color jittering, making feature extraction invariant to domestic ambient lighting shifts.

---

### Q17: What is ONNX and why is it used as an intermediate step?
**Answer:** Open Neural Network Exchange (ONNX) is an open standard format for machine learning models. PyTorch exports models into an ONNX computational graph (.onnx) which TensorRT's parser reads to build target-specific optimized engines (.engine).

---

### Q18: What is dynamic axis in ONNX export?
**Answer:** By specifying dynamic axes for batch size and frame dimensions, the exported ONNX model can accept variable batch sizes or resolutions during inference rather than being hardcoded to a single shape.

---

### Q19: What is the latency threshold for real-time robotic reaction?
**Answer:** For ground companion robotics operating at speeds up to $0.5\text{ m/s}$, total perception-to-actuation latency must remain under $50\text{ ms}$ (at least 20 FPS). Our TensorRT engine operates at $0.74\text{ ms}$, exceeding this requirement by over an order of magnitude.

---

### Q20: Could INT8 quantization be used instead of FP16?
**Answer:** Yes. INT8 quantization provides even higher throughput on hardware with DP4A or INT8 Tensor Cores. However, it requires a representative calibration dataset to compute KL-divergence scale factors without accuracy degradation. FP16 requires no calibration and offers zero accuracy loss out-of-the-box.

---

### Q21: What camera specifications are required?
**Answer:** A standard RGB monocular camera (e.g. Raspberry Pi Camera Module V2, Sony IMX219, or standard USB webcam) capable of 640x480 resolution at 30 FPS.

---

### Q22: What happens if two people appear in the camera frame?
**Answer:** The primary tracking brain targets the detection with the highest confidence / closest proximity (largest bounding box area), maintaining patient lock while ignoring background passersby.

---

### Q23: How does the web dashboard interact with the robot perception engine?
**Answer:** The dashboard uses a dual-channel architecture: an MJPEG stream or HTML5 Canvas WebSocket/POST endpoint sending frames to Python, which runs the YOLOv8-Pose inference and returns JSON telemetry packets containing `v_linear`, `w_angular`, `distance`, `fps`, and `is_fall`.

---

### Q24: What fail-safe mechanism exists if communication between AI and motors drops?
**Answer:** A dead-man's watchdog timer. The motor microcontroller halts all motors if a fresh `cmd_vel` heartbeat packet is not received within $200\text{ ms}$.

---

### Q25: How does this project align with UCS671 syllabus?
**Answer:** It directly covers:
1. Embedded vision architectures (Jetson / Edge GPU constraints).
2. TensorRT compilation and FP16 quantization benchmarks.
3. Neural network perception (YOLOv8-Pose 17-keypoint extraction).
4. Kinematic robot teleoperation and closed-loop visual servoing (`cmd_vel`).
5. Real-time safety-critical autonomous decision systems.
