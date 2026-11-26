# Unit 2: NVIDIA TensorRT Acceleration & Quantization

## 1. What is NVIDIA TensorRT?
NVIDIA TensorRT™ is an SDK for high-performance deep learning inference. Unlike training frameworks (PyTorch, TensorFlow) which prioritize gradient tracking and dynamic computational graphs, TensorRT is an inference optimizer designed to extract maximum hardware throughput from NVIDIA GPUs.

### Key TensorRT Optimizations:
1. **Layer & Tensor Fusion:** Combines adjacent operations into a single execution kernel. For example, `Convolution + Bias + ReLU` are fused into a single fused CBR kernel, drastically reducing DRAM read/write roundtrips.
2. **Kernel Auto-Tuning:** During engine compilation, TensorRT profiles candidate CUDA kernels across different block and grid configurations on the target GPU architecture and locks in the fastest kernel.
3. **Dynamic Tensor Memory:** Pre-allocates and reuses activation memory buffers across layers whose lifecycles do not overlap, shrinking the peak VRAM footprint.

---

## 2. Quantization Mathematics: FP32 vs FP16 vs INT8

### 2.1 Single-Precision Floating Point (FP32)
Standard IEEE 754 32-bit format:
- 1 sign bit ($s$)
- 8 exponent bits ($e$)
- 23 mantissa/fraction bits ($m$)
$$\text{Value} = (-1)^s \times 2^{e-127} \times \left(1 + \sum_{i=1}^{23} m_i 2^{-i}\right)$$
- Dynamic range: $\approx 10^{-38}$ to $10^{38}$. Extremely accurate, but consumes large memory bandwidth and power.

### 2.2 Half-Precision Floating Point (FP16)
IEEE 754 16-bit format:
- 1 sign bit
- 5 exponent bits (bias = 15)
- 10 mantissa bits
$$\text{Value} = (-1)^s \times 2^{e-15} \times \left(1 + \sum_{i=1}^{10} m_i 2^{-i}\right)$$
- Cuts memory bandwidth requirements by **50% (2x reduction)**.
- Directly executes on specialized NVIDIA Tensor Cores at double the throughput of FP32.
- Maintains zero perceptible loss in skeletal keypoint localization accuracy ($< 0.1\%$ mAP variance).

### 2.3 INT8 Quantization & Calibration
Maps 32-bit continuous floating point values to 8-bit discrete integers $[-128, 127]$:
$$x_{\text{int8}} = \text{clip}\left(\left\lfloor \frac{x_{\text{fp32}}}{S} \right\rceil, -128, 127\right)$$
Where $S$ is the scale factor determined via **Kullback-Leibler (KL) Divergence Minimization** against a representative calibration dataset:
$$D_{KL}(P \parallel Q) = \sum_{i} P(i) \log \left(\frac{P(i)}{Q(i)}\right)$$

---

## 3. Empirical Benchmark Results from Google Colab / Jetson Edge Stack

| Precision Engine | Runtime Framework | Latency (ms) | Throughput (FPS) | Speedup Gain |
| :--- | :--- | :--- | :--- | :--- |
| **FP32 (Eager)** | PyTorch 2.x | 7.85 ms | 127.5 FPS | 1.00x (Baseline) |
| **FP32 (Optimized)** | ONNX Runtime CUDA | 3.36 ms | 298.0 FPS | 2.34x |
| **FP32 Engine** | TensorRT Engine | 1.54 ms | 647.8 FPS | 5.08x |
| **FP16 Quantized** | **TensorRT FP16** | **0.74 ms** | **1,354.4 FPS** | **10.63x Speedup** |

*Inference benchmark verified on 640x480 input tensor batch size = 1.*
