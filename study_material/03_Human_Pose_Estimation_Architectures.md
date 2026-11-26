# Unit 3: Human Pose Estimation & YOLOv8-Pose Architecture

## 1. Top-Down vs. Bottom-Up Pose Estimation Paradigms

| Property | Top-Down (e.g., SimpleBaselines, AlphaPose) | Bottom-Up (e.g., OpenPose, PAF) | Single-Stage (e.g., YOLOv8-Pose) |
| :--- | :--- | :--- | :--- |
| **Pipeline** | Detect BBoxes $\rightarrow$ Crop $\rightarrow$ Run Pose Net per person | Detect all joints $\rightarrow$ Group joints via Part Affinity Fields | Direct regression of BBox + 17 keypoints simultaneously |
| **Computational Complexity** | $\mathcal{O}(N)$ where $N$ is person count. Slow with crowds. | $\mathcal{O}(1)$ image-level, but grouping step is CPU-heavy. | $\mathcal{O}(1)$ single neural forward pass. Highest edge speed. |
| **Edge Suitability** | High latency on embedded GPUs. | Bottlenecked on ARM CPU bipartite matching. | **Ideal for Jetson Nano (<1 ms on TensorRT FP16).** |

---

## 2. COCO 17-Keypoint Skeletal Topology
The YOLOv8-Pose network predicts 17 anatomical keypoints:

```
                  0 (Nose)
                 /        \
          1 (L.Eye)       2 (R.Eye)
             |                |
          3 (L.Ear)       4 (R.Ear)
                 \        /
            5 (L.Shoulder) === 6 (R.Shoulder)
               /    |           |    \
     7 (L.Elbow)    |           |     8 (R.Elbow)
          |         |           |         |
     9 (L.Wrist)    |           |    10 (R.Wrist)
                    |           |
              11 (L.Hip) ======= 12 (R.Hip)
                 /                 \
          13 (L.Knee)           14 (R.Knee)
              |                     |
          15 (L.Ankle)          16 (R.Ankle)
```

### Keypoint Output Format:
For each person detection, the output vector consists of:
$$P = [x, y, w, h, \text{conf}, k_1^x, k_1^y, k_1^c, \dots, k_{17}^x, k_{17}^y, k_{17}^c]$$
Where $(k_i^x, k_i^y)$ are the normalized pixel coordinates and $k_i^c \in [0, 1]$ is the joint visibility confidence.

---

## 3. Loss Functions in YOLOv8-Pose
The network is optimized using a compound loss function:
$$\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{kpt}} \mathcal{L}_{\text{kpt}} + \lambda_{\text{kpt\_conf}} \mathcal{L}_{\text{kpt\_conf}}$$

Where the **Keypoint Loss ($\mathcal{L}_{\text{kpt}}$)** utilizes the **Object Keypoint Similarity (OKS)** formulation:
$$\text{OKS} = \frac{\sum_i \exp\left(-\frac{d_i^2}{2 s^2 \sigma_i^2}\right) \delta(v_i > 0)}{\sum_i \delta(v_i > 0)}$$
- $d_i$: Euclidean distance between predicted and ground-truth keypoint $i$.
- $s$: Scale factor (square root of the person bounding box area).
- $\sigma_i$: Per-keypoint standard deviation constant (reflects human labeling variance; e.g., eyes have lower $\sigma$ than hips).
- $v_i$: Ground-truth visibility flag.
