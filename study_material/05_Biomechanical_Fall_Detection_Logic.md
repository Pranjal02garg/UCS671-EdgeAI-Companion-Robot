# Unit 5: Biomechanical Fall Detection & Emergency Braking

## 1. Why Naive Bounding Box Detection Fails
Many basic projects rely solely on the bounding box aspect ratio:
$$\text{Aspect Ratio} = \frac{W_{\text{bbox}}}{H_{\text{bbox}}}$$
- **False Positives:** A person sitting on a sofa, crouching to pick up an object, or walking away into the distance triggers an aspect ratio $> 1.0$, falsely engaging emergency alarms.
- **False Negatives:** A person falling toward the camera or obscured by furniture might maintain a narrow vertical box while lying injured on the floor.

---

## 2. Robust Multi-Criteria Biomechanical Decision Tree
Our system implements a 3-layer biomechanical verification engine:

```mermaid
flowchart TD
    Kpts["17-Keypoint Detection Tensor"] --> Check1{"Torso Vector Check: |dx| > 1.05 * |dy|?"}
    Check1 -- "Yes (Horizontal Torso)" --> FallAlert["🚨 TRIGGER EMERGENCY BRAKE"]
    Check1 -- "No" --> Check2{"Shoulder Tilt Check: |s_dy| > 0.9 * |s_dx|?"}
    Check2 -- "Yes (Lateral Collapse)" --> FallAlert
    Check2 -- "No" --> Check3{"Aspect Ratio > 1.05?"}
    Check3 -- "Yes" --> FallAlert
    Check3 -- "No" --> Nominal["✅ NOMINAL POSTURE (Tracking / Following)"]
```

### 2.1 Layer 1: Anatomical Torso Alignment Vector
The vector connecting the midpoint of the shoulders to the midpoint of the hips:
$$\mathbf{P}_{\text{shoulder}} = \left(\frac{x_5 + x_6}{2}, \frac{y_5 + y_6}{2}\right)$$
$$\mathbf{P}_{\text{hip}} = \left(\frac{x_{11} + x_{12}}{2}, \frac{y_{11} + y_{12}}{2}\right)$$
$$\Delta x = |x_{\text{hip}} - x_{\text{shoulder}}|, \quad \Delta y = |y_{\text{hip}} - y_{\text{shoulder}}|$$
- In an upright human, $\Delta y \gg \Delta x$ (vertical vector).
- In a recumbent / fallen patient, $\Delta x > 1.05 \cdot \Delta y$ (horizontal vector).

### 2.2 Layer 2: Lateral Shoulder Angle Check
Detects sudden sideways falls (e.g., patient fainting or slipping laterally):
$$\Delta s_x = |x_5 - x_6|, \quad \Delta s_y = |y_5 - y_6|$$
If $\Delta s_y > 0.9 \cdot \Delta s_x$ and $\Delta s_y > 25\text{ px}$, the shoulder line is tilted $> 45^\circ$, confirming a lateral collapse.

### 2.3 Layer 3: Failsafe Emergency Braking Protocol
When `is_fall == True`:
1. Instantly overwrite twist commands: $v_{\text{linear}} \leftarrow 0.00\text{ m/s}, \quad \omega_{\text{angular}} \leftarrow 0.00\text{ rad/s}$.
2. Transmit high-priority telemetry alert flag to cloud / medical dashboard.
3. Flash red HUD beacon and emit acoustic warning chime.
