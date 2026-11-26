# Unit 4: Autonomous Companion Robot Kinematics & Visual Servoing

## 1. Differential Drive Robot Kinematics (Unicycle Model)
Mobile companion robots (e.g., JetBot, TurtleBot) typically operate on a two-wheeled differential drive base:

```
        Left Wheel [v_L]
           ┌──────┐
           │      │
           │  ●───┼──────► Linear Velocity (v)
           │      │        Angular Velocity (w)
           └──────┘
        Right Wheel [v_R]
           ◄── L ──► (Wheelbase Track Width)
```

The robot's pose in the 2D plane is given by state vector $\mathbf{q} = [x, y, \theta]^T$.
The kinematic equations of motion are:
$$\begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \end{bmatrix} = \begin{bmatrix} \cos\theta & 0 \\ \sin\theta & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} v \\ \omega \end{bmatrix}$$

Mapping twist velocity commands $(v, \omega)$ to individual wheel angular velocities $(\omega_L, \omega_R)$:
$$v_L = v - \frac{\omega \cdot L}{2}, \quad v_R = v + \frac{\omega \cdot L}{2}$$
$$\omega_L = \frac{v_L}{R_{\text{wheel}}}, \quad \omega_R = \frac{v_R}{R_{\text{wheel}}}$$

---

## 2. Visual Servoing Control Loop

### 2.1 Centering & Steering Controller (Proportional P-Control)
To keep the tracked patient in the center of the camera field of view:
$$\text{Error}_x = \frac{c_x - \frac{W}{2}}{\frac{W}{2}} \in [-1.0, 1.0]$$
$$\omega_{\text{angular}} = -K_p \cdot \text{Error}_x$$
Where $c_x = \frac{x_1 + x_2}{2}$ is the horizontal center of the person's bounding box, $W = 640$ is image width, and $K_p \approx 0.85\text{ rad/s}$.

### 2.2 Distance Maintenance Controller
Using the pinhole camera projection model:
$$\text{Distance } d \approx \frac{f \cdot H_{\text{real}}}{h_{\text{bbox}}}$$
Where $f$ is camera focal length, $H_{\text{real}}$ is nominal human height ($\approx 1.7\text{ m}$), and $h_{\text{bbox}}$ is pixel height.
- If $d > 1.4\text{ m}$: Drive forward ($v = +0.35\text{ m/s}$).
- If $0.9\text{ m} \le d \le 1.4\text{ m}$: Maintain station / hover ($v = 0.0\text{ m/s}$).
- If $d < 0.9\text{ m}$: Reverse safety buffer ($v = -0.15\text{ m/s}$).
