"""
Kinematic Teleoperation and Visual Servoing Controller for Autonomous Companion Robot.
Author: Pranjal Garg
Course: UCS671 Edge AI and Robotics: Embedded Vision
"""

from typing import Dict, Any, Tuple


class CompanionRobotKinematics:
    """
    Computes differential-drive velocity commands (cmd_vel: v_linear, w_angular)
    based on visual servoing tracking of patient centroid and distance estimation.
    """

    def __init__(self, frame_w: int = 640, frame_h: int = 480, target_dist: float = 1.4):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.target_dist = target_dist
        self.kp_steer = 0.85
        self.max_v = 0.45
        self.focal_constant = 320.0

    def compute_cmd_vel(self, bbox: Tuple[float, float, float, float], is_fall: bool = False, gesture: str = "NORMAL") -> Dict[str, Any]:
        """
        Calculate linear and angular velocities from target detection.

        Args:
            bbox: (x1, y1, x2, y2) bounding box coordinates.
            is_fall: Boolean indicating fall detection alert.
            gesture: Detected patient gesture ('NORMAL', 'GESTURE: STOP', etc.).

        Returns:
            Dict containing v_linear, w_angular, distance, and telemetry status.
        """
        if is_fall:
            return {
                "v_linear": 0.0,
                "w_angular": 0.0,
                "distance": 0.0,
                "status": "ALERT: EMERGENCY BRAKE (PATIENT FALL)"
            }

        if "STOP" in gesture:
            return {
                "v_linear": 0.0,
                "w_angular": 0.0,
                "distance": 0.0,
                "status": "TELEOP: GESTURE STOP ENGAGED"
            }

        x1, y1, x2, y2 = bbox
        box_h = max(1.0, float(y2 - y1))
        cx = (x1 + x2) / 2.0

        # Estimate distance from bounding box height
        dist = max(0.6, self.focal_constant / box_h)

        # Angular steering from horizontal pixel offset
        offset_x = (cx - self.frame_w / 2.0) / (self.frame_w / 2.0)
        w_angular = -float(offset_x) * self.kp_steer

        # Forward velocity proportional to distance gap
        if dist > self.target_dist:
            v_linear = min(self.max_v, 0.2 + (dist - self.target_dist) * 0.15)
            status = "TRACKING & FOLLOWING PATIENT"
        elif dist < 0.9:
            v_linear = -0.15 # Reverse back
            status = "MAINTAINING SAFETY DISTANCE (REVERSING)"
        else:
            v_linear = 0.0
            status = "AT TARGET DISTANCE (HOVERING)"

        return {
            "v_linear": round(v_linear, 2),
            "w_angular": round(w_angular, 2),
            "distance": round(dist, 2),
            "status": status
        }
