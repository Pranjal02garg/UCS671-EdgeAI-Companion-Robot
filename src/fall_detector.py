"""
Biomechanical Fall Detection Engine for Assistive Companion Robots.
Author: Pranjal Garg
Course: UCS671 Edge AI and Robotics: Embedded Vision
"""

from typing import Dict, Any, List, Tuple


class BiomechanicalFallDetector:
    """
    Analyzes 17-keypoint COCO human skeleton topology to identify acute falls
    and collapsed patient postures using multi-criteria biomechanical metrics.
    """

    def __init__(self, aspect_ratio_thresh: float = 1.05, lateral_tilt_thresh: float = 0.9):
        self.aspect_ratio_thresh = aspect_ratio_thresh
        self.lateral_tilt_thresh = lateral_tilt_thresh

    def analyze(self, keypoints: List[Tuple[float, float]], bbox: Tuple[float, float, float, float]) -> Dict[str, Any]:
        """
        Evaluate body posture from detected skeletal joints and bounding box.
        
        Args:
            keypoints: 17 (x, y) coordinates corresponding to COCO keypoint topology.
            bbox: (x1, y1, x2, y2) bounding box coordinates.

        Returns:
            Dictionary with fall classification, confidence, and biomechanical indicators.
        """
        x1, y1, x2, y2 = bbox
        box_w = max(1.0, float(x2 - x1))
        box_h = max(1.0, float(y2 - y1))
        aspect_ratio = box_w / box_h

        is_fall = False
        reasons = []

        # 1. Torso Alignment Metric (Vector between Shoulders [5, 6] and Hips [11, 12])
        if len(keypoints) >= 13:
            s_x = (keypoints[5][0] + keypoints[6][0]) / 2.0
            s_y = (keypoints[5][1] + keypoints[6][1]) / 2.0
            h_x = (keypoints[11][0] + keypoints[12][0]) / 2.0
            h_y = (keypoints[11][1] + keypoints[12][1]) / 2.0

            # If hips and shoulders have valid detections
            if (keypoints[5][0] > 0 or keypoints[6][0] > 0) and (keypoints[11][0] > 0 or keypoints[12][0] > 0):
                dx = abs(h_x - s_x)
                dy = abs(h_y - s_y)
                if dx > dy * 1.05 and dy > 5:
                    is_fall = True
                    reasons.append(f"Horizontal Torso Alignment (dx={dx:.1f} > dy={dy:.1f})")

        # 2. Lateral Shoulder Collapse / Tilt (Shoulders [5, 6] tilted past 45 degrees)
        if len(keypoints) >= 7 and keypoints[5][0] > 0 and keypoints[6][0] > 0:
            s_dx = abs(keypoints[5][0] - keypoints[6][0])
            s_dy = abs(keypoints[5][1] - keypoints[6][1])
            if s_dy > s_dx * self.lateral_tilt_thresh and s_dy > 25:
                is_fall = True
                reasons.append(f"Severe Lateral Shoulder Collapse (s_dy={s_dy:.1f} > s_dx={s_dx:.1f})")

        # 3. Bounding Box Geometry Aspect Ratio (Horizontal person silhouette)
        if aspect_ratio > self.aspect_ratio_thresh:
            is_fall = True
            reasons.append(f"Wide Aspect Ratio (AR={aspect_ratio:.2f} > {self.aspect_ratio_thresh})")

        return {
            "is_fall": is_fall,
            "aspect_ratio": round(aspect_ratio, 2),
            "reasons": reasons,
            "status": "CRITICAL EMERGENCY: FALL DETECTED" if is_fall else "UPRIGHT / NOMINAL"
        }
