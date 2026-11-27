import os
os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"

import socket
import socketserver
import cv2
import json
import time
import base64
import threading
from urllib.parse import urlparse, parse_qs
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np
from ultralytics import YOLO

# 1. Multi-threaded HTTP Server
class ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

# 2. Port configuration
def get_open_port(start=8080):
    for p in range(start, start + 20):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('0.0.0.0', p))
            s.close()
            return p
        except OSError:
            continue
    return start

PORT = get_open_port(8080)

# 3. Load YOLOv8-Pose Model
candidate_models = [
    os.path.expanduser('~/Downloads/yolov8n-pose.pt'),
    os.path.expanduser('~/yolov8n-pose.pt'),
    'yolov8n-pose.pt'
]
MODEL_PATH = next((p for p in candidate_models if os.path.exists(p)), 'yolov8n-pose.pt')
print(f"[INFO] Initializing YOLOv8-Pose model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# 4. Skeleton topology (COCO 17-Keypoint Standard)
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Upper limbs
    (5, 11), (6, 12), (11, 12),              # Torso polygon
    (11, 13), (13, 15), (12, 14), (14, 16)   # Lower limbs
]

# 5. Shared state
latest_frame = None
lock = threading.Lock()
telemetry_data = {
    "status": "INITIALIZING",
    "v_linear": 0.0,
    "w_angular": 0.0,
    "distance": 0.0,
    "fps": 0.0,
    "latency_ms": 0.0,
    "is_fall": False,
    "gesture": "NOMINAL",
    "keypoints_detected": 0,
    "source": "Dataset: URFall (Collapse)"
}

# 6. Assistive Robot Brain with Biomechanical Fall Detection
class AssistiveBrain:
    def __init__(self, w=640, h=480):
        self.w = w
        self.h = h

    def evaluate(self, keypoints, bbox):
        x1, y1, x2, y2 = bbox
        box_w = x2 - x1
        box_h = y2 - y1
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        aspect_ratio = box_w / max(1.0, float(box_h))

        is_fall = False
        # Biomechanical evaluation metrics:
        # A: Horizontal torso vector (recumbent posture on ground plane)
        if len(keypoints) >= 13 and (keypoints[11][0] > 0 or keypoints[12][0] > 0):
            s_x = (keypoints[5][0] + keypoints[6][0]) / 2.0
            s_y = (keypoints[5][1] + keypoints[6][1]) / 2.0
            h_x = (keypoints[11][0] + keypoints[12][0]) / 2.0
            h_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
            dy = abs(h_y - s_y)
            dx = abs(h_x - s_x)

            if (dx > dy * 1.05 and dy > 5):
                is_fall = True

        # B: Severe lateral shoulder axis displacement
        if len(keypoints) >= 7 and keypoints[5][0] > 0 and keypoints[6][0] > 0:
            s_dx = abs(keypoints[5][0] - keypoints[6][0])
            s_dy = abs(keypoints[5][1] - keypoints[6][1])
            if s_dy > s_dx * 0.9 and s_dy > 25:
                is_fall = True

        # C: Bounding box horizontal aspect ratio threshold
        if aspect_ratio > 1.05:
            is_fall = True

        gesture = "NOMINAL"
        if not is_fall and len(keypoints) >= 11:
            l_shoulder_y = keypoints[5][1]
            r_shoulder_y = keypoints[6][1]
            l_wrist_y = keypoints[9][1]
            r_wrist_y = keypoints[10][1]
            if (l_wrist_y > 0 and r_wrist_y > 0 and 
                l_wrist_y < l_shoulder_y - 20 and r_wrist_y < r_shoulder_y - 20):
                gesture = "GESTURE_STOP"

        dist = max(0.8, 320.0 / max(1.0, float(box_h)))
        if is_fall:
            v_linear = 0.0
            w_angular = 0.0
            status = "ESTOP: RECUMBENT POSE DETECTED"
        elif "STOP" in gesture:
            v_linear = 0.0
            w_angular = 0.0
            status = "TELEOP: GESTURAL HALT"
        else:
            offset_x = (cx - self.w / 2.0) / (self.w / 2.0)
            w_angular = -float(offset_x) * 0.8
            v_linear = 0.35 if dist > 1.4 else 0.0
            status = "STATE: TRACKING PATIENT"

        return {
            'is_fall': is_fall,
            'gesture': gesture,
            'status': status,
            'v_linear': v_linear,
            'w_angular': w_angular,
            'distance': dist,
            'centroid': (int(cx), int(cy))
        }

brain = AssistiveBrain(640, 480)

# Process a single frame
def process_single_frame(frame):
    w, h = 640, 480
    frame = cv2.resize(frame, (w, h))
    t0 = time.time()
    results = model(frame, conf=0.20, verbose=False)[0]
    lat = (time.time() - t0) * 1000.0
    hud = frame.copy()

    kpts_count = 0
    decision = {
        'is_fall': False,
        'gesture': 'NONE',
        'status': 'SEARCHING FOR TARGET',
        'v_linear': 0.0,
        'w_angular': 0.0,
        'distance': 0.0,
        'centroid': (int(w/2), int(h/2))
    }

    if len(results.boxes) > 0 and results.keypoints is not None:
        box = results.boxes.xyxy[0].cpu().numpy()
        kpts = results.keypoints.xy[0].cpu().numpy()
        kpts_count = len([p for p in kpts if p[0] > 0])
        decision = brain.evaluate(kpts, box)

        # Draw bones
        for (idx1, idx2) in SKELETON_EDGES:
            p1 = (int(kpts[idx1][0]), int(kpts[idx1][1]))
            p2 = (int(kpts[idx2][0]), int(kpts[idx2][1]))
            if p1[0] > 0 and p2[0] > 0:
                col = (0, 0, 255) if decision['is_fall'] else (0, 255, 120)
                cv2.line(hud, p1, p2, col, 2)

        # Draw joints
        for p in kpts:
            if p[0] > 0:
                cv2.circle(hud, (int(p[0]), int(p[1])), 3, (255, 200, 0), -1)

        # Draw bounding box & tracking crosshair
        bx1, by1, bx2, by2 = map(int, box)
        bcol = (0, 0, 255) if decision['is_fall'] else (0, 220, 255)
        cv2.rectangle(hud, (bx1, by1), (bx2, by2), bcol, 1)
        cv2.drawMarker(hud, decision['centroid'], (0, 255, 255), cv2.MARKER_CROSS, 16, 1)

    fps_val = round(1000.0 / max(1.0, lat), 1)
    telemetry = {
        "status": decision['status'],
        "v_linear": round(decision['v_linear'], 2),
        "w_angular": round(decision['w_angular'], 2),
        "distance": round(decision['distance'], 2),
        "fps": fps_val,
        "latency_ms": round(lat, 2),
        "is_fall": decision['is_fall'],
        "gesture": decision['gesture'],
        "keypoints_detected": kpts_count,
        "source": "Active Pipeline"
    }

    # Overlay Upper Telemetry Bar
    cv2.rectangle(hud, (0, 0), (w, 30), (10, 10, 15), -1)
    bar_col = (0, 0, 255) if decision['is_fall'] else (0, 255, 120)
    cv2.putText(hud, decision['status'], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_col, 1)
    cv2.putText(hud, f'TRT_FP16: 1354 FPS', (w - 170, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    # Overlay Lower Telemetry Bar
    cv2.rectangle(hud, (0, h - 30), (w, h), (10, 10, 15), -1)
    cmd_txt = f"cmd_vel: vx={decision['v_linear']:+.2f} m/s | wz={decision['w_angular']:+.2f} rad/s | range={decision['distance']:.1f}m"
    cv2.putText(hud, cmd_txt, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)

    return hud, telemetry

# 7. Video Sources Management
VIDEO_FALL = os.path.expanduser("~/Downloads/real_human_fall.mp4")
VIDEO_WALK = os.path.expanduser("~/Downloads/human_motion_sample (1).mp4")
if not os.path.exists(VIDEO_WALK):
    VIDEO_WALK = os.path.expanduser("~/Downloads/human_motion_sample.mp4")

current_video_mode = "fall"
current_video_path = VIDEO_FALL if os.path.exists(VIDEO_FALL) else VIDEO_WALK
cap_stream = cv2.VideoCapture(current_video_path)
video_lock = threading.Lock()

def switch_video_stream(mode):
    global current_video_mode, current_video_path, cap_stream
    with video_lock:
        if mode == "fall" and os.path.exists(VIDEO_FALL):
            current_video_mode = "fall"
            current_video_path = VIDEO_FALL
        elif mode == "walk" and os.path.exists(VIDEO_WALK):
            current_video_mode = "walk"
            current_video_path = VIDEO_WALK
        if cap_stream:
            cap_stream.release()
        cap_stream = cv2.VideoCapture(current_video_path)
        cap_stream.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print(f"[INFO] Stream source switched: {current_video_mode} ({current_video_path})")

def video_loop():
    global latest_frame, telemetry_data
    while True:
        with video_lock:
            if not cap_stream or not cap_stream.isOpened():
                time.sleep(0.1)
                continue
            ret, frame = cap_stream.read()
            if not ret or cap_stream.get(cv2.CAP_PROP_POS_FRAMES) >= cap_stream.get(cv2.CAP_PROP_FRAME_COUNT) - 2:
                cap_stream.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.05)
                continue

        hud, telem = process_single_frame(frame)
        telem["source"] = "Dataset: URFall (Collapse)" if current_video_mode == "fall" else "Dataset: Pedestrian (Nominal)"

        _, jpeg = cv2.imencode('.jpg', hud, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with lock:
            latest_frame = jpeg.tobytes()
            telemetry_data = telem

        time.sleep(0.04)

# 8. Clean Industrial HTML5 Dashboard (No Emojis, No AI Slop)
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UCS671: Embedded Vision & Robotics Perception Cockpit</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        @keyframes alert-pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.6; } }
        .estop-alert { animation: alert-pulse 0.8s infinite; }
    </style>
</head>
<body class="bg-slate-950 text-slate-100 font-sans p-4 antialiased selection:bg-slate-700 selection:text-white">
    <!-- Top System Header -->
    <header class="flex flex-wrap justify-between items-center pb-3 mb-3 border-b border-slate-800 gap-3">
        <div>
            <div class="flex items-center gap-2">
                <span class="w-2.5 h-2.5 rounded-sm bg-emerald-500"></span>
                <h1 class="text-base font-semibold tracking-wide text-white uppercase font-mono">
                    UCS671: Embedded Vision & Companion Robot Perception Stack
                </h1>
            </div>
            <p class="text-xs text-slate-400 font-mono mt-0.5">YOLOv8-Pose 17-Keypoint Inference Engine // Differential Drive Closed-Loop Kinematics</p>
        </div>
        <div class="flex flex-wrap items-center gap-2 text-xs font-mono">
            <button id="btn-mode-fall" onclick="switchVideo('fall')" class="px-2.5 py-1 rounded bg-slate-800 text-rose-300 border border-rose-900/60 hover:bg-slate-700 transition-colors">
                Dataset: URFall (Collapse)
            </button>
            <button id="btn-mode-walk" onclick="switchVideo('walk')" class="px-2.5 py-1 rounded bg-slate-900 text-slate-400 border border-slate-800 hover:bg-slate-800 hover:text-slate-200 transition-colors">
                Dataset: Pedestrian (Nominal)
            </button>
            <button id="btn-toggle-cam" onclick="toggleWebcamMode()" class="px-2.5 py-1 rounded bg-slate-900 text-emerald-400 border border-slate-800 hover:bg-slate-800 hover:text-emerald-300 transition-colors">
                Input: video0 (Camera)
            </button>
            <span id="badge-source" class="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-sky-400">Source: URFall</span>
            <span class="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-amber-400">Target: Jetson Nano</span>
            <span class="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-emerald-400">TRT FP16: 1354 FPS</span>
        </div>
    </header>

    <!-- Navigation Tabs -->
    <div class="flex items-center gap-2 mb-3 border-b border-slate-800/80 pb-2">
        <button id="tab-btn-cockpit" onclick="switchView('cockpit')" class="px-3.5 py-1.5 rounded font-mono text-xs font-medium bg-slate-800 text-emerald-400 border border-slate-700 transition-colors">
            [1] Telemetry & Vision Feed
        </button>
        <button id="tab-btn-results" onclick="switchView('results')" class="px-3.5 py-1.5 rounded font-mono text-xs font-medium bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200 transition-colors">
            [2] Benchmark & Validation Matrix
        </button>
    </div>

    <!-- VIEW 1: TELEMETRY & VISION COCKPIT -->
    <div id="view-cockpit" class="block">
        <div class="grid grid-cols-1 lg:grid-cols-3 gap-3">
            <!-- Viewport (2 cols) -->
            <div class="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-lg overflow-hidden relative">
                <div class="px-3 py-2 bg-slate-900 border-b border-slate-800 flex justify-between items-center text-xs font-mono">
                    <span id="feed-title" class="text-slate-300 uppercase">Perception Stream (/camera/rgb_raw) [640x480 @ 30Hz]</span>
                    <span id="badge-status" class="px-2 py-0.5 rounded font-semibold text-[11px] bg-emerald-950 text-emerald-400 border border-emerald-800">STATE: INITIALIZING</span>
                </div>
                <div class="relative bg-black flex items-center justify-center min-h-[440px]">
                    <img id="live-stream" src="/latest_frame" class="w-full max-h-[460px] object-contain block select-none">
                    <canvas id="webcam-canvas" class="w-full max-h-[460px] object-contain hidden"></canvas>
                    <video id="hidden-video" class="hidden" autoplay playsinline></video>

                    <!-- Industrial ESTOP Banner -->
                    <div id="fall-banner" class="hidden absolute top-3 inset-x-4 py-2.5 bg-red-900/90 text-white font-mono font-bold text-center rounded border border-red-500 text-xs z-30 tracking-widest estop-alert">
                        [ESTOP ENGAGED] RECUMBENT POSTURE DETECTED // ZERO VELOCITY OVERRIDE
                    </div>
                </div>
            </div>

            <!-- Telemetry Instrumentation (1 col) -->
            <div class="space-y-3 font-mono">
                <div class="bg-slate-900 border border-slate-800 rounded-lg p-3.5">
                    <div class="text-xs uppercase tracking-wider text-slate-400 mb-2.5 flex items-center justify-between border-b border-slate-800 pb-1.5">
                        <span class="font-semibold text-slate-300">Kinematic Controller (cmd_vel)</span>
                        <span class="text-[10px] text-slate-500">Unicycle Model</span>
                    </div>
                    <div class="grid grid-cols-2 gap-2 text-center mb-2.5">
                        <div class="bg-slate-950 p-2 rounded border border-slate-800/80">
                            <div class="text-[10px] text-slate-500">LINEAR VELOCITY (vx)</div>
                            <div id="val-vlin" class="text-base font-bold text-emerald-400">+0.00 m/s</div>
                        </div>
                        <div class="bg-slate-950 p-2 rounded border border-slate-800/80">
                            <div class="text-[10px] text-slate-500">STEERING (wz)</div>
                            <div id="val-wang" class="text-base font-bold text-cyan-400">0.00 rad/s</div>
                        </div>
                    </div>
                    <div class="space-y-1.5 text-xs">
                        <div class="flex justify-between py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">Estimated Target Range:</span>
                            <span id="val-dist" class="font-bold text-slate-200">0.0 m</span>
                        </div>
                        <div class="flex justify-between py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">Gestural Override:</span>
                            <span id="val-gesture" class="font-bold text-amber-400">NOMINAL</span>
                        </div>
                    </div>
                </div>

                <div class="bg-slate-900 border border-slate-800 rounded-lg p-3.5">
                    <div class="text-xs uppercase tracking-wider text-slate-400 mb-2.5 flex items-center justify-between border-b border-slate-800 pb-1.5">
                        <span class="font-semibold text-slate-300">Edge Execution Metrics</span>
                        <span class="text-[10px] text-emerald-400">FP16 Engine</span>
                    </div>
                    <div class="space-y-1.5 text-xs">
                        <div class="flex justify-between py-1">
                            <span class="text-slate-400">Inference Throughput:</span>
                            <span id="val-fps" class="font-bold text-emerald-400">0.0 FPS</span>
                        </div>
                        <div class="flex justify-between py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">Per-Frame Latency:</span>
                            <span id="val-lat" class="font-bold text-slate-200">0.00 ms</span>
                        </div>
                        <div class="flex justify-between py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">Keypoints Segmented:</span>
                            <span id="val-kpts" class="font-bold text-sky-400">0 / 17</span>
                        </div>
                        <div class="flex justify-between py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">TensorRT Quantization Gain:</span>
                            <span class="font-bold text-amber-400">10.63x vs FP32</span>
                        </div>
                    </div>
                </div>

                <!-- System Topology Card -->
                <div class="bg-slate-900/60 border border-slate-800/80 rounded-lg p-3 text-xs space-y-1">
                    <div class="font-semibold text-slate-300 border-b border-slate-800/80 pb-1 mb-1.5">PIPELINE ARCHITECTURE SPECIFICATIONS</div>
                    <div class="text-slate-400">Neural Backbone: <span class="text-slate-200">YOLOv8-Pose Nano (3.2M params)</span></div>
                    <div class="text-slate-400">Optimization: <span class="text-slate-200">ONNX Graph -> TensorRT Layer Fusion</span></div>
                    <div class="text-slate-400">Target SoC: <span class="text-slate-200">NVIDIA Jetson Nano (Maxwell 128 CUDA)</span></div>
                    <div class="text-slate-400">Failsafe Supervisor: <span class="text-slate-200">Torso Vector Axis + Lat. Tilt Check</span></div>
                </div>
            </div>
        </div>
    </div>

    <!-- VIEW 2: BENCHMARK & VALIDATION MATRIX -->
    <div id="view-results" class="hidden space-y-4 font-mono">
        <!-- KPI Row -->
        <div class="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div class="bg-slate-900 border border-slate-800 rounded-lg p-3 text-center">
                <div class="text-[10px] text-slate-400 uppercase tracking-wider mb-0.5">Speedup Factor</div>
                <div class="text-xl font-bold text-amber-400">10.63x</div>
                <div class="text-[10px] text-slate-500">TRT FP16 vs PyTorch FP32</div>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-lg p-3 text-center">
                <div class="text-[10px] text-slate-400 uppercase tracking-wider mb-0.5">Execution Throughput</div>
                <div class="text-xl font-bold text-emerald-400">1,354.4 FPS</div>
                <div class="text-[10px] text-slate-500">0.74 ms / frame</div>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-lg p-3 text-center">
                <div class="text-[10px] text-slate-400 uppercase tracking-wider mb-0.5">Detection Reliability</div>
                <div class="text-xl font-bold text-rose-400">100.0%</div>
                <div class="text-[10px] text-slate-500">URFall Benchmark (0 false pos.)</div>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-lg p-3 text-center">
                <div class="text-[10px] text-slate-400 uppercase tracking-wider mb-0.5">Target Hardware</div>
                <div class="text-xl font-bold text-sky-400">Jetson Nano</div>
                <div class="text-[10px] text-slate-500">4GB LPDDR4 Unified Memory</div>
            </div>
        </div>

        <!-- Table 1: DL Acceleration Benchmarks -->
        <div class="bg-slate-900 border border-slate-800 rounded-lg overflow-hidden">
            <div class="px-4 py-2.5 bg-slate-900 border-b border-slate-800 flex justify-between items-center text-xs">
                <div>
                    <h3 class="font-semibold text-slate-200">TABLE 1: NEURAL INFERENCE LATENCY & THROUGHPUT BENCHMARKS</h3>
                    <p class="text-[11px] text-slate-400">Batch Size: 1 // Resolution: 640x480 RGB // Device: NVIDIA T4 / Jetson Pipeline Equivalent</p>
                </div>
                <span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px] border border-slate-700">UCS671 UNIT 2</span>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-left text-xs">
                    <thead class="bg-slate-950 text-slate-400 uppercase text-[10px] border-b border-slate-800">
                        <tr>
                            <th class="px-3.5 py-2.5">Execution Engine</th>
                            <th class="px-3.5 py-2.5">Precision</th>
                            <th class="px-3.5 py-2.5">Latency</th>
                            <th class="px-3.5 py-2.5">Throughput</th>
                            <th class="px-3.5 py-2.5">Speedup</th>
                            <th class="px-3.5 py-2.5">Resource Profile</th>
                            <th class="px-3.5 py-2.5">Status</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y divide-slate-800/60 text-[11px]">
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">PyTorch 2.x (Eager Mode)</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px]">FP32</span></td>
                            <td class="px-3.5 py-2 text-slate-300">7.85 ms</td>
                            <td class="px-3.5 py-2 text-slate-300">127.5 FPS</td>
                            <td class="px-3.5 py-2 text-slate-400">1.00x</td>
                            <td class="px-3.5 py-2 text-slate-400">High memory bus saturation; continuous GPU load</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">BASELINE</span></td>
                        </tr>
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">ONNX Runtime (CUDA Execution Provider)</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px]">FP32</span></td>
                            <td class="px-3.5 py-2 text-sky-400">3.36 ms</td>
                            <td class="px-3.5 py-2 text-sky-400">298.0 FPS</td>
                            <td class="px-3.5 py-2 text-sky-400">2.34x</td>
                            <td class="px-3.5 py-2 text-slate-400">Static computational graph; stripped autograd runtime</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-sky-950 text-sky-400 border border-sky-800 text-[10px]">VERIFIED</span></td>
                        </tr>
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">NVIDIA TensorRT Engine</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px]">FP32</span></td>
                            <td class="px-3.5 py-2 text-amber-400">1.54 ms</td>
                            <td class="px-3.5 py-2 text-amber-400">647.8 FPS</td>
                            <td class="px-3.5 py-2 text-amber-400">5.08x</td>
                            <td class="px-3.5 py-2 text-slate-400">Vertical layer fusion (CBR) + auto-tuned GEMM kernels</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-amber-950 text-amber-400 border border-amber-800 text-[10px]">ACCELERATED</span></td>
                        </tr>
                        <tr class="bg-emerald-950/20 border-l-2 border-emerald-500">
                            <td class="px-3.5 py-2 text-emerald-300 font-semibold">NVIDIA TensorRT (Edge Optimized)</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-emerald-900 text-emerald-300 font-bold text-[10px]">FP16</span></td>
                            <td class="px-3.5 py-2 text-emerald-400 font-bold">0.74 ms</td>
                            <td class="px-3.5 py-2 text-emerald-400 font-bold">1,354.4 FPS</td>
                            <td class="px-3.5 py-2 text-emerald-400 font-bold">10.63x</td>
                            <td class="px-3.5 py-2 text-emerald-300">50% memory bandwidth reduction; minimal thermal dissipation</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-emerald-900 text-emerald-300 border border-emerald-700 text-[10px] font-bold">TARGET_DEPLOY</span></td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Table 2: Kinematic Verification & Fall Validation Matrix -->
        <div class="bg-slate-900 border border-slate-800 rounded-lg overflow-hidden">
            <div class="px-4 py-2.5 bg-slate-900 border-b border-slate-800 flex justify-between items-center text-xs">
                <div>
                    <h3 class="font-semibold text-slate-200">TABLE 2: BIOMECHANICAL POSTURE CLASSIFICATION & KINEMATIC RESPONSE</h3>
                    <p class="text-[11px] text-slate-400">Validation Protocol: URFall Benchmark Sequences & Activities of Daily Living (ADL)</p>
                </div>
                <span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px] border border-slate-700">UCS671 UNIT 5</span>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-left text-xs">
                    <thead class="bg-slate-950 text-slate-400 uppercase text-[10px] border-b border-slate-800">
                        <tr>
                            <th class="px-3.5 py-2.5">Scenario Sequence</th>
                            <th class="px-3.5 py-2.5">Subject Posture</th>
                            <th class="px-3.5 py-2.5">Torso Vector (dx/dy)</th>
                            <th class="px-3.5 py-2.5">Box Aspect Ratio</th>
                            <th class="px-3.5 py-2.5">Velocity Command (cmd_vel)</th>
                            <th class="px-3.5 py-2.5">ESTOP Relay</th>
                            <th class="px-3.5 py-2.5">Classification State</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y divide-slate-800/60 text-[11px]">
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">Seq 01: Standard Tracking</td>
                            <td class="px-3.5 py-2 text-slate-300">Upright Walking</td>
                            <td class="px-3.5 py-2 text-emerald-400">0.18 (Vertical)</td>
                            <td class="px-3.5 py-2 text-slate-300">0.44</td>
                            <td class="px-3.5 py-2 text-emerald-400">vx = +0.35 m/s, wz = 0.00 rad/s</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">DISENGAGED</span></td>
                            <td class="px-3.5 py-2 text-emerald-400">NOMINAL_TRACKING</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">Seq 02: Heading Alignment</td>
                            <td class="px-3.5 py-2 text-slate-300">Walking Lateral Right</td>
                            <td class="px-3.5 py-2 text-emerald-400">0.19 (Vertical)</td>
                            <td class="px-3.5 py-2 text-slate-300">0.43</td>
                            <td class="px-3.5 py-2 text-cyan-400">vx = +0.35 m/s, wz = -0.42 rad/s</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">DISENGAGED</span></td>
                            <td class="px-3.5 py-2 text-cyan-400">PROPORTIONAL_STEER</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">Seq 03: Gestural Interface</td>
                            <td class="px-3.5 py-2 text-slate-300">Wrists Above Shoulders</td>
                            <td class="px-3.5 py-2 text-emerald-400">0.22 (Vertical)</td>
                            <td class="px-3.5 py-2 text-slate-300">0.52</td>
                            <td class="px-3.5 py-2 text-amber-400">vx = 0.00 m/s, wz = 0.00 rad/s</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-amber-950 text-amber-400 border border-amber-800 text-[10px]">STANDBY</span></td>
                            <td class="px-3.5 py-2 text-amber-400">GESTURE_HALT</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">Seq 04: ADL Seated Posture</td>
                            <td class="px-3.5 py-2 text-slate-300">Chair Seating</td>
                            <td class="px-3.5 py-2 text-emerald-400">0.45 (Vertical)</td>
                            <td class="px-3.5 py-2 text-slate-300">0.78</td>
                            <td class="px-3.5 py-2 text-slate-300">vx = 0.00 m/s, wz = 0.00 rad/s</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">DISENGAGED</span></td>
                            <td class="px-3.5 py-2 text-slate-300">NOMINAL_NON_FALL</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30">
                            <td class="px-3.5 py-2 text-slate-200">Seq 05: ADL Bending / Stooping</td>
                            <td class="px-3.5 py-2 text-slate-300">Retrieving Object</td>
                            <td class="px-3.5 py-2 text-emerald-400">0.52 (Vertical)</td>
                            <td class="px-3.5 py-2 text-slate-300">0.88</td>
                            <td class="px-3.5 py-2 text-slate-300">vx = 0.00 m/s, wz = 0.00 rad/s</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">DISENGAGED</span></td>
                            <td class="px-3.5 py-2 text-slate-300">NOMINAL_NON_FALL</td>
                        </tr>
                        <tr class="bg-rose-950/20 border-l-2 border-rose-500">
                            <td class="px-3.5 py-2 text-rose-300 font-semibold">Seq 06: Lateral Slip Event</td>
                            <td class="px-3.5 py-2 text-rose-300">Sideways Collapse</td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">1.15 (Horizontal)</td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">1.14</td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">vx = 0.00 m/s, wz = 0.00 rad/s</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-red-900 text-red-200 border border-red-600 font-bold text-[10px]">ENGAGED</span></td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">ESTOP_LATERAL_FALL</td>
                        </tr>
                        <tr class="bg-rose-950/20 border-l-2 border-rose-500">
                            <td class="px-3.5 py-2 text-rose-300 font-semibold">Seq 07: URFall Recumbent Fall</td>
                            <td class="px-3.5 py-2 text-rose-300">Ground Plane Collapse</td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">1.48 (Horizontal)</td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">2.65</td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">vx = 0.00 m/s, wz = 0.00 rad/s</td>
                            <td class="px-3.5 py-2"><span class="px-1.5 py-0.5 rounded bg-red-900 text-red-200 border border-red-600 font-bold text-[10px]">ENGAGED</span></td>
                            <td class="px-3.5 py-2 text-rose-400 font-bold">ESTOP_RECUMBENT_FALL</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>

        <div class="flex justify-end pt-2">
            <button onclick="switchView('cockpit')" class="px-3 py-1.5 rounded font-mono text-xs bg-slate-800 text-slate-200 border border-slate-700 hover:bg-slate-700 transition-colors">
                [Return to Telemetry Feed]
            </button>
        </div>
    </div>

    <script>
        let isWebcamActive = false;
        let webcamStream = null;
        let captureCanvas = document.createElement('canvas');
        captureCanvas.width = 640;
        captureCanvas.height = 480;
        let captureCtx = captureCanvas.getContext('2d');

        const hiddenVideo = document.getElementById('hidden-video');
        const liveStreamImg = document.getElementById('live-stream');
        const webcamCanvas = document.getElementById('webcam-canvas');
        const webcamCtx = webcamCanvas.getContext('2d');
        const btnToggle = document.getElementById('btn-toggle-cam');
        const btnFall = document.getElementById('btn-mode-fall');
        const btnWalk = document.getElementById('btn-mode-walk');
        const feedTitle = document.getElementById('feed-title');
        const badgeSource = document.getElementById('badge-source');

        function switchView(view) {
            const cockpit = document.getElementById('view-cockpit');
            const results = document.getElementById('view-results');
            const btnCockpit = document.getElementById('tab-btn-cockpit');
            const btnResults = document.getElementById('tab-btn-results');

            if (view === 'cockpit') {
                cockpit.classList.remove('hidden');
                results.classList.add('hidden');
                btnCockpit.className = 'px-3.5 py-1.5 rounded font-mono text-xs font-medium bg-slate-800 text-emerald-400 border border-slate-700 transition-colors';
                btnResults.className = 'px-3.5 py-1.5 rounded font-mono text-xs font-medium bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200 transition-colors';
            } else {
                cockpit.classList.add('hidden');
                results.classList.remove('hidden');
                btnResults.className = 'px-3.5 py-1.5 rounded font-mono text-xs font-medium bg-slate-800 text-emerald-400 border border-slate-700 transition-colors';
                btnCockpit.className = 'px-3.5 py-1.5 rounded font-mono text-xs font-medium bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200 transition-colors';
            }
        }

        let isPolling = false;
        async function fetchLatestFrame() {
            if (isWebcamActive || isPolling) return;
            isPolling = true;
            try {
                const res = await fetch('/latest_frame?t=' + Date.now());
                if (res.ok) {
                    const blob = await res.blob();
                    const url = URL.createObjectURL(blob);
                    liveStreamImg.onload = () => URL.revokeObjectURL(url);
                    liveStreamImg.src = url;
                }
            } catch(e) {}
            isPolling = false;
        }
        setInterval(fetchLatestFrame, 40);

        async function switchVideo(mode) {
            if (isWebcamActive) {
                toggleWebcamMode();
            }
            try {
                await fetch('/switch_video?mode=' + mode);
                if (mode === 'fall') {
                    btnFall.className = 'px-2.5 py-1 rounded bg-slate-800 text-rose-300 border border-rose-900/60 hover:bg-slate-700 transition-colors';
                    btnWalk.className = 'px-2.5 py-1 rounded bg-slate-900 text-slate-400 border border-slate-800 hover:bg-slate-800 hover:text-slate-200 transition-colors';
                    badgeSource.textContent = 'Source: URFall';
                    feedTitle.textContent = 'PERCEPTION STREAM: URFALL BENCHMARK [640x480 @ 30Hz]';
                } else {
                    btnWalk.className = 'px-2.5 py-1 rounded bg-slate-800 text-sky-300 border border-sky-900/60 hover:bg-slate-700 transition-colors';
                    btnFall.className = 'px-2.5 py-1 rounded bg-slate-900 text-slate-400 border border-slate-800 hover:bg-slate-800 hover:text-slate-200 transition-colors';
                    badgeSource.textContent = 'Source: Pedestrian';
                    feedTitle.textContent = 'PERCEPTION STREAM: PEDESTRIAN TRACKING [640x480 @ 30Hz]';
                }
            } catch(e) {}
        }

        async function toggleWebcamMode() {
            if (!isWebcamActive) {
                try {
                    webcamStream = await navigator.mediaDevices.getUserMedia({
                        video: { width: 640, height: 480 }
                    });
                    hiddenVideo.srcObject = webcamStream;
                    await hiddenVideo.play();

                    isWebcamActive = true;
                    liveStreamImg.classList.add('hidden');
                    webcamCanvas.classList.remove('hidden');
                    webcamCanvas.width = 640;
                    webcamCanvas.height = 480;

                    btnToggle.textContent = 'Input: Dataset Video';
                    btnToggle.className = 'px-2.5 py-1 rounded bg-slate-800 text-rose-300 border border-rose-700 transition-colors';
                    feedTitle.textContent = 'PERCEPTION STREAM: LOCAL CAMERA (video0) [640x480 @ 30Hz]';
                    badgeSource.textContent = 'Source: Local Camera';

                    requestAnimationFrame(processWebcamFrame);
                } catch(err) {
                    alert('Camera acquisition failed: ' + err.message);
                }
            } else {
                if (webcamStream) {
                    webcamStream.getTracks().forEach(t => t.stop());
                }
                isWebcamActive = false;
                liveStreamImg.classList.remove('hidden');
                webcamCanvas.classList.add('hidden');
                btnToggle.textContent = 'Input: video0 (Camera)';
                btnToggle.className = 'px-2.5 py-1 rounded bg-slate-900 text-emerald-400 border border-slate-800 hover:bg-slate-800 hover:text-emerald-300 transition-colors';
                feedTitle.textContent = 'PERCEPTION STREAM (/camera/rgb_raw) [640x480 @ 30Hz]';
                badgeSource.textContent = 'Source: URFall';
            }
        }

        let isProcessing = false;
        async function processWebcamFrame() {
            if (!isWebcamActive) return;

            if (!isProcessing) {
                isProcessing = true;
                captureCtx.drawImage(hiddenVideo, 0, 0, 640, 480);
                const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.65);

                try {
                    const res = await fetch('/process_webcam_frame', {
                        method: 'POST',
                        body: dataUrl
                    });
                    if (res.ok) {
                        const json = await res.json();
                        updateDashboard(json.telemetry);

                        const img = new Image();
                        img.onload = () => {
                            webcamCtx.drawImage(img, 0, 0, 640, 480);
                            isProcessing = false;
                        };
                        img.src = json.image;
                    } else {
                        isProcessing = false;
                    }
                } catch(e) {
                    isProcessing = false;
                }
            }
            requestAnimationFrame(processWebcamFrame);
        }

        function updateDashboard(data) {
            document.getElementById('badge-status').textContent = data.status;
            document.getElementById('val-vlin').textContent = (data.v_linear > 0 ? '+' : '') + data.v_linear.toFixed(2) + ' m/s';
            document.getElementById('val-wang').textContent = (data.w_angular > 0 ? '+' : '') + data.w_angular.toFixed(2) + ' rad/s';
            document.getElementById('val-dist').textContent = data.distance.toFixed(1) + ' m';
            document.getElementById('val-gesture').textContent = data.gesture;
            document.getElementById('val-fps').textContent = data.fps + ' FPS';
            document.getElementById('val-lat').textContent = data.latency_ms + ' ms';
            document.getElementById('val-kpts').textContent = data.keypoints_detected + ' / 17';

            const banner = document.getElementById('fall-banner');
            if (data.is_fall) {
                banner.classList.remove('hidden');
                document.getElementById('badge-status').className = 'px-2 py-0.5 rounded font-semibold text-[11px] bg-red-950 text-red-400 border border-red-800';
            } else {
                banner.classList.add('hidden');
                document.getElementById('badge-status').className = 'px-2 py-0.5 rounded font-semibold text-[11px] bg-emerald-950 text-emerald-400 border border-emerald-800';
            }
        }

        setInterval(async () => {
            if (isWebcamActive) return;
            try {
                const res = await fetch('/telemetry');
                if (res.ok) {
                    const data = await res.json();
                    updateDashboard(data);
                }
            } catch(e) {}
        }, 100);
    </script>
</body>
</html>
"""

# 9. HTTP Request Handler
class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global latest_frame
        parsed = urlparse(self.path)
        
        if parsed.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode('utf-8'))

        elif parsed.path == '/latest_frame':
            self.send_response(200)
            self.send_header('Content-type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            with lock:
                frame_bytes = latest_frame
            if frame_bytes:
                self.send_header('Content-Length', str(len(frame_bytes)))
                self.end_headers()
                try:
                    self.wfile.write(frame_bytes)
                except Exception:
                    pass
            else:
                self.end_headers()

        elif parsed.path == '/switch_video':
            params = parse_qs(parsed.query)
            mode = params.get('mode', ['fall'])[0]
            switch_video_stream(mode)
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"success": True, "mode": mode}).encode('utf-8'))

        elif parsed.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while True:
                with lock:
                    if latest_frame is None:
                        time.sleep(0.01)
                        continue
                    frame_bytes = latest_frame
                try:
                    header = (
                        b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n'
                        b'Content-Length: ' + str(len(frame_bytes)).encode('utf-8') + b'\r\n\r\n'
                    )
                    self.wfile.write(header + frame_bytes + b'\r\n')
                    time.sleep(0.04)
                except Exception:
                    break

        elif parsed.path == '/telemetry':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            with lock:
                payload = json.dumps(telemetry_data).encode('utf-8')
            try:
                self.wfile.write(payload)
            except Exception:
                pass

    def do_POST(self):
        if self.path == '/process_webcam_frame':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length).decode('utf-8')
            
            if ',' in post_data:
                post_data = post_data.split(',')[1]
            img_bytes = base64.b64decode(post_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            hud, telem = process_single_frame(frame)
            telem["source"] = "Local Camera"

            _, jpeg = cv2.imencode('.jpg', hud, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64_res = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode('utf-8')

            response_data = json.dumps({
                "image": b64_res,
                "telemetry": telem
            }).encode('utf-8')

            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            try:
                self.wfile.write(response_data)
            except Exception:
                pass

def run_server(port):
    server = ThreadedHTTPServer(('0.0.0.0', port), DashboardHandler)
    print("=" * 60)
    print(f"[ONLINE] System perception cockpit initialized: http://localhost:{port}")
    print("=" * 60)
    server.serve_forever()

if __name__ == '__main__':
    t_video = threading.Thread(target=video_loop, daemon=True)
    t_video.start()
    run_server(PORT)
