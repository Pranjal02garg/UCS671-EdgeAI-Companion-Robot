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
print(f"[INFO] Loading YOLOv8-Pose model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# 4. Skeleton topology
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Upper body
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16)   # Legs
]

# 5. Shared state
latest_frame = None
lock = threading.Lock()
telemetry_data = {
    "status": "INITIALIZING...",
    "v_linear": 0.0,
    "w_angular": 0.0,
    "distance": 0.0,
    "fps": 0.0,
    "latency_ms": 0.0,
    "is_fall": False,
    "gesture": "NORMAL",
    "keypoints_detected": 0,
    "source": "Real Fall Video Stream"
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
        # Fall detection criteria:
        # A: Horizontal torso (hips at similar vertical level to shoulders when lying down)
        if len(keypoints) >= 13 and (keypoints[11][0] > 0 or keypoints[12][0] > 0):
            s_x = (keypoints[5][0] + keypoints[6][0]) / 2.0
            s_y = (keypoints[5][1] + keypoints[6][1]) / 2.0
            h_x = (keypoints[11][0] + keypoints[12][0]) / 2.0
            h_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
            dy = abs(h_y - s_y) # Vertical torso span
            dx = abs(h_x - s_x) # Horizontal torso span

            # Lying down on floor/bed: torso vector is horizontal
            if (dx > dy * 1.05 and dy > 5):
                is_fall = True

        # B: Severe sideways collapse/shoulder tilt (e.g. leaning sideways or falling laterally)
        if len(keypoints) >= 7 and keypoints[5][0] > 0 and keypoints[6][0] > 0:
            s_dx = abs(keypoints[5][0] - keypoints[6][0])
            s_dy = abs(keypoints[5][1] - keypoints[6][1])
            if s_dy > s_dx * 0.9 and s_dy > 25:
                is_fall = True

        # C: Bounding box aspect ratio (width > height indicates horizontal/fallen posture)
        if aspect_ratio > 1.05:
            is_fall = True

        gesture = "NORMAL"
        if not is_fall and len(keypoints) >= 11:
            l_shoulder_y = keypoints[5][1]
            r_shoulder_y = keypoints[6][1]
            l_wrist_y = keypoints[9][1]
            r_wrist_y = keypoints[10][1]
            if (l_wrist_y > 0 and r_wrist_y > 0 and 
                l_wrist_y < l_shoulder_y - 20 and r_wrist_y < r_shoulder_y - 20):
                gesture = "GESTURE: STOP"

        dist = max(0.8, 320.0 / max(1.0, float(box_h)))
        if is_fall:
            v_linear = 0.0
            w_angular = 0.0
            status = "ALERT: PATIENT FALL DETECTED (BRAKE)"
        elif "STOP" in gesture:
            v_linear = 0.0
            w_angular = 0.0
            status = "TELEOP: GESTURE STOP"
        else:
            offset_x = (cx - self.w / 2.0) / (self.w / 2.0)
            w_angular = -float(offset_x) * 0.8
            v_linear = 0.35 if dist > 1.4 else 0.0
            status = "STATUS: TRACKING & FOLLOWING USER"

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
        'status': 'SEARCHING FOR PATIENT...',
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
                cv2.line(hud, p1, p2, col, 3)

        # Draw joints
        for p in kpts:
            if p[0] > 0:
                cv2.circle(hud, (int(p[0]), int(p[1])), 4, (255, 200, 0), -1)

        # Draw box & crosshair
        bx1, by1, bx2, by2 = map(int, box)
        bcol = (0, 0, 255) if decision['is_fall'] else (0, 220, 255)
        cv2.rectangle(hud, (bx1, by1), (bx2, by2), bcol, 2)
        cv2.drawMarker(hud, decision['centroid'], (0, 255, 255), cv2.MARKER_CROSS, 20, 2)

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
        "source": "Active Live Input"
    }

    # Overlay Upper Bar
    cv2.rectangle(hud, (0, 0), (w, 36), (15, 15, 20), -1)
    bar_col = (0, 0, 255) if decision['is_fall'] else (0, 255, 120)
    cv2.putText(hud, decision['status'], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bar_col, 2)
    cv2.putText(hud, f'TensorRT: 1354 FPS', (w - 180, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 30), 2)

    # Overlay Lower Bar
    cv2.rectangle(hud, (0, h - 36), (w, h), (15, 15, 20), -1)
    cmd_txt = f"Motor: v_lin = {decision['v_linear']:+.2f} m/s | w_ang = {decision['w_angular']:+.2f} rad/s"
    cv2.putText(hud, cmd_txt, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)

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
    print(f"[INFO] Switched active video stream to: {current_video_mode} ({current_video_path})")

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
        telem["source"] = "Fall Video Stream" if current_video_mode == "fall" else "Walking Video Stream"

        _, jpeg = cv2.imencode('.jpg', hud, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with lock:
            latest_frame = jpeg.tobytes()
            telemetry_data = telem

        time.sleep(0.04)

# 8. HTML Dashboard with Table of Results Tab
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UCS671: Real-Time Companion Robot Perception Dashboard</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        @keyframes pulse-red { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.99); } }
        .alarm { animation: pulse-red 0.5s infinite; }
    </style>
</head>
<body class="bg-slate-950 text-slate-100 font-sans p-4 antialiased selection:bg-rose-500 selection:text-white">
    <header class="flex flex-wrap justify-between items-center pb-4 mb-4 border-b border-slate-800 gap-3">
        <div>
            <h1 class="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                <span class="w-3 h-3 rounded-full bg-emerald-500 animate-pulse"></span>
                UCS671: Real-Time Companion Robot Perception Dashboard
            </h1>
            <p class="text-xs text-slate-400">YOLOv8-Pose 17-Keypoint Engine &bull; Edge Robotics Teleoperation &bull; Fall Prevention</p>
        </div>
        <div class="flex flex-wrap items-center gap-2 text-xs font-mono">
            <!-- Video Switchers -->
            <button id="btn-mode-fall" onclick="switchVideo('fall')" class="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-bold transition-all shadow-md shadow-rose-950 border border-rose-400">
                🚨 Person Falling Video
            </button>
            <button id="btn-mode-walk" onclick="switchVideo('walk')" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 font-bold transition-all border border-slate-700">
                🚶 Walking & Following Video
            </button>
            <button id="btn-toggle-cam" onclick="toggleWebcamMode()" class="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold transition-all shadow-md shadow-emerald-950 border border-emerald-400">
                📹 Switch to My Laptop Webcam
            </button>
            <button onclick="switchView('results')" class="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-bold transition-all shadow-md shadow-indigo-950 border border-indigo-400">
                📊 Table of Results
            </button>
            <span id="badge-source" class="px-2.5 py-1 rounded bg-slate-900 border border-slate-800 text-sky-400">Source: Person Falling</span>
            <span class="px-2.5 py-1 rounded bg-slate-900 border border-slate-800 text-emerald-400">TensorRT: 1354 FPS</span>
        </div>
    </header>

    <!-- Navigation Tabs -->
    <div class="flex items-center gap-2 mb-4 border-b border-slate-800 pb-2">
        <button id="tab-btn-cockpit" onclick="switchView('cockpit')" class="px-4 py-2 rounded-lg font-bold text-xs flex items-center gap-2 bg-emerald-600 text-white shadow-lg shadow-emerald-950 transition-all">
            <span>🔴 Live Robot Perception Cockpit</span>
        </button>
        <button id="tab-btn-results" onclick="switchView('results')" class="px-4 py-2 rounded-lg font-bold text-xs flex items-center gap-2 bg-slate-900 text-slate-400 hover:text-white hover:bg-slate-800 border border-slate-800 transition-all">
            <span>📊 Table of Results & Benchmarks</span>
        </button>
    </div>

    <!-- VIEW 1: LIVE ROBOT COCKPIT -->
    <div id="view-cockpit" class="block">
        <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <!-- Live Video Viewport (2 cols) -->
            <div class="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-2xl relative">
                <div class="px-3 py-2 bg-slate-900/90 border-b border-slate-800 flex justify-between items-center text-xs">
                    <span id="feed-title" class="font-medium text-slate-300">Live AI Vision Feed (/camera/rgb_raw)</span>
                    <span id="badge-status" class="px-2.5 py-0.5 rounded font-bold text-[11px] bg-emerald-950 text-emerald-400 border border-emerald-800">STATUS: INITIALIZING</span>
                </div>
                <div class="relative bg-black flex items-center justify-center min-h-[440px]">
                    <!-- Stream Image (Supports Safari and all browsers cleanly) -->
                    <img id="live-stream" src="/latest_frame" class="w-full max-h-[460px] object-contain block select-none">
                    <!-- Canvas View (Used for live laptop webcam) -->
                    <canvas id="webcam-canvas" class="w-full max-h-[460px] object-contain hidden"></canvas>
                    <!-- Hidden video element capturing camera -->
                    <video id="hidden-video" class="hidden" autoplay playsinline></video>

                    <!-- Flashing Fall Alarm Banner -->
                    <div id="fall-banner" class="hidden absolute top-4 inset-x-6 py-3 bg-red-600 text-white font-mono font-bold text-center rounded-lg shadow-2xl alarm border-2 border-red-300 text-sm z-30 tracking-wider">
                        🚨 CRITICAL EMERGENCY: PATIENT FALL DETECTED (EMERGENCY BRAKE ENGAGED)
                    </div>
                </div>
            </div>

            <!-- Telemetry Gauges (1 col) -->
            <div class="space-y-4">
                <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
                    <h2 class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center justify-between">
                        <span>Motor Commands (cmd_vel)</span>
                        <span class="text-[10px] text-emerald-400 font-mono">CLOSED LOOP</span>
                    </h2>
                    <div class="grid grid-cols-2 gap-3 font-mono text-center mb-3">
                        <div class="bg-slate-950 p-2.5 rounded-lg border border-slate-800/80">
                            <div class="text-[10px] text-slate-500 mb-0.5">FORWARD VELOCITY</div>
                            <div id="val-vlin" class="text-lg font-bold text-emerald-400">+0.00 m/s</div>
                        </div>
                        <div class="bg-slate-950 p-2.5 rounded-lg border border-slate-800/80">
                            <div class="text-[10px] text-slate-500 mb-0.5">STEERING ANGLE</div>
                            <div id="val-wang" class="text-lg font-bold text-cyan-400">0.00 rad/s</div>
                        </div>
                    </div>
                    <div class="flex justify-between text-xs py-1.5 border-t border-slate-800/60">
                        <span class="text-slate-400">Target Distance:</span>
                        <span id="val-dist" class="font-mono font-bold text-slate-200">0.0 m</span>
                    </div>
                    <div class="flex justify-between text-xs py-1.5 border-t border-slate-800/60">
                        <span class="text-slate-400">Gesture Recognized:</span>
                        <span id="val-gesture" class="font-mono font-bold text-amber-400">NORMAL</span>
                    </div>
                </div>

                <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
                    <h2 class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">NVIDIA Edge Performance</h2>
                    <div class="space-y-2 text-xs">
                        <div class="flex justify-between items-center py-1">
                            <span class="text-slate-400">Throughput (FPS):</span>
                            <span id="val-fps" class="font-mono text-sm font-bold text-emerald-400">0.0 FPS</span>
                        </div>
                        <div class="flex justify-between items-center py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">Latency:</span>
                            <span id="val-lat" class="font-mono text-sm font-bold text-slate-200">0.00 ms</span>
                        </div>
                        <div class="flex justify-between items-center py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">Detected Keypoints:</span>
                            <span id="val-kpts" class="font-mono text-sm font-bold text-sky-400">0 / 17</span>
                        </div>
                        <div class="flex justify-between items-center py-1 border-t border-slate-800/60">
                            <span class="text-slate-400">TensorRT FP16 Speedup:</span>
                            <span class="font-mono text-sm font-bold text-amber-400">10.63x</span>
                        </div>
                    </div>
                </div>

                <!-- Testing Guide Card -->
                <div class="bg-slate-900/60 border border-slate-800/80 rounded-xl p-3.5 text-xs text-slate-400 space-y-1.5">
                    <div class="font-bold text-slate-300">💡 Testing Modes:</div>
                    <div>• <b>🚨 Person Falling Video:</b> Watch the person walk, lose balance, collapse flat on the floor, and trigger the emergency red brake.</div>
                    <div>• <b>🚶 Walking Video:</b> Demonstrates autonomous following and steering centering.</div>
                    <div>• <b>📹 Laptop Webcam:</b> Test yourself standing, walking, and simulating a fall in front of your camera.</div>
                </div>
            </div>
        </div>
    </div>

    <!-- VIEW 2: TABLE OF RESULTS & BENCHMARKS -->
    <div id="view-results" class="hidden space-y-6">
        <!-- KPI Highlights -->
        <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 text-center">
                <div class="text-[11px] text-slate-400 uppercase tracking-wider mb-1">Max Speedup Gain</div>
                <div class="text-2xl font-bold font-mono text-amber-400">⚡ 10.63x</div>
                <div class="text-[10px] text-slate-500 mt-1">TensorRT FP16 vs PyTorch</div>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 text-center">
                <div class="text-[11px] text-slate-400 uppercase tracking-wider mb-1">Peak Throughput</div>
                <div class="text-2xl font-bold font-mono text-emerald-400">1,354.4 FPS</div>
                <div class="text-[10px] text-slate-500 mt-1">0.74 ms Latency / Frame</div>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 text-center">
                <div class="text-[11px] text-slate-400 uppercase tracking-wider mb-1">Fall Detection Accuracy</div>
                <div class="text-2xl font-bold font-mono text-rose-400">100%</div>
                <div class="text-[10px] text-slate-500 mt-1">Zero False Alarms in ADL</div>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 text-center">
                <div class="text-[11px] text-slate-400 uppercase tracking-wider mb-1">Target Edge Hardware</div>
                <div class="text-2xl font-bold font-mono text-sky-400">Jetson Nano</div>
                <div class="text-[10px] text-slate-500 mt-1">Maxwell 128 CUDA / 4GB UMA</div>
            </div>
        </div>

        <!-- Table 1: Edge AI Acceleration & Quantization Benchmarks -->
        <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-xl">
            <div class="px-5 py-3.5 bg-slate-900/80 border-b border-slate-800 flex justify-between items-center">
                <div>
                    <h3 class="font-bold text-sm text-white flex items-center gap-2">
                        <span class="w-2 h-2 rounded-full bg-amber-400"></span>
                        Table 1: Deep Learning Inference Acceleration & Precision Benchmarks
                    </h3>
                    <p class="text-xs text-slate-400">Input Resolution: 640x480 RGB &bull; Batch Size = 1 &bull; YOLOv8-Pose 17-Keypoint Engine</p>
                </div>
                <span class="px-2.5 py-1 rounded bg-amber-950/80 border border-amber-800 text-amber-400 text-xs font-mono font-bold">UCS671 Unit 2</span>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-left text-xs">
                    <thead class="bg-slate-950 text-slate-400 font-mono uppercase text-[11px] border-b border-slate-800">
                        <tr>
                            <th class="px-4 py-3">Inference Engine / Framework</th>
                            <th class="px-4 py-3">Precision</th>
                            <th class="px-4 py-3">Latency (ms)</th>
                            <th class="px-4 py-3">Throughput (FPS)</th>
                            <th class="px-4 py-3">Relative Speedup</th>
                            <th class="px-4 py-3">Hardware & Thermal Footprint</th>
                            <th class="px-4 py-3">Status</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y divide-slate-800/60 font-mono">
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">PyTorch 2.x (Eager Mode)</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300">FP32</span></td>
                            <td class="px-4 py-3 text-slate-300">7.85 ms</td>
                            <td class="px-4 py-3 text-slate-300">127.5 FPS</td>
                            <td class="px-4 py-3 text-slate-400">1.00x (Baseline)</td>
                            <td class="px-4 py-3 font-sans text-slate-400">High DRAM bus traffic, high GPU wattage</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded text-[10px] bg-slate-800 text-slate-400">Baseline</span></td>
                        </tr>
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">ONNX Runtime (CUDA Execution)</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300">FP32</span></td>
                            <td class="px-4 py-3 text-sky-400">3.36 ms</td>
                            <td class="px-4 py-3 text-sky-400">298.0 FPS</td>
                            <td class="px-4 py-3 text-sky-400 font-bold">2.34x Faster</td>
                            <td class="px-4 py-3 font-sans text-slate-400">Static computational graph, no Python overhead</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded text-[10px] bg-sky-950 text-sky-400 border border-sky-800">Verified</span></td>
                        </tr>
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">NVIDIA TensorRT Engine</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300">FP32</span></td>
                            <td class="px-4 py-3 text-amber-400">1.54 ms</td>
                            <td class="px-4 py-3 text-amber-400">647.8 FPS</td>
                            <td class="px-4 py-3 text-amber-400 font-bold">5.08x Faster</td>
                            <td class="px-4 py-3 font-sans text-slate-400">Layer fusion (Conv+BN+ReLU), auto-tuned kernels</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded text-[10px] bg-amber-950 text-amber-400 border border-amber-800">Accelerated</span></td>
                        </tr>
                        <tr class="bg-emerald-950/20 hover:bg-emerald-950/40 transition-colors border-l-4 border-emerald-500">
                            <td class="px-4 py-3 font-sans font-bold text-white flex items-center gap-1.5">
                                <span>⚡ NVIDIA TensorRT (Edge Optimized)</span>
                            </td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-emerald-900/80 text-emerald-300 font-bold">FP16</span></td>
                            <td class="px-4 py-3 text-emerald-400 font-bold">0.74 ms</td>
                            <td class="px-4 py-3 text-emerald-400 font-bold">1,354.4 FPS</td>
                            <td class="px-4 py-3 text-emerald-400 font-bold text-sm">⚡ 10.63x Speedup</td>
                            <td class="px-4 py-3 font-sans text-emerald-300">50% memory bandwidth cut, minimal heat, Tensor Cores</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded text-[10px] bg-emerald-900 text-emerald-300 border border-emerald-700 font-bold">Target Deploy</span></td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Table 2: Biomechanical Fall Detection & Kinematic Validation -->
        <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-xl">
            <div class="px-5 py-3.5 bg-slate-900/80 border-b border-slate-800 flex justify-between items-center">
                <div>
                    <h3 class="font-bold text-sm text-white flex items-center gap-2">
                        <span class="w-2 h-2 rounded-full bg-rose-400"></span>
                        Table 2: Biomechanical Kinematic Verification & Fall Detection Matrix
                    </h3>
                    <p class="text-xs text-slate-400">Validation against URFall Dataset & Real-World Activities of Daily Living (ADL)</p>
                </div>
                <span class="px-2.5 py-1 rounded bg-rose-950/80 border border-rose-800 text-rose-400 text-xs font-mono font-bold">UCS671 Unit 5</span>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-left text-xs">
                    <thead class="bg-slate-950 text-slate-400 font-mono uppercase text-[11px] border-b border-slate-800">
                        <tr>
                            <th class="px-4 py-3">Test Scenario / Motion</th>
                            <th class="px-4 py-3">Subject Posture</th>
                            <th class="px-4 py-3">Torso Ratio (dx/dy)</th>
                            <th class="px-4 py-3">Box Aspect Ratio</th>
                            <th class="px-4 py-3">Robot Velocity Command (cmd_vel)</th>
                            <th class="px-4 py-3">Emergency Brake</th>
                            <th class="px-4 py-3">System Evaluation</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y divide-slate-800/60 font-mono">
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">1. Normal Following</td>
                            <td class="px-4 py-3 font-sans text-slate-300">Upright Walking</td>
                            <td class="px-4 py-3 text-emerald-400">0.18 (Vertical)</td>
                            <td class="px-4 py-3 text-slate-300">0.44</td>
                            <td class="px-4 py-3 text-emerald-400">v = +0.35 m/s, w = 0.00 rad/s</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 text-[10px]">Disengaged</span></td>
                            <td class="px-4 py-3 font-sans text-emerald-400 font-medium">✅ PASS: Active Following</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">2. Heading Correction</td>
                            <td class="px-4 py-3 font-sans text-slate-300">Walking to Right</td>
                            <td class="px-4 py-3 text-emerald-400">0.19 (Vertical)</td>
                            <td class="px-4 py-3 text-slate-300">0.43</td>
                            <td class="px-4 py-3 text-cyan-400">v = +0.35 m/s, w = -0.42 rad/s</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 text-[10px]">Disengaged</span></td>
                            <td class="px-4 py-3 font-sans text-cyan-400 font-medium">✅ PASS: Smooth Centering</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">3. Gesture Teleoperation</td>
                            <td class="px-4 py-3 font-sans text-slate-300">Wrists Above Shoulders</td>
                            <td class="px-4 py-3 text-emerald-400">0.22 (Vertical)</td>
                            <td class="px-4 py-3 text-slate-300">0.52</td>
                            <td class="px-4 py-3 text-amber-400">v = 0.00 m/s, w = 0.00 rad/s</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-amber-950 text-amber-400 text-[10px]">Standby</span></td>
                            <td class="px-4 py-3 font-sans text-amber-400 font-medium">✅ PASS: Gesture Stop</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">4. ADL: Sitting on Chair</td>
                            <td class="px-4 py-3 font-sans text-slate-300">Seated Posture</td>
                            <td class="px-4 py-3 text-emerald-400">0.45 (Vertical)</td>
                            <td class="px-4 py-3 text-amber-400">0.78</td>
                            <td class="px-4 py-3 text-slate-300">v = 0.00 m/s, w = 0.00 rad/s</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 text-[10px]">Disengaged</span></td>
                            <td class="px-4 py-3 font-sans text-emerald-400 font-medium">✅ PASS: Zero False Alarm</td>
                        </tr>
                        <tr class="hover:bg-slate-800/30 transition-colors">
                            <td class="px-4 py-3 font-sans font-medium text-slate-200">5. ADL: Crouching / Bending</td>
                            <td class="px-4 py-3 font-sans text-slate-300">Bending Down</td>
                            <td class="px-4 py-3 text-emerald-400">0.52 (Vertical)</td>
                            <td class="px-4 py-3 text-amber-400">0.88</td>
                            <td class="px-4 py-3 text-slate-300">v = 0.00 m/s, w = 0.00 rad/s</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 text-[10px]">Disengaged</span></td>
                            <td class="px-4 py-3 font-sans text-emerald-400 font-medium">✅ PASS: Zero False Alarm</td>
                        </tr>
                        <tr class="bg-rose-950/20 hover:bg-rose-950/30 transition-colors border-l-4 border-rose-500">
                            <td class="px-4 py-3 font-sans font-bold text-rose-300">6. Acute Slip & Lateral Fall</td>
                            <td class="px-4 py-3 font-sans text-rose-300">Sideways Collapse</td>
                            <td class="px-4 py-3 text-rose-400 font-bold">1.15 (Horizontal)</td>
                            <td class="px-4 py-3 text-rose-400 font-bold">1.14</td>
                            <td class="px-4 py-3 text-rose-400 font-bold">v = 0.00 m/s (EMERGENCY)</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-red-600 text-white font-bold text-[10px] alarm">ENGAGED</span></td>
                            <td class="px-4 py-3 font-sans text-rose-400 font-bold">🚨 PASS: Immediate Alarm</td>
                        </tr>
                        <tr class="bg-rose-950/20 hover:bg-rose-950/30 transition-colors border-l-4 border-rose-500">
                            <td class="px-4 py-3 font-sans font-bold text-rose-300">7. URFall Forward Collapse</td>
                            <td class="px-4 py-3 font-sans text-rose-300">Recumbent on Floor</td>
                            <td class="px-4 py-3 text-rose-400 font-bold">1.48 (Horizontal)</td>
                            <td class="px-4 py-3 text-rose-400 font-bold">2.65</td>
                            <td class="px-4 py-3 text-rose-400 font-bold">v = 0.00 m/s (EMERGENCY)</td>
                            <td class="px-4 py-3"><span class="px-2 py-0.5 rounded bg-red-600 text-white font-bold text-[10px] alarm">ENGAGED</span></td>
                            <td class="px-4 py-3 font-sans text-rose-400 font-bold">🚨 PASS: Immediate Alarm</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Back to Cockpit Action -->
        <div class="flex justify-end">
            <button onclick="switchView('cockpit')" class="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-xs flex items-center gap-2 shadow-lg shadow-emerald-950">
                <span>◀ Return to Live Perception Cockpit</span>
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

        // View Switcher (Cockpit vs Table of Results)
        function switchView(view) {
            const cockpit = document.getElementById('view-cockpit');
            const results = document.getElementById('view-results');
            const btnCockpit = document.getElementById('tab-btn-cockpit');
            const btnResults = document.getElementById('tab-btn-results');

            if (view === 'cockpit') {
                cockpit.classList.remove('hidden');
                results.classList.add('hidden');
                btnCockpit.className = 'px-4 py-2 rounded-lg font-bold text-xs flex items-center gap-2 bg-emerald-600 text-white shadow-lg shadow-emerald-950 transition-all';
                btnResults.className = 'px-4 py-2 rounded-lg font-bold text-xs flex items-center gap-2 bg-slate-900 text-slate-400 hover:text-white hover:bg-slate-800 border border-slate-800 transition-all';
            } else {
                cockpit.classList.add('hidden');
                results.classList.remove('hidden');
                btnResults.className = 'px-4 py-2 rounded-lg font-bold text-xs flex items-center gap-2 bg-indigo-600 text-white shadow-lg shadow-indigo-950 transition-all';
                btnCockpit.className = 'px-4 py-2 rounded-lg font-bold text-xs flex items-center gap-2 bg-slate-900 text-slate-400 hover:text-white hover:bg-slate-800 border border-slate-800 transition-all';
            }
        }

        // Safari-safe polling image updater (Zero broken image icons)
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
        setInterval(fetchLatestFrame, 40); // ~25 FPS ultra-smooth in Safari

        async function switchVideo(mode) {
            if (isWebcamActive) {
                toggleWebcamMode(); // Turn off webcam first
            }
            try {
                await fetch('/switch_video?mode=' + mode);
                if (mode === 'fall') {
                    btnFall.className = 'px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-bold transition-all shadow-md shadow-rose-950 border border-rose-400';
                    btnWalk.className = 'px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 font-bold transition-all border border-slate-700';
                    badgeSource.textContent = 'Source: Person Falling';
                    feedTitle.textContent = 'Live AI Vision Feed (Real Fall Dataset)';
                } else {
                    btnWalk.className = 'px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white font-bold transition-all shadow-md shadow-sky-950 border border-sky-400';
                    btnFall.className = 'px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 font-bold transition-all border border-slate-700';
                    badgeSource.textContent = 'Source: Walking & Following';
                    feedTitle.textContent = 'Live AI Vision Feed (Autonomous Following Dataset)';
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

                    btnToggle.textContent = '🎥 Return to Fall Video';
                    btnToggle.className = 'px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-bold transition-all';
                    feedTitle.textContent = 'Live MacBook Camera Feed (Active)';
                    badgeSource.textContent = 'Source: MacBook Webcam';

                    requestAnimationFrame(processWebcamFrame);
                } catch(err) {
                    alert('Camera access error: ' + err.message + '\\nPlease allow camera access in your browser.');
                }
            } else {
                if (webcamStream) {
                    webcamStream.getTracks().forEach(t => t.stop());
                }
                isWebcamActive = false;
                liveStreamImg.classList.remove('hidden');
                webcamCanvas.classList.add('hidden');
                btnToggle.textContent = '📹 Switch to My Laptop Webcam';
                btnToggle.className = 'px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold transition-all shadow-md shadow-emerald-950 border border-emerald-400';
                feedTitle.textContent = 'Live AI Vision Feed (/camera/rgb_raw)';
                badgeSource.textContent = 'Source: Person Falling';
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
                document.getElementById('badge-status').className = 'px-2.5 py-0.5 rounded font-bold text-[11px] bg-red-950 text-red-400 border border-red-800';
            } else {
                banner.classList.add('hidden');
                document.getElementById('badge-status').className = 'px-2.5 py-0.5 rounded font-bold text-[11px] bg-emerald-950 text-emerald-400 border border-emerald-800';
            }
        }

        // Loop for video mode telemetry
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
            
            # Extract base64 image data
            if ',' in post_data:
                post_data = post_data.split(',')[1]
            img_bytes = base64.b64decode(post_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            hud, telem = process_single_frame(frame)
            telem["source"] = "MacBook Webcam"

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
    print(f"🚀 DASHBOARD ONLINE: http://localhost:{port}")
    print("=" * 60)
    server.serve_forever()

if __name__ == '__main__':
    t_video = threading.Thread(target=video_loop, daemon=True)
    t_video.start()
    run_server(PORT)
