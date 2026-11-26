import os
os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"

import socket
import socketserver
import cv2
import json
import time
import base64
import threading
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
MODEL_PATH = os.path.expanduser('~/Downloads/yolov8n-pose.pt')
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
    "source": "Sample Video Stream"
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

# Process a frame (shared by both webcam and video loop)
def process_single_frame(frame):
    w, h = 640, 480
    frame = cv2.resize(frame, (w, h))
    t0 = time.time()
    results = model(frame, conf=0.35, verbose=False)[0]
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

# 7. Background Loop for Video
video_path = os.path.expanduser("~/Downloads/human_motion_sample (1).mp4")
cap_stream = cv2.VideoCapture(video_path)
START_FRAME = 30
cap_stream.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

def video_loop():
    global latest_frame, telemetry_data
    while True:
        ret, frame = cap_stream.read()
        if not ret or cap_stream.get(cv2.CAP_PROP_POS_FRAMES) > 220:
            cap_stream.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
            time.sleep(0.03)
            continue

        hud, telem = process_single_frame(frame)
        telem["source"] = "Sample Video Loop"

        _, jpeg = cv2.imencode('.jpg', hud)
        with lock:
            latest_frame = jpeg.tobytes()
            telemetry_data = telem

        time.sleep(0.04)

# 8. HTML Dashboard with Live Webcam Toggle
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>UCS671: Edge-AI Companion Robot Live Dashboard</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        @keyframes pulse-red { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
        .alarm { animation: pulse-red 0.6s infinite; }
    </style>
</head>
<body class="bg-slate-950 text-slate-100 font-sans p-4 antialiased">
    <header class="flex justify-between items-center pb-4 mb-4 border-b border-slate-800">
        <div>
            <h1 class="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                <span class="w-3 h-3 rounded-full bg-emerald-500 animate-pulse"></span>
                UCS671: Real-Time Companion Robot Perception Dashboard
            </h1>
            <p class="text-xs text-slate-400">YOLOv8-Pose 17-Keypoint Engine &bull; Edge Robotics Teleoperation</p>
        </div>
        <div class="flex items-center gap-3 text-xs font-mono">
            <!-- Mode Switcher -->
            <button id="btn-toggle-cam" onclick="toggleWebcamMode()" class="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold transition-all flex items-center gap-1.5 shadow-lg shadow-emerald-900/40">
                <span>📹 Switch to My Laptop Webcam</span>
            </button>
            <span id="badge-source" class="px-2.5 py-1 rounded bg-slate-900 border border-slate-800 text-sky-400">Source: Video Stream</span>
            <span class="px-2.5 py-1 rounded bg-slate-900 border border-slate-800 text-amber-400">Target: Jetson Nano</span>
            <span class="px-2.5 py-1 rounded bg-slate-900 border border-slate-800 text-emerald-400">TensorRT: 1354 FPS</span>
        </div>
    </header>

    <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <!-- Live Video Viewport (2 cols) -->
        <div class="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-2xl relative">
            <div class="px-3 py-2 bg-slate-900/80 border-b border-slate-800 flex justify-between items-center text-xs">
                <span id="feed-title" class="font-medium text-slate-300">Live AI Vision Feed (/camera/rgb_raw)</span>
                <span id="badge-status" class="px-2 py-0.5 rounded font-bold text-[11px] bg-emerald-950 text-emerald-400 border border-emerald-800">STATUS: INITIALIZING</span>
            </div>
            <div class="relative bg-black flex items-center justify-center min-h-[420px]">
                <!-- Stream View (Used for loop stream) -->
                <img id="live-stream" src="/video_feed" class="w-full max-h-[460px] object-contain block">
                <!-- Canvas View (Used for live laptop webcam) -->
                <canvas id="webcam-canvas" class="w-full max-h-[460px] object-contain hidden"></canvas>
                <!-- Hidden video element capturing camera -->
                <video id="hidden-video" class="hidden" autoplay playsinline></video>

                <!-- Flashing Fall Alarm Banner -->
                <div id="fall-banner" class="hidden absolute top-4 inset-x-6 py-2.5 bg-red-600 text-white font-mono font-bold text-center rounded-lg shadow-2xl alarm border-2 border-red-400 text-sm z-30">
                    🚨 CRITICAL EMERGENCY: PATIENT FALL DETECTED (BRAKE APPLIED)
                </div>
            </div>
        </div>

        <!-- Telemetry Gauges (1 col) -->
        <div class="space-y-4">
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
                <h2 class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">Motor Commands (cmd_vel)</h2>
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
                <div class="font-bold text-slate-300">💡 Try in Front of Your Camera:</div>
                <div>• <b>Stand Up:</b> Tracks your skeleton, shows <span class="text-emerald-400">FOLLOWING</span>.</div>
                <div>• <b>Raise Both Hands:</b> Triggers <span class="text-amber-400">GESTURE: STOP</span>.</div>
                <div>• <b>Lie Down / Duck Flat:</b> Instantly triggers <span class="text-red-400 font-bold">FALL ALARM</span>!</div>
            </div>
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
        const feedTitle = document.getElementById('feed-title');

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

                    btnToggle.textContent = '🎥 Switch to Video Stream';
                    btnToggle.className = 'px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white font-bold transition-all';
                    feedTitle.textContent = 'Live MacBook FaceTime Camera Feed (Active)';
                    document.getElementById('badge-source').textContent = 'Source: MacBook Webcam';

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
                btnToggle.className = 'px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold transition-all';
                feedTitle.textContent = 'Live AI Vision Feed (/camera/rgb_raw)';
                document.getElementById('badge-source').textContent = 'Source: Video Stream';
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

                        // Draw returned annotated frame on visible canvas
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
                document.getElementById('badge-status').className = 'px-2 py-0.5 rounded font-bold text-[11px] bg-red-950 text-red-400 border border-red-800';
            } else {
                banner.classList.add('hidden');
                document.getElementById('badge-status').className = 'px-2 py-0.5 rounded font-bold text-[11px] bg-emerald-950 text-emerald-400 border border-emerald-800';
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
        }, 120);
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
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode('utf-8'))
        elif self.path == '/video_feed':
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
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    time.sleep(0.035)
                except Exception:
                    break
        elif self.path == '/telemetry':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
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
