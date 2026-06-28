import os
import urllib.request
import numpy as np
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import threading
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

# Setup matplotlib and seaborn styles for plotting
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.size': 11})

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = "face_landmarker.task"
MODEL_CLASSIFIER_PATH = "yawn_detector.joblib"

# Ensure the MediaPipe model exists
if not os.path.exists(MODEL_PATH):
    print("Downloading face_landmarker.task...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download completed!")

# Check if classifier model exists
if not os.path.exists(MODEL_CLASSIFIER_PATH):
    raise FileNotFoundError(f"Error: Trained model '{MODEL_CLASSIFIER_PATH}' not found. Please train it first.")

# Load models
print("Loading yawning detector model...")
model = joblib.load(MODEL_CLASSIFIER_PATH)
print("Model loaded successfully!")

# Initialize MediaPipe Face Landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)
detector_lock = threading.Lock()

# Load yawn_model.js content for client-side processing
yawn_model_path = os.path.join(os.path.dirname(__file__), "yawn_model.js")
if os.path.exists(yawn_model_path):
    with open(yawn_model_path, "r", encoding="utf-8") as f:
        yawn_model_js = f.read()
else:
    yawn_model_js = ""

webcam_html_layout = """
<div class="webcam-app-container" style="display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 1.2rem; width: 100%;">
    <div id="loading-status" style="color: #94a3b8; font-size: 1.1rem; text-align: center; padding: 2.5rem; background-color: #1e293b; border-radius: 16px; border: 1px solid #334155; width: 100%; max-width: 360px;">
        <div class="spinner" style="border: 4px solid rgba(255,255,255,0.1); width: 40px; height: 40px; border-radius: 50%; border-left-color: #8b5cf6; animation: spin 1s linear infinite; margin: 0 auto 15px auto;"></div>
        <div id="loading-text">Initializing MediaPipe Face Landmarker...</div>
    </div>
    
    <div id="webcam-wrapper" style="position: relative; display: none; width: 100%; max-width: 360px; aspect-ratio: 3/4; border-radius: 16px; overflow: hidden; border: 2px solid #8b5cf6; box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.4); background-color: #0f172a; margin: 0 auto;">
        <video id="webcam-element" autoplay playsinline style="display: none;"></video>
        <canvas id="webcam-canvas" width="360" height="480" style="width: 100%; height: 100%; display: block;"></canvas>
    </div>
    
    <div id="webcam-controls" style="display: none; gap: 1rem; justify-content: center; width: 100%;">
        <button id="camera-toggle-btn" style="background-color: #8b5cf6; color: #ffffff; border: none; padding: 0.85rem 2.5rem; border-radius: 10px; font-weight: 700; cursor: pointer; font-size: 1.05rem; transition: all 0.2s; box-shadow: 0 4px 6px -1px rgba(139, 92, 246, 0.3);">Start Webcam</button>
    </div>
</div>

<style>
@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
#camera-toggle-btn:hover {
    background-color: #1d4ed8;
    transform: translateY(-1px);
}
#camera-toggle-btn:active {
    transform: translateY(1px);
}
</style>
"""

webcam_js_script = """
<script type="module">
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/vision_bundle.mjs";

// INJECT_MODEL_HERE

let faceLandmarker = null;
let webcamRunning = false;
let earBuffer = [];
let marBuffer = [];
let consecutiveClosedFrames = 0;
let yawnPrediction = 0;
let yawnProba = 0.0;
let alertStatus = "ACTIVE / ALERT";
let alertColor = "#00ff00";
let lastTime = 0;
let fps = 0;
let lastTimestamp = -1;

// Global variables for elements
let videoElement = null;
let canvasElement = null;
let ctx = null;
let loadingStatus = null;
let loadingText = null;
let webcamWrapper = null;
let webcamControls = null;
let cameraToggleBtn = null;

// Stats helper
function getStats(arr) {
    const sum = arr.reduce((a, b) => a + b, 0);
    const mean = sum / arr.length;
    const min = Math.min(...arr);
    const max = Math.max(...arr);
    const sqDiff = arr.map(v => Math.pow(v - mean, 2));
    const std = Math.sqrt(sqDiff.reduce((a, b) => a + b, 0) / arr.length);
    return { mean, std, min, max };
}

// Distance helper
function euclideanDistance(p1, p2) {
    return Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));
}

// Aspect ratio calculations
function calculateEAR(landmarks) {
    const p1 = landmarks[362]; // left corner
    const p4 = landmarks[263]; // right corner
    const p2 = landmarks[385]; // top lid mid-left
    const p6 = landmarks[380]; // bottom lid mid-left
    const p3 = landmarks[387]; // top lid mid-right
    const p5 = landmarks[373]; // bottom lid mid-right
    
    const leftEAR = (euclideanDistance(p2, p6) + euclideanDistance(p3, p5)) / (2.0 * euclideanDistance(p1, p4) + 1e-6);
    
    const p1_r = landmarks[33];  // right corner
    const p4_r = landmarks[133]; // left corner
    const p2_r = landmarks[160]; // top lid mid-left
    const p6_r = landmarks[144]; // bottom lid mid-left
    const p3_r = landmarks[158]; // top lid mid-right
    const p5_r = landmarks[153]; // bottom lid mid-right
    
    const rightEAR = (euclideanDistance(p2_r, p6_r) + euclideanDistance(p3_r, p5_r)) / (2.0 * euclideanDistance(p1_r, p4_r) + 1e-6);
    
    return (leftEAR + rightEAR) / 2.0;
}

function calculateMAR(landmarks) {
    const p1 = landmarks[78];  // left corner
    const p4 = landmarks[308]; // right corner
    const p2 = landmarks[82];  // top lip mid-left
    const p6 = landmarks[87];  // bottom lip mid-left
    const p3 = landmarks[312]; // top lip mid-right
    const p5 = landmarks[317]; // bottom lip mid-right
    
    return (euclideanDistance(p2, p6) + euclideanDistance(p3, p5)) / (2.0 * euclideanDistance(p1, p4) + 1e-6);
}

// Main webcam loop
function predictLoop() {
    if (!webcamRunning) {
        return;
    }
    
    let nowInMs = performance.now();
    if (nowInMs <= lastTimestamp) {
        nowInMs = lastTimestamp + 1; // force at least 1ms increase
    }
    lastTimestamp = nowInMs;
    
    // Draw webcam frame mirrored and cropped to portrait (3:4 aspect ratio)
    ctx.save();
    ctx.translate(canvasElement.width, 0);
    ctx.scale(-1, 1);
    
    const vW = videoElement.videoWidth;
    const vH = videoElement.videoHeight;
    const cW = canvasElement.width;
    const cH = canvasElement.height;
    
    // Crop center
    const srcHeight = vH;
    const srcWidth = vH * (cW / cH);
    const srcX = (vW - srcWidth) / 2;
    
    ctx.drawImage(videoElement, srcX, 0, srcWidth, srcHeight, 0, 0, cW, cH);
    ctx.restore();
    
    // Calculate FPS
    if (lastTime !== 0) {
        fps = 1000 / (nowInMs - lastTime);
    }
    lastTime = nowInMs;
    
    let currentEAR = NaN;
    let currentMAR = NaN;
    let probText = "Yawn Prob: Calibrating (" + earBuffer.length + "/60)";
    
    try {
        const result = faceLandmarker.detectForVideo(videoElement, nowInMs);
        
        if (result.faceLandmarks && result.faceLandmarks.length > 0) {
            const landmarks = result.faceLandmarks[0];
            
            // Convert normalized coordinates to pixel coordinates to match Python's feature scale exactly (using actual video dimensions to preserve aspect ratio)
            const vW = videoElement.videoWidth || 640;
            const vH = videoElement.videoHeight || 480;
            const cW = canvasElement.width;
            const cH = canvasElement.height;
            
            const srcHeight = vH;
            const srcWidth = vH * (cW / cH);
            const srcX = (vW - srcWidth) / 2;
            
            const coords = landmarks.map(lm => ({
                x: (lm.x * vW - srcX) * (cW / srcWidth),
                y: lm.y * cH
            }));
            
            currentEAR = calculateEAR(coords);
            currentMAR = calculateMAR(coords);
            
            earBuffer.push(currentEAR);
            marBuffer.push(currentMAR);
            
            if (earBuffer.length > 60) earBuffer.shift();
            if (marBuffer.length > 60) marBuffer.shift();
            
            // Draw eye points (Cyan)
            ctx.fillStyle = "rgba(0, 255, 255, 0.85)";
            const eyeIndices = [33, 133, 160, 144, 158, 153, 362, 263, 385, 380, 387, 373];
            eyeIndices.forEach(idx => {
                const x = canvasElement.width - coords[idx].x;
                const y = coords[idx].y;
                ctx.beginPath();
                ctx.arc(x, y, 2.5, 0, 2 * Math.PI);
                ctx.fill();
            });
            
            // Draw mouth points (Yellow)
            ctx.fillStyle = "rgba(255, 255, 0, 0.85)";
            const mouthIndices = [78, 308, 82, 87, 312, 317];
            mouthIndices.forEach(idx => {
                const x = canvasElement.width - coords[idx].x;
                const y = coords[idx].y;
                ctx.beginPath();
                ctx.arc(x, y, 2.5, 0, 2 * Math.PI);
                ctx.fill();
            });
            
            // Heuristic eye check
            if (currentEAR < 0.19) {
                consecutiveClosedFrames++;
            } else {
                consecutiveClosedFrames = 0;
            }
            
            // XGBoost prediction
            if (earBuffer.length >= 60) {
                const earStats = getStats(earBuffer);
                const marStats = getStats(marBuffer);
                
                const features = [
                    earStats.mean, earStats.std, earStats.min, earStats.max,
                    marStats.mean, marStats.std, marStats.min, marStats.max
                ];
                
                if (typeof predictYawning === 'undefined') {
                    probText = "Yawn Prob: Model JS Missing";
                } else {
                    try {
                        yawnProba = predictYawning(features);
                        yawnPrediction = yawnProba > 0.5 ? 1 : 0;
                        probText = "Yawn Prob: " + (yawnProba * 100).toFixed(0) + "%";
                        
                        console.log("XGBoost Predict - EAR Mean: " + earStats.mean.toFixed(3) + 
                                    " | MAR Mean: " + marStats.mean.toFixed(3) + 
                                    " | MAR Max: " + marStats.max.toFixed(3) + 
                                    " | Yawn Prob: " + (yawnProba * 100).toFixed(1) + "%");
                    } catch (modelErr) {
                        console.error("XGBoost Inference failed:", modelErr);
                        probText = "Yawn Prob: Model Error";
                    }
                }
            }
        } else {
            consecutiveClosedFrames = 0;
        }
    } catch (err) {
        console.error("Error in landmark detection:", err);
    }
    
    // Status assessment
    if (consecutiveClosedFrames >= 35) {
        alertStatus = "MICRO-SLEEP DETECTED!";
        alertColor = "#ff3333";
    } else if (yawnPrediction === 1 || yawnProba > 0.5) {
        alertStatus = "YAWNING DETECTED! (" + (yawnProba * 100).toFixed(1) + "%)";
        alertColor = "#ff9900";
    } else {
        alertStatus = "ACTIVE / ALERT";
        alertColor = "#33cc33";
    }
    
    // Draw Overlay text
    // Top banner
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillRect(0, 0, canvasElement.width, 60);
    
    ctx.fillStyle = alertColor;
    ctx.font = "bold 16px 'Inter', sans-serif";
    ctx.fillText("STATUS: " + alertStatus, 15, 36);
    
    // Bottom details
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillRect(0, canvasElement.height - 45, canvasElement.width, 45);
    
    ctx.fillStyle = "#ffffff";
    ctx.font = "12px 'Inter', sans-serif";
    const earText = isNaN(currentEAR) ? "EAR: N/A" : "EAR: " + currentEAR.toFixed(3);
    const marText = isNaN(currentMAR) ? "MAR: N/A" : "MAR: " + currentMAR.toFixed(3);
    ctx.fillText(earText + "  |  " + marText + "  |  " + probText, 15, canvasElement.height - 18);
    ctx.fillText("FPS: " + fps.toFixed(1), canvasElement.width - 70, canvasElement.height - 18);
    
    if (consecutiveClosedFrames > 5) {
        ctx.fillStyle = "#ff3333";
        ctx.font = "bold 12px 'Inter', sans-serif";
        ctx.fillText("Closed: " + consecutiveClosedFrames, canvasElement.width - 85, 36);
    }
    
    requestAnimationFrame(predictLoop);
}

// Setup and check for asynchronously rendered components
function setupWebcamApp() {
    videoElement = document.getElementById("webcam-element");
    canvasElement = document.getElementById("webcam-canvas");
    cameraToggleBtn = document.getElementById("camera-toggle-btn");
    loadingStatus = document.getElementById("loading-status");
    loadingText = document.getElementById("loading-text");
    webcamWrapper = document.getElementById("webcam-wrapper");
    webcamControls = document.getElementById("webcam-controls");
    
    if (!videoElement || !canvasElement || !cameraToggleBtn || !loadingStatus || !loadingText || !webcamWrapper || !webcamControls) {
        // Elements not rendered yet, wait 200ms
        setTimeout(setupWebcamApp, 200);
        return;
    }
    
    if (window.webcamAppInitialized) {
        return;
    }
    window.webcamAppInitialized = true;
    ctx = canvasElement.getContext("2d");
    
    // Initialize face landmarker
    async function initialize() {
        try {
            loadingText.innerText = "Loading MediaPipe WASM libraries...";
            const vision = await FilesetResolver.forVisionTasks(
                "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm"
            );
            loadingText.innerText = "Downloading Face Landmarker model (3.7MB)...";
            faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                    delegate: "GPU"
                },
                outputFaceBlendshapes: false,
                outputFacialTransformationMatrixes: false,
                runningMode: "VIDEO",
                numFaces: 1
            });
            
            loadingStatus.style.display = "none";
            webcamWrapper.style.display = "block";
            webcamControls.style.display = "flex";
        } catch (err) {
            console.error("Initialization failed:", err);
            loadingText.innerHTML = "<span style='color: #ef4444;'>Failed to load detector. Please reload or check your connection.</span>";
        }
    }
    
    // Toggle camera handler
    cameraToggleBtn.addEventListener("click", () => {
        if (webcamRunning) {
            webcamRunning = false;
            cameraToggleBtn.innerText = "Start Webcam";
            cameraToggleBtn.style.backgroundColor = "#2563eb";
            
            const stream = videoElement.srcObject;
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
            }
            videoElement.srcObject = null;
            
            ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);
            ctx.fillStyle = "#0f172a";
            ctx.fillRect(0, 0, canvasElement.width, canvasElement.height);
        } else {
            webcamRunning = true;
            cameraToggleBtn.innerText = "Stop Webcam";
            cameraToggleBtn.style.backgroundColor = "#dc2626";
            
            navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
                .then(stream => {
                    videoElement.srcObject = stream;
                    videoElement.addEventListener("loadedmetadata", () => {
                        videoElement.play();
                        earBuffer = [];
                        marBuffer = [];
                        consecutiveClosedFrames = 0;
                        yawnPrediction = 0;
                        yawnProba = 0.0;
                        lastTime = 0;
                        predictLoop();
                    });
                })
                .catch(err => {
                    console.error("Camera access failed:", err);
                    alert("Camera access denied or unavailable. Please enable permissions.");
                    webcamRunning = false;
                    cameraToggleBtn.innerText = "Start Webcam";
                    cameraToggleBtn.style.backgroundColor = "#2563eb";
                });
        }
    });
    
    initialize();
}

setupWebcamApp();
</script>
""".replace("// INJECT_MODEL_HERE", yawn_model_js)
# Landmark calculations
def euclidean_distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def calculate_ear(coords):
    # Left eye landmarks
    p1 = coords[362] # left corner
    p4 = coords[263] # right corner
    p2 = coords[385] # top lid mid-left
    p6 = coords[380] # bottom lid mid-left
    p3 = coords[387] # top lid mid-right
    p5 = coords[373] # bottom lid mid-right
    
    left_ear = (euclidean_distance(p2, p6) + euclidean_distance(p3, p5)) / (2.0 * euclidean_distance(p1, p4) + 1e-6)
    
    # Right eye landmarks
    p1_r = coords[33]  # right corner
    p4_r = coords[133] # left corner
    p2_r = coords[160] # top lid mid-left
    p6_r = coords[144] # bottom lid mid-left
    p3_r = coords[158] # top lid mid-right
    p5_r = coords[153] # bottom lid mid-right
    
    right_ear = (euclidean_distance(p2_r, p6_r) + euclidean_distance(p3_r, p5_r)) / (2.0 * euclidean_distance(p1_r, p4_r) + 1e-6)
    
    return float((left_ear + right_ear) / 2.0)

def calculate_mar(coords):
    # Inner lip landmarks
    p1 = coords[78]  # left corner
    p4 = coords[308] # right corner
    p2 = coords[82]  # top lip mid-left
    p6 = coords[87]  # bottom lip mid-left
    p3 = coords[312] # top lip mid-right
    p5 = coords[317] # bottom lip mid-right
    
    mar = (euclidean_distance(p2, p6) + euclidean_distance(p3, p5)) / (2.0 * euclidean_distance(p1, p4) + 1e-6)
    return float(mar)

# Stream processing function
def predict_stream(image, state):
    if image is None:
        return None, state
        
    if state is None:
        state = {
            "ear_buffer": [],
            "mar_buffer": [],
            "consecutive_closed_frames": 0,
            "yawn_prediction": 0,
            "yawn_proba": 0.0,
            "alert_status": "NORMAL",
            "alert_color": (0, 255, 0)
        }
        
    # Incoming image is RGB
    frame = image.copy()
    h, w, _ = frame.shape
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    
    with detector_lock:
        result = detector.detect(mp_image)
        
    current_ear = np.nan
    current_mar = np.nan
    
    if result.face_landmarks:
        landmarks = result.face_landmarks[0]
        coords = np.array([[l.x * w, l.y * h] for l in landmarks])
        
        current_ear = calculate_ear(coords)
        current_mar = calculate_mar(coords)
        
        state["ear_buffer"].append(current_ear)
        state["mar_buffer"].append(current_mar)
        
        if len(state["ear_buffer"]) > 60:
            state["ear_buffer"].pop(0)
        if len(state["mar_buffer"]) > 60:
            state["mar_buffer"].pop(0)
            
        # Draw eyes (Cyan in RGB)
        for idx in [33, 133, 160, 144, 158, 153, 362, 263, 385, 380, 387, 373]:
            pt = coords[idx].astype(int)
            cv2.circle(frame, tuple(pt), 2, (0, 255, 255), -1)
        # Draw mouth inner lip (Yellow in RGB)
        for idx in [78, 308, 82, 87, 312, 317]:
            pt = coords[idx].astype(int)
            cv2.circle(frame, tuple(pt), 2, (255, 255, 0), -1)
            
        # Heuristic eye check
        if current_ear < 0.19:
            state["consecutive_closed_frames"] += 1
        else:
            state["consecutive_closed_frames"] = 0
            
        # ML yawn check
        if len(state["ear_buffer"]) == 60:
            ear_mean = np.mean(state["ear_buffer"])
            ear_std = np.std(state["ear_buffer"])
            ear_min = np.min(state["ear_buffer"])
            ear_max = np.max(state["ear_buffer"])
            
            mar_mean = np.mean(state["mar_buffer"])
            mar_std = np.std(state["mar_buffer"])
            mar_min = np.min(state["mar_buffer"])
            mar_max = np.max(state["mar_buffer"])
            
            features = np.array([[
                ear_mean, ear_std, ear_min, ear_max,
                mar_mean, mar_std, mar_min, mar_max
            ]])
            
            state["yawn_prediction"] = model.predict(features)[0]
            state["yawn_proba"] = model.predict_proba(features)[0][1]
    else:
        state["consecutive_closed_frames"] = 0
        
    # Determine alert state
    if state["consecutive_closed_frames"] >= 35:
        state["alert_status"] = "MICRO-SLEEP DETECTED!"
        state["alert_color"] = (255, 0, 0) # Red
    elif state["yawn_prediction"] == 1 or state["yawn_proba"] > 0.5:
        state["alert_status"] = f"YAWNING DETECTED! ({state['yawn_proba']*100:.1f}%)"
        state["alert_color"] = (255, 165, 0) # Orange
    else:
        state["alert_status"] = "ACTIVE / ALERT"
        state["alert_color"] = (0, 255, 0) # Green
        
    # Top banner background overlay
    cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
    cv2.putText(frame, f"STATUS: {state['alert_status']}", (20, 42), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, state["alert_color"], 2, cv2.LINE_AA)
                
    # Bottom details
    ear_text = f"EAR: {current_ear:.3f}" if not np.isnan(current_ear) else "EAR: N/A"
    mar_text = f"MAR: {current_mar:.3f}" if not np.isnan(current_mar) else "MAR: N/A"
    cv2.putText(frame, ear_text, (20, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, mar_text, (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    
    if state["consecutive_closed_frames"] > 5:
        cv2.putText(frame, f"Closed frames: {state['consecutive_closed_frames']}", (w - 220, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, cv2.LINE_AA)
                    
    return frame, state

# Video file processing function
def process_video_file(video_path, progress=gr.Progress()):
    if video_path is None:
        return None, None
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    output_path = "processed_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    ear_buffer = []
    mar_buffer = []
    consecutive_closed_frames = 0
    yawn_prediction = 0
    yawn_proba = 0.0
    
    time_series = []
    ear_values = []
    mar_values = []
    drowsiness_alerts = []
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        progress(frame_idx / max(1, total_frames), desc=f"Processing frame {frame_idx}/{total_frames}")
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        with detector_lock:
            result = detector.detect(mp_image)
            
        current_ear = np.nan
        current_mar = np.nan
        
        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            coords = np.array([[l.x * width, l.y * height] for l in landmarks])
            current_ear = calculate_ear(coords)
            current_mar = calculate_mar(coords)
            
            ear_buffer.append(current_ear)
            mar_buffer.append(current_mar)
            
            if len(ear_buffer) > 60:
                ear_buffer.pop(0)
            if len(mar_buffer) > 60:
                mar_buffer.pop(0)
                
            # Draw eyes (Cyan in BGR: B=255, G=255, R=0)
            for idx in [33, 133, 160, 144, 158, 153, 362, 263, 385, 380, 387, 373]:
                pt = coords[idx].astype(int)
                cv2.circle(frame, tuple(pt), 2, (255, 255, 0), -1)
            # Draw mouth inner lip (Yellow in BGR: B=0, G=255, R=255)
            for idx in [78, 308, 82, 87, 312, 317]:
                pt = coords[idx].astype(int)
                cv2.circle(frame, tuple(pt), 2, (0, 255, 255), -1)
                
            # Heuristic eye check
            if current_ear < 0.19:
                consecutive_closed_frames += 1
            else:
                consecutive_closed_frames = 0
                
            # ML yawn check
            if len(ear_buffer) == 60:
                ear_mean = np.mean(ear_buffer)
                ear_std = np.std(ear_buffer)
                ear_min = np.min(ear_buffer)
                ear_max = np.max(ear_buffer)
                
                mar_mean = np.mean(mar_buffer)
                mar_std = np.std(mar_buffer)
                mar_min = np.min(mar_buffer)
                mar_max = np.max(mar_buffer)
                
                features = np.array([[
                    ear_mean, ear_std, ear_min, ear_max,
                    mar_mean, mar_std, mar_min, mar_max
                ]])
                
                yawn_prediction = model.predict(features)[0]
                yawn_proba = model.predict_proba(features)[0][1]
        else:
            consecutive_closed_frames = 0
            
        # Determine status
        if consecutive_closed_frames >= 35:
            status_str = "MICRO-SLEEP DETECTED!"
            status_color = (0, 0, 255) # Red in BGR
            alert_val = 2
        elif yawn_prediction == 1 or yawn_proba > 0.5:
            status_str = f"YAWNING DETECTED! ({yawn_proba*100:.1f}%)"
            status_color = (0, 165, 255) # Orange in BGR
            alert_val = 1
        else:
            status_str = "ACTIVE / ALERT"
            status_color = (0, 255, 0) # Green in BGR
            alert_val = 0
            
        # Top banner background overlay
        cv2.rectangle(frame, (0, 0), (width, 60), (30, 30, 30), -1)
        cv2.putText(frame, f"STATUS: {status_str}", (20, 42), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2, cv2.LINE_AA)
                    
        # Bottom details
        ear_text = f"EAR: {current_ear:.3f}" if not np.isnan(current_ear) else "EAR: N/A"
        mar_text = f"MAR: {current_mar:.3f}" if not np.isnan(current_mar) else "MAR: N/A"
        cv2.putText(frame, ear_text, (20, height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, mar_text, (20, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
        if consecutive_closed_frames > 5:
            cv2.putText(frame, f"Closed frames: {consecutive_closed_frames}", (width - 220, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                        
        out.write(frame)
        
        time_series.append(frame_idx / fps)
        ear_values.append(current_ear if not np.isnan(current_ear) else 0.0)
        mar_values.append(current_mar if not np.isnan(current_mar) else 0.0)
        drowsiness_alerts.append(alert_val)
        
        frame_idx += 1
        
    cap.release()
    out.release()
    
    # Generate timeline plot
    plt.figure(figsize=(10, 4.5))
    plt.plot(time_series, ear_values, label='EAR (Eyes)', color='#1f77b4', linewidth=2)
    plt.plot(time_series, mar_values, label='MAR (Mouth)', color='#ff7f0e', linewidth=2)
    
    # Shade alert regions
    current_alert = 0
    start_t = None
    for i, t in enumerate(time_series):
        a = drowsiness_alerts[i]
        if a != current_alert:
            if current_alert != 0 and start_t is not None:
                color = '#ff7f0e' if current_alert == 1 else '#d62728'
                label = 'Yawn Zone' if current_alert == 1 else 'Sleep Zone'
                plt.axvspan(start_t, t, color=color, alpha=0.25)
            current_alert = a
            start_t = t
            
    if current_alert != 0 and start_t is not None:
        color = '#ff7f0e' if current_alert == 1 else '#d62728'
        plt.axvspan(start_t, time_series[-1], color=color, alpha=0.25)
        
    plt.title("Driver Biometrics Timeline (EAR & MAR)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Aspect Ratio")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    plot_path = "output_processed_plot.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    
    return output_path, plot_path

# Create custom theme styling
css = """
body {
    background-color: #0f172a;
}
.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto;
}
.main-header {
    text-align: center;
    margin: 2rem 0;
}
.main-title {
    font-size: 2.8rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.main-subtitle {
    color: #94a3b8;
    font-size: 1.15rem;
    font-weight: 400;
}
.section-card {
    background-color: #1e293b;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    border: 1px solid #334155;
}
.panel-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 1rem;
    border-bottom: 2px solid #3b82f6;
    padding-bottom: 0.3rem;
    display: inline-block;
}
.equation-box {
    background-color: #0f172a;
    padding: 1rem;
    border-radius: 8px;
    border-left: 4px solid #8b5cf6;
    font-family: monospace;
    color: #cbd5e1;
    margin: 0.8rem 0;
}
"""

with gr.Blocks() as demo:
    
    # Custom HTML header for top-tier styling
    gr.HTML("""
    <div class='main-header'>
        <h1 class='main-title'>🥱 Yawning & Driver Fatigue Detector</h1>
        <p class='main-subtitle'>Real-time Driver Drowsiness and Yawning Monitoring Powered by Computer Vision & XGBoost</p>
    </div>
    """)
    
    if not yawn_model_js:
        gr.HTML("""
        <div style="background-color: #f59e0b; color: #0f172a; padding: 1.2rem; border-radius: 8px; margin: 1rem 0; font-weight: bold; border-left: 6px solid #d97706; text-align: left; font-family: sans-serif;">
            ⚠️ <strong>WARNING: yawn_model.js is missing!</strong><br/>
            The custom JavaScript yawning detector model weights (yawn_model.js) were not found in the current folder. 
            <strong>Yawning detection will be disabled on the webcam stream.</strong><br/>
            <em>To fix this:</em> Please upload the file <code>yawn_model.js</code> from your project folder to your Hugging Face Space repository.
        </div>
        """)
    
    with gr.Tabs():
        
        # TAB 1: REAL-TIME DETECTION
        with gr.TabItem("🎬 Live & Video Detector"):
            gr.Markdown("Test the yawning and drowsiness alerts live. Choose to stream from your webcam or upload a driver video file.")
            
            with gr.Tabs():
                with gr.Tab("📷 Webcam Stream (Real-Time 30+ FPS)"):
                    gr.HTML(webcam_html_layout)
                    
                with gr.Tab("📁 Video File Upload"):
                    with gr.Row():
                        with gr.Column():
                            video_input = gr.Video(label="Upload Driver Video (.mp4, .avi)")
                            process_btn = gr.Button("🚀 Process Video", variant="primary")
                        with gr.Column():
                            video_output = gr.Video(label="Annotated Video Output")
                            plot_output = gr.Image(label="EAR & MAR Timeline Chart")
                    
                    process_btn.click(
                        fn=process_video_file, 
                        inputs=[video_input], 
                        outputs=[video_output, plot_output]
                    )
        
        # TAB 2: PERFORMANCE & EVALUATION
        with gr.TabItem("📊 Performance & Evaluation"):
            gr.HTML("""
            <div class='section-card'>
                <span class='panel-title'>Model Metrics (Unseen Subjects)</span>
                <p style='color: #94a3b8;'>The machine learning model was trained using an 80/20 group split by subject ID, meaning the validation subjects were completely unseen during training to ensure high generalization capabilities.</p>
                <div style='display: flex; gap: 2rem; margin: 1.5rem 0;'>
                    <div style='background-color: #0f172a; padding: 1rem; border-radius: 8px; flex: 1; text-align: center; border: 1px solid #334155;'>
                        <div style='font-size: 2.2rem; font-weight: 800; color: #10b981;'>99.68%</div>
                        <div style='color: #64748b; font-size: 0.9rem;'>Test Accuracy</div>
                    </div>
                    <div style='background-color: #0f172a; padding: 1rem; border-radius: 8px; flex: 1; text-align: center; border: 1px solid #334155;'>
                        <div style='font-size: 2.2rem; font-weight: 800; color: #3b82f6;'>99.99%</div>
                        <div style='color: #64748b; font-size: 0.9rem;'>ROC AUC Score</div>
                    </div>
                </div>
            </div>
            """)
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Learning Curves")
                    gr.Image(value="visualizations/7_learning_curves.png", show_label=False)
                    gr.Markdown("*Logloss convergence for training and testing splits across XGBoost iterations.*")
                with gr.Column():
                    gr.Markdown("### Confusion Matrix")
                    gr.Image(value="visualizations/8_confusion_matrix.png", show_label=False)
                    gr.Markdown("*Confusion matrix highlighting the classification performance on unseen driver subjects.*")
                    
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### ROC Curve")
                    gr.Image(value="visualizations/9_roc_curve.png", show_label=False)
                    gr.Markdown("*Receiver Operating Characteristic curve displaying area under curve (AUC) of 99.99%.*")
                with gr.Column():
                    gr.Markdown("### Precision-Recall Curve")
                    gr.Image(value="visualizations/10_precision_recall_curve.png", show_label=False)
                    gr.Markdown("*PR curve demonstrating robustness under class imbalances.*")
                    
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### XGBoost Feature Importance")
                    gr.Image(value="visualizations/11_feature_importance.png", show_label=False)
                    gr.Markdown("*Feature importance scores by Gain. `mar_max` and `mar_mean` are the strongest drivers for yawning detection.*")
                with gr.Column():
                    gr.HTML("""
                    <div class='section-card' style='height: 100%; display: flex; flex-direction: column; justify-content: center;'>
                        <h4 style='color: #f8fafc; font-size: 1.15rem; margin-bottom: 0.5rem;'>Classification Report (Test subjects)</h4>
                        <pre style='background-color: #0f172a; padding: 1rem; border-radius: 8px; font-family: monospace; color: #cbd5e1; border: 1px solid #334155; font-size: 0.85rem;'>
              precision    recall  f1-score   support

       Alert       1.00      1.00      1.00      4081
     Yawning       0.98      0.98      0.98       349

    accuracy                           1.00      4430
   macro avg       0.99      0.99      0.99      4430
weighted avg       1.00      1.00      1.00      4430
                        </pre>
                    </div>
                    """)
                    
        # TAB 3: DATASET INSIGHTS
        with gr.TabItem("📈 Dataset Insights"):
            gr.Markdown("Insights and distributions extracted from the **YawDD (Yawning Detection Dataset)** used to train the fatigue detection model.")
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### YawDD Dataset Subject Distribution")
                    gr.Image(value="visualizations/0_yawdd_dataset_distribution.png", show_label=False)
                    gr.Markdown("*Distribution of gender and video labels (Normal, Talking, Yawning) in the YawDD dataset.*")
                with gr.Column():
                    gr.Markdown("### Raw EAR & MAR Comparison")
                    gr.Image(value="visualizations/1_raw_ear_mar_comparison.png", show_label=False)
                    gr.Markdown("*Frame-by-frame values of EAR and MAR across a normal video and a yawning video.*")
                    
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Aspect Ratio KDE Distributions")
                    gr.Image(value="visualizations/2_raw_distribution.png", show_label=False)
                    gr.Markdown("*Kernel Density Estimate (KDE) showing the values distribution of EAR and MAR per frame class.*")
                with gr.Column():
                    gr.Markdown("### EAR and MAR Boxplots by Class")
                    gr.Image(value="visualizations/3_raw_boxplots.png", show_label=False)
                    gr.Markdown("*Boxplots showing median, quartiles, and outliers of raw aspect ratios for Normal, Talking, and Yawning frames.*")
                    
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Heuristic Threshold Scatter Plot")
                    gr.Image(value="visualizations/4_heuristic_threshold.png", show_label=False)
                    gr.Markdown("*Filtering and separating real yawning windows from talking/alert states in yawning videos.*")
                with gr.Column():
                    gr.Markdown("### Windowed Feature Space")
                    gr.Image(value="visualizations/5_feature_scatter.png", show_label=False)
                    gr.Markdown("*Scatter plot showing clustering of Alert vs Yawning windows in the mean EAR/MAR feature space.*")
                    
        # TAB 4: HOW IT WORKS
        with gr.TabItem("⚙️ How It Works"):
            with gr.Row():
                with gr.Column():
                    gr.HTML("""
                    <div class='section-card'>
                        <span class='panel-title'>Biometric Formulations</span>
                        <p>The system tracks two vital facial biometric ratios calculated from MediaPipe's facial landmarks:</p>
                        
                        <h4 style='color: #cbd5e1; margin-top: 1rem;'>1. Eye Aspect Ratio (EAR)</h4>
                        <p>Determines eye openness. A low EAR indicates closed eyes (micro-sleep).</p>
                        <div class='equation-box'>
                            EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
                        </div>
                        <p style='font-size: 0.85rem; color: #64748b;'>Landmarks: Eye corners (p1, p4), upper lid (p2, p3), lower lid (p5, p6) for both eyes.</p>
                        
                        <h4 style='color: #cbd5e1; margin-top: 1.5rem;'>2. Mouth Aspect Ratio (MAR)</h4>
                        <p>Determines mouth opening. A sustained high MAR indicates yawning.</p>
                        <div class='equation-box'>
                            MAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
                        </div>
                        <p style='font-size: 0.85rem; color: #64748b;'>Landmarks: Inner lip corners (p1, p4), upper lip (p2, p3), lower lip (p5, p6).</p>
                    </div>
                    """)
                with gr.Column():
                    gr.HTML("""
                    <div class='section-card'>
                        <span class='panel-title'>Dual-Channel Detection Pipeline</span>
                        <p>Drowsiness and fatigue are evaluated along two parallel paths to balance rapid alerts and high accuracy:</p>
                        
                        <h4 style='color: #cbd5e1; margin-top: 1rem;'>Channel A: Heuristic (Micro-sleep Detector)</h4>
                        <ul style='list-style-type: square; padding-left: 1.2rem; color: #cbd5e1;'>
                            <li>Checks individual frame EAR.</li>
                            <li>If EAR falls below <strong>0.19</strong>, it triggers a closed frame counter.</li>
                            <li>If consecutive closed frames exceed <strong>35</strong> (~1.2 seconds at 30 fps), it immediately triggers a <strong>MICRO-SLEEP DETECTED</strong> alarm.</li>
                        </ul>
                        
                        <h4 style='color: #cbd5e1; margin-top: 1.5rem;'>Channel B: XGBoost ML (Yawning Detector)</h4>
                        <ul style='list-style-type: square; padding-left: 1.2rem; color: #cbd5e1;'>
                            <li>Maintains a rolling buffer of <strong>60 frames (2 seconds)</strong> of EAR and MAR values.</li>
                            <li>Extracts 8 statistical window features: mean, standard deviation, minimum, and maximum for both ratios.</li>
                            <li>Feeds the features into a trained XGBoost Classifier to output a yawning probability.</li>
                            <li>If yawning probability exceeds <strong>50%</strong>, it triggers a <strong>YAWNING DETECTED</strong> alert.</li>
                        </ul>
                    </div>
                    """)

# Launch the Gradio app
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        theme=gr.themes.Default(primary_hue="blue", secondary_hue="indigo"), 
        css=css,
        head=webcam_js_script
    )
