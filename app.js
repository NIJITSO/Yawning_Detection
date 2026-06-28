import { FilesetResolver, FaceLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/vision_bundle.mjs";

// --- DOM Elements ---
const video = document.getElementById("webcam");
const canvasElement = document.getElementById("output_canvas");
const canvasCtx = canvasElement.getContext("2d");
const chartCanvas = document.getElementById("chart-canvas");
const chartCtx = chartCanvas.getContext("2d");

const startCta = document.getElementById("start-cta");
const loadingScreen = document.getElementById("loading-screen");
const loadingMsg = document.getElementById("loading-msg");
const btnStart = document.getElementById("btn-start");
const btnCalibrate = document.getElementById("btn-calibrate");
const btnTestSound = document.getElementById("btn-test-sound");
const visualAlert = document.getElementById("visual-alert");

// Displays
const fpsVal = document.getElementById("fps-val");
const connectionStatus = document.getElementById("connection-status");
const statusCard = document.getElementById("status-card");
const statusText = document.getElementById("status-text");
const statusDesc = document.getElementById("status-desc");
const earVal = document.getElementById("ear-val");
const earFill = document.getElementById("ear-fill");
const marVal = document.getElementById("mar-val");
const marFill = document.getElementById("mar-fill");
const mlVal = document.getElementById("ml-val");
const mlFill = document.getElementById("ml-fill");
const mlClass = document.getElementById("ml-class");
const eyeClosedCount = document.getElementById("eye-closed-count");
const headerPulse = document.getElementById("header-pulse");

// Controls
const sliderEar = document.getElementById("slider-ear");
const sliderEarVal = document.getElementById("slider-ear-val");
const sliderFrames = document.getElementById("slider-frames");
const sliderFramesVal = document.getElementById("slider-frames-val");
const toggleAudio = document.getElementById("toggle-audio");
const earThresholdLbl = document.getElementById("ear-threshold-lbl");

// --- Audio & Web Audio API ---
let audioCtx = null;
let audioEnabled = true;

function initAudio() {
    if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
}

function playBeep(freq, duration, type = "sine") {
    if (!audioCtx || !audioEnabled) return;
    try {
        if (audioCtx.state === "suspended") {
            audioCtx.resume();
        }
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        
        osc.type = type;
        osc.frequency.value = freq;
        
        gain.gain.setValueAtTime(0.25, audioCtx.currentTime);
        // Exponential decay to avoid cracking sounds
        gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration / 1000);
        
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        
        osc.start();
        osc.stop(audioCtx.currentTime + duration / 1000);
    } catch (e) {
        console.error("Audio beep error:", e);
    }
}

// --- Tracking State Variables ---
let faceLandmarker = null;
let lastVideoTime = -1;
let isMonitoring = false;

// Rolling buffers (window size 60 frames, approx 2 seconds at 30 fps)
const windowSize = 60;
const earBuffer = [];
const marBuffer = [];

// Detection thresholds
let earClosedThreshold = 0.19;
let consecutiveClosedFramesTrigger = 35;

let consecutiveClosedFrames = 0;
let alertStatus = "NORMAL"; // NORMAL, YAWNING, SLEEPING
let lastAlarmTime = 0;

// Calibration variables
let isCalibrating = false;
const calibrationData = { ears: [], mars: [] };
let calibrationTimer = null;

// Performance timing
let frameCount = 0;
let lastFpsUpdate = 0;

// --- Oscilloscope Chart Utility ---
const chartData = {
    ear: Array(120).fill(0.25),
    mar: Array(120).fill(0.15)
};

function updateOscilloscope(ear, mar) {
    chartData.ear.push(ear);
    chartData.mar.push(mar);
    if (chartData.ear.length > 120) {
        chartData.ear.shift();
        chartData.mar.shift();
    }
    drawOscilloscope();
}

function drawOscilloscope() {
    const w = chartCanvas.width;
    const h = chartCanvas.height;
    chartCtx.clearRect(0, 0, w, h);
    
    // Grid Lines
    chartCtx.strokeStyle = "rgba(255, 255, 255, 0.05)";
    chartCtx.lineWidth = 1;
    for (let y = h / 4; y < h; y += h / 4) {
        chartCtx.beginPath();
        chartCtx.moveTo(0, y);
        chartCtx.lineTo(w, y);
        chartCtx.stroke();
    }
    
    // Draw EAR Line (Blue)
    chartCtx.strokeStyle = "#3b82f6";
    chartCtx.lineWidth = 2.5;
    chartCtx.beginPath();
    for (let i = 0; i < chartData.ear.length; i++) {
        const x = (i / (chartData.ear.length - 1)) * w;
        // EAR values typically between 0.1 and 0.4. Map 0.0-0.5 to h-0
        const val = Math.max(0, Math.min(0.5, chartData.ear[i]));
        const y = h - (val / 0.5) * h;
        if (i === 0) chartCtx.moveTo(x, y);
        else chartCtx.lineTo(x, y);
    }
    chartCtx.stroke();
    
    // Draw MAR Line (Yellow)
    chartCtx.strokeStyle = "#eab308";
    chartCtx.lineWidth = 2.5;
    chartCtx.beginPath();
    for (let i = 0; i < chartData.mar.length; i++) {
        const x = (i / (chartData.mar.length - 1)) * w;
        // MAR values typically between 0.0 and 0.8. Map 0.0-1.0 to h-0
        const val = Math.max(0, Math.min(1.0, chartData.mar[i]));
        const y = h - (val / 1.0) * h;
        if (i === 0) chartCtx.moveTo(x, y);
        else chartCtx.lineTo(x, y);
    }
    chartCtx.stroke();
}

// Rescale Canvas to fit parent size
function resizeCanvas() {
    canvasElement.width = video.videoWidth || 640;
    canvasElement.height = video.videoHeight || 480;
    
    chartCanvas.width = chartCanvas.parentElement.clientWidth;
    chartCanvas.height = chartCanvas.parentElement.clientHeight;
    drawOscilloscope();
}

window.addEventListener('resize', resizeCanvas);

// --- Math & Metric Helpers ---
function euclideanDistance(p1, p2, w, h) {
    const dx = (p1.x - p2.x) * w;
    const dy = (p1.y - p2.y) * h;
    return Math.sqrt(dx * dx + dy * dy);
}

function calculateEAR(landmarks, w, h) {
    // Left eye contours (MediaPipe indices)
    const p1 = landmarks[362]; // left corner
    const p4 = landmarks[263]; // right corner
    const p2 = landmarks[385]; // top lid mid-left
    const p6 = landmarks[380]; // bottom lid mid-left
    const p3 = landmarks[387]; // top lid mid-right
    const p5 = landmarks[373]; // bottom lid mid-right
    
    const leftEAR = (euclideanDistance(p2, p6, w, h) + euclideanDistance(p3, p5, w, h)) / (2.0 * euclideanDistance(p1, p4, w, h) + 1e-6);
    
    // Right eye contours
    const p1_r = landmarks[33];  // right corner
    const p4_r = landmarks[133]; // left corner
    const p2_r = landmarks[160]; // top lid mid-left
    const p6_r = landmarks[144]; // bottom lid mid-left
    const p3_r = landmarks[158]; // top lid mid-right
    const p5_r = landmarks[153]; // bottom lid mid-right
    
    const rightEAR = (euclideanDistance(p2_r, p6_r, w, h) + euclideanDistance(p3_r, p5_r, w, h)) / (2.0 * euclideanDistance(p1_r, p4_r, w, h) + 1e-6);
    
    return (leftEAR + rightEAR) / 2.0;
}

function calculateMAR(landmarks, w, h) {
    // Inner lip landmarks
    const p1 = landmarks[78];  // left corner
    const p4 = landmarks[308]; // right corner
    const p2 = landmarks[82];  // top lip mid-left
    const p6 = landmarks[87];  // bottom lip mid-left
    const p3 = landmarks[312]; // top lip mid-right
    const p5 = landmarks[317]; // bottom lip mid-right
    
    return (euclideanDistance(p2, p6, w, h) + euclideanDistance(p3, p5, w, h)) / (2.0 * euclideanDistance(p1, p4, w, h) + 1e-6);
}

// Statistical functions for sliding window
function getMean(arr) {
    return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function getStd(arr, mean) {
    const variance = arr.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / arr.length;
    return Math.sqrt(variance);
}

// --- MediaPipe FaceLandmarker Initialization ---
async function initDetector() {
    loadingScreen.style.display = "flex";
    loadingMsg.innerText = "Downloading WebAssembly resolver...";
    
    try {
        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm"
        );
        
        loadingMsg.innerText = "Loading facial landmark model...";
        faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                delegate: "GPU"
            },
            runningMode: "VIDEO",
            numFaces: 1
        });
        
        loadingScreen.style.display = "none";
        connectionStatus.className = "system-status-pill normal";
        connectionStatus.innerText = "SYSTEM ACTIVE";
        btnCalibrate.disabled = false;
        console.log("MediaPipe FaceLandmarker initialized.");
    } catch (e) {
        console.error("Initialization failed:", e);
        loadingMsg.innerHTML = `<span style="color: var(--color-danger)">Initialization failed!</span><br>${e.message}`;
        connectionStatus.className = "system-status-pill danger";
        connectionStatus.innerText = "LOAD ERROR";
    }
}

// --- Start Camera Feed & Predict Loop ---
async function startCamera() {
    initAudio();
    startCta.style.display = "none";
    
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, frameRate: { ideal: 30 } },
            audio: false
        });
        video.srcObject = stream;
        video.addEventListener("loadedmetadata", () => {
            resizeCanvas();
            isMonitoring = true;
            requestAnimationFrame(predictLoop);
        });
    } catch (err) {
        console.error("Camera access error:", err);
        alert("Camera access denied! Please grant camera permissions to run the demo.");
        startCta.style.display = "flex";
    }
}

// --- Calibration Logic ---
function runCalibration() {
    if (!isMonitoring || isCalibrating) return;
    
    isCalibrating = true;
    calibrationData.ears = [];
    calibrationData.mars = [];
    
    btnCalibrate.innerText = "CALIBRATING (3s)...";
    btnCalibrate.className = "btn btn-secondary btn-full warning";
    playBeep(600, 200);
    
    calibrationTimer = setTimeout(() => {
        isCalibrating = false;
        btnCalibrate.innerText = "🎯 CALIBRATE BASELINE";
        btnCalibrate.className = "btn btn-secondary btn-full";
        
        if (calibrationData.ears.length > 0) {
            const baselineEAR = getMean(calibrationData.ears);
            const baselineMAR = getMean(calibrationData.mars);
            
            // Adjust threshold to be 65% of normal open-eye baseline
            const calculatedThreshold = Math.max(0.14, Math.min(0.24, baselineEAR * 0.65));
            earClosedThreshold = parseFloat(calculatedThreshold.toFixed(2));
            
            sliderEar.value = earClosedThreshold;
            sliderEarVal.innerText = earClosedThreshold;
            earThresholdLbl.innerText = earClosedThreshold;
            
            playBeep(880, 400);
            alert(`Calibration Complete!\nBaseline EAR: ${baselineEAR.toFixed(3)}\nBaseline MAR: ${baselineMAR.toFixed(3)}\nNew Eye Closed Threshold: ${earClosedThreshold}`);
        } else {
            alert("Calibration failed - no face detected. Please try again in good lighting.");
        }
    }, 3000);
}

// --- Core Predict Loop ---
function predictLoop() {
    if (!isMonitoring) return;
    
    const w = video.videoWidth;
    const h = video.videoHeight;
    
    if (w === 0 || h === 0) {
        requestAnimationFrame(predictLoop);
        return;
    }
    
    // 1. Calculate FPS
    const now = performance.now();
    frameCount++;
    if (now - lastFpsUpdate >= 1000) {
        const fps = Math.round((frameCount * 1000) / (now - lastFpsUpdate));
        fpsVal.innerText = `FPS: ${fps}`;
        frameCount = 0;
        lastFpsUpdate = now;
    }
    
    // 2. Perform Landmark Detection
    if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        
        canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
        
        const result = faceLandmarker.detectForVideo(video, now);
        
        let currentEAR = null;
        let currentMAR = null;
        
        if (result.faceLandmarks && result.faceLandmarks.length > 0) {
            const landmarks = result.faceLandmarks[0];
            
            // EAR & MAR calculations
            currentEAR = calculateEAR(landmarks, w, h);
            currentMAR = calculateMAR(landmarks, w, h);
            
            // Add to rolling window buffers
            earBuffer.push(currentEAR);
            marBuffer.push(currentMAR);
            if (earBuffer.length > windowSize) {
                earBuffer.shift();
                marBuffer.shift();
            }
            
            // Collect calibration data if active
            if (isCalibrating) {
                calibrationData.ears.push(currentEAR);
                calibrationData.mars.push(currentMAR);
            }
            
            // Draw visual points on canvas
            drawGlowLandmarks(landmarks);
            
            // --- Drowsiness Logic (Heuristic based on eye closure duration) ---
            if (currentEAR < earClosedThreshold) {
                consecutiveClosedFrames++;
            } else {
                consecutiveClosedFrames = 0;
            }
            
            // --- Yawning ML Prediction (XGBoost logic running in JS) ---
            let yawnProba = 0.0;
            if (earBuffer.length === windowSize) {
                const earMean = getMean(earBuffer);
                const earStd = getStd(earBuffer, earMean);
                const earMin = Math.min(...earBuffer);
                const earMax = Math.max(...earBuffer);
                
                const marMean = getMean(marBuffer);
                const marStd = getStd(marBuffer, marMean);
                const marMin = Math.min(...marBuffer);
                const marMax = Math.max(...marBuffer);
                
                // Formulate the feature list identical to python input:
                // ear_mean, ear_std, ear_min, ear_max, mar_mean, mar_std, mar_min, mar_max
                const features = [
                    earMean, earStd, earMin, earMax,
                    marMean, marStd, marMin, marMax
                ];
                
                // Invoke python-exported XGBoost model in window scope
                if (window.predictYawning) {
                    yawnProba = window.predictYawning(features);
                }
            }
            
            // 3. Determine Alert State
            if (consecutiveClosedFrames >= consecutiveClosedFramesTrigger) {
                alertStatus = "SLEEPING";
            } else if (yawnProba > 0.50) {
                alertStatus = "YAWNING";
            } else {
                alertStatus = "NORMAL";
            }
            
            // 4. Update Diagnostics UI Panel
            updateTelemetryUI(currentEAR, currentMAR, yawnProba);
            updateOscilloscope(currentEAR, currentMAR);
            
            // 5. Trigger Sound Beep Alarms
            triggerAlarms(now);
            
        } else {
            // No face detected, reset counters
            consecutiveClosedFrames = 0;
            updateTelemetryUI(null, null, 0.0);
            updateOscilloscope(0.25, 0.15); // Fallback reference flatlines
            resetAlertState();
        }
    }
    
    requestAnimationFrame(predictLoop);
}

// --- Draw Custom Landmark Indicators ---
function drawGlowLandmarks(landmarks) {
    const w = canvasElement.width;
    const h = canvasElement.height;
    
    // Choose glow color depending on status
    let glowColor = "rgba(16, 185, 129, 0.7)"; // Green
    if (alertStatus === "YAWNING") {
        glowColor = "rgba(245, 158, 11, 0.8)"; // Orange
    } else if (alertStatus === "SLEEPING") {
        glowColor = "rgba(239, 68, 68, 0.9)"; // Red
    }
    
    // Draw Eyes & Mouth Contours as glowing dots
    const leftEyeIndices = [362, 263, 385, 380, 387, 373];
    const rightEyeIndices = [33, 133, 160, 144, 158, 153];
    const innerLipIndices = [78, 308, 82, 87, 312, 317];
    
    const drawIndices = [...leftEyeIndices, ...rightEyeIndices, ...innerLipIndices];
    
    canvasCtx.shadowBlur = 8;
    canvasCtx.shadowColor = glowColor;
    canvasCtx.fillStyle = glowColor;
    
    drawIndices.forEach(idx => {
        const pt = landmarks[idx];
        canvasCtx.beginPath();
        canvasCtx.arc(pt.x * w, pt.y * h, 3, 0, 2 * Math.PI);
        canvasCtx.fill();
    });
    
    // Reset shadow
    canvasCtx.shadowBlur = 0;
}

// --- UI Sync Functions ---
function updateTelemetryUI(ear, mar, yawnProba) {
    // EAR
    if (ear !== null) {
        earVal.innerText = ear.toFixed(3);
        const earPercent = Math.min(100, (ear / 0.45) * 100);
        earFill.style.width = `${earPercent}%`;
        
        if (ear < earClosedThreshold) {
            earFill.className = "progress-bar-fill fill-danger";
            eyeClosedCount.style.display = "inline";
            eyeClosedCount.innerText = `CLOSED: ${consecutiveClosedFrames}f`;
        } else {
            earFill.className = "progress-bar-fill fill-normal";
            eyeClosedCount.style.display = "none";
        }
    } else {
        earVal.innerText = "N/A";
        earFill.style.width = "0%";
    }
    
    // MAR
    if (mar !== null) {
        marVal.innerText = mar.toFixed(3);
        const marPercent = Math.min(100, (mar / 0.8) * 100);
        marFill.style.width = `${marPercent}%`;
        
        if (mar > 0.50) {
            marFill.className = "progress-bar-fill fill-warning";
        } else {
            marFill.className = "progress-bar-fill fill-normal";
        }
    } else {
        marVal.innerText = "N/A";
        marFill.style.width = "0%";
    }
    
    // ML Probability
    const probPercent = Math.round(yawnProba * 100);
    mlVal.innerText = `${probPercent}%`;
    mlFill.style.width = `${probPercent}%`;
    
    if (yawnProba > 0.50) {
        mlFill.className = "progress-bar-fill fill-warning";
        mlClass.innerText = "YAWNING / FATIGUED";
        mlClass.style.color = "var(--color-warning)";
    } else {
        mlFill.className = "progress-bar-fill fill-normal";
        mlClass.innerText = "ALERT";
        mlClass.style.color = "var(--color-success)";
    }
    
    // Main State Cards Updates
    if (alertStatus === "SLEEPING") {
        statusCard.className = "status-card danger";
        statusText.innerText = "MICRO-SLEEP DETECTED!";
        statusDesc.innerText = "IMMEDIATE ATTENTION REQUIRED! Alarm sounding.";
        connectionStatus.className = "system-status-pill danger";
        connectionStatus.innerText = "ALARM - SLEEP";
        headerPulse.className = "pulse-icon danger";
        visualAlert.className = "visual-alert-overlay active";
    } else if (alertStatus === "YAWNING") {
        statusCard.className = "status-card warning";
        statusText.innerText = "YAWN DETECTED";
        statusDesc.innerText = "Fatigue detected by the ML classifier. Warning sounding.";
        connectionStatus.className = "system-status-pill warning";
        connectionStatus.innerText = "WARNING - FATIGUE";
        headerPulse.className = "pulse-icon warning";
        visualAlert.className = "visual-alert-overlay";
    } else {
        statusCard.className = "status-card normal";
        statusText.innerText = "DRIVER ACTIVE & ALERT";
        statusDesc.innerText = "Eye aspect ratio and yawning parameters are within safety limits.";
        connectionStatus.className = "system-status-pill normal";
        connectionStatus.innerText = "MONITORING ACTIVE";
        headerPulse.className = "pulse-icon normal";
        visualAlert.className = "visual-alert-overlay";
    }
}

function resetAlertState() {
    alertStatus = "NORMAL";
    updateTelemetryUI(null, null, 0.0);
}

// --- Sound Alarms State Trigger ---
function triggerAlarms(now) {
    const elapsed = (now - lastAlarmTime) / 1000;
    
    if (alertStatus === "SLEEPING") {
        // Micro-sleep alarms: continuous short high-pitch beeps every 0.35s
        if (elapsed > 0.35) {
            playBeep(1800, 200, "sawtooth");
            lastAlarmTime = now;
        }
    } else if (alertStatus === "YAWNING") {
        // Yawning alarms: lower pitch warning beeps every 1.5s
        if (elapsed > 1.5) {
            playBeep(850, 450, "sine");
            lastAlarmTime = now;
        }
    }
}

// --- Control Event Handlers ---
sliderEar.addEventListener("input", (e) => {
    earClosedThreshold = parseFloat(e.target.value);
    sliderEarVal.innerText = earClosedThreshold;
    earThresholdLbl.innerText = earClosedThreshold;
});

sliderFrames.addEventListener("input", (e) => {
    consecutiveClosedFramesTrigger = parseInt(e.target.value);
    sliderFramesVal.innerText = `${consecutiveClosedFramesTrigger}f (~${(consecutiveClosedFramesTrigger / 30).toFixed(1)}s)`;
});

toggleAudio.addEventListener("change", (e) => {
    audioEnabled = e.target.checked;
});

btnTestSound.addEventListener("click", () => {
    initAudio();
    playBeep(880, 250);
});

btnStart.addEventListener("click", () => {
    startCamera();
});

btnCalibrate.addEventListener("click", () => {
    runCalibration();
});

// Initialize model detector on startup
initDetector();
