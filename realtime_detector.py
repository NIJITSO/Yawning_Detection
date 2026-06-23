import cv2
import urllib.request
import os
import numpy as np
import collections
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import threading
import time

# Windows native sound library
import winsound

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = "face_landmarker.task"
MODEL_CLASSIFIER_PATH = "yawn_detector.joblib"

# Ensure the MediaPipe model exists
if not os.path.exists(MODEL_PATH):
    print("Downloading face_landmarker.task...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download completed!")

def play_alert_sound(frequency=1000, duration=400):
    # Run sound in a separate thread so it doesn't freeze the camera stream
    def beep():
        try:
            winsound.Beep(frequency, duration)
        except Exception:
            pass
    threading.Thread(target=beep, daemon=True).start()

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

def main():
    # Check if classifier model exists
    if not os.path.exists(MODEL_CLASSIFIER_PATH):
        print(f"Error: Trained model '{MODEL_CLASSIFIER_PATH}' not found.")
        print("Please run train_model.py first to train the classifier.")
        return

    print("Loading yawning detector model...")
    model = joblib.load(MODEL_CLASSIFIER_PATH)
    print("Model loaded successfully!")

    # MediaPipe Face Landmarker configuration
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    print("MediaPipe FaceLandmarker initialized.")

    # Rolling buffer for EAR and MAR (2 seconds at 30 fps = 60 frames)
    window_size = 60
    ear_buffer = collections.deque(maxlen=window_size)
    mar_buffer = collections.deque(maxlen=window_size)

    # Drowsiness detection parameters
    EAR_CLOSED_THRESHOLD = 0.19  # eye openness below this is considered closed
    CONSECUTIVE_CLOSED_FRAMES_TRIGGER = 35  # ~1.2 seconds at 30 fps
    
    consecutive_closed_frames = 0
    yawn_prediction = 0
    yawn_proba = 0.0
    
    # Alert status trackers
    alert_status = "NORMAL"  # "NORMAL", "YAWNING", "MICRO-SLEEP"
    alert_color = (0, 255, 0) # Green for normal
    
    # Sound alarm timing variables
    last_alarm_time = 0
    alarm_cooldown = 1.5  # seconds between alarm sounds

    # Capture from default webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam stream. Press 'q' to exit.")
    
    prev_time = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip frame horizontally for natural mirror view
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Calculate FPS
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time + 1e-6)
        prev_time = current_time
        
        # Detect landmarks
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect(mp_image)
        
        current_ear = np.nan
        current_mar = np.nan
        
        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            coords = np.array([[l.x * w, l.y * h] for l in landmarks])
            
            # Compute EAR & MAR
            current_ear = calculate_ear(coords)
            current_mar = calculate_mar(coords)
            
            # Add to rolling buffers
            ear_buffer.append(current_ear)
            mar_buffer.append(current_mar)
            
            # Optional: Visualize eyes and mouth contours (a subset of indices)
            # Draw eyes
            for idx in [33, 133, 160, 144, 158, 153, 362, 263, 385, 380, 387, 373]:
                pt = coords[idx].astype(int)
                cv2.circle(frame, tuple(pt), 2, (255, 255, 0), -1)
            # Draw mouth inner lip
            for idx in [78, 308, 82, 87, 312, 317]:
                pt = coords[idx].astype(int)
                cv2.circle(frame, tuple(pt), 2, (0, 255, 255), -1)
                
            # --- Path 1: Micro-sleep Detection (EAR heuristic) ---
            if current_ear < EAR_CLOSED_THRESHOLD:
                consecutive_closed_frames += 1
            else:
                consecutive_closed_frames = 0
                
            # --- Path 2: Yawning Detection (XGBoost ML model) ---
            if len(ear_buffer) == window_size:
                # Extract features for current window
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
            # Face not detected
            consecutive_closed_frames = 0
            # Keep rolling buffer content but don't append new

        # Determine Alert Status
        if consecutive_closed_frames >= CONSECUTIVE_CLOSED_FRAMES_TRIGGER:
            alert_status = "MICRO-SLEEP DETECTED!"
            alert_color = (0, 0, 255) # Red
            
            # Play high pitch fast alarm
            if current_time - last_alarm_time > 0.5:
                play_alert_sound(frequency=1800, duration=250)
                last_alarm_time = current_time
        elif yawn_prediction == 1 or yawn_proba > 0.5:
            alert_status = f"YAWNING DETECTED! ({yawn_proba*100:.1f}%)"
            alert_color = (0, 165, 255) # Orange
            
            # Play warning sound
            if current_time - last_alarm_time > alarm_cooldown:
                play_alert_sound(frequency=800, duration=400)
                last_alarm_time = current_time
        else:
            alert_status = "ACTIVE / ALERT"
            alert_color = (0, 255, 0) # Green

        # Draw Warning overlay UI
        # Top banner background
        cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
        # Display state
        cv2.putText(frame, f"STATUS: {alert_status}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, alert_color, 2, cv2.LINE_AA)
        
        # Display metrics
        ear_text = f"EAR: {current_ear:.3f}" if not np.isnan(current_ear) else "EAR: N/A"
        mar_text = f"MAR: {current_mar:.3f}" if not np.isnan(current_mar) else "MAR: N/A"
        
        cv2.putText(frame, ear_text, (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, mar_text, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Show eye closure frames counter if sleeping
        if consecutive_closed_frames > 5:
            cv2.putText(frame, f"Eyes Closed: {consecutive_closed_frames}", (w - 200, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow("Driver Fatigue & Yawning Detector", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
