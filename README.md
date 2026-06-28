---
title: Yawning & Driver Fatigue Detector
emoji: 🥱
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "6.19.0"
app_file: app.py
pinned: false
python_version: "3.10"
---

# Yawning & Driver Fatigue Detection System

An AI-powered real-time system to detect driver fatigue, drowsiness, and yawning. It utilizes **Computer Vision** (MediaPipe Face Landmarker) and **Machine Learning** (XGBoost) to detect micro-sleep episodes and yawning patterns.

## 🚀 Live Demo on Hugging Face Spaces

You can test the system in real-time using your webcam or uploading a video directly from your browser:

👉 **[Launch Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/CASAJUTS/driver-fatigue-yawn-detector)**

> [!NOTE]
> The webcam stream calculations run **100% client-side** in your browser at 60+ FPS using MediaPipe WebAssembly and a browser-compatible XGBoost tree exporter. No camera images or video frames are sent over the network, ensuring complete privacy.

## Features

1. **Dual-Channel Fatigue Detection**:
   - **Heuristic Path (Micro-sleep)**: Triggers an alert if the driver's eyes remain closed (Eye Aspect Ratio - EAR < 0.19) for more than 1.2 seconds (~35 frames at 30 FPS).
   - **Machine Learning Path (Yawning)**: Uses a trained XGBoost model evaluating a rolling 2-second window (60 frames) of EAR and MAR (Mouth Aspect Ratio) statistics to predict yawning events. This prevents false positives from talking or other mouth movements.
2. **Webcam Stream Support**: Allows live, in-browser webcam testing on Hugging Face Spaces.
3. **Video Upload Analysis**: Processes video files frame-by-frame, returns the annotated output, and plots the driver's drowsiness indicators (EAR/MAR) over the video timeline.
4. **Performance & Analytics Panels**: Displays evaluation results (Learning Curves, Confusion Matrix, ROC/PR curves) and dataset exploration insights from the YawDD dataset.

## Mathematics

- **Eye Aspect Ratio (EAR)**:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$
- **Mouth Aspect Ratio (MAR)**:
  $$\text{MAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$ (using inner lip landmarks)

## Model Performance

The XGBoost model achieves outstanding results on unseen test subjects:
- **Global Accuracy**: **99.68%**
- **ROC AUC**: **99.99%**

## How to Run Locally

If you prefer to run the Gradio application locally:
1. Clone the repository files.
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Gradio app:
   ```bash
   python app.py
   ```
4. Open the local link (e.g., `http://127.0.0.1:7860`) in your browser.
