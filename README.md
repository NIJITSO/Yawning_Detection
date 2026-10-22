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

# 🥱 Real-Time Driver Fatigue, Drowsiness & Yawning Detection System
### Comprehensive Technical Report & Implementation Guide
*An AI-Powered Computer Vision & Machine Learning Framework for Non-Intrusive Driver Vigilance Monitoring*

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow?style=for-the-badge)](https://huggingface.co/spaces/CASAJUTS/driver-fatigue-yawn-detector)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/NIJITSO/Yawning_Detection)
[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Landmarker-0097A7?style=for-the-badge&logo=google)](https://developers.google.com/mediapipe)
[![XGBoost](https://img.shields.io/badge/XGBoost-GPU%20Accelerated-FF6F00?style=for-the-badge&logo=xgboost)](https://xgboost.readthedocs.io/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.68%25-2ECC71?style=for-the-badge)](#6-experimental-evaluation--quantitative-results)
[![ROC AUC](https://img.shields.io/badge/ROC%20AUC-99.99%25-brightgreen?style=for-the-badge)](#6-experimental-evaluation--quantitative-results)

---

## 🚀 Interactive Live Demonstration

You can test the complete system in real time using your webcam or by uploading pre-recorded driving footage directly in your browser:

👉 **[Launch Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/CASAJUTS/driver-fatigue-yawn-detector)**

> [!IMPORTANT]
> **Zero Latency & 100% Client-Side Privacy Guarantee**:
> In standard web applications, sending camera frames across the internet to a remote server creates severe network latency (often dropping performance to 3–5 FPS). 
> Our system executes **100% inside your web browser**:
> - Facial landmark tracking runs via **MediaPipe WebAssembly (WASM)** with GPU hardware acceleration.
> - The trained XGBoost classifier evaluates decisions client-side through a serialized JavaScript tree-traversal engine (`yawn_model.js`).
> - Streams operate at silky-smooth **60–100 FPS**, and **no video frames or images are ever transmitted over the network**, guaranteeing total user privacy.

---

## 📑 Table of Contents
1. [Abstract & Executive Summary](#1-abstract--executive-summary)
2. [Problem Statement & Industrial Motivation](#2-problem-statement--industrial-motivation)
3. [System Architecture & Methodology](#3-system-architecture--methodology)
4. [Facial Feature Extraction & Mathematical Modeling](#4-facial-feature-extraction--mathematical-modeling)
5. [Dataset Exploration & Exploratory Data Analysis (EDA)](#5-dataset-exploration--exploratory-data-analysis-eda)
6. [Temporal Feature Engineering & Dataset Curation](#6-temporal-feature-engineering--dataset-curation)
7. [Machine Learning Modeling & Training](#7-machine-learning-modeling--training)
8. [Experimental Evaluation & Quantitative Results](#8-experimental-evaluation--quantitative-results)
9. [Real-Time Deployment & Implementation](#9-real-time-deployment--implementation)
10. [Repository Structure](#10-repository-structure)
11. [Installation & Local Execution Guide](#11-installation--local-execution-guide)
12. [Academic References](#12-academic-references)

---

## 1. Abstract & Executive Summary

Driver fatigue and microsleep episodes are among the primary contributors to catastrophic road collisions worldwide, accounting for an estimated **20% to 30% of all serious traffic incidents**. Precursor fatigue symptoms—such as prolonged eyelid closures and involuntary, repetitive yawning—manifest several minutes before full sleep onset.

This project delivers a **cost-effective, non-intrusive, real-time edge driver monitoring system** utilizing standard optical cameras. The architecture combines:
1. **Geometric Facial Landmark Tracking**: 478 three-dimensional facial landmarks extracted via the state-of-the-art **Google MediaPipe Face Landmarker** neural network.
2. **Biological Metric Formulations**: Continuous calculation of the **Eye Aspect Ratio (EAR)** and **Mouth Aspect Ratio (MAR)**.
3. **Dual-Channel Processing Pipeline**:
   - A **deterministic heuristic path** for instantaneous microsleep recognition ($\text{EAR} < 0.19$ for $\ge 1.2$ seconds).
   - A **machine learning path** powered by a **GPU-accelerated XGBoost classifier** that analyzes sliding temporal windows (60 frames / 2.0 seconds) to detect genuine yawns while eliminating false positives caused by natural speaking, humming, or facial expressions.
4. **Subject-Independent Validation**: Validated on the public **YawDD benchmark** using a strict **Leave-One-Group-Out** scheme across 47 participants. On **10 completely unseen drivers**, the model achieved **99.68% global accuracy**, **99.99% ROC-AUC**, and **99.91% Average Precision**.

---

## 2. Problem Statement & Industrial Motivation

### 2.1 The Human and Economic Toll of Driver Fatigue
According to the *National Highway Traffic Safety Administration (NHTSA)* and the *World Health Organization (WHO)*:
- Falling asleep at the wheel causes hundreds of thousands of vehicular crashes annually.
- Fatigue impairs cognitive reaction times, spatial awareness, and steering precision to a degree comparable with alcohol intoxication (blood alcohol concentration of 0.08%).
- Commercial trucking, long-haul freight operations, public transit, and late-night commuting exhibit the highest vulnerability.

### 2.2 Shortcomings of Existing Monitoring Systems
| Approach | Working Principle | Major Limitations |
| :--- | :--- | :--- |
| **Physiological Sensors (EEG, ECG, PPG)** | Measuring brain waves, heart rate variability, or skin conductance | Highly intrusive, requires wearable headbands or electrodes; impractical and uncomfortable for everyday driving. |
| **Vehicle Telematics (Steering & Lane Departure)** | Monitoring lane drift and abrupt steering wheel corrections | Only triggers *after* the driver has already lost control; ineffective on straight highways or unstriped rural roads. |
| **Factory OEM In-Cabin Systems** | Proprietary multi-sensor optical suites (e.g., luxury automotive packages) | Expensive options locked to premium vehicle models, leaving existing fleets and consumer vehicles unprotected. |

### 2.3 Project Objective
To engineer an open, deployable, low-latency, and privacy-preserving fatigue detection framework capable of running on consumer hardware (laptops, mobile web browsers, or embedded edge computers like Raspberry Pi / Jetson) with standard low-cost webcams.

---

## 3. System Architecture & Methodology

The application operates as an interconnected dual-channel real-time pipeline. Incoming video frames are ingested at 30+ FPS, mirrored for ergonomic visual feedback, and processed without blocking the user interface.

```mermaid
flowchart TD
    A["Webcam / Video Input Stream (30+ FPS)"] --> B["Horizontal Mirroring & Spatial Normalization"]
    B --> C["MediaPipe Face Landmarker (478 3D Landmarks)"]
    
    C --> D["Extract Ocular Landmarks (Left & Right Eyes)"]
    C --> E["Extract Buccal Landmarks (Inner Lips)"]
    
    D --> F["Compute Eye Aspect Ratio (EAR)"]
    E --> G["Compute Mouth Aspect Ratio (MAR)"]
    
    F --> H{"Channel 1: Heuristic Microsleep Check<br/>EAR < 0.19 ?"}
    H -- "Yes" --> I["Increment Closed Frame Counter"]
    H -- "No" --> J["Reset Closed Frame Counter to 0"]
    
    I --> K{"Counter >= 35 Frames?<br/>(~1.2 seconds)"}
    K -- "True" --> L["🔴 CRITICAL ALERT: MICRO-SLEEP DETECTED!"]
    
    F --> M["Append to 60-Frame FIFO Rolling Buffers"]
    G --> M
    
    M --> N["Channel 2: Temporal Statistical Extraction (8 Features)"]
    N --> O["XGBoost Gradient Boosted Classifier"]
    O --> P{"Yawn Probability > 0.50 ?"}
    P -- "True" --> Q["🟠 WARNING ALERT: YAWNING DETECTED!"]
    P -- "False" --> R["🟢 NORMAL STATE: ACTIVE / ALERT"]
    
    L --> S["Priority Arbitration & Decision Fusion"]
    Q --> S
    R --> S
    
    S --> T["Render HUD Overlay & Dispatch Asynchronous Acoustic Beeps"]
```

### 3.1 Priority Arbitration & Conflict Resolution
When a person yawns vigorously, they naturally squint or close their eyes due to facial muscle contractions. If a system treated yawns and closed eyes independently, an eye closure occurring during a yawn could trigger contradictory warnings. 

Our architecture enforces a **deterministic priority hierarchy**:
1. **Priority 1 (Critical - Red)**: **Micro-Sleep Alert**. If eyelids remain closed for $\ge 35$ consecutive frames ($\ge 1.2$ s), it takes immediate precedence over any yawning prediction because imminent sleep represents the highest collision hazard.
2. **Priority 2 (Warning - Orange)**: **Yawning Alert**. If eyes are open (or closed for less than 1.2s) and the XGBoost classifier predicts yawning ($\hat{P}(\text{Yawn}) > 0.50$), an orange warning is issued.
3. **Priority 3 (Nominal - Green)**: **Active / Alert**. Driver is awake, eyes are open, and mouth dynamics indicate normal breathing, resting, or speech.

---

## 4. Facial Feature Extraction & Mathematical Modeling

### 4.1 MediaPipe Face Landmarker Architecture
Instead of obsolete 68-landmark Dlib models that suffer from high CPU latency and pose sensitivity, our system integrates the **Google MediaPipe Face Landmarker**. This model uses lightweight convolutional architectures accelerated through WebAssembly / GPU shaders to predict 478 high-precision 3D facial coordinates normalized to $[0.0, 1.0]$.

```
      Eye Aspect Ratio (EAR)                  Mouth Aspect Ratio (MAR)
            p2     p3                                   p2     p3
          o-------o                                   o-------o
       p1/         \p4                             p1/         \p4
         \         /                                 \         /
          o-------o                                   o-------o
            p6     p5                                   p6     p5
```

### 4.2 Eye Aspect Ratio (EAR) Formulation
The Eye Aspect Ratio (EAR), originally formalized by Soukupová and Čech (2016), measures instantaneous eyelid opening by relating two vertical eyelid distances to one horizontal eye corner distance.

For the **Left Eye** (MediaPipe indices $p_1=362, p_2=385, p_3=387, p_4=263, p_5=373, p_6=380$):
$$\text{EAR}_{\text{left}} = \frac{\|p_{385} - p_{380}\| + \|p_{387} - p_{373}\|}{2 \cdot \|p_{362} - p_{263}\|}$$

For the **Right Eye** (MediaPipe indices $p_1=33, p_2=160, p_3=158, p_4=133, p_5=153, p_6=144$):
$$\text{EAR}_{\text{right}} = \frac{\|p_{160} - p_{144}\| + \|p_{158} - p_{153}\|}{2 \cdot \|p_{33} - p_{133}\|}$$

The composite bilateral eye metric is computed as:
$$\text{EAR} = \frac{\text{EAR}_{\text{left}} + \text{EAR}_{\text{right}}}{2}$$

**Physiological Characteristics**:
- **Wide awake**: $\text{EAR} \in [0.28, 0.36]$.
- **Involuntary blink**: $\text{EAR}$ drops sharply below $0.19$ for $100 - 250\text{ ms}$ (3 to 8 frames) before rebounding immediately.
- **Micro-sleep**: $\text{EAR}$ stays suppressed below $0.19$ for over $1.2\text{ seconds}$ ($\ge 35$ consecutive frames).

### 4.3 Mouth Aspect Ratio (MAR) Formulation
To quantify mouth opening while preventing facial hair or external lips from distorting measurements, we track the **inner mucosal lip boundary** (MediaPipe indices $p_1=78, p_2=82, p_3=312, p_4=308, p_5=317, p_6=87$):

$$\text{MAR} = \frac{\|p_{82} - p_{87}\| + \|p_{312} - p_{317}\|}{2 \cdot \|p_{78} - p_{308}\|}$$

**Physiological Dynamics**:
- **Closed / Resting mouth**: $\text{MAR} \in [0.00, 0.10]$.
- **Talking / Singing**: Rapid, high-frequency oscillations between $\text{MAR} \approx 0.15$ and $0.35$.
- **Yawning**: Smooth, wide, high-amplitude bell curve where $\text{MAR} \ge 0.50$ (frequently reaching $0.70 - 0.95$) sustained over $2.0$ to $5.0\text{ seconds}$.

---

## 5. Dataset Exploration & Exploratory Data Analysis (EDA)

### 5.1 The YawDD Benchmark Dataset
Model training and quantitative evaluation were conducted on the **YawDD (Yawning Detection Dataset)**, established by the University of Ottawa. We focused on the in-cabin **Mirror configuration** (camera installed underneath the central rear-view mirror), replicating real-world driver monitoring geometry.

- **Total Video Sequences**: 319 videos.
- **Total Ingested Frames**: 222,954 frames.
- **Subject Diversity**: 47 unique participants spanning diverse genders, ethnicities, facial hair variations (beards, mustaches), and eyewear (prescription glasses, sunglasses).
- **Behavioral Scenarios**:
  1. `Normal`: Driver in silent alert state, blinking naturally.
  2. `Talking`: Driver speaking, laughing, or talking on hands-free phone.
  3. `Yawning`: Driver undergoing natural or simulated yawns.

<div align="center">
  <img src="visualizations/0_yawdd_dataset_distribution.png" width="800" alt="YawDD Dataset Distribution"/>
  <p><em>Figure 1: Distribution of YawDD dataset videos categorized by gender and behavioral action classes.</em></p>
</div>

### 5.2 Signal Comparison & Distribution Profiles
Visualizing frame-level biometric signals demonstrates how mouth dynamics separate talking from yawning:

<div align="center">
  <img src="visualizations/1_raw_ear_mar_comparison.png" width="850" alt="Raw EAR/MAR Comparison"/>
  <p><em>Figure 2: Frame-by-frame temporal trajectory comparing a yawning episode against normal driving.</em></p>
</div>

<div align="center">
  <table style="width:100%; border:none;">
    <tr>
      <td width="50%"><img src="visualizations/2_raw_distribution.png" width="100%" alt="Raw Metric Distribution"/></td>
      <td width="50%"><img src="visualizations/3_raw_boxplots.png" width="100%" alt="Raw Metric Boxplots"/></td>
    </tr>
    <tr>
      <td align="center"><em>Figure 3: Kernel Density Estimation (KDE) of EAR and MAR across classes.</em></td>
      <td align="center"><em>Figure 4: Statistical boxplot quartiles comparing metric distributions.</em></td>
    </tr>
  </table>
</div>

---

## 6. Temporal Feature Engineering & Dataset Curation

### 6.1 Sliding Window Segmentation
Single-frame detection cannot reliably distinguish a driver speaking an open syllable (e.g., "Ah", "Oh") from the beginning of a yawn. A temporal window is necessary to capture behavioral dynamics.

- **Window Duration ($W$)**: 60 frames ($2.0\text{ seconds}$ at $30\text{ FPS}$).
- **Step Stride ($S$)**: 10 frames ($0.33\text{ seconds}$ offset, yielding an $83.3\%$ temporal overlap).
- **Extracted Feature Vector ($\mathbf{x} \in \mathbb{R}^8$)**:
  $$\mathbf{x} = \Big[ \mu_{\text{EAR}},\, \sigma_{\text{EAR}},\, \min(\text{EAR}),\, \max(\text{EAR}),\, \mu_{\text{MAR}},\, \sigma_{\text{MAR}},\, \min(\text{MAR}),\, \max(\text{MAR}) \Big]$$

### 6.2 Heuristic Label Denoising
In the raw YawDD dataset, an entire 30-second video is labeled `Yawning` even though the participant only yawns for 4 to 6 seconds within that clip. Marking all frames in that video as positive introduces significant label noise.

We implemented an **adaptive peak threshold filter**:
$$y_{\text{window}} = \begin{cases} 1, & \text{if Video Label} = \text{Yawning} \;\;\text{and}\;\; \max(\text{MAR}) \ge 0.50 \\ 0, & \text{otherwise} \end{cases}$$

<div align="center">
  <img src="visualizations/4_heuristic_threshold.png" width="800" alt="Heuristic Label Threshold Validation"/>
  <p><em>Figure 5: Validation of the 0.50 peak MAR boundary separating genuine yawn windows from preparatory alert periods.</em></p>
</div>

### 6.3 Feature Space Clustering & Class Imbalance
Projecting the extracted windows into the feature subspace demonstrates clear separability between normal wakefulness and yawning:

<div align="center">
  <table style="width:100%; border:none;">
    <tr>
      <td width="55%"><img src="visualizations/5_feature_scatter.png" width="100%" alt="Feature Scatter Clustering"/></td>
      <td width="45%"><img src="visualizations/6_class_imbalance.png" width="100%" alt="Class Imbalance Distribution"/></td>
    </tr>
    <tr>
      <td align="center"><em>Figure 6: Scatter clustering in mean EAR vs. mean MAR feature space.</em></td>
      <td align="center"><em>Figure 7: Ratio of Alert (negative) to Yawning (positive) samples.</em></td>
    </tr>
  </table>
</div>

---

## 7. Machine Learning Modeling & Training

### 7.1 Subject-Independent Validation Protocol
A common pitfall in computer vision research is randomly shuffling video frames into train and test sets. When frames from the same video or participant appear in both sets, the model memorizes facial morphology rather than learning the target behavior, resulting in inflated evaluation metrics that collapse in production.

To ensure realistic evaluation, we used a **Leave-One-Group-Out subject partitioning**:
- **Training Partition**: 37 subjects (16,129 temporal windows).
- **Testing Partition**: 10 subjects (4,430 temporal windows) whose faces were **never seen during training**.

### 7.2 Gradient Boosted Classifier Configuration
We selected **XGBoost (eXtreme Gradient Boosting)** for its inference speed, resistance to overfitting on tabular features, and hardware acceleration support.

```python
import xgboost as xgb

model = xgb.XGBClassifier(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    tree_method='hist',
    device='cuda', # Hardware acceleration
    scale_pos_weight=imbalance_ratio, # Dynamic compensation for class skew
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

**Training Efficiency**: On an NVIDIA RTX GPU, model training over 16,129 samples converged in **0.46 seconds**.

---

## 8. Experimental Evaluation & Quantitative Results

### 8.1 Convergence & Learning Trajectory
Monitoring binary cross-entropy (logarithmic loss) across boosting rounds shows stable convergence with zero divergence or overfitting:

<div align="center">
  <img src="visualizations/7_learning_curves.png" width="800" alt="Training and Validation Learning Curves"/>
  <p><em>Figure 8: XGBoost training and test logloss across 150 gradient boosting estimators.</em></p>
</div>

### 8.2 Confusion Matrix Analysis
Evaluating the 4,430 test windows from unseen participants demonstrates high classification fidelity:

<div align="center">
  <img src="visualizations/8_confusion_matrix.png" width="550" alt="Confusion Matrix on Unseen Subjects"/>
  <p><em>Figure 9: Confusion matrix on 10 unseen test subjects (4,430 evaluation windows).</em></p>
</div>

- **False Positive Alarms**: **0 windows**. The model generated zero false alarms on wakeful drivers, preventing notification fatigue.
- **False Negative Misses**: Only **14 windows** out of 349 positive yawn windows were missed (primarily brief borderline transitions where $\text{MAR} \approx 0.49$).

### 8.3 Diagnostic Curves (ROC & Precision-Recall)
Because fatigue detection datasets are heavily imbalanced (~12:1 alert to yawn ratio), evaluating both ROC-AUC and Precision-Recall (PR) curves is essential:

<div align="center">
  <table style="width:100%; border:none;">
    <tr>
      <td width="50%"><img src="visualizations/9_roc_curve.png" width="100%" alt="ROC Curve"/></td>
      <td width="50%"><img src="visualizations/10_precision_recall_curve.png" width="100%" alt="Precision-Recall Curve"/></td>
    </tr>
    <tr>
      <td align="center"><em>Figure 10: Receiver Operating Characteristic (ROC) curve (AUC = 99.99%).</em></td>
      <td align="center"><em>Figure 11: Precision-Recall (PR) curve (Average Precision = 99.91%).</em></td>
    </tr>
  </table>
</div>

### 8.4 Feature Importance Analysis
Analyzing normalized gain values highlights the most discriminative features:

<div align="center">
  <img src="visualizations/11_feature_importance.png" width="800" alt="XGBoost Feature Importances"/>
  <p><em>Figure 12: XGBoost feature importances ranked by predictive information gain.</em></p>
</div>

As expected from human physiology, **$\max(\text{MAR})$** and **$\mu_{\text{MAR}}$** provide over **70% of total predictive gain**, followed by mouth variation ($\sigma_{\text{MAR}}$) and ocular minimums ($\min(\text{EAR})$).

### 8.5 Comprehensive Evaluation Metrics Table
Evaluation results on the 10 unseen test subjects:

| Metric | Scientific Score |
| :--- | :--- |
| **Global Accuracy** | **99.68 %** |
| **ROC AUC** | **99.99 %** |
| **Average Precision (PR AUC)** | **99.91 %** |
| **Negative Class (Alert) Precision / Recall / F1** | **1.00 / 1.00 / 1.00** |
| **Positive Class (Yawning) Precision / Recall / F1** | **0.98 / 0.98 / 0.98** |
| **Evaluation Sample Size** | **4,430 unseen windows (10 distinct subjects)** |

---

## 9. Real-Time Deployment & Implementation

The repository provides two complementary deployment targets:

### 9.1 Desktop Application (`realtime_detector.py`)
Built for local workstation or in-vehicle embedded deployment:
- **Video Capture Pipeline**: Reads webcam frames via OpenCV at 30 FPS.
- **Multithreaded Asynchronous Audio**: Leverages non-blocking threads with `winsound.Beep` to emit audio alerts without pausing the video processing loop:
  - Drowsiness warning: **800 Hz** (400 ms).
  - Micro-sleep alert: **1800 Hz** (600 ms).
- **HUD Visualization**: Draws real-time facial contours (cyan for eyes, yellow for inner lips) and telemetry readouts.

### 9.2 Web & Cloud Deployment (`app.py`)
Configured for browser execution and Hugging Face Spaces:
- **Client-Side MediaPipe Engine**: MediaPipe FaceLandmarker executes in JavaScript via WebAssembly (WASM) and WebGL shaders.
- **Browser-Native XGBoost Engine**: The 150 trained decision trees are exported into a standalone JavaScript execution engine (`yawn_model.js`). Tree traversals execute in sub-millisecond time inside the browser runtime.
- **Mobile-Responsive 3:4 Portrait HUD**:
  - Automatically center-crops landscape video feeds to a 3:4 portrait view suitable for mobile and desktop screens.
  - Dynamically computes landmark coordinates to maintain metric aspect ratios regardless of camera sensor resolution.
  - Displays real-time telemetry (EAR, MAR, Yawn Probability, FPS, and consecutive closed-frame counters).
- **Offline Video Analysis Suite**: Accepts uploaded `.mp4` or `.avi` videos, processes them frame-by-frame, and generates downloadable annotated videos alongside an EAR/MAR timeline graph.

---

## 10. Repository Structure

```tree
Yawning_Detection/
├── .git/                                 # Git version control metadata
├── visualizations/                       # Exported publication-ready plots
│   ├── 0_yawdd_dataset_distribution.png  # Dataset demographics breakdown
│   ├── 1_raw_ear_mar_comparison.png      # Raw frame-level signal time series
│   ├── 2_raw_distribution.png            # KDE probability densities
│   ├── 3_raw_boxplots.png                # Metric boxplot quartiles
│   ├── 4_heuristic_threshold.png         # MAR peak boundary validation
│   ├── 5_feature_scatter.png             # Feature space clustering
│   ├── 6_class_imbalance.png             # Negative vs. Positive class balance
│   ├── 7_learning_curves.png             # Logloss training convergence curves
│   ├── 8_confusion_matrix.png            # Evaluation confusion matrix
│   ├── 9_roc_curve.png                   # Receiver Operating Characteristic
│   ├── 10_precision_recall_curve.png     # Precision-Recall curve
│   └── 11_feature_importance.png         # Feature importance breakdown
├── app.py                                # Gradio Web application with client-side JS engine
├── extract_features.py                   # Parallel multiprocessing feature extractor
├── generate_dataset_distribution.py      # Script generating dataset distribution plots
├── generate_visualizations.py            # Generates comprehensive evaluation figures
├── packages.txt                          # Linux system dependencies (libGL, libEGL)
├── rapport_academique.md                 # Complete academic French research report
├── README.md                             # Project documentation & report
├── realtime_detector.py                  # OpenCV desktop live webcam detection script
├── requirements.txt                      # Python library dependencies
├── run_detector.bat                      # Windows one-click startup batch script
├── train_model.py                        # XGBoost training & Leave-One-Group-Out validation
├── walkthrough.md                        # Deployment & verification notes
├── yawn_detector.joblib                  # Serialized XGBoost Python model (300 KB)
├── yawn_detector.json                    # XGBoost Booster model JSON dump
└── yawn_model.js                         # Browser-compiled JavaScript XGBoost inference engine
```

---

## 11. Installation & Local Execution Guide

### 11.1 Prerequisites
- **Python**: Version `3.10` or `3.11`.
- **Webcam**: Standard USB or built-in optical camera.
- **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS.

### 11.2 Environment Setup
```bash
# 1. Clone the repository
git clone https://github.com/NIJITSO/Yawning_Detection.git
cd Yawning_Detection

# 2. Create a virtual environment (recommended)
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> [!TIP]
> If you plan to run the desktop OpenCV interface (`realtime_detector.py`), install standard GUI OpenCV:
> ```bash
> pip uninstall -y opencv-python-headless
> pip install opencv-python
> ```

### 11.3 Running the Applications

#### Option A: Run the Gradio Web App Locally
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:7860`. The web interface will load with the real-time webcam detector, video upload analyzer, and analytics dashboards.

#### Option B: Run the Desktop OpenCV Detector
```bash
python realtime_detector.py
```
*Note*: Press `q` while focused on the video window to exit.

#### Option C: Re-extract Features or Retrain the Model
```bash
# Run multiprocessing feature extraction across YawDD video folders
python extract_features.py

# Train XGBoost with GPU acceleration and generate evaluation metrics
python train_model.py

# Generate all 11 diagnostic plots into the visualizations directory
python generate_visualizations.py
```

---

## 12. Academic References

1. **Abtahi, S., Omidyeganeh, M., Shirmohammadi, S., & Hariri, B.** (2014). "YawDD: A Yawning Detection Dataset". *Proceedings of the 5th ACM Multimedia Systems Conference (MMSys '14)*, pp. 24–28. DOI: [10.1145/2557642.2563678](https://doi.org/10.1145/2557642.2563678).
2. **Soukupová, T., & Čech, J.** (2016). "Real-Time Eye Blink Detection using Facial Landmarks". *21st Computer Vision Winter Workshop (CVWW 2016)*, Rimske Toplice, Slovenia.
3. **Chen, T., & Guestrin, C.** (2016). "XGBoost: A Scalable Tree Boosting System". *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785–794. DOI: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
4. **Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Vakunov, M.** (2019). "Real-time Facial Surface Geometry from Monocular Video on Mobile Devices". *arXiv preprint arXiv:1907.06724*.
5. **National Highway Traffic Safety Administration (NHTSA)**. "Drowsy Driving Research and Safety Programs". *U.S. Department of Transportation*.

---

<div align="center">
  <sub>Developed by <b>Badr Martaj</b> • Powered by Computer Vision & Machine Learning</sub>
</div>
