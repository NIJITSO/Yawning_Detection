import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    classification_report, 
    accuracy_score, 
    roc_auc_score, 
    confusion_matrix, 
    roc_curve, 
    precision_recall_curve,
    average_precision_score
)
import xgboost as xgb

# ----------------------------------------------------
# 1. SETUP & STYLE INITIALIZATION
# ----------------------------------------------------
# Set professional seaborn theme
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 16,
    'figure.dpi': 300
})

# Output directory for visualizations
output_dir = "visualizations"
os.makedirs(output_dir, exist_ok=True)
print(f"Created output directory: {output_dir}")

# Load raw frame features
features_csv = "extracted_features.csv"
if not os.path.exists(features_csv):
    raise FileNotFoundError(f"Error: {features_csv} not found. Please run feature extraction first.")

print("Loading raw features CSV...")
df_raw = pd.read_csv(features_csv)
print(f"Loaded {len(df_raw)} frame-level records.")

# ----------------------------------------------------
# 2. PHASE 1: DATA EXPLORATION (EDA)
# ----------------------------------------------------
print("\n--- PHASE 1: Generating Data Exploration Plots ---")

# Plot 1: Raw EAR/MAR comparison for a Yawning vs Normal video
yawn_videos = df_raw[df_raw['label'] == 2]['video_name'].unique()
normal_videos = df_raw[df_raw['label'] == 0]['video_name'].unique()

if len(yawn_videos) > 0 and len(normal_videos) > 0:
    yawn_vid = yawn_videos[0]
    normal_vid = normal_videos[0]
    
    df_yawn_vid = df_raw[df_raw['video_name'] == yawn_vid].sort_values('frame_idx')
    df_normal_vid = df_raw[df_raw['video_name'] == normal_vid].sort_values('frame_idx')
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
    
    # Yawning video
    axes[0].plot(df_yawn_vid['frame_idx'], df_yawn_vid['ear'], label='EAR (Eye)', color='#1f77b4', linewidth=1.5)
    axes[0].plot(df_yawn_vid['frame_idx'], df_yawn_vid['mar'], label='MAR (Mouth)', color='#ff7f0e', linewidth=1.5)
    axes[0].set_title(f"Yawning Video: {yawn_vid} (Label = Yawning)")
    axes[0].set_ylabel("Metric Value")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle='--', alpha=0.6)
    
    # Normal video
    axes[1].plot(df_normal_vid['frame_idx'], df_normal_vid['ear'], label='EAR (Eye)', color='#1f77b4', linewidth=1.5)
    axes[1].plot(df_normal_vid['frame_idx'], df_normal_vid['mar'], label='MAR (Mouth)', color='#ff7f0e', linewidth=1.5)
    axes[1].set_title(f"Normal Video: {normal_vid} (Label = Normal)")
    axes[1].set_xlabel("Frame Index")
    axes[1].set_ylabel("Metric Value")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plot1_path = os.path.join(output_dir, "1_raw_ear_mar_comparison.png")
    plt.savefig(plot1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot1_path}")

# Plot 2: Distribution of raw EAR and MAR across all frames (Histogram/KDE)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
label_map = {0: 'Normal', 1: 'Talking', 2: 'Yawning'}
df_temp = df_raw.copy()
df_temp['Class'] = df_temp['label'].map(label_map)

sns.kdeplot(data=df_temp, x='ear', hue='Class', fill=True, common_norm=False, alpha=0.4, linewidth=1.5, ax=axes[0])
axes[0].set_title("Distribution of Raw EAR (Eye Aspect Ratio)")
axes[0].set_xlabel("EAR")
axes[0].set_ylabel("Density")

sns.kdeplot(data=df_temp, x='mar', hue='Class', fill=True, common_norm=False, alpha=0.4, linewidth=1.5, ax=axes[1])
axes[1].set_title("Distribution of Raw MAR (Mouth Aspect Ratio)")
axes[1].set_xlabel("MAR")
axes[1].set_ylabel("Density")

plt.tight_layout()
plot2_path = os.path.join(output_dir, "2_raw_distribution.png")
plt.savefig(plot2_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot2_path}")

# Plot 3: Boxplots of EAR and MAR by class
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
sns.boxplot(data=df_temp, x='Class', y='ear', ax=axes[0], hue='Class', legend=False, palette="muted")
axes[0].set_title("EAR Boxplot by Class")
axes[0].set_ylabel("EAR")
axes[0].set_xlabel("Class")

sns.boxplot(data=df_temp, x='Class', y='mar', ax=axes[1], hue='Class', legend=False, palette="muted")
axes[1].set_title("MAR Boxplot by Class")
axes[1].set_ylabel("MAR")
axes[1].set_xlabel("Class")

plt.tight_layout()
plot3_path = os.path.join(output_dir, "3_raw_boxplots.png")
plt.savefig(plot3_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot3_path}")

# ----------------------------------------------------
# 3. PHASE 2: DATA PREPROCESSING
# ----------------------------------------------------
print("\n--- PHASE 2: Generating Data Preprocessing Plots ---")

def extract_window_features(df, window_size=60, step_size=10):
    window_data = []
    grouped = df.groupby('video_name')
    
    for name, group in grouped:
        try:
            subject_id = int(name.split('-')[0])
        except Exception:
            subject_id = 999
            
        video_label = group['label'].iloc[0]
        
        ears = group['ear'].values
        mars = group['mar'].values
        n_frames = len(group)
        
        for start in range(0, n_frames - window_size + 1, step_size):
            end = start + window_size
            window_ear = ears[start:end]
            window_mar = mars[start:end]
            
            ear_mean = np.mean(window_ear)
            ear_std = np.std(window_ear)
            ear_min = np.min(window_ear)
            ear_max = np.max(window_ear)
            
            mar_mean = np.mean(window_mar)
            mar_std = np.std(window_mar)
            mar_min = np.min(window_mar)
            mar_max = np.max(window_mar)
            
            # Heuristic labeling
            if video_label == 2:
                if mar_max >= 0.50:
                    label = 1
                else:
                    label = 0
            else:
                label = 0
                
            window_data.append({
                'subject_id': subject_id,
                'video_name': name,
                'video_label': video_label,
                'ear_mean': ear_mean,
                'ear_std': ear_std,
                'ear_min': ear_min,
                'ear_max': ear_max,
                'mar_mean': mar_mean,
                'mar_std': mar_std,
                'mar_min': mar_min,
                'mar_max': mar_max,
                'label': label
            })
            
    return pd.DataFrame(window_data)

window_df = extract_window_features(df_raw, window_size=60, step_size=10)
print(f"Extracted {len(window_df)} windowed samples.")

# Plot 4: Heuristic Threshold Scatter Plot (max MAR in window for Yawning videos)
# Filter only windows coming from yawning videos (video_label == 2)
yawn_vid_windows = window_df[window_df['video_label'] == 2].copy()
yawn_vid_windows['Assigned Label'] = yawn_vid_windows['label'].map({0: 'Alert (Heuristic < 0.5)', 1: 'Yawning (Heuristic >= 0.5)'})

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=yawn_vid_windows, 
    x='subject_id', 
    y='mar_max', 
    hue='Assigned Label', 
    style='Assigned Label',
    palette={ 'Alert (Heuristic < 0.5)': '#2ca02c', 'Yawning (Heuristic >= 0.5)': '#d62728' },
    alpha=0.7, 
    s=50
)
plt.axhline(y=0.50, color='blue', linestyle='--', linewidth=2, label='Threshold (0.50)')
plt.title("Heuristic Labeling Threshold for Windows (Yawning Videos Only)")
plt.xlabel("Subject ID")
plt.ylabel("Maximum MAR in Window")
plt.legend(loc='lower right')
plt.tight_layout()
plot4_path = os.path.join(output_dir, "4_heuristic_threshold.png")
plt.savefig(plot4_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot4_path}")

# Plot 5: Feature Scatter Plot (ear_mean vs mar_mean & ear_std vs mar_std)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
window_df_temp = window_df.copy()
window_df_temp['Window Label'] = window_df_temp['label'].map({0: 'Alert (0)', 1: 'Yawning (1)'})

sns.scatterplot(
    data=window_df_temp, 
    x='ear_mean', 
    y='mar_mean', 
    hue='Window Label', 
    palette={'Alert (0)': '#1f77b4', 'Yawning (1)': '#ff7f0e'}, 
    alpha=0.6, 
    ax=axes[0]
)
axes[0].set_title("Window Feature Space: Mean EAR vs Mean MAR")
axes[0].set_xlabel("Mean EAR")
axes[0].set_ylabel("Mean MAR")

sns.scatterplot(
    data=window_df_temp, 
    x='ear_std', 
    y='mar_std', 
    hue='Window Label', 
    palette={'Alert (0)': '#1f77b4', 'Yawning (1)': '#ff7f0e'}, 
    alpha=0.6, 
    ax=axes[1]
)
axes[1].set_title("Window Feature Space: Std EAR vs Std MAR")
axes[1].set_xlabel("Std EAR")
axes[1].set_ylabel("Std MAR")

plt.tight_layout()
plot5_path = os.path.join(output_dir, "5_feature_scatter.png")
plt.savefig(plot5_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot5_path}")

# Plot 6: Class Imbalance Bar Chart
plt.figure(figsize=(8, 5))
class_counts = window_df['label'].value_counts()
class_names = ['Alert (0)', 'Yawning (1)']
sns.barplot(x=class_names, y=class_counts.values, hue=class_names, legend=False, palette=["#1f77b4", "#ff7f0e"])
plt.title("Class Distribution in Windowed Dataset")
plt.xlabel("Label Class")
plt.ylabel("Number of Samples")
for i, val in enumerate(class_counts.values):
    plt.text(i, val + (max(class_counts.values)*0.01), f"{val} ({val/len(window_df)*100:.1f}%)", ha='center', fontweight='bold')
plt.tight_layout()
plot6_path = os.path.join(output_dir, "6_class_imbalance.png")
plt.savefig(plot6_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot6_path}")

# ----------------------------------------------------
# 4. PHASE 3: MODEL TRAINING, TESTING & EVALUATION
# ----------------------------------------------------
print("\n--- PHASE 3: Training Model and Generating Evaluation Plots ---")

feature_cols = [
    'ear_mean', 'ear_std', 'ear_min', 'ear_max',
    'mar_mean', 'mar_std', 'mar_min', 'mar_max'
]
X = window_df[feature_cols].values
y = window_df['label'].values
groups = window_df['subject_id'].values

unique_subjects = np.unique(groups)
np.random.seed(42)
np.random.shuffle(unique_subjects)

# 80/20 train/test subject split
split_idx = int(len(unique_subjects) * 0.8)
train_subs = unique_subjects[:split_idx]
test_subs = unique_subjects[split_idx:]

train_mask = np.isin(groups, train_subs)
test_mask = np.isin(groups, test_subs)

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"Training on {len(train_subs)} subjects ({len(X_train)} samples)")
print(f"Testing on {len(test_subs)} subjects ({len(X_test)} samples)")

# Instantiate and fit XGBoost classifier with tracking enabled
print("Training XGBoost Classifier...")
# We use scale_pos_weight to balance the classes
scale_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])

model = xgb.XGBClassifier(
    tree_method='hist',
    device='cpu',  # CPU fallback used here for portability
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_weight,
    random_state=42
)

# Train the model, keeping track of evaluation metrics at each epoch
model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=False
)

print("Training finished!")

# Plot 7: Model Learning Curves (Logloss over boosting iterations)
eval_results = model.evals_result()
train_loss = eval_results['validation_0']['logloss']
test_loss = eval_results['validation_1']['logloss']
epochs = len(train_loss)

plt.figure(figsize=(10, 6))
plt.plot(range(1, epochs + 1), train_loss, label='Training Loss', color='#1f77b4', linewidth=2)
plt.plot(range(1, epochs + 1), test_loss, label='Testing Loss', color='#ff7f0e', linewidth=2)
plt.title("XGBoost Model Learning Curves")
plt.xlabel("Boosting Iteration (Trees)")
plt.ylabel("Logloss")
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plot7_path = os.path.join(output_dir, "7_learning_curves.png")
plt.savefig(plot7_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot7_path}")

# Make predictions on test set
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Print metrics to console
print("\n--- Evaluation on Unseen Subjects ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
print(classification_report(y_test, y_pred, target_names=['Alert', 'Yawning']))

# Plot 8: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Alert', 'Yawning'], yticklabels=['Alert', 'Yawning'], annot_kws={"size": 14})
plt.title("Confusion Matrix on Test Subjects")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plot8_path = os.path.join(output_dir, "8_confusion_matrix.png")
plt.savefig(plot8_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot8_path}")

# Plot 9: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = roc_auc_score(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plot9_path = os.path.join(output_dir, "9_roc_curve.png")
plt.savefig(plot9_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot9_path}")

# Plot 10: Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
avg_precision = average_precision_score(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='forestgreen', lw=2, label=f'PR curve (AP = {avg_precision:.4f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall (PR) Curve')
plt.legend(loc="lower left")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plot10_path = os.path.join(output_dir, "10_precision_recall_curve.png")
plt.savefig(plot10_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot10_path}")

# Plot 11: Feature Importance
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
sorted_features = [feature_cols[i] for i in indices]
sorted_importances = importances[indices]

plt.figure(figsize=(10, 6))
sns.barplot(x=sorted_importances, y=sorted_features, hue=sorted_features, legend=False, palette="viridis")
plt.title("XGBoost Feature Importances (Gain)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plot11_path = os.path.join(output_dir, "11_feature_importance.png")
plt.savefig(plot11_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {plot11_path}")

print("\nAll 11 visualizations generated and saved successfully!")
