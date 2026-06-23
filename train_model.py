import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
import xgboost as xgb
import time

def extract_window_features(df, window_size=60, step_size=10):
    print("Segmenting data into windows and extracting features...")
    window_data = []
    
    # Group by video_name to ensure windows don't cross videos
    grouped = df.groupby('video_name')
    
    for name, group in grouped:
        # Parse subject ID and video label
        # Filename starts with ID like "1-MaleNoGlasses-Yawning.avi"
        try:
            subject_id = int(name.split('-')[0])
        except Exception:
            subject_id = 999  # Fallback
            
        video_label = group['label'].iloc[0]
        
        ears = group['ear'].values
        mars = group['mar'].values
        n_frames = len(group)
        
        # Slide window
        for start in range(0, n_frames - window_size + 1, step_size):
            end = start + window_size
            window_ear = ears[start:end]
            window_mar = mars[start:end]
            
            # Compute stats
            ear_mean = np.mean(window_ear)
            ear_std = np.std(window_ear)
            ear_min = np.min(window_ear)
            ear_max = np.max(window_ear)
            
            mar_mean = np.mean(window_mar)
            mar_std = np.std(window_mar)
            mar_min = np.min(window_mar)
            mar_max = np.max(window_mar)
            
            # Label refinement heuristic:
            # If the video is a Yawning video (label=2), we only label this window as 1 (Yawning/Drowsy)
            # if the max MAR in this window is high (e.g. >= 0.50), meaning they are actually yawning.
            # Otherwise, label it as 0 (Alert).
            if video_label == 2:
                # If they open their mouth wide, it's a yawn
                if mar_max >= 0.50:
                    label = 1
                else:
                    label = 0
            else:
                label = 0
                
            window_data.append({
                'subject_id': subject_id,
                'video_name': name,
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

def main():
    features_csv = "extracted_features.csv"
    if not os.path.exists(features_csv):
        print(f"Error: {features_csv} not found. Please run extract_features.py first.")
        return
        
    print(f"Loading features from {features_csv}...")
    df = pd.read_csv(features_csv)
    
    # Process windowed features
    window_df = extract_window_features(df, window_size=60, step_size=10)
    print(f"Extracted {len(window_df)} window samples.")
    print("Class distribution:")
    print(window_df['label'].value_counts())
    
    # Features and Labels
    feature_cols = [
        'ear_mean', 'ear_std', 'ear_min', 'ear_max',
        'mar_mean', 'mar_std', 'mar_min', 'mar_max'
    ]
    
    X = window_df[feature_cols].values
    y = window_df['label'].values
    groups = window_df['subject_id'].values
    
    # Perform cross-validation split by subject (group)
    # This ensures that a person in the validation set is never seen during training
    logo = LeaveOneGroupOut()
    
    # To split train/test: we will take approximately 80% subjects for train and 20% for test
    unique_subjects = np.unique(groups)
    np.random.seed(42)
    np.random.shuffle(unique_subjects)
    
    split_idx = int(len(unique_subjects) * 0.8)
    train_subs = unique_subjects[:split_idx]
    test_subs = unique_subjects[split_idx:]
    
    train_mask = np.isin(groups, train_subs)
    test_mask = np.isin(groups, test_subs)
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    
    print(f"Training on {len(train_subs)} subjects ({len(X_train)} samples)")
    print(f"Testing on {len(test_subs)} subjects ({len(X_test)} samples)")
    
    # Try training using GPU
    print("Initializing XGBoost classifier with GPU acceleration...")
    try:
        model = xgb.XGBClassifier(
            tree_method='hist',
            device='cuda',
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]), # balance classes
            random_state=42
        )
        start_time = time.time()
        model.fit(X_train, y_train)
        print(f"Model trained successfully on GPU in {time.time() - start_time:.2f} seconds!")
    except Exception as e:
        print(f"GPU training failed/not supported: {e}")
        print("Falling back to CPU training...")
        model = xgb.XGBClassifier(
            tree_method='hist',
            device='cpu',
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]),
            random_state=42
        )
        start_time = time.time()
        model.fit(X_train, y_train)
        print(f"Model trained successfully on CPU in {time.time() - start_time:.2f} seconds!")
        
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n--- Evaluation on Unseen Subjects ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Alert', 'Yawning']))
    
    # Save the model
    model_filename = "yawn_detector.joblib"
    joblib.dump(model, model_filename)
    print(f"Saved trained model to '{model_filename}'")

if __name__ == "__main__":
    main()
