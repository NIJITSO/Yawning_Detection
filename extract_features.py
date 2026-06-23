import os
import cv2
import urllib.request
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from multiprocessing import Pool, cpu_count
import time

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = "face_landmarker.task"

# Ensure the MediaPipe model exists
if not os.path.exists(MODEL_PATH):
    print("Downloading face_landmarker.task...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download completed!")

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

def process_single_video(args):
    video_path, video_name, label = args
    
    # Initialize detector in each process
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(video_path)
    frames_features = []
    frame_idx = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect(mp_image)
        
        ear = np.nan
        mar = np.nan
        
        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            # Convert to numpy array of coordinates
            coords = np.array([[l.x * w, l.y * h] for l in landmarks])
            ear = calculate_ear(coords)
            mar = calculate_mar(coords)
            
        frames_features.append({
            'video_name': video_name,
            'frame_idx': frame_idx,
            'ear': ear,
            'mar': mar,
            'label': label
        })
        frame_idx += 1
        
    cap.release()
    return frames_features

def main():
    # Source directories for videos
    mirror_dirs = [
        r"c:\Users\BADR\Desktop\Yawning Detection\Mirror\Mirror\Male_mirror Avi Videos",
        r"c:\Users\BADR\Desktop\Yawning Detection\Mirror\Mirror\Female_mirror"
    ]
    
    video_tasks = []
    print("Collecting video files...")
    
    for base_dir in mirror_dirs:
        if not os.path.exists(base_dir):
            print(f"Warning: Directory not found: {base_dir}")
            continue
            
        for file in os.listdir(base_dir):
            if file.endswith('.avi'):
                video_path = os.path.join(base_dir, file)
                
                # Determine label based on file name
                file_lower = file.lower()
                if "yawning" in file_lower:
                    label = 2  # Yawning
                elif "talking" in file_lower:
                    label = 1  # Talking
                elif "normal" in file_lower:
                    label = 0  # Normal
                else:
                    # Default label if not explicitly matches standard patterns
                    label = 0
                
                video_tasks.append((video_path, file, label))
                
    total_videos = len(video_tasks)
    print(f"Found {total_videos} videos to process.")
    
    # Use multiprocessing to speed up feature extraction
    num_workers = max(1, cpu_count() - 1)
    print(f"Starting feature extraction with {num_workers} parallel workers...")
    
    start_time = time.time()
    
    all_results = []
    processed_count = 0
    
    with Pool(processes=num_workers) as pool:
        for result in pool.imap_unordered(process_single_video, video_tasks):
            all_results.extend(result)
            processed_count += 1
            if processed_count % 10 == 0 or processed_count == total_videos:
                elapsed = time.time() - start_time
                avg_time = elapsed / processed_count
                remaining_time = avg_time * (total_videos - processed_count)
                print(f"Processed {processed_count}/{total_videos} videos. "
                      f"Elapsed: {elapsed:.1f}s, Est. remaining: {remaining_time:.1f}s")
                
    # Create DataFrame and save to CSV
    print("Saving extracted features...")
    df = pd.DataFrame(all_results)
    
    # Fill NaN values by interpolating (if face detection failed on a few frames)
    # Group by video_name to avoid interpolating across videos
    df['ear'] = df.groupby('video_name')['ear'].transform(lambda x: x.interpolate(limit_direction='both'))
    df['mar'] = df.groupby('video_name')['mar'].transform(lambda x: x.interpolate(limit_direction='both'))
    
    # If still NaN (e.g. video with no faces detected at all), fill with defaults
    df['ear'] = df['ear'].fillna(0.3)
    df['mar'] = df['mar'].fillna(0.2)
    
    output_csv = "extracted_features.csv"
    df.to_csv(output_csv, index=False)
    
    total_time = time.time() - start_time
    print(f"Successfully saved features for {len(df)} frames to '{output_csv}'.")
    print(f"Total time taken: {total_time/60:.2f} minutes.")

if __name__ == "__main__":
    main()
