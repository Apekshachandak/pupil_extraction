# step1_extract_raw_frames.py
import cv2, os
from tqdm import tqdm

VIDEOS_DIR = "videos"
OUTPUT_DIR = "raw_frames"
os.makedirs(OUTPUT_DIR, exist_ok=True)

video_files = sorted([f for f in os.listdir(VIDEOS_DIR) if f.endswith(".mp4")])
print(f"Found {len(video_files)} videos")

for video_file in tqdm(video_files, desc="Extracting frames"):
    video_name = video_file.replace(".mp4", "")
    out_dir = os.path.join(OUTPUT_DIR, video_name)

    # Skip if already extracted
    if os.path.exists(out_dir) and len(os.listdir(out_dir)) > 0:
        continue

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(VIDEOS_DIR, video_file))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(f"{out_dir}/frame_{frame_idx:05d}.jpg", frame)
        frame_idx += 1

    cap.release()

print("Done. raw_frames/ contains one folder per video.")