# step2_extract_dino_features.py
import os, torch, numpy as np
from PIL import Image
from torchvision import transforms
from transformers import AutoModel
from tqdm import tqdm

RAW_FRAMES_DIR = "raw_frames"
OUTPUT_DIR     = "dino_features"
BATCH_SIZE     = 8    # keep low for CPU
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

print("Loading DINOv2 (downloads ~85MB on first run)...")
model = AutoModel.from_pretrained("facebook/dinov2-small")
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def run_batch(batch_imgs):
    tensor = torch.stack([transform(img) for img in batch_imgs]).to(device)
    with torch.no_grad():
        out = model(pixel_values=tensor)
        patch_tokens = out.last_hidden_state[:, 1:, :]  # drop CLS → [B, 256, 384]
        pooled = patch_tokens.mean(dim=1)               # mean pool → [B, 384]
    return pooled.cpu().numpy()

video_dirs = sorted(os.listdir(RAW_FRAMES_DIR))
print(f"Processing {len(video_dirs)} videos...")

for video_name in tqdm(video_dirs, desc="Videos"):
    out_path = os.path.join(OUTPUT_DIR, f"{video_name}.npy")

    # Skip if already done
    if os.path.exists(out_path):
        continue

    frame_dir   = os.path.join(RAW_FRAMES_DIR, video_name)
    frame_files = sorted([f for f in os.listdir(frame_dir) if f.endswith(".jpg")])

    if len(frame_files) == 0:
        print(f"  Warning: no frames found for {video_name}")
        continue

    all_features = []
    batch = []

    for fname in frame_files:
        img = Image.open(os.path.join(frame_dir, fname)).convert("RGB")
        batch.append(img)

        if len(batch) == BATCH_SIZE:
            all_features.append(run_batch(batch))
            batch = []

    if batch:
        all_features.append(run_batch(batch))

    features = np.vstack(all_features)  # [N_frames, 384]
    np.save(out_path, features)

print("Done. dino_features/ contains one .npy per video.")