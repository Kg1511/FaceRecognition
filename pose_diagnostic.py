"""
Pose Diagnostic — check whether gradient asymmetry is a valid pose proxy.

Outputs:
1. Histogram of asymmetry values across all 1000 images
2. Face-crop asymmetry vs full-image asymmetry comparison
3. Profile images saved for visual spot-check
4. CSV diagnostic file
"""

import os
import sys
import json
import csv
import random
import numpy as np
from PIL import Image

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
LFW_ROOT   = os.path.join(BASE_DIR, "LFW Dataset", "lfw-deepfunneled", "lfw-deepfunneled")
OUTPUT_DIR = os.path.join(BASE_DIR, "task1_results", "mtcnn")
DIAG_DIR   = os.path.join(OUTPUT_DIR, "pose_diagnostic")
os.makedirs(DIAG_DIR, exist_ok=True)

RANDOM_SEED = 42

# Load MTCNN results
with open(os.path.join(OUTPUT_DIR, "results.json")) as f:
    data = json.load(f)

results = data["per_image"]
print(f"Loaded {len(results)} results\n")


def compute_asymmetry(image_rgb, crop_box=None):
    """Compute gradient asymmetry on full image or cropped region."""
    if crop_box:
        x1, y1, x2, y2 = crop_box
        image_rgb = image_rgb[y1:y2, x1:x2]
    if image_rgb.size == 0:
        return 0.0

    grey = (0.299 * image_rgb[:, :, 0] +
            0.587 * image_rgb[:, :, 1] +
            0.114 * image_rgb[:, :, 2]).astype(np.float32)
    grad_x = np.abs(np.diff(grey, axis=1))
    if grad_x.shape[1] < 2:
        return 0.0
    mid = grad_x.shape[1] // 2
    l = grad_x[:, :mid].mean()
    r = grad_x[:, mid:].mean()
    total = l + r
    if total < 1e-6:
        return 0.0
    return abs(l - r) / total


# ---- 1. Compute asymmetry for ALL 1000 images ----
full_asymmetries = []
crop_asymmetries = []
pose_categories_full = []
pose_categories_crop = []

for entry in results:
    person = entry["person"]
    img_name = entry["image"]
    img_path = os.path.join(LFW_ROOT, person, img_name)
    img = np.array(Image.open(img_path).convert("RGB"))

    # Full-image asymmetry
    full_asym = compute_asymmetry(img)
    full_asymmetries.append(full_asym)

    # Face-crop asymmetry (using MTCNN bounding box)
    if entry["detections"]:
        box = entry["detections"][0]["box"]  # highest-confidence face
        crop_asym = compute_asymmetry(img, crop_box=box)
    else:
        crop_asym = full_asym  # fallback
    crop_asymmetries.append(crop_asym)

    # Categorise with both methods
    def categorise(a):
        if a < 0.05: return "frontal"
        elif a < 0.12: return "slight"
        else: return "profile"

    pose_categories_full.append(categorise(full_asym))
    pose_categories_crop.append(categorise(crop_asym))


# ---- 2. Print distribution stats ----
fa = np.array(full_asymmetries)
ca = np.array(crop_asymmetries)

print("=" * 60)
print("FULL-IMAGE Gradient Asymmetry Distribution")
print("=" * 60)
print(f"  min:    {fa.min():.4f}")
print(f"  25th:   {np.percentile(fa, 25):.4f}")
print(f"  median: {np.median(fa):.4f}")
print(f"  75th:   {np.percentile(fa, 75):.4f}")
print(f"  max:    {fa.max():.4f}")
print(f"  mean:   {fa.mean():.4f}")
print(f"  std:    {fa.std():.4f}")
print()

from collections import Counter
full_counts = Counter(pose_categories_full)
crop_counts = Counter(pose_categories_crop)

print("  Full-image category distribution:")
for cat in ["frontal", "slight", "profile"]:
    print(f"    {cat:10s}: {full_counts.get(cat, 0):4d} ({full_counts.get(cat, 0)/len(results):.1%})")

print()
print("=" * 60)
print("FACE-CROP Gradient Asymmetry Distribution")
print("=" * 60)
print(f"  min:    {ca.min():.4f}")
print(f"  25th:   {np.percentile(ca, 25):.4f}")
print(f"  median: {np.median(ca):.4f}")
print(f"  75th:   {np.percentile(ca, 75):.4f}")
print(f"  max:    {ca.max():.4f}")
print(f"  mean:   {ca.mean():.4f}")
print(f"  std:    {ca.std():.4f}")
print()
print("  Face-crop category distribution:")
for cat in ["frontal", "slight", "profile"]:
    print(f"    {cat:10s}: {crop_counts.get(cat, 0):4d} ({crop_counts.get(cat, 0)/len(results):.1%})")

# ---- 3. How many changed category between full vs crop? ----
changed = sum(1 for f, c in zip(pose_categories_full, pose_categories_crop) if f != c)
print(f"\n  Category changed (full->crop): {changed}/{len(results)} ({changed/len(results):.1%})")

# ---- 4. Save "profile" images from both methods for visual spot-check ----
rng = random.Random(RANDOM_SEED)

# Full-image profiles
full_profiles = [i for i, c in enumerate(pose_categories_full) if c == "profile"]
sample_full = rng.sample(full_profiles, min(10, len(full_profiles)))

print(f"\n\n{'=' * 60}")
print(f"SPOT-CHECK: 10 random 'profile' images (full-image method)")
print(f"{'=' * 60}")
for idx in sample_full:
    entry = results[idx]
    asym = full_asymmetries[idx]
    crop_asym = crop_asymmetries[idx]
    crop_cat = pose_categories_crop[idx]
    print(f"  {entry['image']:40s}  full_asym={asym:.4f}  crop_asym={crop_asym:.4f}  crop_cat={crop_cat}")
    # Save image for visual check
    img_path = os.path.join(LFW_ROOT, entry["person"], entry["image"])
    img = Image.open(img_path)
    img.save(os.path.join(DIAG_DIR, f"profile_full_{entry['image'].replace('.jpg', '.png')}"))

# Crop profiles
crop_profiles = [i for i, c in enumerate(pose_categories_crop) if c == "profile"]
sample_crop = rng.sample(crop_profiles, min(10, len(crop_profiles)))

print(f"\n{'=' * 60}")
print(f"SPOT-CHECK: 10 random 'profile' images (face-crop method)")
print(f"{'=' * 60}")
for idx in sample_crop:
    entry = results[idx]
    asym = full_asymmetries[idx]
    crop_asym = crop_asymmetries[idx]
    full_cat = pose_categories_full[idx]
    print(f"  {entry['image']:40s}  crop_asym={crop_asym:.4f}  full_asym={asym:.4f}  full_cat={full_cat}")

# ---- 5. Save CSV diagnostic ----
csv_path = os.path.join(OUTPUT_DIR, "pose_diagnostic.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "person", "full_asymmetry", "crop_asymmetry",
                     "full_pose", "crop_pose", "faces_found"])
    for i, entry in enumerate(results):
        writer.writerow([
            entry["image"], entry["person"],
            f"{full_asymmetries[i]:.4f}", f"{crop_asymmetries[i]:.4f}",
            pose_categories_full[i], pose_categories_crop[i],
            entry["faces_found"]
        ])

print(f"\nDiagnostic CSV: {csv_path}")
print(f"Profile images saved to: {DIAG_DIR}")
print("\nDone.")
