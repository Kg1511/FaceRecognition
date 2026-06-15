"""
Task 1 — MTCNN Face Detection on LFW Dataset (Subset + Variation Analysis)
============================================================================
MTCNN (Multi-task Cascaded Convolutional Neural Network, 2016)

Architecture (Cascaded 3-Stage Detector):
-----------------------------------------
    Input Image
        |
    Stage 1: P-Net (Proposal Network)
        - Scans the image at multiple scales (image pyramid)
        - Generates many rough face candidate boxes
        - Applies Non-Maximum Suppression (NMS) to remove overlaps
        - Fast but imprecise — catches all possible faces
        |
    Stage 2: R-Net (Refine Network)
        - Examines each candidate region more carefully
        - Removes false positives
        - Adjusts bounding box coordinates
        - Outputs fewer, more accurate proposals
        |
    Stage 3: O-Net (Output Network)
        - Final and most accurate stage
        - Confirms face/not-face classification
        - Produces final bounding boxes
        - Predicts 5 facial landmarks:
          left eye, right eye, nose, left mouth, right mouth
        |
    Output: bounding boxes + confidence scores + 5 landmarks

Why MTCNN was chosen:
    - Classic cascaded "coarse-to-fine" approach (historically significant)
    - Multi-task: detects faces AND predicts landmarks simultaneously
    - Lightweight, runs well on CPU without GPU
    - Well-documented, simple API, widely used in academic research
    - Good baseline for comparison against modern single-stage detectors

Limitations:
    - Three sequential networks make it slower than single-stage methods
    - Struggles with very small or heavily occluded faces
    - Older architecture (2016), superseded by RetinaFace/SCRFD

Variation Analysis:
    1. Pose Variation (image-level, INDEPENDENT of detector):
       Uses horizontal gradient asymmetry on the raw greyscale image.
       Profile/turned faces concentrate texture on one side -> high asymmetry.
       Frontal faces have roughly symmetric gradient energy.
         - Frontal:  asymmetry < 0.05
         - Slight:   0.05 <= asymmetry < 0.12
         - Profile:  asymmetry >= 0.12
       This is computed BEFORE detection, so missed images are correctly
       counted in the right pose bucket (not hidden in a 'no_face' bucket).

    2. Illumination Variation (image-level, INDEPENDENT of detector):
       Computed from the greyscale mean pixel value of the full image.
         - Dark:    mean < 80   (low illumination)
         - Medium:  80 <= mean < 170
         - Bright:  mean >= 170 (high illumination)

Dataset:
    LFW (Labeled Faces in the Wild) — 13,233 images, 5,749 subjects
    250x250 px, RGB JPEG, unconstrained "in the wild" conditions

Usage:
    python task1_mtcnn_detection.py [--subset N]
    Default subset: 1000 images (seed=42, same as RetinaFace for fair comparison)
"""

import os
import sys
import json
import time
import random
import argparse
import warnings
import numpy as np
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# -- paths -----------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
LFW_ROOT    = os.path.join(BASE_DIR, "LFW Dataset", "lfw-deepfunneled", "lfw-deepfunneled")
OUTPUT_DIR  = os.path.join(BASE_DIR, "task1_results", "mtcnn")
SAMPLE_DIR  = os.path.join(OUTPUT_DIR, "sample_detections")
MISSED_DIR  = os.path.join(OUTPUT_DIR, "missed_detections")
os.makedirs(SAMPLE_DIR, exist_ok=True)
os.makedirs(MISSED_DIR, exist_ok=True)

RANDOM_SEED    = 42
DEFAULT_SUBSET = 1000  # same default as RetinaFace for fair comparison

# -- dataset loading --------------------------------------------------------

def discover_lfw_images():
    """Walk the LFW directory and return sorted list of (person_name, image_path)."""
    images = []
    if not os.path.isdir(LFW_ROOT):
        print(f"ERROR: LFW dataset not found at {LFW_ROOT}")
        sys.exit(1)

    for person_dir in sorted(os.listdir(LFW_ROOT)):
        person_path = os.path.join(LFW_ROOT, person_dir)
        if not os.path.isdir(person_path):
            continue
        for img_file in sorted(os.listdir(person_path)):
            if img_file.lower().endswith(".jpg"):
                images.append((person_dir, os.path.join(person_path, img_file)))
    return images


# -- detector ---------------------------------------------------------------

_mtcnn_detector = None

def get_mtcnn():
    """Lazily load MTCNN detector (loads P-Net, R-Net, O-Net models)."""
    global _mtcnn_detector
    if _mtcnn_detector is None:
        from mtcnn import MTCNN
        _mtcnn_detector = MTCNN()
    return _mtcnn_detector


def detect_faces(image_rgb: np.ndarray) -> tuple:
    """
    Run MTCNN face detection.

    Pipeline:
        1. P-Net scans image pyramid -> rough candidate boxes -> NMS
        2. R-Net refines candidates -> removes false positives
        3. O-Net final output -> bounding boxes + 5 landmarks + confidence

    Args:
        image_rgb: numpy array of shape (H, W, 3) in RGB format

    Returns:
        (list of {box, confidence, landmarks}, elapsed_seconds)
        landmarks: list of 5 [x, y] points:
            [left_eye, right_eye, nose_tip, left_mouth, right_mouth]
    """
    detector = get_mtcnn()
    t0 = time.perf_counter()
    results = detector.detect_faces(image_rgb)
    elapsed = time.perf_counter() - t0

    detections = []
    for r in results:
        x, y, w, h = r["box"]
        # Extract 5-point landmarks from MTCNN keypoints dict
        kps = r.get("keypoints", {})
        landmarks = []
        for key in ["left_eye", "right_eye", "nose", "mouth_left", "mouth_right"]:
            pt = kps.get(key)
            if pt:
                landmarks.append([int(pt[0]), int(pt[1])])
        detections.append({
            "box": [int(x), int(y), int(x + w), int(y + h)],
            "confidence": float(r["confidence"]),
            "landmarks": landmarks,
        })
    return detections, elapsed


# -- variation analysis -----------------------------------------------------

def estimate_pose_from_image(image_rgb: np.ndarray) -> str:
    """
    Classify pose from raw image pixels — INDEPENDENT of detector output.

    Uses horizontal gradient energy asymmetry between the left and right
    halves of the greyscale image as a proxy for face yaw angle.

    Rationale:
        - Frontal faces are roughly bilaterally symmetric -> low asymmetry
        - Profile / turned faces concentrate texture on one side -> high asymmetry
        - This is computed on the raw image BEFORE detection, so missed
          images are properly counted in frontal/slight/profile buckets
          rather than being hidden in a 'no_face' bin.

    Method:
        1. Convert RGB -> greyscale (ITU-R BT.601)
        2. Compute absolute horizontal gradient: |img[:, i+1] - img[:, i]|
        3. Compare mean gradient energy: left half vs right half
        4. Asymmetry = |left - right| / (left + right)

    Thresholds (calibrated for 250x250 LFW images):
        - frontal:  asymmetry < 0.05
        - slight:   0.05 <= asymmetry < 0.12
        - profile:  asymmetry >= 0.12

    Returns: 'frontal', 'slight', or 'profile'
    """
    grey = (0.299 * image_rgb[:, :, 0] +
            0.587 * image_rgb[:, :, 1] +
            0.114 * image_rgb[:, :, 2]).astype(np.float32)

    # Absolute horizontal gradient (no external deps — pure numpy)
    grad_x = np.abs(np.diff(grey, axis=1))  # shape: (H, W-1)

    _, w = grad_x.shape
    mid = w // 2
    left_energy  = grad_x[:, :mid].mean()
    right_energy = grad_x[:, mid:].mean()

    total = left_energy + right_energy
    if total < 1e-6:
        return "frontal"  # blank/uniform image

    asymmetry = abs(left_energy - right_energy) / total

    if asymmetry < 0.05:
        return "frontal"
    elif asymmetry < 0.12:
        return "slight"
    else:
        return "profile"


def estimate_illumination_category(image_rgb: np.ndarray) -> str:
    """
    Classify illumination based on greyscale mean pixel value.

    Greyscale conversion follows ITU-R BT.601 luma coefficients:
        Y = 0.299*R + 0.587*G + 0.114*B

    Categories:
        - dark:    mean < 80
        - medium:  80 <= mean < 170
        - bright:  mean >= 170
    """
    grey = 0.299 * image_rgb[:, :, 0].astype(float) + \
           0.587 * image_rgb[:, :, 1].astype(float) + \
           0.114 * image_rgb[:, :, 2].astype(float)
    mean_lum = grey.mean()

    if mean_lum < 80:
        return "dark"
    elif mean_lum < 170:
        return "medium"
    else:
        return "bright"


# -- visualization ----------------------------------------------------------

def draw_boxes(image: np.ndarray, detections: list) -> Image.Image:
    """Draw MTCNN bounding boxes (green) with confidence labels."""
    pil = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", max(12, pil.width // 20))
    except (IOError, OSError):
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        conf = det["confidence"]
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
        draw.text((x1, max(0, y1 - 14)), f"MTCNN {conf:.3f}", fill="lime", font=font)
        # Draw landmarks
        for pt in det.get("landmarks", []):
            px, py = pt[0], pt[1]
            r = 3
            draw.ellipse([px - r, py - r, px + r, py + r], fill="yellow", outline="yellow")
    return pil


# -- main experiment --------------------------------------------------------

def run(subset_size: int = DEFAULT_SUBSET):
    print("=" * 60)
    print(f"Task 1 — MTCNN Face Detection on LFW (Subset: {subset_size} images)")
    print("=" * 60)

    # Discover all images
    all_images = discover_lfw_images()
    print(f"LFW dataset: {len(all_images)} images found")

    # Select a random subset (same seed as RetinaFace for fair comparison)
    rng = random.Random(RANDOM_SEED)
    if subset_size < len(all_images):
        selected_indices = sorted(rng.sample(range(len(all_images)), subset_size))
        subset_images = [all_images[i] for i in selected_indices]
    else:
        subset_images = all_images
    print(f"Running on subset: {len(subset_images)} images (seed={RANDOM_SEED})\n")

    # Select 10 random indices for sample annotated images
    sample_indices = set(rng.sample(range(len(subset_images)), min(10, len(subset_images))))

    # Warm up detector
    print("Warming up MTCNN (loading P-Net, R-Net, O-Net)...")
    dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    get_mtcnn().detect_faces(dummy)
    print("Ready.\n")

    results = []
    total_faces = 0
    total_time = 0.0
    missed_count = 0
    multi_face_count = 0

    # Variation tracking — keyed by image-level pre-classification
    # (pose classified from raw pixels BEFORE detection, so misses fall
    #  into the correct pose bucket, not a hidden 'no_face' bin)
    pose_stats  = {"frontal": {"total": 0, "detected": 0},
                   "slight":  {"total": 0, "detected": 0},
                   "profile": {"total": 0, "detected": 0}}
    illum_stats = {"dark":   {"total": 0, "detected": 0},
                   "medium": {"total": 0, "detected": 0},
                   "bright": {"total": 0, "detected": 0}}

    for idx, (person, img_path) in enumerate(subset_images):
        img = np.array(Image.open(img_path).convert("RGB"))
        h, w = img.shape[:2]

        # -- Variation analysis (image-level, before detection) --
        pose_cat  = estimate_pose_from_image(img)   # ← raw image, no detector
        illum_cat = estimate_illumination_category(img)

        dets, elapsed = detect_faces(img)
        total_faces += len(dets)
        total_time += elapsed
        detected = len(dets) >= 1

        # Accumulate variation stats
        pose_stats[pose_cat]["total"] += 1
        if detected:
            pose_stats[pose_cat]["detected"] += 1

        illum_stats[illum_cat]["total"] += 1
        if detected:
            illum_stats[illum_cat]["detected"] += 1

        entry = {
            "person":                 person,
            "image":                  os.path.basename(img_path),
            "shape":                  [h, w, 3],
            "faces_found":            len(dets),
            "time_sec":               round(elapsed, 4),
            "pose_category":          pose_cat,
            "illumination_category":  illum_cat,
            "detections":             dets,
        }
        results.append(entry)

        # Track misses
        if not detected:
            missed_count += 1
            Image.fromarray(img).save(
                os.path.join(MISSED_DIR, f"miss_{person}_{os.path.basename(img_path)}")
            )

        # Track multi-face
        if len(dets) > 1:
            multi_face_count += 1

        # Save sample annotated images
        if idx in sample_indices:
            annotated = draw_boxes(img, dets)
            out_name = f"sample_{person}_{os.path.basename(img_path).replace('.jpg', '.png')}"
            annotated.save(os.path.join(SAMPLE_DIR, out_name))

        # Progress logging every 100 images
        if (idx + 1) % 100 == 0 or idx == len(subset_images) - 1:
            rate = (idx + 1) / total_time if total_time > 0 else 0
            print(f"  [{idx+1:>5}/{len(subset_images)}]  "
                  f"faces={total_faces}  missed={missed_count}  "
                  f"avg={total_time/(idx+1):.3f}s/img  "
                  f"~{rate:.1f} img/s")

    # -- Compute summary ---
    detection_rate = sum(1 for r in results if r["faces_found"] >= 1) / len(results)
    all_confs = [d["confidence"] for r in results for d in r["detections"]]
    avg_conf = float(np.mean(all_confs)) if all_confs else 0.0
    avg_time = total_time / len(results)

    # Pose detection rates
    pose_detection_rates = {}
    for cat, stats in pose_stats.items():
        if stats["total"] > 0:
            pose_detection_rates[cat] = {
                "total_images": stats["total"],
                "detected": stats["detected"],
                "detection_rate": round(stats["detected"] / stats["total"], 4)
            }

    # Illumination detection rates
    illum_detection_rates = {}
    for cat, stats in illum_stats.items():
        if stats["total"] > 0:
            illum_detection_rates[cat] = {
                "total_images": stats["total"],
                "detected": stats["detected"],
                "detection_rate": round(stats["detected"] / stats["total"], 4)
            }

    summary = {
        "model":             "MTCNN",
        "model_version":     "mtcnn v1.0 (ONNX-based)",
        "architecture":      "Cascaded: P-Net -> R-Net -> O-Net (3 sequential networks)",
        "architecture_type": "Multi-stage cascaded detector",
        "year":              2016,
        "dataset":           "LFW (Labeled Faces in the Wild) — deep-funneled",
        "dataset_total":     13233,
        "dataset_images":    len(results),
        "subset_size":       subset_size,
        "random_seed":       RANDOM_SEED,
        "dataset_image_size": "250x250 RGB JPEG",
        "total_faces_detected":       total_faces,
        "detection_rate":             round(detection_rate, 4),
        "average_confidence":         round(avg_conf, 4),
        "average_time_per_image_sec": round(avg_time, 4),
        "total_time_sec":             round(total_time, 2),
        "missed_detections":          missed_count,
        "multi_face_detections":      multi_face_count,
        "pose_variation_analysis":        pose_detection_rates,
        "illumination_variation_analysis": illum_detection_rates,
    }

    # Save
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump({"summary": summary, "per_image": results}, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  MTCNN Results Summary")
    print(f"{'=' * 60}")
    print(f"  Images processed:     {summary['dataset_images']} / {summary['dataset_total']}")
    print(f"  Total faces detected: {summary['total_faces_detected']}")
    print(f"  Detection rate:       {summary['detection_rate']:.1%}")
    print(f"  Avg confidence:       {summary['average_confidence']:.4f}")
    print(f"  Avg time/image:       {summary['average_time_per_image_sec']:.4f}s")
    print(f"  Total time:           {summary['total_time_sec']:.2f}s")
    print(f"  Missed detections:    {summary['missed_detections']}")
    print(f"  Multi-face images:    {summary['multi_face_detections']}")

    print(f"\n  --- Pose Variation Analysis ---")
    for cat, stats in pose_detection_rates.items():
        print(f"  {cat:10s}: {stats['detected']:4d}/{stats['total_images']:4d} detected "
              f"({stats['detection_rate']:.1%})")

    print(f"\n  --- Illumination Variation Analysis ---")
    for cat, stats in illum_detection_rates.items():
        print(f"  {cat:10s}: {stats['detected']:4d}/{stats['total_images']:4d} detected "
              f"({stats['detection_rate']:.1%})")

    print(f"\n  Results: {OUTPUT_DIR}")
    print(f"{'=' * 60}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MTCNN detection on LFW subset")
    parser.add_argument("--subset", type=int, default=DEFAULT_SUBSET,
                        help=f"Number of images to process (default: {DEFAULT_SUBSET})")
    args = parser.parse_args()
    run(subset_size=args.subset)
