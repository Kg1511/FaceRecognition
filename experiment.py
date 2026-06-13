"""
MTCNN vs RetinaFace - Practical Face Detection Experiment
==========================================================
Tests across 4 scenarios using the ORL Face Database:
  Scenario 1: Single image, single person
  Scenario 2: Single image, multiple people (composite)
  Scenario 3: Multiple images, single person  
  Scenario 4: Multiple images, multiple people (composite)

Uses:
  - MTCNN v1.0 (ONNX-based, via `mtcnn` package)
  - RetinaFace (ONNX-based, via `insightface` det_10g model)

Outputs annotated images and a JSON results file.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Suppress noisy logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

# -- paths -----------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET    = os.path.join(BASE_DIR, "Dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "experiment_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

UPSCALE_FACTOR = 3  # ORL images are 92x112, upscale for better detection

# -- helpers ----------------------------------------------------------------

def load_pgm(path: str, upscale: int = UPSCALE_FACTOR) -> np.ndarray:
    """Load a PGM image, upscale, and convert to RGB numpy array."""
    img = Image.open(path).convert("RGB")
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.LANCZOS)
    return np.array(img)


def make_composite(image_arrays: list, cols: int = 0) -> np.ndarray:
    """Stitch multiple face images side-by-side into one composite image."""
    if cols <= 0:
        cols = len(image_arrays)
    rows_list = []
    for i in range(0, len(image_arrays), cols):
        row_imgs = image_arrays[i : i + cols]
        max_h = max(img.shape[0] for img in row_imgs)
        padded = []
        for img in row_imgs:
            if img.shape[0] < max_h:
                pad = np.zeros((max_h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
                img = np.vstack([img, pad])
            padded.append(img)
        rows_list.append(np.hstack(padded))
    max_w = max(r.shape[1] for r in rows_list)
    final_rows = []
    for r in rows_list:
        if r.shape[1] < max_w:
            pad = np.zeros((r.shape[0], max_w - r.shape[1], 3), dtype=np.uint8)
            r = np.hstack([r, pad])
        final_rows.append(r)
    return np.vstack(final_rows)


def draw_boxes(image: np.ndarray, detections: list, label: str, color: str) -> Image.Image:
    """Draw bounding boxes and confidence scores on an image copy."""
    pil = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", max(14, pil.width // 30))
    except (IOError, OSError):
        font = ImageFont.load_default()

    for det in detections:
        box = det["box"]  # [x1, y1, x2, y2]
        conf = det["confidence"]
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, pil.width // 150))
        text = f"{label} {conf:.3f}"
        draw.text((x1, max(0, y1 - 16)), text, fill=color, font=font)
    return pil


# -- detector wrappers -------------------------------------------------------

_mtcnn_detector = None

def get_mtcnn():
    global _mtcnn_detector
    if _mtcnn_detector is None:
        from mtcnn import MTCNN
        _mtcnn_detector = MTCNN()
    return _mtcnn_detector


def detect_mtcnn(image_rgb: np.ndarray) -> tuple:
    """Run MTCNN detection. Returns (list of {box, confidence}, elapsed_sec)."""
    detector = get_mtcnn()
    t0 = time.perf_counter()
    results = detector.detect_faces(image_rgb)
    elapsed = time.perf_counter() - t0
    detections = []
    for r in results:
        x, y, w, h = r["box"]
        detections.append({
            "box": [int(x), int(y), int(x + w), int(y + h)],
            "confidence": float(r["confidence"]),
        })
    return detections, elapsed


_retinaface_app = None

def get_retinaface():
    """Get insightface FaceAnalysis app (uses RetinaFace det_10g model)."""
    global _retinaface_app
    if _retinaface_app is None:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        _retinaface_app = app
    return _retinaface_app


def detect_retinaface(image_rgb: np.ndarray) -> tuple:
    """Run RetinaFace (insightface) detection. Returns (list of {box, confidence}, elapsed_sec).

    Adds padding around small images where a face may fill the entire
    frame — RetinaFace's anchor-based detection needs surrounding context
    to locate faces reliably.
    """
    app = get_retinaface()
    h, w = image_rgb.shape[:2]

    # Pad small images so the face doesn't fill the entire frame.
    # Threshold: if the image is smaller than 500px on either side, pad it.
    PAD_THRESHOLD = 500
    pad = 0
    if h < PAD_THRESHOLD or w < PAD_THRESHOLD:
        pad = 150  # pixels of black border on each side
        padded = np.zeros((h + 2 * pad, w + 2 * pad, 3), dtype=np.uint8)
        padded[pad:pad + h, pad:pad + w] = image_rgb
        work_img = padded
    else:
        work_img = image_rgb

    # insightface expects BGR
    image_bgr = work_img[:, :, ::-1].copy()
    t0 = time.perf_counter()
    faces = app.get(image_bgr)
    elapsed = time.perf_counter() - t0

    detections = []
    for face in faces:
        bbox = face.bbox.astype(int).tolist()  # [x1, y1, x2, y2]
        if pad > 0:
            # Adjust coordinates back to original (un-padded) image space
            bbox = [bbox[0] - pad, bbox[1] - pad, bbox[2] - pad, bbox[3] - pad]
            # Clamp to image bounds
            bbox = [max(0, bbox[0]), max(0, bbox[1]),
                    min(w, bbox[2]), min(h, bbox[3])]
        detections.append({
            "box": bbox,
            "confidence": float(face.det_score),
        })
    return detections, elapsed


# -- scenario builders --------------------------------------------------------

def build_scenarios() -> dict:
    """
    Build the 4 scenarios using the ORL dataset.
    Returns dict of scenario_name -> list of (label, np.ndarray).
    """
    scenarios = {}

    # Scenario 1: Single image, single person
    img1 = load_pgm(os.path.join(DATASET, "s1", "1.pgm"))
    scenarios["scenario1_single_img_single_person"] = [
        ("s1_img1", img1),
    ]

    # Scenario 2: Single image (composite), multiple people
    faces_for_composite = []
    for subj in ["s1", "s2", "s3", "s4", "s5"]:
        faces_for_composite.append(load_pgm(os.path.join(DATASET, subj, "1.pgm")))
    composite = make_composite(faces_for_composite, cols=5)
    scenarios["scenario2_single_img_multi_person"] = [
        ("composite_5_faces", composite),
    ]

    # Scenario 3: Multiple images, single person (subject s1, images 1-5)
    multi_imgs = []
    for i in range(1, 6):
        img = load_pgm(os.path.join(DATASET, "s1", f"{i}.pgm"))
        multi_imgs.append((f"s1_img{i}", img))
    scenarios["scenario3_multi_img_single_person"] = multi_imgs

    # Scenario 4: Multiple images, each a composite of multiple people
    composites = []
    subjects_groups = [
        ["s1", "s2", "s3"],
        ["s4", "s5", "s6"],
        ["s7", "s8", "s9", "s10"],
    ]
    for gi, group in enumerate(subjects_groups):
        faces = [load_pgm(os.path.join(DATASET, s, "1.pgm")) for s in group]
        comp = make_composite(faces, cols=len(faces))
        composites.append((f"composite_group{gi+1}_{len(faces)}faces", comp))
    scenarios["scenario4_multi_img_multi_person"] = composites

    return scenarios


# -- main experiment ----------------------------------------------------------

def run_experiment():
    print("=" * 60)
    print("MTCNN vs RetinaFace - Face Detection Experiment")
    print("=" * 60)
    print(f"Dataset: ORL Face Database (92x112 PGM, upscaled {UPSCALE_FACTOR}x)")
    print(f"MTCNN:      mtcnn v1.0 (ONNX)")
    print(f"RetinaFace: insightface det_10g (ONNX)")
    print(f"Output:     {OUTPUT_DIR}")

    # Warm up both detectors
    print("\nWarming up detectors...")
    dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    get_mtcnn().detect_faces(dummy)
    get_retinaface()  # model loads on prepare()
    print("Detectors ready.\n")

    scenarios = build_scenarios()
    all_results = {}

    for scenario_name, images in scenarios.items():
        print(f"\n{'=' * 55}")
        print(f"  {scenario_name}")
        print(f"  Images to process: {len(images)}")
        print(f"{'=' * 55}")
        scenario_dir = os.path.join(OUTPUT_DIR, scenario_name)
        os.makedirs(scenario_dir, exist_ok=True)

        scenario_results = []
        total_mtcnn_faces = 0
        total_retina_faces = 0
        total_mtcnn_time = 0.0
        total_retina_time = 0.0

        for label, img_array in images:
            h, w = img_array.shape[:2]
            print(f"\n  [{label}]  {w}x{h}")
            entry = {"image_label": label, "shape": [h, w, 3]}

            # -- MTCNN --
            try:
                mtcnn_dets, mtcnn_time = detect_mtcnn(img_array)
            except Exception as e:
                mtcnn_dets, mtcnn_time = [], 0.0
                print(f"    [MTCNN ERROR] {e}")
            entry["mtcnn"] = {
                "faces_found": len(mtcnn_dets),
                "time_sec": round(mtcnn_time, 4),
                "detections": mtcnn_dets,
            }
            total_mtcnn_faces += len(mtcnn_dets)
            total_mtcnn_time += mtcnn_time
            confs_m = [round(d['confidence'], 3) for d in mtcnn_dets]
            print(f"    MTCNN      : {len(mtcnn_dets)} face(s) in {mtcnn_time:.4f}s  conf={confs_m}")

            # -- RetinaFace --
            try:
                retina_dets, retina_time = detect_retinaface(img_array)
            except Exception as e:
                retina_dets, retina_time = [], 0.0
                print(f"    [RetinaFace ERROR] {e}")
            entry["retinaface"] = {
                "faces_found": len(retina_dets),
                "time_sec": round(retina_time, 4),
                "detections": retina_dets,
            }
            total_retina_faces += len(retina_dets)
            total_retina_time += retina_time
            confs_r = [round(d['confidence'], 3) for d in retina_dets]
            print(f"    RetinaFace : {len(retina_dets)} face(s) in {retina_time:.4f}s  conf={confs_r}")

            # -- Save annotated images --
            Image.fromarray(img_array).save(
                os.path.join(scenario_dir, f"{label}_original.png")
            )
            mtcnn_img = draw_boxes(img_array, mtcnn_dets, "MTCNN", "lime")
            mtcnn_img.save(os.path.join(scenario_dir, f"{label}_mtcnn.png"))
            retina_img = draw_boxes(img_array, retina_dets, "Retina", "cyan")
            retina_img.save(os.path.join(scenario_dir, f"{label}_retinaface.png"))
            # Side-by-side comparison
            side_w = max(mtcnn_img.width, retina_img.width)
            side_h = max(mtcnn_img.height, retina_img.height)
            side_by_side = Image.new("RGB", (side_w * 2 + 4, side_h + 24), (30, 30, 30))
            side_by_side.paste(mtcnn_img, (0, 24))
            side_by_side.paste(retina_img, (side_w + 4, 24))
            draw_sbs = ImageDraw.Draw(side_by_side)
            try:
                small_font = ImageFont.truetype("arial.ttf", 14)
            except (IOError, OSError):
                small_font = ImageFont.load_default()
            draw_sbs.text((side_w // 3, 4), "MTCNN", fill="lime", font=small_font)
            draw_sbs.text((side_w + 4 + side_w // 3, 4), "RetinaFace", fill="cyan", font=small_font)
            side_by_side.save(os.path.join(scenario_dir, f"{label}_comparison.png"))

            scenario_results.append(entry)

        # Scenario summary
        print(f"\n  --- SUMMARY ---")
        print(f"  MTCNN      : {total_mtcnn_faces} total faces, {total_mtcnn_time:.4f}s total")
        print(f"  RetinaFace : {total_retina_faces} total faces, {total_retina_time:.4f}s total")

        all_results[scenario_name] = {
            "images": scenario_results,
            "summary": {
                "mtcnn_total_faces": total_mtcnn_faces,
                "mtcnn_total_time": round(total_mtcnn_time, 4),
                "retinaface_total_faces": total_retina_faces,
                "retinaface_total_time": round(total_retina_time, 4),
            }
        }

    # -- Save JSON results --
    results_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"DONE! Results saved to: {results_path}")
    print(f"Annotated images in:   {OUTPUT_DIR}")
    print(f"{'=' * 60}")

    return all_results


if __name__ == "__main__":
    run_experiment()
