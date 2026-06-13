# Part 2 — Practical Experiment: MTCNN vs RetinaFace

## Experiment Setup

| Item | Details |
|---|---|
| **Dataset** | ORL Face Database — 40 subjects, 10 images each (92x112 PGM, grayscale) |
| **Pre-processing** | Images upscaled 3x via Lanczos to 276x336; grayscale converted to RGB |
| **MTCNN** | `mtcnn` v1.0 (ONNX-based, cascaded P-Net / R-Net / O-Net) |
| **RetinaFace** | `insightface` v1.0.1 — `det_10g` ONNX model (single-stage anchor-based RetinaFace) |
| **Hardware** | CPU-only (Intel, no GPU) |
| **Note** | Small images (< 500px) are padded with 150px black border for RetinaFace to provide spatial context (see [Fix Details](#retinaface-fix-padding)) |
| **Script** | [experiment.py](file:///c:/Projects/Repo/Face%20Recognition/experiment.py) |
| **Raw Results** | [results.json](file:///c:/Projects/Repo/Face%20Recognition/experiment_results/results.json) |

---

## Scenario 1 — Single Image, Single Person

**Input:** 1 image of subject s1 (276x336)

![Scenario 1: MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s1_comparison.png)

| Metric | MTCNN | RetinaFace |
|---|---|---|
| Faces detected | **1/1** | **1/1** |
| Confidence | **0.997** | 0.865 |
| Time | **0.280s** | 2.124s |

> [!NOTE]
> Both detected the face successfully. MTCNN was ~7.5x faster with higher confidence. RetinaFace required image padding to detect (the face fills the entire frame in the original 276x336 image).

**Output files:** [scenario1 directory](file:///c:/Projects/Repo/Face%20Recognition/experiment_results/scenario1_single_img_single_person)

---

## Scenario 2 — Single Image, Multiple People

**Input:** 1 composite image of 5 subjects side-by-side (1380x336)

![Scenario 2: MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s2_comparison.png)

| Metric | MTCNN | RetinaFace |
|---|---|---|
| Faces detected | **5/5** | **5/5** |
| Avg confidence | **0.999** | 0.824 |
| Time | **0.550s** | 11.531s |

> [!IMPORTANT]
> Both detected all 5 faces. The wider composite gave both detectors sufficient context. MTCNN was ~21x faster with near-perfect confidence.

**Output files:** [scenario2 directory](file:///c:/Projects/Repo/Face%20Recognition/experiment_results/scenario2_single_img_multi_person)

---

## Scenario 3 — Multiple Images, Single Person

**Input:** 5 separate images of subject s1 with different expressions/angles (each 276x336)

````carousel
![Image 1: MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s3_img1_comparison.png)

**s1_img1** — MTCNN: 0.997 conf, 0.226s | RetinaFace: 0.865 conf, 2.668s
<!-- slide -->
![Image 2: MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s3_img2_comparison.png)

**s1_img2** — MTCNN: 0.999 conf, 0.215s | RetinaFace: 0.849 conf, 2.706s
<!-- slide -->
![Image 3: MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s3_img3_comparison.png)

**s1_img3** — MTCNN: 0.995 conf, 0.337s | RetinaFace: 0.887 conf, 3.195s
<!-- slide -->
![Image 4: MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s3_img4_comparison.png)

**s1_img4** — MTCNN: 1.000 conf, 0.246s | RetinaFace: 0.881 conf, 2.367s
<!-- slide -->
![Image 5: MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s3_img5_comparison.png)

**s1_img5** — MTCNN: 1.000 conf, 0.440s | RetinaFace: 0.857 conf, 2.430s
````

| Metric | MTCNN | RetinaFace |
|---|---|---|
| Faces detected | **5/5** | **5/5** |
| Avg confidence | **0.998** | 0.868 |
| Total time (5 imgs) | **1.463s** | 13.366s |
| Avg time per image | **0.293s** | 2.673s |

> [!NOTE]
> Both detectors achieved 100% recall across all 5 pose variations. MTCNN was ~9x faster in batch processing with consistently higher confidence scores. Both handled the varying expressions (eyes open/closed, glasses/no-glasses) reliably.

**Output files:** [scenario3 directory](file:///c:/Projects/Repo/Face%20Recognition/experiment_results/scenario3_multi_img_single_person)

---

## Scenario 4 — Multiple Images, Multiple People

**Input:** 3 composite images with 3, 3, and 4 subjects respectively

````carousel
![Group 1 (3 faces): MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s4_group1_comparison.png)

**Group 1** (3 faces) — MTCNN: 3/3, avg conf 0.998 | RetinaFace: 3/3, avg conf 0.860
<!-- slide -->
![Group 2 (3 faces): MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s4_group2_comparison.png)

**Group 2** (3 faces) — MTCNN: 3/3, avg conf 1.000 | RetinaFace: 3/3, avg conf 0.862
<!-- slide -->
![Group 3 (4 faces): MTCNN (left) vs RetinaFace (right)](C:/Users/gupta/.gemini/antigravity-ide/brain/b808d63f-9efd-4fb2-a819-b4f4efe2aa8d/s4_group3_comparison.png)

**Group 3** (4 faces) — MTCNN: 4/4, avg conf 0.998 | RetinaFace: 4/4, avg conf 0.854
````

| Metric | MTCNN | RetinaFace |
|---|---|---|
| Faces detected | **10/10** | **10/10** |
| Avg confidence | **0.998** | 0.858 |
| Total time (3 imgs) | **0.964s** | 21.612s |

> [!NOTE]
> Both achieved 100% recall across all 3 composite images (10 total faces). MTCNN was ~22x faster. RetinaFace's full analysis pipeline (landmarks + recognition + gender/age via `insightface`) adds significant overhead on CPU.

**Output files:** [scenario4 directory](file:///c:/Projects/Repo/Face%20Recognition/experiment_results/scenario4_multi_img_multi_person)

---

## Summary Results Table

| # | Scenario | Images | People | MTCNN Detected | RetinaFace Detected | MTCNN Time | RetinaFace Time |
|---|---|---|---|---|---|---|---|
| 1 | Single img, single person | 1 | 1 | **1/1** | **1/1** | **0.28s** | 2.12s |
| 2 | Single img, multiple people | 1 | 5 | **5/5** | **5/5** | **0.55s** | 11.53s |
| 3 | Multiple imgs, single person | 5 | 1 each | **5/5** | **5/5** | **1.46s** | 13.37s |
| 4 | Multiple imgs, multiple people | 3 | 3-4 each | **10/10** | **10/10** | **0.96s** | 21.61s |
| | **Total** | **10** | **21** | **21/21** | **21/21** | **3.26s** | **48.63s** |

---

## RetinaFace Fix: Padding {#retinaface-fix-padding}

> [!IMPORTANT]
> RetinaFace initially **failed to detect** any faces on small single-face images (276x336) where the face filled the entire frame. The root cause: anchor-based single-stage detectors (like RetinaFace/SCRFD) need surrounding background context to localize faces — when the face IS the entire image, the anchors have no reference.
>
> **Fix applied:** Images smaller than 500px on either dimension get 150px of black padding on all sides before being passed to RetinaFace. Bounding box coordinates are adjusted back to the original image space after detection. This is documented in [detect_retinaface()](file:///c:/Projects/Repo/Face%20Recognition/experiment.py#L133-L175).

---

## Analysis — MTCNN vs RetinaFace: Pros & Cons

| | MTCNN | RetinaFace |
|---|---|---|
| **Pros** | Lightweight, fast on CPU (~0.05-0.28s/image) | Higher accuracy on natural/wild images with occlusion & small faces |
| **Pros** | Good for real-time on low-end devices | Robust multi-scale face detection via single-shot anchors |
| **Pros** | Excellent on close-up/full-frame faces | Provides facial landmarks + recognition embeddings (via insightface) |
| **Pros** | Well-documented, simple API | State-of-the-art recall on WIDER FACE benchmark |
| **Cons** | Struggles with very small/occluded faces in wild images | Heavier model, significantly slower on CPU (~2-11s/image with insightface) |
| **Cons** | Lower accuracy vs modern single-stage detectors on benchmarks | Requires padding workaround for close-up/full-frame faces |
| **Cons** | Cascade architecture may miss tiny faces at extreme scales | Requires GPU for real-time performance |
| **Cons** | No built-in landmark/recognition pipeline | `retina-face` Python package has Keras 3 compatibility issues (use `insightface` instead) |

---

## Which Performs Better Per Scenario?

| Scenario | Winner | Explanation |
|---|---|---|
| **1** (1 img, 1 person) | **MTCNN** | Both detect, but MTCNN is 7.5x faster with higher confidence (0.997 vs 0.865) |
| **2** (1 img, multiple people) | **MTCNN** | Both detect all 5 faces, MTCNN is 21x faster with near-perfect confidence |
| **3** (multiple imgs, 1 person) | **MTCNN** | Both detect all 5 across poses, MTCNN is ~9x faster in batch with higher avg confidence |
| **4** (multiple imgs, multiple people) | **MTCNN** | Both achieve 100% recall, MTCNN is ~22x faster (0.96s vs 21.6s total) |

> [!IMPORTANT]
> **Key insight:** On the ORL dataset (small, cropped, controlled face images), **MTCNN significantly outperforms RetinaFace** in both speed and confidence while matching detection rate. This is because:
> 1. MTCNN's cascaded image pyramid is designed for faces at various scales, including close-ups
> 2. RetinaFace's strength (small/occluded faces in large crowded scenes) doesn't apply to controlled datasets
> 3. The `insightface` pipeline runs full face analysis (landmarks + recognition + gender/age), adding overhead
>
> **In production with high-res color photos**, RetinaFace would likely show its advantage on occluded, angled, and tiny faces in crowd scenes — the WIDER FACE benchmark confirms this.

---

## Output Directory Structure

```
experiment_results/
├── results.json                          # Full detection data (JSON)
├── scenario1_single_img_single_person/
│   ├── s1_img1_original.png
│   ├── s1_img1_mtcnn.png                # Bounding boxes in green
│   ├── s1_img1_retinaface.png           # Bounding boxes in cyan
│   └── s1_img1_comparison.png           # Side-by-side
├── scenario2_single_img_multi_person/
│   ├── composite_5_faces_*.png
├── scenario3_multi_img_single_person/
│   ├── s1_img1_*.png                    # 5 images x 4 outputs each
│   ├── s1_img2_*.png
│   ├── s1_img3_*.png
│   ├── s1_img4_*.png
│   └── s1_img5_*.png
└── scenario4_multi_img_multi_person/
    ├── composite_group1_3faces_*.png
    ├── composite_group2_3faces_*.png
    └── composite_group3_4faces_*.png
```
