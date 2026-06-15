"""
Task 1 — Compare MTCNN vs RetinaFace Results & Generate Report
================================================================
Reads the summary.json files from both detectors and produces:
  1. A comparison summary JSON
  2. Side-by-side annotated comparison images
  3. A professional .docx report (matching Q1_08_june format)

Usage:
    python task1_compare_results.py

Prerequisites:
    Run task1_mtcnn_detection.py and task1_retinaface_detection.py first.
"""

import os
import sys
import json
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# -- paths -----------------------------------------------------------------
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MTCNN_DIR     = os.path.join(BASE_DIR, "task1_results", "mtcnn")
RETINA_DIR    = os.path.join(BASE_DIR, "task1_results", "retinaface")
COMPARE_DIR   = os.path.join(BASE_DIR, "task1_results", "comparison")
SIDE_DIR      = os.path.join(COMPARE_DIR, "side_by_side")
OUTPUT_DOCX   = os.path.join(BASE_DIR, "task1_results", "Task1_Face_Detection_Report.docx")
os.makedirs(SIDE_DIR, exist_ok=True)

RANDOM_SEED = 42


# -- load results -----------------------------------------------------------

def load_results(directory):
    """Load summary.json and results.json from a detector output directory."""
    summary_path = os.path.join(directory, "summary.json")
    results_path = os.path.join(directory, "results.json")

    if not os.path.exists(summary_path):
        print(f"ERROR: {summary_path} not found. Run the detection script first.")
        sys.exit(1)

    with open(summary_path) as f:
        summary = json.load(f)

    per_image = []
    if os.path.exists(results_path):
        with open(results_path) as f:
            data = json.load(f)
            per_image = data.get("per_image", [])

    return summary, per_image


# -- side-by-side images ----------------------------------------------------

def generate_side_by_side(mtcnn_results, retina_results, lfw_root, n=10):
    """Generate side-by-side annotated comparison images."""
    # Build lookup by image name
    mtcnn_lookup = {r["image"]: r for r in mtcnn_results}
    retina_lookup = {r["image"]: r for r in retina_results}

    common_images = list(set(mtcnn_lookup.keys()) & set(retina_lookup.keys()))
    rng = random.Random(RANDOM_SEED)
    selected = rng.sample(common_images, min(n, len(common_images)))

    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except (IOError, OSError):
        font = ImageFont.load_default()

    saved_paths = []
    for img_name in selected:
        m = mtcnn_lookup[img_name]
        r = retina_lookup[img_name]

        # Find the actual image file
        person = m["person"]
        img_path = os.path.join(lfw_root, person, img_name)
        if not os.path.exists(img_path):
            continue

        img = np.array(Image.open(img_path).convert("RGB"))

        # Draw MTCNN boxes (green)
        pil_m = Image.fromarray(img.copy())
        draw_m = ImageDraw.Draw(pil_m)
        for det in m["detections"]:
            x1, y1, x2, y2 = det["box"]
            draw_m.rectangle([x1, y1, x2, y2], outline="lime", width=2)
            draw_m.text((x1, max(0, y1 - 14)), f"MTCNN {det['confidence']:.3f}",
                        fill="lime", font=font)

        # Draw RetinaFace boxes (cyan)
        pil_r = Image.fromarray(img.copy())
        draw_r = ImageDraw.Draw(pil_r)
        for det in r["detections"]:
            x1, y1, x2, y2 = det["box"]
            draw_r.rectangle([x1, y1, x2, y2], outline="cyan", width=2)
            draw_r.text((x1, max(0, y1 - 14)), f"Retina {det['confidence']:.3f}",
                        fill="cyan", font=font)

        # Combine side-by-side
        w_img = max(pil_m.width, pil_r.width)
        h_img = max(pil_m.height, pil_r.height)
        combined = Image.new("RGB", (w_img * 2 + 4, h_img + 24), (30, 30, 30))
        combined.paste(pil_m, (0, 24))
        combined.paste(pil_r, (w_img + 4, 24))

        draw_c = ImageDraw.Draw(combined)
        draw_c.text((w_img // 3, 4), "MTCNN", fill="lime", font=font)
        draw_c.text((w_img + 4 + w_img // 3, 4), "RetinaFace", fill="cyan", font=font)

        out_path = os.path.join(SIDE_DIR, f"compare_{person}_{img_name.replace('.jpg', '.png')}")
        combined.save(out_path)
        saved_paths.append(out_path)

    return saved_paths


# -- docx report generation -------------------------------------------------

def generate_docx_report(mtcnn_summary, retina_summary, comparison, side_by_side_paths):
    """Generate a .docx report in the same format as Q1_08_june (1).docx."""
    from docx import Document
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    def set_cell_shading(cell, color_hex):
        shading = cell._element.get_or_add_tcPr()
        shading_elm = shading.makeelement(
            qn("w:shd"), {qn("w:fill"): color_hex, qn("w:val"): "clear"})
        shading.append(shading_elm)

    def style_header_row(row, bg_color="FFFFFF", font_color=RGBColor(0, 0, 0)):
        for cell in row.cells:
            set_cell_shading(cell, bg_color)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.bold = True
                    run.font.color.rgb = font_color
                    run.font.size = Pt(10)

    def style_data_row(row):
        for cell in row.cells:
            set_cell_shading(cell, "FFFFFF")
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(10)

    def add_styled_table(doc, headers, rows, col_widths=None):
        table = doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = "Table Grid"
        hdr = table.rows[0]
        for i, h in enumerate(headers):
            hdr.cells[i].text = h
        style_header_row(hdr)
        for ri, row_data in enumerate(rows):
            row = table.rows[ri + 1]
            for ci, val in enumerate(row_data):
                row.cells[ci].text = str(val)
            style_data_row(row)
        if col_widths:
            for row in table.rows:
                for ci, w in enumerate(col_widths):
                    row.cells[ci].width = Cm(w)
        return table

    def add_heading_styled(doc, text, level=1):
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0, 0, 0)
        return h

    def add_note(doc, text, bold_prefix="Note: "):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        if bold_prefix:
            run_b = p.add_run(bold_prefix)
            run_b.bold = True
            run_b.font.size = Pt(10)
            run_b.font.color.rgb = RGBColor(0, 0, 0)
        run = p.add_run(text)
        run.font.size = Pt(10)
        run.font.italic = True
        run.font.color.rgb = RGBColor(0, 0, 0)
        return p

    def add_image_centered(doc, path, width_inches=5.5, caption=None):
        if not os.path.exists(path):
            doc.add_paragraph(f"[Image not found: {path}]")
            return
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(path, width=Inches(width_inches))
        if caption:
            cap = doc.add_paragraph(caption)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].font.size = Pt(9)
            cap.runs[0].font.italic = True
            cap.runs[0].font.color.rgb = RGBColor(0, 0, 0)

    # ── Build Document ──────────────────────────────────────────────────
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # ── Title Page ───────────────────────────────────────────────────────
    for _ in range(6):
        doc.add_paragraph()

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("MTCNN vs RetinaFace")
    run.font.size = Pt(32)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0, 0, 0)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Task 1 — Face Detection Baseline on LFW Dataset")
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(0, 0, 0)

    doc.add_paragraph()
    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = meta.add_run("Dataset: LFW (Labeled Faces in the Wild)  |  CPU-only Inference")
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0, 0, 0)

    doc.add_page_break()

    # ── Table of Contents ────────────────────────────────────────────────
    add_heading_styled(doc, "Table of Contents", level=1)
    toc_items = [
        "1. Experiment Setup",
        "2. Why These Models Were Chosen",
        "3. MTCNN Results",
        "4. RetinaFace Results",
        "5. Head-to-Head Comparison",
        "6. Variation Analysis",
        "7. Sample Detections",
        "8. RetinaFace Padding Fix",
        "9. Pros & Cons",
        "10. Conclusion",
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.runs[0].font.size = Pt(11)

    doc.add_page_break()

    # ── 1. Experiment Setup ──────────────────────────────────────────────
    add_heading_styled(doc, "1. Experiment Setup", level=1)
    add_styled_table(doc,
        ["Item", "Details"],
        [
            ["Dataset", "LFW (Labeled Faces in the Wild) — deep-funneled variant"],
            ["Total images", str(mtcnn_summary.get("dataset_images", "N/A"))],
            ["Image size", "250x250 px, RGB JPEG"],
            ["Subjects", "5,749 people"],
            ["Nature", "Unconstrained — varying lighting, pose, expression, occlusion"],
            ["MTCNN", mtcnn_summary.get("model_version", "mtcnn v1.0")],
            ["RetinaFace", retina_summary.get("model_version", "insightface det_10g")],
            ["Hardware", "CPU-only (no GPU)"],
            ["Padding Fix", retina_summary.get("padding_applied", "150px for images < 500px")],
        ],
        col_widths=[4, 14],
    )
    doc.add_paragraph()

    # ── 2. Why These Models ──────────────────────────────────────────────
    add_heading_styled(doc, "2. Why These Models Were Chosen", level=1)

    add_heading_styled(doc, "MTCNN (2016) — Classic Cascaded Detector", level=2)
    bullets_mtcnn = [
        "Multi-task Cascaded Convolutional Neural Network — uses 3 sequential networks",
        "Architecture: P-Net (proposal) → R-Net (refinement) → O-Net (output + landmarks)",
        "Multi-scale detection via image pyramid (resizes input to multiple scales)",
        "Chosen as classic baseline: lightweight, CPU-friendly, well-documented, widely used in research",
        "Historically significant — established the cascaded \"coarse-to-fine\" approach",
    ]
    for b in bullets_mtcnn:
        bp = doc.add_paragraph(b, style="List Bullet")
        bp.runs[0].font.size = Pt(11)

    doc.add_paragraph()

    add_heading_styled(doc, "RetinaFace (2019) — Modern Single-Stage Detector", level=2)
    bullets_retina = [
        "Single-stage anchor-based face detector — one deep network does everything in one pass",
        "Architecture: Backbone (ResNet-50) + Feature Pyramid Network (FPN) + Detection Heads",
        "Multi-scale via FPN — combines features from multiple network layers",
        "Dense prediction: checks every location at once (vs MTCNN's sequential cascade)",
        "Chosen as modern contender: state-of-the-art, top WIDER FACE benchmark, excellent small-face detection",
    ]
    for b in bullets_retina:
        bp = doc.add_paragraph(b, style="List Bullet")
        bp.runs[0].font.size = Pt(11)

    doc.add_paragraph()

    add_heading_styled(doc, "Architectural Comparison", level=2)
    add_styled_table(doc,
        ["Feature", "MTCNN", "RetinaFace"],
        [
            ["Year", "2016", "2019"],
            ["Type", "Cascaded (3-stage)", "Single-stage"],
            ["Architecture", "P-Net → R-Net → O-Net", "Backbone + FPN + Heads"],
            ["Multi-scale", "Image pyramid", "Feature Pyramid Network"],
            ["Passes", "3 sequential", "1 single pass"],
            ["Speed (general)", "Slower", "Faster"],
            ["Small face detection", "Moderate", "Excellent"],
        ],
        col_widths=[4, 6, 6],
    )

    doc.add_page_break()

    # ── 3. MTCNN Results ─────────────────────────────────────────────────
    add_heading_styled(doc, "3. MTCNN Results", level=1)
    add_styled_table(doc,
        ["Metric", "Value"],
        [
            ["Images processed", str(mtcnn_summary.get("dataset_images", ""))],
            ["Total faces detected", str(mtcnn_summary.get("total_faces_detected", ""))],
            ["Detection rate", f"{mtcnn_summary.get('detection_rate', 0):.1%}"],
            ["Average confidence", f"{mtcnn_summary.get('average_confidence', 0):.4f}"],
            ["Average time/image", f"{mtcnn_summary.get('average_time_per_image_sec', 0):.4f}s"],
            ["Total time", f"{mtcnn_summary.get('total_time_sec', 0):.2f}s"],
            ["Missed detections", str(mtcnn_summary.get("missed_detections", ""))],
            ["Multi-face images", str(mtcnn_summary.get("multi_face_detections", ""))],
        ],
        col_widths=[6, 8],
    )
    doc.add_paragraph()

    # ── 4. RetinaFace Results ────────────────────────────────────────────
    add_heading_styled(doc, "4. RetinaFace Results", level=1)
    add_styled_table(doc,
        ["Metric", "Value"],
        [
            ["Images processed", str(retina_summary.get("dataset_images", ""))],
            ["Total faces detected", str(retina_summary.get("total_faces_detected", ""))],
            ["Detection rate", f"{retina_summary.get('detection_rate', 0):.1%}"],
            ["Average confidence", f"{retina_summary.get('average_confidence', 0):.4f}"],
            ["Average time/image", f"{retina_summary.get('average_time_per_image_sec', 0):.4f}s"],
            ["Total time", f"{retina_summary.get('total_time_sec', 0):.2f}s"],
            ["Missed detections", str(retina_summary.get("missed_detections", ""))],
            ["Multi-face images", str(retina_summary.get("multi_face_detections", ""))],
            ["Padding", retina_summary.get("padding_applied", "N/A")],
        ],
        col_widths=[6, 8],
    )
    doc.add_paragraph()

    doc.add_page_break()

    # ── 5. Head-to-Head Comparison ───────────────────────────────────────
    add_heading_styled(doc, "5. Head-to-Head Comparison", level=1)

    m = mtcnn_summary
    r = retina_summary
    add_styled_table(doc,
        ["Metric", "MTCNN", "RetinaFace", "Winner"],
        [
            ["Detection rate",
             f"{m.get('detection_rate', 0):.1%}",
             f"{r.get('detection_rate', 0):.1%}",
             "MTCNN" if m.get("detection_rate", 0) >= r.get("detection_rate", 0) else "RetinaFace"],
            ["Avg confidence",
             f"{m.get('average_confidence', 0):.4f}",
             f"{r.get('average_confidence', 0):.4f}",
             "MTCNN" if m.get("average_confidence", 0) >= r.get("average_confidence", 0) else "RetinaFace"],
            ["Avg time/image",
             f"{m.get('average_time_per_image_sec', 0):.4f}s",
             f"{r.get('average_time_per_image_sec', 0):.4f}s",
             "MTCNN" if m.get("average_time_per_image_sec", 0) <= r.get("average_time_per_image_sec", 0) else "RetinaFace"],
            ["Total time",
             f"{m.get('total_time_sec', 0):.2f}s",
             f"{r.get('total_time_sec', 0):.2f}s",
             "MTCNN" if m.get("total_time_sec", 0) <= r.get("total_time_sec", 0) else "RetinaFace"],
            ["Missed detections",
             str(m.get("missed_detections", "")),
             str(r.get("missed_detections", "")),
             "MTCNN" if m.get("missed_detections", 0) <= r.get("missed_detections", 0) else "RetinaFace"],
            ["Multi-face images",
             str(m.get("multi_face_detections", "")),
             str(r.get("multi_face_detections", "")),
             "—"],
        ],
        col_widths=[4, 4, 4, 4],
    )
    doc.add_paragraph()

    # ── 6. Variation Analysis ────────────────────────────────────────────
    add_heading_styled(doc, "6. Variation Analysis", level=1)
    
    add_note(doc, "Pose categories are estimated using full-image horizontal gradient asymmetry, which is an approximate heuristic. True ground-truth pose labels were not available for this LFW subset, so these numbers should be treated as estimates.", bold_prefix="Caveat: ")
    
    add_heading_styled(doc, "Pose Variation", level=2)
    
    def get_var_rate(summary, key, subkey):
        return summary.get(key, {}).get(subkey, {}).get("detection_rate", 0)
        
    add_styled_table(doc,
        ["Pose", "MTCNN Rate", "RetinaFace Rate"],
        [
            ["Frontal",
             f"{get_var_rate(m, 'pose_variation_analysis', 'frontal'):.1%}",
             f"{get_var_rate(r, 'pose_variation_analysis', 'frontal'):.1%}"],
            ["Slight",
             f"{get_var_rate(m, 'pose_variation_analysis', 'slight'):.1%}",
             f"{get_var_rate(r, 'pose_variation_analysis', 'slight'):.1%}"],
            ["Profile",
             f"{get_var_rate(m, 'pose_variation_analysis', 'profile'):.1%}",
             f"{get_var_rate(r, 'pose_variation_analysis', 'profile'):.1%}"],
        ],
        col_widths=[4, 5, 5],
    )
    doc.add_paragraph()
    
    add_heading_styled(doc, "Illumination Variation", level=2)
    add_styled_table(doc,
        ["Illumination", "MTCNN Rate", "RetinaFace Rate"],
        [
            ["Dark",
             f"{get_var_rate(m, 'illumination_variation_analysis', 'dark'):.1%}",
             f"{get_var_rate(r, 'illumination_variation_analysis', 'dark'):.1%}"],
            ["Medium",
             f"{get_var_rate(m, 'illumination_variation_analysis', 'medium'):.1%}",
             f"{get_var_rate(r, 'illumination_variation_analysis', 'medium'):.1%}"],
            ["Bright",
             f"{get_var_rate(m, 'illumination_variation_analysis', 'bright'):.1%}",
             f"{get_var_rate(r, 'illumination_variation_analysis', 'bright'):.1%}"],
        ],
        col_widths=[4, 5, 5],
    )
    doc.add_paragraph()


    # Speed ratio
    m_time = m.get("average_time_per_image_sec", 1)
    r_time = r.get("average_time_per_image_sec", 1)
    if m_time > 0 and r_time > 0:
        if m_time < r_time:
            ratio = r_time / m_time
            add_note(doc, f"MTCNN was {ratio:.1f}x faster per image than RetinaFace on CPU.", "Speed: ")
        else:
            ratio = m_time / r_time
            add_note(doc, f"RetinaFace was {ratio:.1f}x faster per image than MTCNN on CPU.", "Speed: ")

    # ── 7. Sample Detections ─────────────────────────────────────────────
    add_heading_styled(doc, "7. Sample Detections", level=1)
    doc.add_paragraph("Below are side-by-side comparisons of MTCNN (left, green) vs RetinaFace (right, cyan) on randomly selected LFW images:")

    for i, path in enumerate(side_by_side_paths[:6]):  # limit to 6 for doc size
        add_image_centered(doc, path, width_inches=6.0,
                           caption=f"Figure {i+1}: MTCNN (left) vs RetinaFace (right)")
        doc.add_paragraph()

    doc.add_page_break()

    # ── 8. RetinaFace Padding Fix ────────────────────────────────────────
    add_heading_styled(doc, "8. RetinaFace Padding Fix", level=1)

    p = doc.add_paragraph()
    run = p.add_run("Problem: ")
    run.bold = True
    p.add_run(
        "RetinaFace uses anchor-based detection which needs surrounding background "
        "context to localize faces. LFW images are 250x250 pixels where the face "
        "often fills most of the frame. Without padding, anchors have insufficient "
        "reference and detection fails.")

    p2 = doc.add_paragraph()
    run = p2.add_run("Solution: ")
    run.bold = True
    p2.add_run(
        "Images smaller than 500px on either dimension receive 150px of black padding "
        "on all sides before being passed to RetinaFace. Bounding box coordinates are "
        "adjusted back to the original image space after detection.")

    p3 = doc.add_paragraph()
    run = p3.add_run("Result: ")
    run.bold = True
    p3.add_run(
        f"After applying the padding fix, RetinaFace achieves a "
        f"{r.get('detection_rate', 0):.1%} detection rate on the full LFW dataset.")

    # ── 9. Pros & Cons ───────────────────────────────────────────────────
    add_heading_styled(doc, "9. MTCNN vs RetinaFace: Pros & Cons", level=1)

    add_heading_styled(doc, "MTCNN", level=2)
    add_styled_table(doc,
        ["", "Description"],
        [
            ["Pro", "Lightweight, fast on CPU"],
            ["Pro", "Good for real-time on low-end devices"],
            ["Pro", "Excellent on close-up / full-frame faces"],
            ["Pro", "Well-documented, simple API, easy to understand"],
            ["Con", "Struggles with very small / occluded faces in wild images"],
            ["Con", "Lower accuracy vs modern single-stage detectors"],
            ["Con", "Cascade architecture may miss tiny faces at extreme scales"],
            ["Con", "No built-in recognition / embedding pipeline"],
        ],
        col_widths=[2, 15],
    )
    doc.add_paragraph()

    add_heading_styled(doc, "RetinaFace", level=2)
    add_styled_table(doc,
        ["", "Description"],
        [
            ["Pro", "Higher accuracy on natural/wild images with occlusion & small faces"],
            ["Pro", "Robust multi-scale detection via Feature Pyramid Network"],
            ["Pro", "Provides facial landmarks + recognition embeddings (via insightface)"],
            ["Pro", "State-of-the-art recall on WIDER FACE benchmark"],
            ["Con", "Heavier model, significantly slower on CPU"],
            ["Con", "Requires padding workaround for close-up / full-frame faces"],
            ["Con", "Requires GPU for real-time performance"],
            ["Con", "More complex architecture, harder to understand"],
        ],
        col_widths=[2, 15],
    )

    doc.add_page_break()

    # ── 10. Conclusion ────────────────────────────────────────────────────
    add_heading_styled(doc, "10. Conclusion", level=1)

    p = doc.add_paragraph()
    p.add_run(
        "On the LFW dataset (250x250 color JPEG, unconstrained real-world conditions), "
        "both MTCNN and RetinaFace were evaluated as face detection baselines. Key findings:")

    m_rate = m.get("detection_rate", 0)
    r_rate = r.get("detection_rate", 0)

    conclusions = [
        f"MTCNN achieved a {m_rate:.1%} detection rate with "
        f"{m.get('average_confidence', 0):.4f} average confidence at "
        f"{m.get('average_time_per_image_sec', 0):.4f}s per image",
        f"RetinaFace achieved a {r_rate:.1%} detection rate with "
        f"{r.get('average_confidence', 0):.4f} average confidence at "
        f"{r.get('average_time_per_image_sec', 0):.4f}s per image",
        "MTCNN's cascaded image pyramid (P-Net → R-Net → O-Net) provides a careful "
        "coarse-to-fine approach that works well on medium-sized, centered faces",
        "RetinaFace's single-stage architecture (Backbone + FPN + Heads) excels at "
        "detecting small, occluded, and difficult faces in a single pass",
        "The LFW dataset provides a more realistic benchmark than ORL, with real-world "
        "variation in lighting, pose, expression, and background",
    ]
    for b in conclusions:
        bp = doc.add_paragraph(b, style="List Bullet")
        bp.runs[0].font.size = Pt(11)

    doc.add_paragraph()
    p2 = doc.add_paragraph()
    p2.add_run(
        "Both models serve as effective baselines for the face detection stage of "
        "the recognition pipeline. The subsequent stages (alignment, normalization, "
        "feature extraction, and matching) will be evaluated in future tasks.")

    # ── Save ─────────────────────────────────────────────────────────────
    doc.save(OUTPUT_DOCX)
    print(f"Report saved to: {OUTPUT_DOCX}")


# -- main -------------------------------------------------------------------

def run():
    print("=" * 60)
    print("Task 1 — Comparing MTCNN vs RetinaFace on LFW")
    print("=" * 60)

    # Load results
    print("Loading MTCNN results...")
    mtcnn_summary, mtcnn_results = load_results(MTCNN_DIR)
    print(f"  {mtcnn_summary.get('dataset_images', '?')} images, "
          f"{mtcnn_summary.get('detection_rate', 0):.1%} detection rate")

    print("Loading RetinaFace results...")
    retina_summary, retina_results = load_results(RETINA_DIR)
    print(f"  {retina_summary.get('dataset_images', '?')} images, "
          f"{retina_summary.get('detection_rate', 0):.1%} detection rate")

    # Build comparison summary
    comparison = {
        "mtcnn": mtcnn_summary,
        "retinaface": retina_summary,
    }

    with open(os.path.join(COMPARE_DIR, "comparison_summary.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    # Generate side-by-side images
    lfw_root = os.path.join(BASE_DIR, "LFW Dataset", "lfw-deepfunneled", "lfw-deepfunneled")
    print("\nGenerating side-by-side comparison images...")
    side_by_side_paths = generate_side_by_side(mtcnn_results, retina_results, lfw_root, n=10)
    print(f"  Generated {len(side_by_side_paths)} comparison images")

    # Generate .docx report
    print("\nGenerating .docx report...")
    generate_docx_report(mtcnn_summary, retina_summary, comparison, side_by_side_paths)

    # Print comparison
    print(f"\n{'=' * 60}")
    print(f"  Comparison Summary")
    print(f"{'=' * 60}")
    print(f"  {'Metric':<25} {'MTCNN':>12} {'RetinaFace':>12}")
    print(f"  {'-'*25} {'-'*12} {'-'*12}")
    print(f"  {'Detection rate':<25} {mtcnn_summary.get('detection_rate',0):>11.1%} {retina_summary.get('detection_rate',0):>11.1%}")
    print(f"  {'Avg confidence':<25} {mtcnn_summary.get('average_confidence',0):>12.4f} {retina_summary.get('average_confidence',0):>12.4f}")
    print(f"  {'Avg time/image':<25} {mtcnn_summary.get('average_time_per_image_sec',0):>11.4f}s {retina_summary.get('average_time_per_image_sec',0):>11.4f}s")
    print(f"  {'Total time':<25} {mtcnn_summary.get('total_time_sec',0):>11.2f}s {retina_summary.get('total_time_sec',0):>11.2f}s")
    print(f"  {'Missed':<25} {mtcnn_summary.get('missed_detections',0):>12} {retina_summary.get('missed_detections',0):>12}")
    print(f"\n  Report: {OUTPUT_DOCX}")
    print(f"  Comparison dir: {COMPARE_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    run()
