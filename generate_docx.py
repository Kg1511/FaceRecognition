"""
Generate a professional .docx report for the MTCNN vs RetinaFace experiment.
"""
import os
import json
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "experiment_results")
OUTPUT_DOCX = os.path.join(BASE_DIR, "MTCNN_vs_RetinaFace_Report_BlackAndWhite.docx")

# ── styling helpers ──────────────────────────────────────────────────────

def set_cell_shading(cell, color_hex: str):
    """Set background color of a table cell."""
    shading = cell._element.get_or_add_tcPr()
    shading_elm = shading.makeelement(
        qn("w:shd"),
        {qn("w:fill"): color_hex, qn("w:val"): "clear"},
    )
    shading.append(shading_elm)


def style_header_row(row, bg_color="FFFFFF", font_color=RGBColor(0, 0, 0)):
    """Style a table header row with white background and black bold text."""
    for cell in row.cells:
        set_cell_shading(cell, bg_color)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.bold = True
                run.font.color.rgb = font_color
                run.font.size = Pt(10)


def style_data_row(row, alt=False):
    """Style a data row with white background."""
    bg = "FFFFFF"
    for cell in row.cells:
        set_cell_shading(cell, bg)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.size = Pt(10)


def add_styled_table(doc, headers, rows, col_widths=None):
    """Add a professionally styled table to the document."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        hdr.cells[i].text = h
    style_header_row(hdr)

    # Data rows
    for ri, row_data in enumerate(rows):
        row = table.rows[ri + 1]
        for ci, val in enumerate(row_data):
            row.cells[ci].text = str(val)
        style_data_row(row, alt=(ri % 2 == 1))

    # Column widths
    if col_widths:
        for row in table.rows:
            for ci, w in enumerate(col_widths):
                row.cells[ci].width = Cm(w)

    return table


def add_heading_styled(doc, text, level=1):
    """Add a heading with custom styling."""
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)  # Black
    return h


def add_note(doc, text, bold_prefix="Note: "):
    """Add a styled note paragraph."""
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


def add_image_centered(doc, path, width_inches=6.0, caption=None):
    """Add a centered image with optional caption."""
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


# ── main ─────────────────────────────────────────────────────────────────

def generate_report():
    doc = Document()

    # -- Page setup --
    section = doc.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    # -- Default font --
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # ═══════════════════════════════════════════════════════════════════
    # TITLE PAGE
    # ═══════════════════════════════════════════════════════════════════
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
    run = subtitle.add_run("Face Detection — Practical Experiment Report")
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(0, 0, 0)

    doc.add_paragraph()

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = meta.add_run("Part 2 — Practical Experiment")
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0, 0, 0)

    doc.add_paragraph()
    meta2 = doc.add_paragraph()
    meta2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = meta2.add_run("Dataset: ORL Face Database  |  CPU-only Inference")
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0, 0, 0)

    doc.add_page_break()

    # ═══════════════════════════════════════════════════════════════════
    # TABLE OF CONTENTS
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "Table of Contents", level=1)
    toc_items = [
        "1. Experiment Setup",
        "2. Scenario 1 — Single Image, Single Person",
        "3. Scenario 2 — Single Image, Multiple People",
        "4. Scenario 3 — Multiple Images, Single Person",
        "5. Scenario 4 — Multiple Images, Multiple People",
        "6. Summary Results",
        "7. RetinaFace Fix: Image Padding",
        "8. Analysis — Pros & Cons",
        "9. Per-Scenario Winner",
        "10. Conclusion",
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.runs[0].font.size = Pt(11)

    doc.add_page_break()

    # ═══════════════════════════════════════════════════════════════════
    # 1. EXPERIMENT SETUP
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "1. Experiment Setup", level=1)

    add_styled_table(
        doc,
        ["Item", "Details"],
        [
            ["Dataset", "ORL Face Database — 40 subjects, 10 images each (92x112 PGM, grayscale)"],
            ["Pre-processing", "Images upscaled 3x via Lanczos to 276x336; grayscale converted to RGB"],
            ["MTCNN", "mtcnn v1.0 (ONNX-based, cascaded P-Net / R-Net / O-Net)"],
            ["RetinaFace", "insightface v1.0.1 — det_10g ONNX model (single-stage anchor-based)"],
            ["Hardware", "CPU-only (Intel, no GPU)"],
            ["Padding Fix", "Small images (<500px) padded with 150px black border for RetinaFace"],
        ],
        col_widths=[4, 14],
    )
    doc.add_paragraph()

    # ═══════════════════════════════════════════════════════════════════
    # 2. SCENARIO 1
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "2. Scenario 1 — Single Image, Single Person", level=1)
    doc.add_paragraph("Input: 1 image of subject s1 (276x336)")

    img_path = os.path.join(RESULTS_DIR, "scenario1_single_img_single_person", "s1_img1_comparison.png")
    add_image_centered(doc, img_path, width_inches=5.5, caption="Figure 1: Scenario 1 — MTCNN (left) vs RetinaFace (right)")

    add_styled_table(
        doc,
        ["Metric", "MTCNN", "RetinaFace"],
        [
            ["Faces detected", "1/1", "1/1"],
            ["Confidence", "0.997", "0.865"],
            ["Time", "0.280s", "2.124s"],
        ],
        col_widths=[5, 5, 5],
    )
    add_note(doc, "Both detected the face successfully. MTCNN was ~7.5x faster with higher confidence. RetinaFace required image padding to detect the close-up face.")

    # ═══════════════════════════════════════════════════════════════════
    # 3. SCENARIO 2
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "3. Scenario 2 — Single Image, Multiple People", level=1)
    doc.add_paragraph("Input: 1 composite image of 5 subjects side-by-side (1380x336)")

    img_path = os.path.join(RESULTS_DIR, "scenario2_single_img_multi_person", "composite_5_faces_comparison.png")
    add_image_centered(doc, img_path, width_inches=6.2, caption="Figure 2: Scenario 2 — MTCNN (left) vs RetinaFace (right)")

    add_styled_table(
        doc,
        ["Metric", "MTCNN", "RetinaFace"],
        [
            ["Faces detected", "5/5", "5/5"],
            ["Avg confidence", "0.999", "0.824"],
            ["Time", "0.550s", "11.531s"],
        ],
        col_widths=[5, 5, 5],
    )
    add_note(doc, "Both detected all 5 faces. The wider composite gave both detectors sufficient context. MTCNN was ~21x faster with near-perfect confidence.")

    # ═══════════════════════════════════════════════════════════════════
    # 4. SCENARIO 3  — all 5 images
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "4. Scenario 3 — Multiple Images, Single Person", level=1)
    doc.add_paragraph("Input: 5 separate images of subject s1 with different expressions and angles (each 276x336)")

    s3_data = [
        ("s1_img1", "0.997", "0.865", "0.226s", "2.668s"),
        ("s1_img2", "0.999", "0.849", "0.215s", "2.706s"),
        ("s1_img3", "0.995", "0.887", "0.337s", "3.195s"),
        ("s1_img4", "1.000", "0.881", "0.246s", "2.367s"),
        ("s1_img5", "1.000", "0.857", "0.440s", "2.430s"),
    ]

    for label, m_conf, r_conf, m_time, r_time in s3_data:
        doc.add_paragraph()
        p = doc.add_paragraph()
        run = p.add_run(f"{label}")
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0, 0, 0)
        run2 = p.add_run(f"  —  MTCNN: {m_conf} conf, {m_time}  |  RetinaFace: {r_conf} conf, {r_time}")
        run2.font.size = Pt(10)

        img_path = os.path.join(RESULTS_DIR, "scenario3_multi_img_single_person", f"{label}_comparison.png")
        add_image_centered(doc, img_path, width_inches=5.5)

    doc.add_paragraph()

    add_heading_styled(doc, "Scenario 3 — Summary", level=2)
    add_styled_table(
        doc,
        ["Metric", "MTCNN", "RetinaFace"],
        [
            ["Faces detected", "5/5", "5/5"],
            ["Avg confidence", "0.998", "0.868"],
            ["Total time (5 imgs)", "1.463s", "13.366s"],
            ["Avg time per image", "0.293s", "2.673s"],
        ],
        col_widths=[5, 5, 5],
    )
    add_note(doc, "Both detectors achieved 100% recall across all 5 pose variations. MTCNN was ~9x faster in batch processing with consistently higher confidence scores.")

    # ═══════════════════════════════════════════════════════════════════
    # 5. SCENARIO 4  — all 3 composites
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "5. Scenario 4 — Multiple Images, Multiple People", level=1)
    doc.add_paragraph("Input: 3 composite images with 3, 3, and 4 subjects respectively")

    s4_data = [
        ("composite_group1_3faces", "Group 1 (3 faces)", "3/3", "0.998", "3/3", "0.860"),
        ("composite_group2_3faces", "Group 2 (3 faces)", "3/3", "1.000", "3/3", "0.862"),
        ("composite_group3_4faces", "Group 3 (4 faces)", "4/4", "0.998", "4/4", "0.854"),
    ]

    for fname, label, m_det, m_conf, r_det, r_conf in s4_data:
        doc.add_paragraph()
        p = doc.add_paragraph()
        run = p.add_run(label)
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0, 0, 0)
        run2 = p.add_run(f"  —  MTCNN: {m_det}, avg conf {m_conf}  |  RetinaFace: {r_det}, avg conf {r_conf}")
        run2.font.size = Pt(10)

        img_path = os.path.join(RESULTS_DIR, "scenario4_multi_img_multi_person", f"{fname}_comparison.png")
        add_image_centered(doc, img_path, width_inches=6.0)

    doc.add_paragraph()

    add_heading_styled(doc, "Scenario 4 — Summary", level=2)
    add_styled_table(
        doc,
        ["Metric", "MTCNN", "RetinaFace"],
        [
            ["Faces detected", "10/10", "10/10"],
            ["Avg confidence", "0.998", "0.858"],
            ["Total time (3 imgs)", "0.964s", "21.612s"],
        ],
        col_widths=[5, 5, 5],
    )
    add_note(doc, "Both achieved 100% recall across all 3 composite images (10 total faces). MTCNN was ~22x faster.")

    doc.add_page_break()

    # ═══════════════════════════════════════════════════════════════════
    # 6. SUMMARY RESULTS TABLE
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "6. Summary Results", level=1)

    add_styled_table(
        doc,
        ["#", "Scenario", "Images", "People", "MTCNN Detected", "RetinaFace Detected", "MTCNN Time", "RetinaFace Time"],
        [
            ["1", "Single img, single person", "1", "1", "1/1", "1/1", "0.28s", "2.12s"],
            ["2", "Single img, multi people", "1", "5", "5/5", "5/5", "0.55s", "11.53s"],
            ["3", "Multi imgs, single person", "5", "1 each", "5/5", "5/5", "1.46s", "13.37s"],
            ["4", "Multi imgs, multi people", "3", "3-4 each", "10/10", "10/10", "0.96s", "21.61s"],
            ["", "TOTAL", "10", "21", "21/21", "21/21", "3.26s", "48.63s"],
        ],
        col_widths=[1, 4.5, 1.5, 1.5, 2.5, 2.8, 2, 2.5],
    )
    doc.add_paragraph()

    # ═══════════════════════════════════════════════════════════════════
    # 7. RETINAFACE FIX
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "7. RetinaFace Fix: Image Padding", level=1)

    p = doc.add_paragraph()
    run = p.add_run("Problem: ")
    run.bold = True
    p.add_run(
        "RetinaFace initially failed to detect any faces on small single-face images (276x336) "
        "where the face filled the entire frame. Anchor-based single-stage detectors need surrounding "
        "background context to localize faces — when the face IS the entire image, the anchors have no reference."
    )

    p2 = doc.add_paragraph()
    run = p2.add_run("Solution: ")
    run.bold = True
    p2.add_run(
        "Images smaller than 500px on either dimension receive 150px of black padding on all sides "
        "before being passed to RetinaFace. Bounding box coordinates are adjusted back to the original "
        "image space after detection. This is implemented in the detect_retinaface() function."
    )

    p3 = doc.add_paragraph()
    run = p3.add_run("Result: ")
    run.bold = True
    p3.add_run("After applying the padding fix, RetinaFace achieves 100% recall across all 4 scenarios (21/21 faces detected).")

    # ═══════════════════════════════════════════════════════════════════
    # 8. PROS & CONS
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "8. Analysis — MTCNN vs RetinaFace: Pros & Cons", level=1)

    add_heading_styled(doc, "MTCNN", level=2)
    add_styled_table(
        doc,
        ["", "Description"],
        [
            ["Pro", "Lightweight, fast on CPU (~0.05-0.28s/image)"],
            ["Pro", "Good for real-time on low-end devices"],
            ["Pro", "Excellent on close-up / full-frame faces"],
            ["Pro", "Well-documented, simple API"],
            ["Con", "Struggles with very small / occluded faces in wild images"],
            ["Con", "Lower accuracy vs modern single-stage detectors on benchmarks"],
            ["Con", "Cascade architecture may miss tiny faces at extreme scales"],
            ["Con", "No built-in landmark / recognition pipeline"],
        ],
        col_widths=[2, 15],
    )

    doc.add_paragraph()

    add_heading_styled(doc, "RetinaFace", level=2)
    add_styled_table(
        doc,
        ["", "Description"],
        [
            ["Pro", "Higher accuracy on natural/wild images with occlusion & small faces"],
            ["Pro", "Robust multi-scale face detection via single-shot anchors"],
            ["Pro", "Provides facial landmarks + recognition embeddings (via insightface)"],
            ["Pro", "State-of-the-art recall on WIDER FACE benchmark"],
            ["Con", "Heavier model, significantly slower on CPU (~2-11s/image with insightface)"],
            ["Con", "Requires padding workaround for close-up / full-frame faces"],
            ["Con", "Requires GPU for real-time performance"],
            ["Con", "retina-face Python package has Keras 3 compatibility issues"],
        ],
        col_widths=[2, 15],
    )

    doc.add_paragraph()

    # ═══════════════════════════════════════════════════════════════════
    # 9. PER-SCENARIO WINNER
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "9. Which Performs Better Per Scenario?", level=1)

    add_styled_table(
        doc,
        ["Scenario", "Winner", "Explanation"],
        [
            ["1 (1 img, 1 person)", "MTCNN", "Both detect, MTCNN is 7.5x faster with higher conf (0.997 vs 0.865)"],
            ["2 (1 img, multi people)", "MTCNN", "Both detect all 5, MTCNN is 21x faster with near-perfect confidence"],
            ["3 (multi imgs, 1 person)", "MTCNN", "Both detect all 5 across poses, MTCNN ~9x faster in batch"],
            ["4 (multi imgs, multi people)", "MTCNN", "Both 100% recall, MTCNN ~22x faster (0.96s vs 21.6s)"],
        ],
        col_widths=[4, 2.5, 11],
    )

    doc.add_paragraph()

    # ═══════════════════════════════════════════════════════════════════
    # 10. CONCLUSION
    # ═══════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "10. Conclusion", level=1)

    p = doc.add_paragraph()
    p.add_run(
        "On the ORL dataset (small, cropped, controlled face images), MTCNN significantly "
        "outperforms RetinaFace in both speed and confidence while matching detection rate. "
        "This is because:"
    )

    bullets = [
        "MTCNN's cascaded image pyramid is designed for faces at various scales, including close-ups",
        "RetinaFace's strength (small/occluded faces in large crowded scenes) doesn't apply to controlled datasets",
        "The insightface pipeline runs full face analysis (landmarks + recognition + gender/age), adding overhead",
    ]
    for b in bullets:
        bp = doc.add_paragraph(b, style="List Bullet")
        bp.runs[0].font.size = Pt(11)

    doc.add_paragraph()
    p2 = doc.add_paragraph()
    run = p2.add_run("In production with high-resolution color photographs, ")
    run.font.size = Pt(11)
    run = p2.add_run("RetinaFace would likely show its advantage ")
    run.bold = True
    run.font.size = Pt(11)
    run = p2.add_run(
        "on occluded, angled, and tiny faces in crowd scenes — "
        "the WIDER FACE benchmark confirms this."
    )
    run.font.size = Pt(11)

    # ═══════════════════════════════════════════════════════════════════
    # SAVE
    # ═══════════════════════════════════════════════════════════════════
    doc.save(OUTPUT_DOCX)
    print(f"Report saved to: {OUTPUT_DOCX}")


if __name__ == "__main__":
    generate_report()
