"""
PDF Report Generator
====================
Generates professional PDF exam proctoring reports with:
  - Header with exam details
  - Student risk summary table
  - Behavior time breakdown
  - Evidence screenshots
"""

import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, PageBreak, HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT


def generate_pdf_report(
    report_data: dict,
    evidence_files: list[dict],
    output_path: str,
    behavior_time: dict = None,
) -> str:
    """
    Generate a professional PDF report from session data.

    Args:
        report_data: The report dict from ReportGenerator
        evidence_files: List of evidence capture metadata dicts
        output_path: Where to save the PDF
        behavior_time: {student_id: {behavior: seconds}}

    Returns:
        Path to generated PDF
    """
    if behavior_time is None:
        behavior_time = {}

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    styles.add(ParagraphStyle(
        "ReportTitle", parent=styles["Title"],
        fontSize=22, spaceAfter=6,
        textColor=colors.HexColor("#1e293b"),
    ))
    styles.add(ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"],
        fontSize=12, spaceAfter=20,
        textColor=colors.HexColor("#64748b"),
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "SectionTitle", parent=styles["Heading2"],
        fontSize=14, spaceBefore=20, spaceAfter=10,
        textColor=colors.HexColor("#6366f1"),
    ))
    styles.add(ParagraphStyle(
        "ReportBody", parent=styles["Normal"],
        fontSize=10, spaceAfter=6,
        textColor=colors.HexColor("#334155"),
    ))

    elements = []

    # ─── Header ───────────────────────────────────────────────
    elements.append(Paragraph(
        "AI Exam Proctoring Report", styles["ReportTitle"]
    ))

    exam_info = report_data.get("exam_session", {})
    generated_at = report_data.get("generated_at", datetime.now().isoformat())
    elements.append(Paragraph(
        f"Session: {exam_info.get('session_id', 'N/A')} | "
        f"Generated: {generated_at[:19]}",
        styles["ReportSubtitle"],
    ))

    elements.append(HRFlowable(
        width="100%", thickness=2,
        color=colors.HexColor("#6366f1"),
        spaceAfter=20,
    ))

    # ─── Exam Summary ────────────────────────────────────────
    elements.append(Paragraph("📋 Exam Session Summary", styles["SectionTitle"]))

    summary = report_data.get("summary", {})
    summary_data = [
        ["Duration", f"{exam_info.get('duration_seconds', 0):.0f} seconds"],
        ["Frames Processed", str(exam_info.get("total_frames_processed", 0))],
        ["Average FPS", f"{exam_info.get('average_fps', 0):.1f}"],
        ["Students Tracked", str(summary.get("total_students_tracked", 0))],
        ["Students Flagged", str(summary.get("students_flagged", 0))],
        ["Overall Risk Level", summary.get("overall_risk_level", "normal").upper()],
    ]

    summary_table = Table(summary_data, colWidths=[3.5 * inch, 3.5 * inch])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1e293b")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 20))

    # ─── Student Risk Summary Table ──────────────────────────
    students = report_data.get("students", [])
    if students:
        elements.append(Paragraph("👤 Student Risk Assessment", styles["SectionTitle"]))

        table_data = [["Student", "Risk %", "Severity", "Phone", "Book", "Leaning", "Cheating"]]

        for s in students:
            risk = s.get("risk_assessment", {})
            bt = s.get("behavior_times", {})
            severity = risk.get("severity_level", "normal").upper()

            # Color-code severity
            table_data.append([
                f"Student {s.get('student_id', '?')}",
                f"{risk.get('risk_percentage', 0)}%",
                severity,
                f"{bt.get('phone_usage_sec', 0):.1f}s",
                f"{bt.get('book_usage_sec', 0):.1f}s",
                f"{bt.get('leaning_to_copy_sec', 0):.1f}s",
                f"{bt.get('cheating_time_sec', 0):.1f}s",
            ])

        col_widths = [1.2 * inch, 0.8 * inch, 1 * inch, 0.8 * inch, 0.8 * inch, 0.9 * inch, 1 * inch]
        student_table = Table(table_data, colWidths=col_widths)

        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6366f1")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ]

        # Color-code severity column
        for i, s in enumerate(students, 1):
            sev = s.get("risk_assessment", {}).get("severity_level", "normal")
            if sev == "high":
                style_cmds.append(("BACKGROUND", (2, i), (2, i), colors.HexColor("#fecaca")))
                style_cmds.append(("TEXTCOLOR", (2, i), (2, i), colors.HexColor("#dc2626")))
            elif sev == "medium":
                style_cmds.append(("BACKGROUND", (2, i), (2, i), colors.HexColor("#fed7aa")))
                style_cmds.append(("TEXTCOLOR", (2, i), (2, i), colors.HexColor("#ea580c")))
            elif sev == "low":
                style_cmds.append(("BACKGROUND", (2, i), (2, i), colors.HexColor("#fef9c3")))
                style_cmds.append(("TEXTCOLOR", (2, i), (2, i), colors.HexColor("#ca8a04")))
            else:
                style_cmds.append(("BACKGROUND", (2, i), (2, i), colors.HexColor("#dcfce7")))
                style_cmds.append(("TEXTCOLOR", (2, i), (2, i), colors.HexColor("#16a34a")))

        student_table.setStyle(TableStyle(style_cmds))
        elements.append(student_table)
        elements.append(Spacer(1, 20))

    # ─── Detailed Behavior Breakdown ─────────────────────────
    if students:
        elements.append(Paragraph("⏱ Behavior Time Breakdown", styles["SectionTitle"]))

        for s in students:
            sid = s.get("student_id", "?")
            bt = s.get("behavior_times", {})
            risk = s.get("risk_assessment", {})

            elements.append(Paragraph(
                f"<b>Student {sid}</b> — Risk: {risk.get('risk_percentage', 0)}% "
                f"({risk.get('severity_level', 'normal').upper()})",
                styles["ReportBody"],
            ))

            time_data = [
                ["Normal Sitting", f"{bt.get('normal_sitting_sec', 0):.1f}s"],
                ["Phone Usage", f"{bt.get('phone_usage_sec', 0):.1f}s"],
                ["Book Usage", f"{bt.get('book_usage_sec', 0):.1f}s"],
                ["Looking Around", f"{bt.get('looking_around_sec', 0):.1f}s"],
                ["Leaning to Copy", f"{bt.get('leaning_to_copy_sec', 0):.1f}s"],
                ["Looking Down Extreme", f"{bt.get('looking_down_extreme_sec', 0):.1f}s"],
                ["Total Cheating Time", f"{bt.get('cheating_time_sec', 0):.1f}s"],
            ]

            time_table = Table(time_data, colWidths=[3 * inch, 2 * inch])
            time_table.setStyle(TableStyle([
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#fef2f2")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ]))
            elements.append(time_table)
            elements.append(Spacer(1, 12))

    # ─── Evidence Screenshots ────────────────────────────────
    if evidence_files:
        elements.append(PageBreak())
        elements.append(Paragraph("📸 Evidence Screenshots", styles["SectionTitle"]))
        elements.append(Paragraph(
            f"Auto-captured {len(evidence_files)} evidence screenshot(s) "
            f"when student risk exceeded 50%.",
            styles["ReportBody"],
        ))
        elements.append(Spacer(1, 10))

        for i, ev in enumerate(evidence_files[:20]):  # cap at 20
            if not os.path.exists(ev.get("path", "")):
                continue

            # Evidence caption
            caption = (
                f"Evidence #{i + 1} — Student {ev.get('student_id', '?')} | "
                f"Risk: {ev.get('risk_score', 0):.0%} | "
                f"Behavior: {ev.get('behavior', 'Unknown')} | "
                f"Time: {ev.get('timestamp', 0):.1f}s"
            )
            elements.append(Paragraph(caption, styles["ReportBody"]))

            try:
                img = RLImage(ev["path"], width=5.5 * inch, height=3.5 * inch)
                img.hAlign = "CENTER"
                elements.append(img)
            except Exception:
                elements.append(Paragraph("(Image could not be loaded)", styles["ReportBody"]))

            elements.append(Spacer(1, 15))

    # ─── Footer ──────────────────────────────────────────────
    elements.append(Spacer(1, 30))
    elements.append(HRFlowable(
        width="100%", thickness=1,
        color=colors.HexColor("#e2e8f0"),
        spaceAfter=10,
    ))
    elements.append(Paragraph(
        "Generated by AI Exam Proctoring System | Confidential",
        ParagraphStyle(
            "Footer", parent=styles["Normal"],
            fontSize=8, textColor=colors.HexColor("#94a3b8"),
            alignment=TA_CENTER,
        ),
    ))

    # Build PDF
    doc.build(elements)
    return output_path
