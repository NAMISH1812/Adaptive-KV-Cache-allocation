"""Build the complete project documentation PDF.

Usage:
    python scripts/build_documentation_pdf.py

Requires the ``reportlab`` package. The generated PDF is intentionally based
on a checked-in Markdown source so it can be reviewed and regenerated.
"""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib import colors


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "project_documentation.md"
OUTPUT = ROOT / "docs" / "adaptive_kv_cache_complete_documentation.pdf"


def esc(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def build() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="DocTitle",
            parent=styles["Title"],
            fontSize=22,
            leading=27,
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H1Custom",
            parent=styles["Heading1"],
            fontSize=16,
            leading=19,
            spaceBefore=12,
            spaceAfter=7,
            textColor=colors.HexColor("#17365d"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="H2Custom",
            parent=styles["Heading2"],
            fontSize=12,
            leading=15,
            spaceBefore=9,
            spaceAfter=5,
            textColor=colors.HexColor("#24527a"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCustom",
            parent=styles["BodyText"],
            fontSize=9.2,
            leading=12.2,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletCustom",
            parent=styles["BodyText"],
            fontSize=9.2,
            leading=12.2,
            leftIndent=13,
            firstLineIndent=-7,
            bulletIndent=3,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontSize=7.5,
            leading=9,
        )
    )

    story = [
        Paragraph("Adaptive KV Cache Allocation", styles["DocTitle"]),
        Paragraph("Complete implementation, gap analysis, and code guide", styles["H2Custom"]),
        Paragraph(
            "Generated from the repository at "
            f"{ROOT}. This document separates implemented software "
            "from GPU-dependent work that could not be executed on the current host.",
            styles["BodyCustom"],
        ),
        Spacer(1, 6),
    ]

    in_code = False
    code_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("```"):
            if in_code:
                story.append(Preformatted("\n".join(code_lines), styles["Code"]))
                story.append(Spacer(1, 5))
                code_lines = []
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not line:
            story.append(Spacer(1, 2))
            continue
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            story.append(Paragraph(esc(line[3:]), styles["H1Custom"]))
            continue
        if line.startswith("### "):
            story.append(Paragraph(esc(line[4:]), styles["H2Custom"]))
            continue
        if line.startswith("* "):
            story.append(Paragraph(esc(line[2:]), styles["BulletCustom"], bulletText="•"))
            continue
        if line.startswith("1. ") or line.startswith("2. "):
            story.append(Paragraph(esc(line[3:]), styles["BulletCustom"]))
            continue
        if line.startswith("`") and line.endswith("`"):
            story.append(Preformatted(line.strip("`"), styles["Code"]))
            continue
        story.append(Paragraph(esc(line), styles["BodyCustom"]))

    # Add the checked-in figures as an appendix so the PDF is self-contained.
    story.append(PageBreak())
    story.append(Paragraph("Appendix: Current generated figures", styles["H1Custom"]))
    for name in ("hit_rate.png", "throughput.png", "ttft.png", "fairness.png"):
        figure = ROOT / "report" / "figures" / name
        if figure.exists():
            story.append(Paragraph(name, styles["H2Custom"]))
            story.append(Image(str(figure), width=165 * mm, height=92 * mm))
            story.append(Spacer(1, 6))

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="Adaptive KV Cache Allocation - Complete Documentation",
        author="Project documentation generator",
    )
    doc.build(story)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    build()
