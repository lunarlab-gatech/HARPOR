"""Build the short summary PDF (HARPOR in brief) from brief.md.

    .venv/bin/python build_compact.py BRIEF.md PIPELINE.png OUT.pdf

Same Markdown subset as build_pdf.py, without a title page or contents: a title block, unnumbered ## sections,
and the figure at the full text width.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_pdf as B  # noqa: E402  (registers the fonts)

from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image,  # noqa: E402
                                KeepTogether)

PAGE_W, PAGE_H = letter
ML = MR = 0.75 * inch
MT = 0.65 * inch
MB = 0.7 * inch
TW = PAGE_W - ML - MR

body = ParagraphStyle("cbody", parent=B.S["body"], fontSize=9.4, leading=13.0, spaceAfter=4.6)
bullet = ParagraphStyle("cbullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=2)
h2 = ParagraphStyle("ch2", parent=B.S["h2"], fontSize=12.2, leading=15, spaceBefore=8, spaceAfter=3.5)
title = ParagraphStyle("ctitle", parent=B.S["title"], fontSize=23, leading=27)
subtitle = ParagraphStyle("csub", parent=B.S["subtitle"], fontSize=11.5, leading=15, spaceBefore=2)
meta = ParagraphStyle("cmeta", parent=B.S["meta"], fontSize=8.4, leading=11, spaceBefore=5)
caption = ParagraphStyle("ccap", parent=B.S["caption"], fontSize=8.0, leading=10.4, spaceBefore=3, spaceAfter=4)


def footer(canv, doc):
    canv.saveState()
    canv.setFont("Sans", 7.8)
    canv.setFillColor(B.MUTED)
    canv.drawString(ML, MB - 26, "HARPOR in brief")
    canv.drawRightString(PAGE_W - MR, MB - 26, "page %d" % canv.getPageNumber())
    canv.restoreState()


def build(md_path, png, out):
    md = open(md_path, encoding="utf-8").read().replace("PIPELINE_PNG", png)
    story = [Paragraph("HARPOR in brief", title),
             Paragraph("How the system turns a capture of one object into simulation models", subtitle),
             Paragraph("1 December 2026. A short summary of the full document "
                       "<font name=\"Mono\" size=\"7.6\">docs/HARPOR_how_it_works.pdf</font> (412 pages), "
                       "which describes the code in detail.", meta),
             Spacer(1, 4), B.Rule(), Spacer(1, 6)]
    for b in B.parse(md):
        kind = b[0]
        if kind == "h":
            story.append(Paragraph(B.inline(b[2], "Sans-Bold"), h2))
        elif kind == "p":
            story.append(Paragraph(B.inline(b[1]), body))
        elif kind == "list":
            for level, marker, text in b[1]:
                bt = marker.rstrip(".)") + "." if marker[0].isdigit() else "•"
                story.append(Paragraph(B.inline(text), bullet, bulletText=bt))
        elif kind == "table":
            story.append(B.table_flowable(b[1], b[2], width=TW))
        elif kind == "code":
            story.append(B.code_block(b[2], width=TW))
        elif kind == "figure":
            path, w_in, cap = b[1], b[2], b[3]
            iw, ih = ImageReader(path).getSize()
            w = min(w_in * inch, TW)
            story.append(KeepTogether([Spacer(1, 2), Image(path, width=w, height=w * ih / iw),
                                       Paragraph(B.inline(cap, "Sans-Italic"), caption)]))
    doc = BaseDocTemplate(out, pagesize=letter, leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                          title="HARPOR in brief", author="HARPOR project",
                          subject="A short summary of how HARPOR works")
    frame = Frame(ML, MB, TW, PAGE_H - MT - MB, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPageEnd=footer)])
    doc.build(story)
    if B.MISSING:
        print("missing glyphs:", "".join(sorted(B.MISSING)))


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
    print("ok", sys.argv[3])
