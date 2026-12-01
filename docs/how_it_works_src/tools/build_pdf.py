"""Build the HARPOR document PDF from Markdown chapter files.

    .venv/bin/python build_pdf.py OUT.pdf CH1.md CH2.md ... [--appendix APP1.md ...]

The Markdown subset: # to #### headings, paragraphs, - and 1. lists (one nested level), pipe tables,
fenced code blocks, `code`, **bold**. A line "<<figure:PATH|WIDTH_IN|CAPTION>>" puts a figure on a
landscape page; "<<pagebreak>>" starts a new page.
"""

import os
import re
import sys
import math
import html

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak,
                                NextPageTemplate, Table, TableStyle, XPreformatted, Image, KeepTogether,
                                CondPageBreak, Flowable)
from reportlab.platypus.tableofcontents import TableOfContents

SUP = "/System/Library/Fonts/Supplemental/"


def register_fonts():
    charter = SUP + "Charter.ttc"
    pdfmetrics.registerFont(TTFont("Body", charter, subfontIndex=0))
    pdfmetrics.registerFont(TTFont("Body-Italic", charter, subfontIndex=1))
    pdfmetrics.registerFont(TTFont("Body-BoldItalic", charter, subfontIndex=2))
    pdfmetrics.registerFont(TTFont("Body-Bold", charter, subfontIndex=3))
    pdfmetrics.registerFont(TTFont("Sans", SUP + "Arial.ttf"))
    pdfmetrics.registerFont(TTFont("Sans-Bold", SUP + "Arial Bold.ttf"))
    pdfmetrics.registerFont(TTFont("Sans-Italic", SUP + "Arial Italic.ttf"))
    pdfmetrics.registerFont(TTFont("Sans-BoldItalic", SUP + "Arial Bold Italic.ttf"))
    menlo = "/System/Library/Fonts/Menlo.ttc"
    pdfmetrics.registerFont(TTFont("Mono", menlo, subfontIndex=0))
    pdfmetrics.registerFont(TTFont("Mono-Bold", menlo, subfontIndex=1))
    pdfmetrics.registerFont(TTFont("Mono-Italic", menlo, subfontIndex=2))
    pdfmetrics.registerFont(TTFont("Mono-BoldItalic", menlo, subfontIndex=3))
    pdfmetrics.registerFont(TTFont("Uni", "/Library/Fonts/Arial Unicode.ttf"))
    for fam in ("Body", "Sans", "Mono"):
        addMapping(fam, 0, 0, fam)
        addMapping(fam, 1, 0, fam + "-Bold")
        addMapping(fam, 0, 1, fam + "-Italic")
        addMapping(fam, 1, 1, fam + "-BoldItalic")
    addMapping("Uni", 0, 0, "Uni")
    addMapping("Uni", 1, 0, "Uni")
    addMapping("Uni", 0, 1, "Uni")
    addMapping("Uni", 1, 1, "Uni")


register_fonts()


def cmap_of(name):
    font = pdfmetrics.getFont(name)
    return set(font.face.charToGlyph.keys())


CMAPS = {n: cmap_of(n) for n in ("Body", "Body-Bold", "Sans", "Sans-Bold", "Mono", "Uni")}

# ---------------------------------------------------------------- colours and styles

INK = colors.HexColor("#1b1f24")
HEAD = colors.HexColor("#1d3a5f")
ACCENT = colors.HexColor("#2f6db3")
CODEINK = colors.HexColor("#22436b")
RULE = colors.HexColor("#c9d1db")
CODEBG = colors.HexColor("#f4f6f9")
CODEBORDER = colors.HexColor("#dde3ea")
THBG = colors.HexColor("#e7edf5")
ZEBRA = colors.HexColor("#f8fafc")
MUTED = colors.HexColor("#5b6673")

PAGE_W, PAGE_H = letter
MARGIN_L = MARGIN_R = 0.85 * inch
MARGIN_T = 0.9 * inch
MARGIN_B = 0.85 * inch
TEXT_W = PAGE_W - MARGIN_L - MARGIN_R

BODY_SIZE = 9.6
S = {}
S["body"] = ParagraphStyle("body", fontName="Body", fontSize=BODY_SIZE, leading=13.6, textColor=INK,
                           spaceAfter=5.5, alignment=TA_LEFT)
S["bullet"] = ParagraphStyle("bullet", parent=S["body"], leftIndent=16, bulletIndent=5, spaceAfter=2.6,
                             bulletFontName="Body")
S["bullet2"] = ParagraphStyle("bullet2", parent=S["body"], leftIndent=31, bulletIndent=20, spaceAfter=2.2,
                              bulletFontName="Body")
S["h1"] = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=22, leading=27, textColor=HEAD, spaceAfter=6)
S["h1label"] = ParagraphStyle("h1label", fontName="Sans-Bold", fontSize=10.5, leading=13, textColor=ACCENT,
                              spaceAfter=4)
S["h2"] = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=14, leading=18, textColor=HEAD, spaceBefore=14,
                         spaceAfter=6, keepWithNext=1)
S["h3"] = ParagraphStyle("h3", fontName="Sans-Bold", fontSize=11.3, leading=14.5, textColor=HEAD,
                         spaceBefore=10, spaceAfter=4, keepWithNext=1)
S["h4"] = ParagraphStyle("h4", fontName="Sans-Bold", fontSize=9.8, leading=13, textColor=INK, spaceBefore=7,
                         spaceAfter=3, keepWithNext=1)
S["code"] = ParagraphStyle("code", fontName="Mono", fontSize=7.15, leading=8.85, textColor=INK, backColor=CODEBG,
                           borderColor=CODEBORDER, borderWidth=0.5, borderPadding=(4.5, 5, 4.5, 5),
                           leftIndent=5, rightIndent=5, spaceBefore=5, spaceAfter=9)
S["cell"] = ParagraphStyle("cell", fontName="Sans", fontSize=7.6, leading=9.5, textColor=INK)
S["cellh"] = ParagraphStyle("cellh", fontName="Sans-Bold", fontSize=7.6, leading=9.5, textColor=HEAD)
S["caption"] = ParagraphStyle("caption", fontName="Sans-Italic", fontSize=8.6, leading=11.5, textColor=MUTED,
                              spaceBefore=6, spaceAfter=6)
S["toc0"] = ParagraphStyle("toc0", fontName="Sans-Bold", fontSize=10.2, leading=15, leftIndent=26,
                           firstLineIndent=-26, spaceBefore=5, textColor=HEAD)
S["toc1"] = ParagraphStyle("toc1", fontName="Sans", fontSize=8.9, leading=11.6, leftIndent=56,
                           firstLineIndent=-30, textColor=INK)
S["title"] = ParagraphStyle("title", fontName="Sans-Bold", fontSize=40, leading=46, textColor=HEAD)
S["subtitle"] = ParagraphStyle("subtitle", fontName="Sans", fontSize=16, leading=21, textColor=INK)
S["meta"] = ParagraphStyle("meta", fontName="Sans", fontSize=9.5, leading=13.5, textColor=MUTED)

CODE_SIZE_INLINE = 8.35  # inline code inside body text

# ---------------------------------------------------------------- inline markup

CHAPTERS = {}  # title (lower) -> (number, anchor)


def fallback(text, font):
    """Wrap characters that the font lacks in a font tag for Arial Unicode. text is escaped XML."""
    cmap = CMAPS.get(font, CMAPS["Body"])
    out = []
    i = 0
    in_tag = False
    in_ent = False
    for ch in text:
        if ch == "<":
            in_tag = True
        if in_tag or in_ent or ch == "&":
            if ch == "&":
                in_ent = True
            out.append(ch)
            if ch == ">":
                in_tag = False
            if ch == ";":
                in_ent = False
            continue
        if ord(ch) > 126 and ord(ch) not in cmap:
            if ord(ch) in CMAPS["Sans"] and not font.startswith("Sans"):
                out.append('<font name="Sans">%s</font>' % ch)
            elif ord(ch) in CMAPS["Uni"]:
                out.append('<font name="Uni">%s</font>' % ch)
            else:
                MISSING.add(ch)
                out.append("?")
        else:
            out.append(ch)
    return "".join(out)


MISSING = set()

XREF = re.compile(r'(the chapter|chapter|chapters) "([^"]+)"')


def xref(text_escaped):
    def rep(m):
        title = html.unescape(m.group(2)).strip()
        hit = CHAPTERS.get(title.lower())
        if not hit:
            # tolerate small differences: prefix match
            for k, v in CHAPTERS.items():
                if k.startswith(title.lower()[:28]):
                    hit = v
                    break
        if not hit:
            UNRESOLVED.add(title)
            return m.group(0)
        num, anchor = hit
        word = "chapter" if m.group(1) != "chapters" else "chapters"
        label = ("appendix %s" % num) if not str(num).isdigit() else ("%s %s" % (word, num))
        return '<a href="#%s" color="#2f6db3">%s, "%s"</a>' % (anchor, label, m.group(2))
    return XREF.sub(rep, text_escaped)


UNRESOLVED = set()


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


CODE_SPAN = re.compile(r"(`+)(.+?)\1")
BOLD = re.compile(r"\*\*(.+?)\*\*")


def inline(text, font="Body", code_size=CODE_SIZE_INLINE, code_color=CODEINK):
    parts = []
    pos = 0
    for m in CODE_SPAN.finditer(text):
        parts.append(("t", text[pos:m.start()]))
        parts.append(("c", m.group(2).strip() if m.group(1) == "``" else m.group(2)))
        pos = m.end()
    parts.append(("t", text[pos:]))
    out = []
    for kind, s in parts:
        if kind == "t":
            e = esc(s)
            e = BOLD.sub(r"<b>\1</b>", e)
            e = xref(e)
            out.append(fallback(e, font))
        else:
            e = esc(s)
            e = fallback(e, "Mono")
            out.append('<font name="Mono" size="%.2f" color="%s">%s</font>' % (code_size, code_color.hexval().replace("0x", "#"), e))
    return "".join(out)


def plain(text):
    """Visible text of a Markdown inline string (for widths and TOC)."""
    t = CODE_SPAN.sub(lambda m: m.group(2), text)
    t = BOLD.sub(r"\1", t)
    return t


# ---------------------------------------------------------------- block parser

H_RE = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
LI_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
FIG_RE = re.compile(r"^<<figure:(.+?)\|([\d.]+)\|(.*)>>\s*$")


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    cells, cur, tick = [], [], 0
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if ch == "`":
            tick ^= 1
        if ch == "|" and not tick:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def parse(md):
    lines = md.replace("\t", "    ").split("\n")
    blocks = []
    para = []
    i = 0

    def flush():
        if para:
            blocks.append(("p", " ".join(x.strip() for x in para)))
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            lang = stripped[3:].strip()
            body = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                body.append(lines[i])
                i += 1
            i += 1
            # drop common indentation
            ind = min((len(b) - len(b.lstrip()) for b in body if b.strip()), default=0)
            blocks.append(("code", lang, [b[ind:] for b in body]))
            continue
        if stripped == "<<pagebreak>>":
            flush()
            blocks.append(("pagebreak",))
            i += 1
            continue
        fm = FIG_RE.match(stripped)
        if fm:
            flush()
            blocks.append(("figure", fm.group(1), float(fm.group(2)), fm.group(3)))
            i += 1
            continue
        hm = H_RE.match(line)
        if hm and not line.startswith("    "):
            flush()
            blocks.append(("h", len(hm.group(1)), hm.group(2)))
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and SEP_RE.match(lines[i + 1]):
            flush()
            header = split_row(stripped)
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            blocks.append(("table", header, rows))
            continue
        lm = LI_RE.match(line)
        if lm and (not para or True):
            flush()
            items = []
            while i < len(lines):
                l2 = lines[i]
                m2 = LI_RE.match(l2)
                if m2:
                    indent = len(m2.group(1))
                    level = 0 if indent < 2 else 1
                    marker = m2.group(2)
                    items.append([level, marker, m2.group(3).strip()])
                    i += 1
                    continue
                if l2.strip() == "":
                    # a blank line: the list goes on only if the next non-blank line is an item
                    j = i + 1
                    while j < len(lines) and lines[j].strip() == "":
                        j += 1
                    if j < len(lines) and LI_RE.match(lines[j]):
                        i = j
                        continue
                    break
                if l2.startswith("  ") and items and not l2.strip().startswith("```") and not l2.strip().startswith("|"):
                    items[-1][2] += " " + l2.strip()
                    i += 1
                    continue
                break
            blocks.append(("list", items))
            continue
        if stripped == "":
            flush()
            i += 1
            continue
        if stripped in ("---", "***", "___"):
            flush()
            i += 1
            continue
        para.append(line)
        i += 1
    flush()
    return blocks


# ---------------------------------------------------------------- flowables


class Anchor(Flowable):
    """A zero-size flowable that records a heading for the TOC, the outline and the header."""

    def __init__(self, key, level, text, toc=True, chapter=None):
        Flowable.__init__(self)
        self.key, self.level, self.text, self.toc, self.chapter = key, level, text, toc, chapter
        self.width = self.height = 0

    def wrap(self, aw, ah):
        return (0, 0)

    def draw(self):
        self.canv.bookmarkPage(self.key)


class Heading(Paragraph):
    def __init__(self, text, style, key, level, toc_text, chapter=None, outline=True):
        Paragraph.__init__(self, text, style)
        self.key, self.level, self.toc_text, self.chapter, self.outline = key, level, toc_text, chapter, outline

    def draw(self):
        self.canv.bookmarkPage(self.key)
        Paragraph.draw(self)


def wrap_code(lines, width_chars):
    out = []
    for ln in lines:
        ln = ln.rstrip()
        while len(ln) > width_chars:
            cut = ln.rfind(" ", int(width_chars * 0.6), width_chars)
            if cut <= 0:
                cut = width_chars
            out.append(ln[:cut])
            ln = "    " + ln[cut:].lstrip()
        out.append(ln)
    return out


def code_block(lines, width=TEXT_W):
    size = S["code"].fontSize
    char_w = pdfmetrics.stringWidth("M", "Mono", size)
    avail = width - 10 - 10 - 2
    nchar = int(avail / char_w)
    wrapped = wrap_code(lines, nchar)
    txt = "\n".join(fallback(esc(l), "Mono") for l in wrapped)
    return XPreformatted(txt, S["code"])


def _cell_widths(text, font, code_font="Mono", size=7.6, code_size=7.0):
    """(natural width, longest word width) of a Markdown cell, in points."""
    parts = []
    pos = 0
    for m in CODE_SPAN.finditer(text):
        parts.append((text[pos:m.start()], font, size))
        parts.append((m.group(2), code_font, code_size))
        pos = m.end()
    parts.append((text[pos:], font, size))
    full = 0.0
    longest = 0.0
    for t, f, sz in parts:
        t = BOLD.sub(r"\1", t)
        full += pdfmetrics.stringWidth(t, f, sz)
        for w in t.split():
            longest = max(longest, pdfmetrics.stringWidth(w, f, sz))
    return full, longest


def col_widths(header, rows, total):
    n = len(header)
    pad = 8.5
    mins, wants = [], []
    for c in range(n):
        vals = [(header[c], "Sans-Bold")] + [((r[c] if c < len(r) else ""), "Sans") for r in rows]
        full = 0.0
        longest = 0.0
        for v, f in vals:
            fw, lw = _cell_widths(v, f)
            full = max(full, fw)
            longest = max(longest, lw)
        mins.append(min(longest, total * 0.42) + pad)
        wants.append(min(full, total * 0.75) + pad)
    if sum(wants) <= total:
        extra = total - sum(wants)
        tot = sum(wants)
        return [w + extra * w / tot for w in wants]
    if sum(mins) >= total:
        tot = sum(mins)
        return [total * m / tot for m in mins]
    room = total - sum(mins)
    gaps = [max(w - m, 0.0) for w, m in zip(wants, mins)]
    # share the room by the square root of the wish, so that one long column does not starve the rest
    weights = [math.sqrt(g) * math.sqrt(w) for g, w in zip(gaps, wants)]
    tw = sum(weights) or 1.0
    widths = [m + room * wt / tw for m, wt in zip(mins, weights)]
    # no column wider than it wants: give the excess back to the others
    for _ in range(3):
        over = [(i, widths[i] - wants[i]) for i in range(n) if widths[i] > wants[i]]
        if not over:
            break
        spare = sum(o for _, o in over)
        for i, o in over:
            widths[i] = wants[i]
        rest = [i for i in range(n) if widths[i] < wants[i]]
        if not rest:
            break
        rw = sum(weights[i] for i in rest) or 1.0
        for i in rest:
            widths[i] += spare * weights[i] / rw
    return widths


def table_flowable(header, rows, width=TEXT_W):
    n = len(header)
    rows = [(r + [""] * n)[:n] for r in rows]
    cw = col_widths(header, rows, width)
    data = [[Paragraph(inline(h, "Sans-Bold", code_size=7.0), S["cellh"]) for h in header]]
    for r in rows:
        data.append([Paragraph(inline(c, "Sans", code_size=7.0), S["cell"]) for c in r])
    t = Table(data, colWidths=cw, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), THBG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, HEAD),
        ("LINEBELOW", (0, 1), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]
    for ri in range(1, len(data)):
        if ri % 2 == 0:
            style.append(("BACKGROUND", (0, ri), (-1, ri), ZEBRA))
    t.setStyle(TableStyle(style))
    t.spaceBefore = 4
    t.spaceAfter = 9
    return t


# ---------------------------------------------------------------- document


class Doc(BaseDocTemplate):
    def __init__(self, path, **kw):
        BaseDocTemplate.__init__(self, path, pagesize=letter, leftMargin=MARGIN_L, rightMargin=MARGIN_R,
                                 topMargin=MARGIN_T, bottomMargin=MARGIN_B, **kw)
        portrait = Frame(MARGIN_L, MARGIN_B, TEXT_W, PAGE_H - MARGIN_T - MARGIN_B, id="p", leftPadding=0,
                         rightPadding=0, topPadding=0, bottomPadding=0)
        lw, lh = landscape(letter)
        land = Frame(0.6 * inch, 0.6 * inch, lw - 1.2 * inch, lh - 1.2 * inch, id="l", leftPadding=0,
                     rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([
            PageTemplate(id="title", frames=[portrait], onPageEnd=self.no_decor, pagesize=letter),
            PageTemplate(id="portrait", frames=[portrait], onPageEnd=self.decor, pagesize=letter),
            PageTemplate(id="landscape", frames=[land], onPageEnd=self.decor_land, pagesize=landscape(letter)),
        ])
        self.chapter_title = ""
        self.chapter_start = set()
        self.short_title = "HARPOR: how it works"

    def handle_documentBegin(self):
        self.chapter_title = ""
        self.chapter_start = set()
        BaseDocTemplate.handle_documentBegin(self)

    def no_decor(self, canv, doc):
        pass

    def decor(self, canv, doc):
        canv.saveState()
        pn = canv.getPageNumber()
        if pn not in self.chapter_start and self.chapter_title:
            canv.setFont("Sans", 7.8)
            canv.setFillColor(MUTED)
            y = PAGE_H - MARGIN_T + 22
            canv.drawString(MARGIN_L, y, self.short_title)
            canv.drawRightString(PAGE_W - MARGIN_R, y, self.chapter_title)
            canv.setStrokeColor(RULE)
            canv.setLineWidth(0.5)
            canv.line(MARGIN_L, y - 5, PAGE_W - MARGIN_R, y - 5)
        canv.setFont("Sans", 8.2)
        canv.setFillColor(MUTED)
        canv.drawCentredString(PAGE_W / 2, MARGIN_B - 30, str(pn))
        canv.restoreState()

    def decor_land(self, canv, doc):
        canv.saveState()
        lw, lh = landscape(letter)
        canv.setFont("Sans", 8.2)
        canv.setFillColor(MUTED)
        canv.drawCentredString(lw / 2, 0.32 * inch, str(canv.getPageNumber()))
        canv.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Heading):
            if f.level == 0:
                self.chapter_title = f.chapter or ""
                self.chapter_start.add(self.page)
            if f.outline:
                self.canv.addOutlineEntry(f.toc_text, f.key, level=f.level, closed=(f.level >= 1))
            if f.level == 0 or (f.level == 1 and not getattr(f, "appendix", False)):
                self.notify("TOCEntry", (f.level, f.toc_text, self.page, f.key))


class Builder:
    def __init__(self):
        self.story = []
        self.n_anchor = 0

    def key(self):
        self.n_anchor += 1
        return "k%d" % self.n_anchor

    def chapter(self, md, label, number, anchor):
        """label: 'Chapter 3' or 'Appendix B'; number: '3' or 'B'."""
        blocks = parse(md)
        h2 = h3 = 0
        first = True
        for b in blocks:
            kind = b[0]
            if kind == "h":
                level, text = b[1], b[2]
                if level == 1:
                    title = plain(text)
                    self.story.append(NextPageTemplate("portrait"))
                    self.story.append(PageBreak())
                    self.story.append(Spacer(1, 0.55 * inch))
                    self.story.append(Paragraph(label.upper(), S["h1label"]))
                    h = Heading('<a name="%s"/>%s' % (anchor, inline(text, "Sans-Bold")), S["h1"], anchor, 0,
                                "%s  %s" % (number, title), chapter="%s. %s" % (number, title))
                    self.story.append(h)
                    self.story.append(Rule())
                    self.story.append(Spacer(1, 10))
                    first = False
                elif level == 2:
                    h2 += 1
                    h3 = 0
                    num = "%s.%d" % (number, h2)
                    k = self.key()
                    self.story.append(CondPageBreak(1.1 * inch))
                    hh = Heading("%s&nbsp;&nbsp;%s" % (num, inline(text, "Sans-Bold")), S["h2"], k, 1,
                                 "%s  %s" % (num, plain(text)))
                    hh.appendix = not str(number).isdigit()
                    self.story.append(hh)
                elif level == 3:
                    h3 += 1
                    num = "%s.%d.%d" % (number, h2, h3)
                    k = self.key()
                    self.story.append(CondPageBreak(0.8 * inch))
                    self.story.append(Heading("%s&nbsp;&nbsp;%s" % (num, inline(text, "Sans-Bold")), S["h3"], k, 2,
                                              "%s  %s" % (num, plain(text))))
                else:
                    self.story.append(Paragraph(inline(text, "Sans-Bold"), S["h4"]))
            elif kind == "p":
                self.story.append(Paragraph(inline(b[1]), S["body"]))
            elif kind == "list":
                ordered_counter = {}
                for level, marker, text in b[1]:
                    st = S["bullet"] if level == 0 else S["bullet2"]
                    if marker[0].isdigit():
                        bt = marker.rstrip(".)") + "."
                    else:
                        bt = "•" if level == 0 else "–"
                    self.story.append(Paragraph(inline(text), st, bulletText=bt))
                self.story.append(Spacer(1, 3))
            elif kind == "code":
                self.story.append(code_block(b[2]))
            elif kind == "table":
                self.story.append(table_flowable(b[1], b[2]))
            elif kind == "pagebreak":
                self.story.append(PageBreak())
            elif kind == "figure":
                path, w_in, cap = b[1], b[2], b[3]
                self.figure(path, w_in, cap)

    def figure(self, path, w_in, caption):
        from reportlab.lib.utils import ImageReader
        ir = ImageReader(path)
        iw, ih = ir.getSize()
        lw, lh = landscape(letter)
        w = min(w_in * inch, lw - 1.2 * inch)
        h = w * ih / iw
        self.story.append(NextPageTemplate("landscape"))
        self.story.append(PageBreak())
        avail = lh - 1.2 * inch
        self.story.append(Spacer(1, max((avail - h - 40) / 2, 0)))
        self.story.append(Image(path, width=w, height=h))
        self.story.append(Paragraph(inline(caption, "Sans-Italic"), S["caption"]))
        self.story.append(NextPageTemplate("portrait"))
        self.story.append(PageBreak())


class Rule(Flowable):
    def wrap(self, aw, ah):
        self.aw = aw
        return (aw, 4)

    def draw(self):
        self.canv.setStrokeColor(ACCENT)
        self.canv.setLineWidth(1.2)
        self.canv.line(0, 2, 60, 2)


def build(out, front_md, chapters, appendices, title_info):
    b = Builder()
    # chapter registry for cross-references
    num = 0
    entries = []
    for path in chapters:
        md = open(path, encoding="utf-8").read()
        m = re.search(r"^#\s+(.+)$", md, re.M)
        title = plain(m.group(1)).strip()
        num += 1
        anchor = "ch%d" % num
        CHAPTERS[title.lower()] = (num, anchor)
        entries.append((md, "Chapter %d" % num, str(num), anchor))
    for i, path in enumerate(appendices):
        md = open(path, encoding="utf-8").read()
        m = re.search(r"^#\s+(.+)$", md, re.M)
        title = plain(m.group(1)).strip()
        letter_ = chr(ord("A") + i)
        anchor = "app%s" % letter_
        CHAPTERS[title.lower()] = (letter_, anchor)
        entries.append((md, "Appendix %s" % letter_, letter_, anchor))

    # title page
    story = b.story
    story.append(NextPageTemplate("title"))
    story.append(Spacer(1, 1.7 * inch))
    story.append(Paragraph("HARPOR", S["title"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(title_info["subtitle"], S["subtitle"]))
    story.append(Spacer(1, 22))
    rule = Rule()
    story.append(rule)
    story.append(Spacer(1, 18))
    for line in title_info["meta"]:
        story.append(Paragraph(inline(line, "Sans"), S["meta"]))
        story.append(Spacer(1, 3))
    if title_info.get("image"):
        from reportlab.lib.utils import ImageReader
        ir = ImageReader(title_info["image"])
        iw, ih = ir.getSize()
        w = TEXT_W
        story.append(Spacer(1, 0.9 * inch))
        story.append(Image(title_info["image"], width=w, height=w * ih / iw))
    # contents
    story.append(NextPageTemplate("portrait"))
    story.append(PageBreak())
    story.append(Paragraph("Contents", S["h1"]))
    story.append(Rule())
    story.append(Spacer(1, 8))
    toc = TableOfContents()
    toc.levelStyles = [S["toc0"], S["toc1"]]
    toc.dotsMinLevel = 0
    story.append(toc)
    # front matter (unnumbered)
    if front_md:
        for md in front_md:
            blocks_md = md
            b.chapter_front(blocks_md) if hasattr(b, "chapter_front") else None
    for md, label, number, anchor in entries:
        b.chapter(md, label, number, anchor)

    doc = Doc(out, title="HARPOR: how it works", author="HARPOR project",
              subject="A detailed technical description of the HARPOR pipeline")
    doc.multiBuild(story)
    return doc


if __name__ == "__main__":
    import json
    cfg = json.load(open(sys.argv[1]))
    build(cfg["out"], None, cfg["chapters"], cfg.get("appendices", []), cfg["title"])
    if MISSING:
        print("missing glyphs:", "".join(sorted(MISSING)))
    if UNRESOLVED:
        print("unresolved cross-references:", sorted(UNRESOLVED))
    print("ok", cfg["out"])
