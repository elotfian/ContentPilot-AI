"""Render a validated Article to PDF bytes in memory, without changing its text.

Fonts are the Bitstream Vera files shipped inside the reportlab package. Their
license (reportlab/fonts/bitstream-vera-license.txt) permits embedding and
redistribution. They cover Western European text and common punctuation, but not
all Central European letters or the non-breaking hyphen (U+2011). An unsupported
character raises ExportError instead of being replaced.
"""
from io import BytesIO
from pathlib import Path
from threading import Lock
from xml.sax.saxutils import escape

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate

from app.article import Article
from ui.settings import MODE_LABELS

# Absolute paths, so ReportLab never searches the system font folders.
_FONT_DIR = Path(reportlab.__file__).parent / "fonts"
REGULAR = TTFont("ArticleRegular", str(_FONT_DIR / "Vera.ttf"))
BOLD = TTFont("ArticleBold", str(_FONT_DIR / "VeraBd.ttf"))
pdfmetrics.registerFont(REGULAR)
pdfmetrics.registerFont(BOLD)

# Explicit alignment per field. ReportLab's TA_JUSTIFY leaves the last line of each paragraph
# left-aligned (justifyLastLine=0), so no final line is stretched. Widow and orphan control keeps
# at least two lines of a paragraph together at a page break; keepWithNext keeps the headline
# on the same page as the lead. Leading is about 1.45 times the font size throughout.
_COMMON = dict(textColor=HexColor("#1A1A1A"), allowWidows=0, allowOrphans=0, justifyLastLine=0)
HEADLINE = ParagraphStyle("headline", fontName=BOLD.fontName, fontSize=18, leading=23, alignment=TA_LEFT,
                          spaceAfter=10, keepWithNext=1, **_COMMON)
LEAD = ParagraphStyle("lead", fontName=BOLD.fontName, fontSize=11, leading=16, alignment=TA_JUSTIFY,
                      spaceAfter=12, **_COMMON)
BODY = ParagraphStyle("body", fontName=REGULAR.fontName, fontSize=10.5, leading=15.5, alignment=TA_JUSTIFY,
                      spaceAfter=9, **_COMMON)
CALL = ParagraphStyle("call", fontName=BOLD.fontName, fontSize=11, leading=16, alignment=TA_LEFT,
                      spaceBefore=6, **_COMMON)

# ReportLab keeps module-level font state, and Streamlit sessions run in threads.
_LOCK = Lock()


class ExportError(Exception):
    """The article cannot be represented faithfully."""


def _paragraph(text: str, style: ParagraphStyle, font: TTFont) -> Paragraph:
    if any(ord(char) not in font.face.charToGlyph for char in text):
        raise ExportError("The PDF font does not support a character in this article.")
    return Paragraph(escape(text), style)


def render_article(article: Article, mode: str) -> bytes:
    label = MODE_LABELS[mode]

    def draw_label(canvas, document):
        if label is None:
            return
        canvas.saveState()
        canvas.setFillColor(HexColor("#8A1C1C"))
        canvas.setFont(BOLD.fontName, 8.5)
        # Paragraphs are inset by the 6 pt padding of the page frame.
        canvas.drawString(document.leftMargin + 6, A4[1] - 14 * mm, label)
        canvas.restoreState()

    with _LOCK:
        # Order and text exactly as validated: headline, lead, three body paragraphs, call to action.
        story = [
            _paragraph(article.headline, HEADLINE, BOLD),
            _paragraph(article.lead, LEAD, BOLD),
            *(_paragraph(text, BODY, REGULAR) for text in article.body),
            _paragraph(article.call_to_action, CALL, BOLD),
        ]
        buffer = BytesIO()
        SimpleDocTemplate(
            buffer, pagesize=A4, title="Newsletter article",
            leftMargin=25 * mm, rightMargin=25 * mm, topMargin=25 * mm, bottomMargin=20 * mm,
        ).build(story, onFirstPage=draw_label, onLaterPages=draw_label)
        return buffer.getvalue()
