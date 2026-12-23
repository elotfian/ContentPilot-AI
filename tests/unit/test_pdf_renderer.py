"""Exported PDF: text fidelity, escaping, wrapping, fonts and mode banner."""
from io import BytesIO

import pdfplumber
import pytest

from app.article import Article
from app.synthetic_demo import ARTICLE
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.units import mm

from ui.pdf_renderer import BODY, BOLD, CALL, HEADLINE, LEAD, REGULAR, ExportError, render_article
from ui.settings import MODE_LABELS


def make(**changes):
    return Article.model_validate({**ARTICLE, **changes})


def read(pdf_bytes):
    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        return [page.extract_text() for page in pdf.pages], [page.chars for page in pdf.pages], pdf.pages[0].width


def article_text(article):
    return " ".join((article.headline, article.lead, *article.body, article.call_to_action))


def exported_text(pdf_bytes, mode="synthetic"):
    """Article text of all pages, with the banner removed from each one."""
    pages, _, _ = read(pdf_bytes)
    label = MODE_LABELS[mode]
    if label:
        assert all(page.startswith(label) for page in pages)
        pages = [page.removeprefix(label) for page in pages]
    return " ".join(" ".join(pages).split())


@pytest.mark.parametrize("mode", list(MODE_LABELS))
def test_same_words_in_same_order(mode):
    article = make()
    assert exported_text(render_article(article, mode), mode) == article_text(article)


def test_banner_by_mode():
    texts = {mode: read(render_article(make(), mode))[0][0] for mode in MODE_LABELS}
    assert texts["synthetic"].startswith("SYNTHETIC") and texts["experimental"].startswith("EXPERIMENTAL")
    assert texts["release"].startswith(ARTICLE["headline"].split()[0])


def test_markup_is_literal():
    article = make(headline="R&D &amp; costs 5>3 or a<b",
                   call_to_action="Ask about &lt;font&gt; &#65; \"quotes\" and 'more'")
    assert exported_text(render_article(article, "synthetic")) == article_text(article)


def test_unicode_punctuation_is_preserved():
    article = make(headline="Café “planning”—it’s Zürich’s 2024–2026 €5 pilot…")
    assert exported_text(render_article(article, "synthetic")) == article_text(article)


@pytest.mark.parametrize("field,text", [
    ("headline", "Planning for 界面"), ("headline", "Planning in Łódź"), ("call_to_action", "Discuss a pilot 🚀now"),
    ("headline", "Non‑breaking hyphen"), ("call_to_action", "Combining x́ mark"),
])
def test_unsupported_character_fails(field, text):
    with pytest.raises(ExportError) as caught:
        render_article(make(**{field: text}), "synthetic")
    assert text not in str(caught.value)


def test_long_content_wraps_and_paginates():
    # Near the validator's character limits: 58 long words plus one unbroken token.
    long_words = " ".join(["x" * 60] * 58)
    article = make(body=[long_words, "y" * 3000 + " word" * 60, " ".join(["word"] * 70)])
    data = render_article(article, "synthetic")
    pages, chars, width = read(data)
    assert len(pages) > 1
    assert all(0 < char["x0"] and char["x1"] < width for page in chars for char in page)
    # Words longer than a line are split, so compare without whitespace.
    assert exported_text(data).replace(" ", "") == article_text(article).replace(" ", "")


def test_fonts_are_the_bundled_files():
    for font in (REGULAR, BOLD):
        assert "reportlab" in font.face.filename.lower()
    _, chars, _ = read(render_article(make(), "synthetic"))
    assert {char["fontname"].split("+")[-1] for char in chars[0]} == {"BitstreamVeraSans-Roman", "BitstreamVeraSans-Bold"}


def test_article_is_not_modified():
    article = make()
    render_article(article, "synthetic")
    assert article.model_dump(mode="json") == ARTICLE


# Layout (Task C, 2026-12-18): explicit styles per field

def test_explicit_alignment_and_weight_per_field():
    assert (HEADLINE.alignment, LEAD.alignment, BODY.alignment, CALL.alignment) == (
        TA_LEFT, TA_JUSTIFY, TA_JUSTIFY, TA_LEFT)
    assert (HEADLINE.fontName, LEAD.fontName, BODY.fontName, CALL.fontName) == (
        BOLD.fontName, BOLD.fontName, REGULAR.fontName, BOLD.fontName)
    for style in (HEADLINE, LEAD, BODY, CALL):
        assert style.justifyLastLine == 0 and style.allowWidows == 0 and style.allowOrphans == 0
    assert HEADLINE.keepWithNext == 1


def test_consistent_line_height_and_spacing():
    for style in (HEADLINE, LEAD, BODY, CALL):
        assert 1.25 <= style.leading / style.fontSize <= 1.5
    assert BODY.fontSize >= 10 and LEAD.spaceAfter >= BODY.spaceAfter > 0 and CALL.spaceBefore > 0


def lines(chars):
    """Group characters into text lines by baseline, top to bottom."""
    rows = {}
    for char in chars:
        rows.setdefault(round(char["top"], 1), []).append(char)
    return [sorted(row, key=lambda c: c["x0"]) for _, row in sorted(rows.items())]


def test_rendered_weights_match_the_fields():
    article = make()
    _, chars, _ = read(render_article(article, "release"))
    regular = "".join(c["text"] for c in chars[0] if c["fontname"].endswith("Roman"))
    bold = "".join(c["text"] for c in chars[0] if c["fontname"].endswith("Bold"))
    assert regular.replace(" ", "") == "".join(article.body).replace(" ", "")
    assert bold.replace(" ", "") == (article.headline + article.lead + article.call_to_action).replace(" ", "")


def test_body_is_justified_with_a_natural_last_line():
    article = make()
    _, chars, width = read(render_article(article, "release"))
    body_lines = lines([c for c in chars[0] if c["fontname"].endswith("Roman")])
    right_margin = width - 25 * mm
    ends = [row[-1]["x1"] for row in body_lines]
    starts = {round(row[0]["x0"], 1) for row in body_lines}
    assert len(starts) == 1  # common left edge
    # Every paragraph has several justified lines ending at the same right edge (within 1 pt) ...
    full = [end for end in ends if abs(end - max(ends)) <= 1.0]
    assert len(full) >= len(ends) - 3 - 1 and max(ends) <= right_margin
    # ... and each of the three final lines ends visibly short of it (not stretched).
    short = [end for end in ends if max(ends) - end > 1.0]
    assert 1 <= len(short) <= 3


def test_headline_and_call_to_action_are_left_aligned_not_stretched():
    article = make(headline="Planning", call_to_action="Book a call")
    _, chars, width = read(render_article(article, "release"))
    big = [c for c in chars[0] if c["size"] >= 18]
    assert "".join(c["text"] for c in big) == "Planning" and big[-1]["x1"] < width / 2
    gaps = [b["x0"] - a["x1"] for a, b in zip(big, big[1:])]
    assert max(gaps) < 1.0  # no letter spacing added


def test_long_valid_headline_wraps_and_stays_with_the_lead():
    headline = " ".join(["Comprehensive"] * 10)  # 10 words: the validator's maximum
    article = make(headline=headline)
    data = render_article(article, "experimental")
    pages, chars, width = read(data)
    big = [c for c in chars[0] if c["size"] >= 18]
    assert len({round(c["top"]) for c in big}) >= 2  # wrapped, not shrunk
    assert all(c["x1"] < width for c in big)
    assert exported_text(data, "experimental") == article_text(article)
    assert article.lead.split()[0] in pages[0]


def test_multipage_keeps_banner_order_and_paragraphs():
    long_words = " ".join(["x" * 60] * 58)
    article = make(body=[long_words, "y" * 3000 + " word" * 60, " ".join(["word"] * 70)])
    data = render_article(article, "experimental")
    pages, chars, _ = read(data)
    assert len(pages) > 1 and all(page.startswith(MODE_LABELS["experimental"]) for page in pages)
    assert pages[0].removeprefix(MODE_LABELS["experimental"]).split()[0] == article.headline.split()[0]
    assert pages[-1].rstrip().endswith(article.call_to_action.split()[-1])


def test_accented_text_is_kept_exactly():
    article = make(lead=ARTICLE["lead"].replace("Harborline", "Härborliné", 1))
    assert exported_text(render_article(article, "synthetic")) == article_text(article)
