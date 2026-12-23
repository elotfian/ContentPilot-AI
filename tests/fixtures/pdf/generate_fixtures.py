"""Optional offline fixture regeneration; requires ReportLab and Pillow.

The committed PDFs are sufficient to run tests; generation is not a test step.
All text and passwords below are synthetic.
"""
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
PLAIN = "Example company provides fictional engineering services."
MULTI = [
    "Synthetic sender provides fictional engineering services.",
    "Synthetic receiver operates fictional distribution centers.",
]


def write_pdf(name, page_lines, encryption=None):
    pdf = canvas.Canvas(str(ROOT / name), pagesize=(612, 792),
                        pageCompression=1, invariant=1, encrypt=encryption)
    for lines in page_lines:
        pdf.setFont("Courier", 8)
        for i, line in enumerate(lines):
            pdf.drawString(40, 750 - 13 * i, line)
        pdf.showPage()
    pdf.save()


def main():
    write_pdf("plain.pdf", [[PLAIN]])
    write_pdf("multi.pdf", [[line] for line in MULTI])
    write_pdf("blank.pdf", [[]])
    write_pdf("mixed_blank.pdf", [[PLAIN], []])
    write_pdf("short.pdf", [["Short title"]])

    image = Image.new("RGB", (900, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 45), PLAIN, fill="black", font_size=25)
    pdf = canvas.Canvas(str(ROOT / "image_only.pdf"), pagesize=(612, 792),
                        pageCompression=1, invariant=1)
    pdf.drawImage(ImageReader(image), 40, 600, width=532, height=118)
    pdf.showPage()
    pdf.save()

    for name, password in [("password.pdf", "fixture-password"),
                           ("encrypted_open.pdf", "")]:
        encryption = StandardEncryption(password, ownerPassword="fixture-owner",
                                        canCopy=0, strength=128)
        write_pdf(name, [[PLAIN]], encryption=encryption)

    for n in (19, 20, 21):
        write_pdf(f"pages_{n}.pdf", [[f"Synthetic page {i}: {PLAIN}"]
                                    for i in range(1, n + 1)])

    # 10 pages, 50 lines per page. Each regular line has 99 characters.
    # pdfplumber inserts 49 newlines per page: 10 * (50*99 + 49) = 49,990.
    # Extend the last line to reach the exact three character boundaries.
    line = "SyntheticEvidence" * 6
    line = line[:99]
    for n in (49_999, 50_000, 50_001):
        pages = [[line] * 50 for _ in range(10)]
        pages[-1][-1] += "X" * (n - 49_990)
        write_pdf(f"chars_{n}.pdf", pages)


if __name__ == "__main__":
    main()
