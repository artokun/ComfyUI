# /// script
# requires-python = ">=3.12"
# dependencies = ["reportlab==5.2.0", "pypdf==7.4.2"]
# ///
"""Rebuild with uv run scripts/model_study.py. Inputs are numeric reports only."""

import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from statistics import median

import reportlab
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "output/pdf/model-study.pdf"
MODELS = (
    ("krea2", "Krea 2 Turbo", "timing"),
    ("minimax-h3", "MiniMax H3 Image", "h3-timing"),
)
INK, BODY, MUTED = "#132D3C", "#213944", "#425D6B"
TEAL, RULE, PALE = "#006A65", "#C3D2D6", "#EEF5F4"
WIDTH, HEIGHT = letter
LEFT = 44
RIGHT = WIDTH - LEFT
SPAN = RIGHT - LEFT


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def counts(report, n):
    """Recount all outcomes, including negatives, from the individual edit rows."""
    rows = report["rows"]
    assert len(rows) == n
    exact = []
    for mode in ("default", "recover"):
        results = Counter(row[mode][flag] for row in rows for flag in ("on", "off"))
        assert results == Counter(report["counts_excluding_originals"][mode])
        assert results["N"] == n and results["W"] == results["F"] == 0
        assert results["E"] + results["M"] == n
        exact.append(results["E"])
    return tuple(exact)


@dataclass(frozen=True)
class Study:
    label: str
    timing: list[str]
    quality: list[str]
    recovery: list[list[str]]
    base_edits: list
    extra_edits: list
    jpeg_result: tuple[int, int]
    first_read: tuple[int, int] | None


def study(slug, label, directory):
    data = read(f"output/data/{slug}.json")
    timing = read(f"models/{directory}/benchmark.json")
    base = read(f"blind/{slug}-results.json")
    extra = read(f"blind/{slug}-extra-results.json")
    size = data["size"]
    assert data["model"] == slug and data["sky_box"] == [16, 16, 208, 208]
    assert timing["model"] == label and timing["size"] == size
    assert "RTX 4090" in timing["gpu"]
    assert timing["warmups_each"] == 3 and timing["trials"] == 20
    assert timing["identical_to_original"] and timing["off_claim"] is None
    assert timing["on_claim"]["system"] == data["record"]["system"]
    assert timing["off_rgb_sha256"] == timing["original_rgb_sha256"]
    off, on = timing["off_ms"], timing["on_ms"]
    assert len(off) == len(on) == 20
    pairs = list(zip(off, on, strict=True))
    ms = [median(off), median(on), median(b - a for a, b in pairs)]
    expected = [timing[k] for k in ("off_median", "on_median", "paired_delta_median")]
    assert all(math.isclose(x, y) for x, y in zip(ms, expected, strict=True))
    relative = median(100 * (b / a - 1) for a, b in pairs)
    time_row = [
        label,
        f"{size:,} × {size:,}",
        f"{ms[0]:.2f}",
        f"{ms[1]:.2f}",
        f"{ms[2]:+.2f}",
        f"{relative:+.1f}%",
    ]

    original, revised = data["v1"], data["v2"]
    for row in (original, revised):
        assert math.isclose(row["psnr_db"], 10 * math.log10(255**2 / row["mse"]))
    quality_row = [
        label,
        f"{original['psnr_db']:.2f}",
        f"{revised['psnr_db']:.2f}",
        f"{original['stripe8_vertical_rms']:.5f}",
        f"{revised['stripe8_vertical_rms']:.5f}",
        f"{revised['sky_unchanged_fraction']:.2%}",
    ]
    crops = data["crops"]
    assert len(crops) == 6 and all(
        c["side"] == 500 and c["control_clear"] for c in crops
    )
    jpeg = read(f"output/data/{slug}-jpeg-crops.json")
    assert jpeg["model"] == slug and "4:2:0 at quality 90" in jpeg["method"]
    assert all(c["exact"] for c in crops)
    for row, crop in zip(jpeg["rows"], crops, strict=True):
        assert all(row[k] == crop[k] for k in ("x", "y", "side"))
    for key in ("off", "v1", "on"):
        for mode in ("direct", "recovery"):
            assert jpeg["counts"][key][mode] == sum(
                row[key][mode] for row in jpeg["rows"]
            )
    assert not any(jpeg["counts"]["off"].values())
    jpeg_result = tuple(jpeg["counts"][k]["recovery"] for k in ("v1", "on"))
    assert base["model_sizes_px"] == {slug: size}
    assert extra["source"] == slug and extra["size_px"] == size
    recovery = []
    for dataset, n, panel in [(base, 34, "Main edits"), (extra, 10, "Follow-ups")]:
        direct, retry = counts(dataset, n)
        recovery.append(
            [label, panel, f"{direct} / {n}", f"{retry} / {n}", f"{n} / {n}"]
        )
    first_read = None
    if slug == "krea2":
        before = read("blind/first/krea2-results.json")
        assert before["model_sizes_px"] == {slug: size}
        for a, b in zip(before["rows"], base["rows"], strict=True):
            assert all(a[k] == b[k] for k in ("edit", "value"))
        first_read = counts(before, 34)
    return Study(
        label,
        time_row,
        quality_row,
        recovery,
        [(r["edit"], r["value"]) for r in base["rows"]],
        [r["edit"] for r in extra["rows"]],
        jpeg_result,
        first_read,
    )


def draw(studies):
    for item in studies:
        assert item.base_edits == studies[0].base_edits
        assert item.extra_edits == studies[0].extra_edits
    fonts = Path(reportlab.__file__).parent / "fonts"
    for family, file in [("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")]:
        pdfmetrics.registerFont(TTFont(family, str(fonts / file)))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold")
    os.environ["SOURCE_DATE_EPOCH"] = str(
        int(datetime(2026, 12, 29, 12, tzinfo=UTC).timestamp())
    )
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=letter, pageCompression=1, invariant=True)
    pdf.setTitle("Still-image provenance checks | ComfyUI VAE Decode")
    pdf.setSubject("Paired BP1 measurements and blind record recovery")
    pdf.setAuthor("ComfyUI VAE provenance proposal")
    pdf.setCreator("BP1 measurement report")
    pdf.setProducer("ReportLab")

    def box(x, y, w, h, color):
        pdf.setFillColor(HexColor(color))
        pdf.rect(x, HEIGHT - y - h, w, h, stroke=0, fill=1)

    def text(x, y, value, pt=10, color=BODY, font="Vera", right=False):
        width = pdfmetrics.stringWidth(value, font, pt)
        start = x - width if right else x
        assert LEFT - 0.1 <= start and start + width <= RIGHT + 0.1, value
        pdf.setFillColor(HexColor(color))
        pdf.setFont(font, pt)
        pdf.drawString(start, HEIGHT - y - pt, value)
        return start + width

    def paragraph(top, value, pt=9.85, leading=13.55, color=BODY):
        style = ParagraphStyle(
            "body",
            fontName="Vera",
            fontSize=pt,
            leading=leading,
            textColor=HexColor(color),
        )
        p = Paragraph(value, style)
        _, h = p.wrap(SPAN, HEIGHT)
        p.drawOn(pdf, LEFT, HEIGHT - top - h)
        return top + h

    def table(y, title, aside, headers, widths, rows, *, nleft=1, h=20):
        end = text(LEFT, y, title, 14, INK, "VeraBold")
        assert end + 8 < RIGHT - pdfmetrics.stringWidth(aside, "Vera", 8.9)
        text(RIGHT, y + 4, aside, 8.9, MUTED, right=True)
        y += 23
        assert sum(widths) == SPAN
        box(LEFT, y, SPAN, h, PALE)
        for j, row in enumerate([headers, *rows]):
            x = LEFT
            for i, (cell, width) in enumerate(zip(row, widths, strict=True)):
                pt = 9.5 if j else 8.15
                font = "VeraBold" if i == 0 or j == 0 else "Vera"
                color = TEAL if j == 0 else (INK if i == 0 else BODY)
                assert pdfmetrics.stringWidth(cell, font, pt) <= width - 11, cell
                right = i >= nleft
                text(
                    x + width - 6 if right else x + 6,
                    y + (h - pt) / 2 - 1,
                    cell,
                    pt,
                    color,
                    font,
                    right,
                )
                x += width
            y += h
            box(LEFT, y, SPAN, 0.48, RULE)
        return y + 8

    box(LEFT, 31, 4, 13, TEAL)
    text(LEFT + 12, 31, "COMFYUI    /    VAE DECODE", 9, INK, "VeraBold")
    text(
        RIGHT,
        31,
        "STILL IMAGE STUDY    /    BP1 V2    /    29 DEC 2026",
        8.7,
        MUTED,
        right=True,
    )
    box(LEFT, 55, SPAN, 0.65, RULE)
    text(LEFT, 67, "Still-image provenance checks", 29, INK, "Times-Bold")
    krea, h3 = studies
    first_h3 = read("initial-h3/output/data/minimax-h3.json")
    current_h3 = read("output/data/minimax-h3.json")
    assert all(
        first_h3[k] == current_h3[k]
        for k in ("model", "size", "record", "v1", "sky_box")
    )
    initial_rms = first_h3["v2"]["stripe8_vertical_rms"]
    assert current_h3["v2"]["stripe8_vertical_rms"] != initial_rms, "H3 retest missing"
    first_main = read("initial-h3/blind/minimax-h3-results.json")
    first_extra = read("initial-h3/blind/minimax-h3-extra-results.json")
    assert [(r["edit"], r["value"]) for r in first_main["rows"]] == h3.base_edits
    assert [r["edit"] for r in first_extra["rows"]] == h3.extra_edits
    early_main = counts(first_main, 34)
    early_extra = counts(first_extra, 10)
    assert early_extra[0] == early_extra[1]
    assert krea.jpeg_result == h3.jpeg_result
    top = paragraph(
        112,
        f"On H3, raising the BP1 threshold from 72 to 288 cut sky stripe RMS from <b>{initial_rms:.5f} "
        f"to {h3.quality[4]}</b>. Recovery on the same 34 edits fell from <b>{early_main[1]} to {h3.recovery[0][3].split()[0]} exact records</b>.",
        11.4,
        15.9,
        INK,
    )

    top = table(
        top + 12,
        "Time to decode one image",
        "RTX 4090    /    20 paired runs",
        ["MODEL", "PIXELS", "OFF (ms)", "V2 ON (ms)", "ADDED (ms)", "ADDED (%)"],
        [125, 95, 66, 78, 83, 77],
        [item.timing for item in studies],
    )
    top = paragraph(
        top,
        "After three warmups per setting, we decoded one fixed sample per model with BP1 off and on, "
        "alternating the order. CUDA-synchronized timing covered VAE Decode only. All values are medians. "
        "We calculated the added time and percent change within each pair.",
    )

    top = table(
        top + 12,
        "Pixel changes against the unmarked original",
        "RGB, 8 bits per channel",
        ["MODEL", "PSNR v1", "PSNR v2", "STRIPE v1", "STRIPE v2", "SKY INTACT v2"],
        [125, 63, 63, 79, 79, 115],
        [item.quality for item in studies],
    )
    top = paragraph(
        top,
        "Both versions embedded the same record per image. Revised v2 raises the threshold when at least 90% "
        "of sampled blocks pass the initial texture test. Higher PSNR (dB) means less whole-image RGB error. "
        "In the 192 × 192 sky patch at (16, 16), lower stripe RMS means weaker vertical bands repeating every "
        "eight pixels in the luma difference. Intact pixels match in all three channels.",
    )

    top = table(
        top + 12,
        "Exact v2 records after editing",
        "One matching unmarked control per edit",
        ["MODEL", "TEST SET", "DEFAULT", "WITH RECOVERY", "CLEAR CONTROLS"],
        [125, 97, 79, 108, 115],
        [row for item in studies for row in item.recovery],
        nleft=2,
        h=18.7,
    )
    top = paragraph(
        top,
        "Both originals matched. The reader saw only RGB pixels. Main edits included grain, color, resizing and "
        "compression. Follow-ups added rotation, mirroring and noise. Recovery varied thresholds, sharpening and "
        "scale. No wrong record appeared. All unmarked controls stayed clear.",
    )
    assert krea.first_read is not None
    top = paragraph(
        top + 7,
        f"<b>Retests.</b> The tables reuse the same images and edits. Before tuning, Krea scored {krea.first_read[0]}/34 by default and "
        f"{krea.first_read[1]}/34 with recovery. H3 scored {early_main[0]}/34 and {early_main[1]}/34, plus {early_extra[0]}/10 in both modes.",
    )
    top = paragraph(
        top + 7,
        f"<b>Crop test.</b> Both versions matched all six unscaled 500 × 500 crops per image. After JPEG (quality 90, "
        f"4:2:0), each image yielded {krea.jpeg_result[0]}/6 with v1 and {krea.jpeg_result[1]}/6 with v2 in recovery mode. Controls stayed clear.",
    )
    top = paragraph(
        top + 7,
        "<b>Limits.</b> One image per model at different resolutions cannot isolate model effects. An unsigned BP1 record "
        "cannot prove authorship or compliance. A missing record is inconclusive.",
    )
    assert top <= 725, f"Body ends at {top:.1f} points"
    box(LEFT, 738, SPAN, 0.65, RULE)
    text(LEFT, 751, "METHOD", 8, MUTED, "VeraBold")
    text(
        LEFT + 53,
        750.5,
        "Paired decoder timings    /    Matched pixel differences    /    Blind reader tests",
        8.55,
        TEAL,
    )
    text(RIGHT, 750.5, "1 / 1", 8.5, MUTED, "VeraBold", right=True)
    pdf.showPage()
    pdf.save()
    output = buffer.getvalue()
    doc = PdfReader(BytesIO(output))
    assert len(doc.pages) == 1 and not doc.attachments
    page = doc.pages[0]
    assert not page.images and "/XObject" not in page["/Resources"]
    extracted = page.extract_text()
    for item in studies:
        for row in [item.timing, item.quality, *item.recovery]:
            assert all(value in extracted for value in row)
    return output


if __name__ == "__main__":
    content = draw([study(*model) for model in MODELS])
    PDF.parent.mkdir(exist_ok=True, parents=True)
    PDF.write_bytes(content)
