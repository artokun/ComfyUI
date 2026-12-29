# /// script
# requires-python = ">=3.12"
# dependencies = ["reportlab==5.2.0", "pypdf==7.4.2", "pillow==13.0.0"]
# ///
"""Run uv run scripts/whitepaper.py from evidence/v4. Reads summary JSON only."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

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
OUTPUT = ROOT / "output/pdf/reconstruction-study.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

PR = "https://github.com/Comfy-Org/ComfyUI/pull/18739"
DATE = datetime(2026, 12, 29, 12, tzinfo=timezone.utc)
os.environ["SOURCE_DATE_EPOCH"] = str(int(DATE.timestamp()))
INK, BODY, MUTED = "#132D3C", "#213944", "#425D6B"
TEAL, PALE, RULE = "#006A65", "#EEF5F4", "#C3D2D6"
W, H = letter
M = 44
WIDTH = W - 2 * M
FONT_DIR = Path(reportlab.__file__).parent / "fonts"
for name, file in [("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold")
pdf = Canvas(str(OUTPUT), pagesize=letter, invariant=1, pageCompression=1)


def line(top, x=M, width=WIDTH, color=RULE, weight=0.65):
    pdf.setStrokeColor(HexColor(color))
    pdf.setLineWidth(weight)
    pdf.line(x, H - top, x + width, H - top)


def rect(x, top, width, height, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, H - top - height, width, height, fill=1, stroke=0)


def text(x, top, value, size=9, color=MUTED, font="Vera", *, right=False, url=None):
    length = pdfmetrics.stringWidth(value, font, size)
    if right:
        x -= length
    assert x >= M - 0.01 and x + length <= W - M + 0.01, value
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font, size)
    baseline = H - top - size
    pdf.drawString(x, baseline, value)
    if url:
        pdf.linkURL(url, (x, baseline - 3, x + length, baseline + size + 1), relative=0)
        line(top + size + 2.1, x, length, color, 0.4)
    return x + length


def para(top, value, *, x=M, width=WIDTH, font="Vera", size=10.4, lead=14.6, color=BODY, draw=True):
    style = ParagraphStyle(
        "body",
        fontName=font,
        fontSize=size,
        leading=lead,
        textColor=HexColor(color),
        splitLongWords=False,
    )
    p = Paragraph(value, style)
    _, height = p.wrap(width, H)
    if draw:
        p.drawOn(pdf, x, H - top - height)
    return top + height


def begin(number, heading, title, subtitle):
    pdf.bookmarkPage(str(number))
    pdf.addOutlineEntry(heading, str(number))
    rect(M, 31, 4, 13, TEAL)
    text(
        M + 12,
        31,
        "COMFYUI    /    VAE DECODE    /    BP1    /    READER UPDATE",
        9,
        INK,
        "VeraBold",
    )
    text(W - M, 31, "TECHNICAL STUDY     /     29 DEC 2026", 8.7, MUTED, right=True)
    line(55)
    text(M, 72, f"0{number}    {heading.upper()}", 9.2, TEAL, "VeraBold")
    text(M, 90, title, 30, INK, "Times-Bold")
    return para(137, subtitle, size=11.9, lead=16.4, color=INK)


def section(top, name, statute=""):
    end = text(M, top, name, 14.4, INK, "VeraBold")
    if statute:
        assert W - M - pdfmetrics.stringWidth(statute, "Vera", 8.9) > end + 5
        text(W - M, top + 4, statute, 8.9, MUTED, right=True)
    return top + 25


def note(top, heading, value):
    opts = dict(x=M + 14, width=WIDTH - 28, size=10.25, lead=14.2)
    end = para(top + 30, value, draw=False, **opts) + 12
    rect(M, top, WIDTH, end - top, PALE)
    rect(M, top, 3, end - top, TEAL)
    text(M + 14, top + 10, heading, 10.2, TEAL, "VeraBold")
    para(top + 30, value, **opts)
    return end


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def finish(n, y, source):
    print(n, round(y, 1))
    assert y <= 725, (n, y)
    line(738)
    text(M, 751, "EVIDENCE", 8, MUTED, "VeraBold")
    assert text(M + 56, 750, source, 8.4, MUTED) < W - M - 125
    text(W - M - 120, 750, "ComfyUI PR #18739", 8.3, TEAL, url=PR)
    text(W - M, 750, f"{n} / 3", 8.5, MUTED, "VeraBold", right=True)
    pdf.showPage()


def table(y, headings, widths, rows, h=22):
    assert sum(widths) == WIDTH
    rect(M, y, WIDTH, h, INK)
    for n, row in enumerate([headings, *rows]):
        x = M
        for i, (label, width) in enumerate(zip(row, widths, strict=True)):
            face = "VeraBold" if not n or not i else "Vera"
            size = 8.15 if n == 0 else 9.5
            color = "#FFFFFF" if n == 0 else (INK if not i else BODY)
            assert pdfmetrics.stringWidth(label, face, size) <= width - 10, label
            text(
                x + width - 7 if i else x + 7,
                y + (h - size) / 2 - 1,
                label,
                size,
                color,
                face,
                right=bool(i),
            )
            x += width
        y += h
        line(y, weight=0.5)
    return y


study = load("results/independent")
cross = load("results/cross")
raw = load("results/original")
assert raw["old_errors"] == 122 and raw["new_errors"] == 4 and raw["recovery"] == "exact"
assert len(study["trials"]) == 36 and len(cross["rows"]) == 48
assert all(a["identical"] for a in load("results/writer").values())
pdf.setTitle("BP1 after VAE reconstruction | Technical addendum")
pdf.setAuthor("ComfyUI provenance experiment")
pdf.setSubject("What survived a decoder with embedding disabled")

y = begin(
    1,
    "Independent readback",
    "Can the original record survive?",
    "With the writer off, recovery found eight of 18 complete BP1 records after SD 1.5 VAE reconstruction. Default reads found none. All 18 controls stayed clear.",
)
y = section(y + 17, "Fresh records on six source files", "Core ComfyUI    /    RTX 4090")
rows = []
for key, label, size in [
    ("704", "SD 1.5", 704),
    ("1000", "SD 1.5", 1000),
    ("1416", "SD 1.5", 1416),
    ("krea2", "Krea 2 Turbo", 1024),
    ("minimax-h3", "MiniMax H3", 2048),
    ("nano", "Nano Banana 3", 2048),
]:
    a = [t for t in study["trials"] if t["source"] == key and t["marked"]]
    assert len(a) == 3 and all(t["default"] == "missing" for t in a)
    n = sum(t["recover"] == "exact" for t in a)
    errs = [t["before_ecc"]["bit_errors"] for t in a]
    rows.append(
        [label, f"{size:,} px", "0 / 3", f"{n} / 3", str(3 - n), f"{min(errs)}–{max(errs)}"]
    )
y = table(
    y,
    ["SOURCE", "SIDE", "DEFAULT", "RECOVERY", "MISSES", "BIT ERRORS"],
    [126, 76, 77, 81, 72, 92],
    rows,
)
y = para(
    y + 9,
    "Misses refer to recovery. Bit errors count differences across 1,600 grid positions after pooling and before error correction. Three sizes reuse the same lighthouse scene. The reader had seen the scenes during development. The identifiers and reconstruction seeds were fresh.",
)
y = section(y + 15, "How the test excluded a rewrite")
y = para(
    y,
    "For each seed, a marked input and its unmarked control went through VAE Encode and VAE Decode with embedding disabled. The harness wrote metadata-free PNGs directly, bypassing Save Image repair. An independent evaluator read 36 randomly named files. Results were frozen and hashed before scoring against the reference records.",
)
y = para(
    y + 8,
    "Recovery pools smooth blocks on the original grid and estimates interference from neighbors. It uses available parity to correct uncertain bits. The CRC, format and field checks still apply. No source image, stored claim or lookup service is supplied to the reader.",
)
y = note(
    y + 16,
    "The original Nano Banana failure",
    "Both Windows and macOS recovered the full record from the archived file that previously failed. Measured bit errors fell from 122 to four before correction. Six re-embeds were pixel-identical to the earlier profile with the same records. The reader change adds no sky lines. Prior fine texture remains.",
)
finish(1, y, "results/independent.json    /    original.json    /    writer.json")

y = begin(
    2,
    "Matched comparison",
    "Changing the VAE changes the result",
    "The same four inputs and two records per input yielded 1/8 exact reads with SD 1.5, 8/8 with the Qwen VAE used by the Krea workflow and 6/8 with the H3 VAE.",
)
y = section(y + 15, "One size, paired records, three VAEs", "Exploratory    /    1024 × 1024")
rows = []
for name, label in [
    ("1000", "SD lighthouse"),
    ("krea2", "Krea 2 Turbo"),
    ("minimax-h3", "MiniMax H3"),
    ("nano", "Nano Banana 3"),
]:
    row = [label]
    for vae in cross["meta"]:
        a = [t for t in cross["rows"] if t["vae"] == vae and t["source"] == name and t["marked"]]
        assert len(a) == 2
        row.append(f"{sum(t['exact'] for t in a)} / 2")
    rows.append(row)
y = table(y, ["INPUT", "SD 1.5 VAE", "QWEN IMAGE VAE", "H3 IMAGE VAE"], [158, 107, 138, 121], rows)
y = para(
    y + 10,
    "Each source was resized before embedding. Both records and reconstruction seeds were held fixed across sources and VAEs. All 24 unmarked controls stayed clear. The Qwen and SD VAEs ran in bfloat16 and H3 in float16. Architecture, weights and precision vary together. These results do not rank the underlying image generators.",
)
y = para(
    y + 9,
    "Scene structure matters too. On the SD 1.5 pass, the median effective weight of repeated cells was about 2.0 for the SD scene and 5.6 for Krea. High contrast reduces the weight given to a block. The experiment cannot isolate how much of the difference comes from texture.",
)
y = section(y + 16, "Partial matches in the ten blind misses")
y = para(
    y,
    "After scoring, we used known field boundaries to count raw matches before error correction. These matches require prior knowledge.",
)
fields = study["fields_missing"]
assert fields["total"] == 10 and fields["exact_lengths"] == 0
counts = fields["exact_raw_fields"]
rows = [
    [k, f"{counts[a]} / 10", m, f"{counts[b]} / 10"]
    for k, a, m, b in [
        ("Content UUID", "uid", "Version", "version"),
        ("Model ID", "model_id", "Timestamp", "timestamp"),
        ("Provider", "provider", "Created or altered bit", "action"),
        ("System", "system", "Assistive bit", "assistive"),
    ]
]
y = table(y + 9, ["FIELD", "MATCHED", "FIELD", "MATCHED"], [140, 106, 172, 106], rows, h=20)
y = note(
    y + 15,
    "Why the public checker withholds partial fields",
    "All ten misses had damaged field lengths. A single flag can agree by chance. No failed file retained a complete raw UUID, provider or model ID. The checker returns an inconclusive result if it cannot validate the full record.",
)
finish(2, y, "results/cross.json    /    results/independent.json")

y = begin(
    3,
    "Failure table",
    "Where the reader still misses",
    "A blind replay of known edits returned 518 complete claims from 599 distinct edited pairs with recovery. The other 81 reads were missing. No wrong claim or false positive was observed.",
)
y = section(y + 14, "Selected edits", "Exact claims    /    matched unmarked controls")
y = table(
    y,
    ["EDIT", "DEFAULT", "RECOVERY", "MISSES AFTER"],
    [263, 78, 85, 98],
    [
        ["Crop to 95% each side and restore", "0 / 6", "0 / 6", "6"],
        ["Resize width to 90%", "0 / 3", "0 / 3", "3"],
        ["Gaussian grain at 12 or 24 levels", "0 / 12", "0 / 12", "12"],
        ["Extra tilt angles, PNG and JPEG crops", "0 / 24", "5 / 24", "19"],
        ["500 × 500 JPEG crops, Q70", "16 / 30", "16 / 30", "14"],
        ["500 × 500 JPEG crops, Q75", "22 / 30", "22 / 30", "8"],
        ["500 × 500 JPEG crops, Q80, 85, 90, 95", "120 / 120", "120 / 120", "0"],
        ["Nano Banana shears on JPEG crops", "0 / 8", "3 / 8", "5"],
        ["Mirrors and quarter turns", "0 / 42", "42 / 42", "0"],
        ["Saturation changes", "24 / 24", "24 / 24", "0"],
        ["Strongest unsharp mask", "0 / 6", "4 / 6", "2"],
    ],
)
y = para(
    y + 9,
    "Default inspection matched 379/599. Recovery improved from 515/599 in the prior reader. All three additional successes came from the strongest sharpening test. The full table covers 57 conditions. Six pixel-identical re-exports and four repeated transforms were excluded.",
)
y = section(y + 14, "Video regression check")
y = para(
    y,
    "Twelve frame selection and transcode edits returned 192/192 expected records in default mode. Recovery read 28/28 spatial edits. The same two source sequences and multiple encodes were reused. Six video reports matched the prior results byte for byte.",
)
y = note(
    y + 15,
    "Limits of the evidence",
    "This replay is non-exhaustive. A miss means no valid record was read. Images, crops and encodes are correlated. This study establishes neither equivalence to SynthID nor legal compliance. A complete BP1 record remains unsigned.",
)
finish(3, y, "blind/DEFEATS.md    /    blind/VIDEO.md")
pdf.save()
assert len(PdfReader(OUTPUT).pages) == 3
