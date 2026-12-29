# /// script
# requires-python = ">=3.12"
# dependencies = ["reportlab==5.2.0", "pypdf==7.4.2", "pillow==13.0.0"]
# ///
"""Run uv run scripts/whitepaper.py from evidence/v3. Reads JSON and the public Krea figure only."""

import json
import math
import os
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean

import reportlab
from PIL import Image
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf/v3-whitepaper.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
GRAPHIC = ROOT / "output/krea2-sky.png"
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
    text(M + 12, 31, "COMFYUI    /    VAE DECODE    /    BP1 v3", 9, INK, "VeraBold")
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
    text(W - M, 750, f"{n} / 6", 8.5, MUTED, "VeraBold", right=True)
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


summary = load("output/data/summary")
clips = load("output/data/clips")
bench = load("output/data/benchmark")
assert clips["commit"].startswith("3dc6642") and bench["commit"].startswith("fcad91b")
assert bench["trials"] == 20 and "4090" in bench["gpu"]
models = {
    "704": "SD 1.5",
    "1000": "SD 1.5",
    "1416": "SD 1.5",
    "krea2": "Krea 2 Turbo",
    "minimax-h3": "MiniMax H3 Image",
}


def overview():
    y = begin(
        1,
        "Scope and measured cost",
        "Pixel provenance in ComfyUI",
        "BP1 v3 embeds a public record in decoded pixels. The default reader recovered all 20 JPEG crops at quality 90, but missed eight at quality 70.",
    )
    y = section(y + 14, "What the decoder writes")
    y = para(
        y,
        "VAE Decode and its tiled variant mark supported images by default. Disabling the toggle preserves "
        "the original precision. When enabled, the writer quantizes RGB or RGBA to eight bits, "
        "preserves quantized alpha and checks that it can read the record back. Both sides must be at least 320 pixels.",
    )
    y = para(
        y + 8,
        "The record contains provider, system, version and model labels, a random content UUID, UTC time, "
        "created or altered status and an assistive flag. A four-dimensional batch gets one record per image. "
        "A five-dimensional temporal decode shares one record within each clip before flattening.",
    )
    y = section(y + 15, "Paired still-image timings", "RTX 4090    /    20 pairs per size")
    rows = []
    for row in summary["timings"]:
        rows.append(
            [
                models[row["name"]],
                f"{row['side']:,} px",
                f"{row['off_ms']:.2f}",
                f"{row['on_ms']:.2f}",
                f"+{row['paired_ms']:.2f}",
                f"{row['rgb_psnr_db']:.2f}",
            ]
        )
    y = table(
        y,
        ["SOURCE", "SIDE", "OFF (ms)", "ON (ms)", "PAIRED (ms)", "PSNR (dB)"],
        [130, 72, 74, 72, 90, 86],
        rows,
    )
    y = para(
        y + 9,
        "Each pair decoded a fixed sample twice in alternating order. CUDA-synchronized wall time covered "
        "VAE Decode only. Timing columns report medians. Paired time is the median of the differences. "
        "PSNR compares saved RGB pairs outside the timer. The separate image replays use fixed records "
        "and can yield slightly different PSNR values.",
    )
    y = para(
        y + 9,
        "The tests used the still writer at <b>fcad91b</b> and video writer at <b>3dc6642</b>. "
        "Both revisions share the same still writer. Blood 0.0.26 handles block operations on the CPU with a NumPy fallback. The linked proposal tracks subsequent reader changes. "
        "The sample includes one Krea image, one H3 image and three sizes of a Stable Diffusion lighthouse scene.",
    )
    y = note(
        y + 16,
        "Trust boundary",
        "Anyone can copy or fabricate this unsigned record. The supplied labels can be wrong. "
        "A successful read cannot establish origin or legal compliance. A missing record is inconclusive. "
        "Check final exports separately and use independent authentication when attribution matters.",
    )
    finish(1, y, "summary.json    /    benchmark.json    /    clips.json")


def sky():
    y = begin(
        2,
        "Still-image carrier",
        "How the sky changes",
        "The v3 diagonal pattern suppresses the vertical stripe component in this sample. A fine repeating texture remains visible, particularly in the amplified difference.",
    )
    assert (
        sha256(GRAPHIC.read_bytes()).hexdigest()
        == "681e3c70605907efa1978434deeccb4fda1cfdb2569f734462e32007d91b1acd"
    )
    h = WIDTH * 1224 / 1360
    pdf.drawImage(ImageReader(str(GRAPHIC)), M, H - y - h - 6, WIDTH, h)
    y = para(
        y + h + 15,
        "The matched 192 × 192 sky patch is more altered in v3. Luma RMS rises from <b>0.01032 to 0.91909</b> "
        "on Krea. On H3 it rises from <b>0.01023 to 1.00011</b>. An isolated stripe measure cannot capture "
        "total distortion or predict how distracting the pattern will be.",
        size=10,
        lead=13.7,
    )
    finish(2, y, "krea2-sky.png    /    krea2.json    /    minimax-h3.json")


def jpeg_rows():
    result = []
    for q in (95, 90, 85, 80, 75, 70):
        group = []
        for name in ("krea2", "minimax-h3"):
            value = load(f"blind/crops-{name}-q{q}")["counts_by_group"]
            row = []
            for label, n in (("requested", 6), ("holdout", 4)):
                c = value[label]["default"]
                assert c["E"] + c["M"] == c["N"] == n and c["W"] == c["F"] == 0
                row.append(c["E"])
            group.append(row)
        k, h = map(sum, group)
        assert k + h == summary["jpeg_per_20"][str(q)]["default"]
        result.append(
            [
                f"Q{q}",
                f"{k} / 10",
                f"{h} / 10",
                f"{sum(g[0] for g in group)} / 12",
                f"{sum(g[1] for g in group)} / 8",
                f"{k + h} / 20",
            ]
        )
    return result


def stills():
    d = load("lsb/results")
    for row in d["images"].values():
        for fmt, test in row["tests"].items():
            for key, n in (("full", 1), ("crop500", 10)):
                assert test[key]["v3"] == {"E": n}
                assert test[key]["lsb"] == {("E" if fmt == "png" else "M"): n}
                assert test[key]["lsb_control"] == test[key]["v3_control"] == {"N": n}
    assert d["video"]["results"]["lsb"]["h264"]["lsb"] == "M"
    assert d["video"]["results"]["v3"]["h264"]["v3"] == "E"
    y = begin(
        3,
        "Still-image tests",
        "What survives JPEG compression?",
        "Ten unscaled 500 × 500 crops per image were encoded once as JPEG 4:2:0. The reader saw the pixels without crop coordinates. A match requires every record field.",
    )
    y = section(
        y + 14, "Exact records by JPEG quality", "Default reader    /    120 paired controls"
    )
    y = table(
        y,
        ["QUALITY", "KREA 2", "H3", "MAIN SET", "OFF GRID", "TOTAL"],
        [77, 82, 68, 103, 100, 94],
        jpeg_rows(),
        21,
    )
    y = para(
        y + 8,
        "The model and position columns group the same 20 trials at each quality. Each main set used four "
        "corners, center and one offset. Four extra origins per image used odd coordinates. Q90 was primary. "
        "Lower quality settings were exploratory. All unmarked controls returned null.",
    )
    y = section(y + 14, "One bit per complete 8 × 8 block")
    y = para(
        y,
        "A 40 × 40 grid repeats every 320 pixels. Its 128 synchronization bits help locate a crop. "
        "The remaining 1,472 bits carry 144 bytes including a checksum, plus 40 bytes of Reed-Solomon parity. "
        "The reader aligns repeated votes and checks the decoded record.",
    )
    y = para(
        y + 7,
        "The diagonal basis is the outer product of [7, 6, 4, 1, -1, -4, -6, -7] with itself. The writer moves a "
        "luma projection to alternating bit centers. A block passes the texture test if its 56 absolute vertical "
        "green differences sum to at least 72. When 90% or more of sampled blocks pass, the step is 3,060. Otherwise it is 2,856. "
        "Clipping can upset the row and column balance.",
    )
    y = section(
        y + 14, "Least significant bit experiment", "Same record, pilot and error correction"
    )
    y = para(
        y,
        "HMAC-SHA256 with a public seed selected one RGB channel and pixel per block. Both methods recovered 20/20 PNG crops. "
        "At Q85, Q90 and Q95 combined, the low-bit method recovered <b>0/60 crops and 0/6 full images</b>. "
        "V3 recovered all 66. The low-bit method gave about 74 dB on both originals. "
        "Its H.264 copy also failed on one Wan sample at CRF 23, where v3 succeeded.",
    )
    y = para(
        y + 9,
        f"<b>Other still edits.</b> The default reader matched {summary['other_edits']['default']} of {summary['other_edits']['controls']} edits, including grain, "
        "resizing, filters and export changes. Every unmarked control returned null. Repeated edits share original pixels.",
        size=9.7,
        lead=13.5,
        color=MUTED,
    )
    finish(3, y, "blind/crops    /    summary.json    /    lsb/results.json")


def video():
    packed = summary["clips"]
    totals = packed["totals"]
    rows = []
    for r in packed["cases"]:
        sizes = [mean(r[k]) for k in ("v2", "v3")]
        growth = [r["v2_growth_pct"], r["v3_growth_pct"]]
        assert all(
            math.isclose(100 * (size / r["off"] - 1), pct)
            for size, pct in zip(sizes, growth, strict=True)
        )
        rows.append(
            [
                f"{r['clip'].title()} / {r['crf']}",
                f"{r['off'] / 1000:.2f}",
                *[f"{v / 1000:.2f}" for v in sizes],
                *[f"+{p:.2f}%" for p in growth],
            ]
        )
    y = begin(
        4,
        "Matched H.264 exports",
        "The cost of marking a clip",
        f"Across 12 matched exports, v3 added <b>{totals['v3_growth_pct']:.2f}%</b> to total MP4 bytes. The previous full-frame pattern added <b>{totals['v2_growth_pct']:.2f}%</b>. The largest increases still occurred on smaller Wan files.",
    )
    y = section(
        y + 14, "Mean file size and growth", "12 fps    /    8-bit 4:2:0    /    decimal kB"
    )
    y = table(
        y,
        ["CLIP / CRF", "OFF (kB)", "V2 (kB)", "V3 (kB)", "V2 GROWTH", "V3 GROWTH"],
        [98, 78, 78, 78, 96, 96],
        rows,
    )
    y = para(
        y + 9,
        "Three records per source and constant rate factor (CRF) used the same frames and labels in v2 and v3. "
        "Growth uses each unmarked file three times. Total growth weights by file size. The 24-frame "
        "1,024 × 576 pan used an SD 1.5 latent. Wan 2.1 re-encoded 17 frames from that pan at 704 × 400.",
    )
    y = section(y + 15, "Where color can change")
    y = para(
        y,
        "Each raw frame carries one blue low bit per block. Every fifth frame starting at zero also carries "
        "the record in red-difference chroma (Cr). Two 160 × 320 strips sit near the side edges. Mean 8 × 8 "
        "Cr moves toward multiples of 12, capped at 9 or 10 levels. The writer adjusts red and green. "
        "Clips of two to five frames also mark frame one.",
    )
    y = para(
        y + 8,
        "Two frames after a scheduled copy, an extra shifted copy is added if over a quarter of neighboring "
        "block-center Cr differences exceed 12. Each copy rolls its grid by 7 rows and 13 columns. Synchronization bits identify the shift. The reader tests full and "
        "interior blocks with BT.709 and BT.601 projections and combines aligned votes across the clip.",
    )
    y = section(y + 14, "Pre-encode distortion", "Levels on an 8-bit scale")
    rows = []
    for name in ("pan", "wan"):
        source = clips["sources"][name]
        marks = source["marks"]
        db = [m["psnr_db"] for m in marks]
        rows.append(
            [
                name.title(),
                f"{min(db):.2f} to {max(db):.2f}",
                str(max(m["max_change"] for m in marks)),
                f"{max(m['peak_luma'] for m in marks):.2f}",
                f"{max(max(m['frame_rms']) for m in marks):.2f}",
            ]
        )
    y = table(
        y,
        ["CLIP", "RGB PSNR (dB)", "MAX CHANNEL", "PEAK LUMA", "PEAK FRAME RMS"],
        [65, 122, 106, 98, 133],
        rows,
    )
    y = para(
        y + 8,
        "Peak luma uses BT.709 weights. Frame RMS measures RGB error against the unmarked frame. "
        "Low luma error can coexist with conspicuous color blocks or flicker. No viewer study assessed visibility. "
        "Short trims and side crops can remove the stronger copies.",
    )
    finish(4, y, "summary.json    /    clips.json    /    scripts/clips.py")


def blind_counts(name):
    groups = load("blind/" + name)["counts"]
    rows = [row for k, row in groups.items() if k != "original"]
    assert all(not r["W"] and not r["F"] and r["N"] == 6 and r["E"] + r["M"] == 16 for r in rows)
    return f"{sum(r['E'] for r in rows)} / {16 * len(rows)}"


def replays():
    expected = load("output/data/expected")
    first = load("blind/video-results")["rows"]
    after = load("blind/video-edits")["rows"]
    assert len(expected) == 22 and sum(bool(r) for r in expected.values()) == 16
    for name, rec in expected.items():
        assert first[name] == after[name]["h264"] == after[name]["remux"] == ("E" if rec else "N")
    stats = load("video-lab/stress-summary")
    counts = []
    for label, key in (
        ("Initial", "stress"),
        ("Revised replay", "replay-stress"),
        ("New records", "stress-new"),
    ):
        groups = stats["results"][key]
        assert len(groups) == 6
        row = [label]
        for variant in ("full", "even_direct", "odd_direct", "even_crf28", "odd_crf28"):
            for r in groups:
                assert r["control_reads"][variant] == "N" and set(r["reads"][variant]) <= {"E", "M"}
            row.append(f"{sum(r['reads'][variant].get('E', 0) for r in groups)} / 36")
        counts.append(row)
    y = begin(
        5,
        "Blind reads and failure cases",
        "Reading across frames",
        "The clip reader recovered 16/16 original marked exports. Individual-frame reads matched only 40/192 pan frames and 28/136 Wan frames after encoding.",
    )
    for key, n in (("wan", 28), ("pan", 40)):
        assert sum(r["frame_records"] for r in clips["sources"][key]["trials"]) == n
    y = section(y + 14, "Replaying the 22 original files", "16 marked    /    6 unmarked")
    y = para(
        y,
        "The files included CRF 0 and 18 as well as 23 and 28. Each remux and each additional full-length "
        "CRF 23 pass preserved all 16 records. The evaluator collected public reads before comparing them with "
        "the expected full objects. Every group of six unmarked controls stayed clear.",
    )
    y = para(
        y + 9,
        f"Five lossless FFV1 selections matched <b>{blind_counts('temporal-results')}</b>, including the center eight frames and alternate frames. "
        "Re-encoding even or odd frames at CRF 23 or 28 gave "
        f"<b>{blind_counts('initial-temporal-h264-results')}</b> initially and <b>{blind_counts('temporal-h264-results')}</b> after the reader revision. "
        "The replay included the known Wan miss. Three additional tail and irregular edits returned "
        f"<b>{blind_counts('temporal-holdout-results')}</b> on replay.",
    )
    y = section(y + 15, "Separate stress test", "Exact records    /    six records per source")
    y = table(
        y,
        ["ROUND", "FULL", "EVEN", "ODD", "EVEN + 28", "ODD + 28"],
        [128, 70, 70, 70, 93, 93],
        counts,
    )
    y = para(
        y + 8,
        "The pan and Wan sequences were joined by a synthetic 20-frame 640 × 384 moving weave. "
        "Each source used six records at CRF 23 and 28. Even and odd columns retain alternate frames. "
        "The last two columns add a second medium-preset libx264 pass at CRF 28 without color tags. "
        "All six controls per column remained clear.",
    )
    y = para(
        y + 9,
        "The revised replay reused the records. The pan and Wan files matched their earlier bytes, "
        "but the extra color copies changed all 12 marked weave files. At CRF 28, weave growth rose "
        "from 13.37% to 28.19% across six files, peaking at 30.50%. The last round introduced "
        "18 new records on the same source frames. These repeats cannot predict performance on new scenes.",
    )
    y = note(
        y + 14,
        "What the replays establish",
        "The revised writer and reader passed these specific tests. The known misses informed both changes. "
        "The extra copies traded file size for readability on the weave. Evaluate new footage, color conversions "
        "and final distribution encodes before relying on the record.",
    )
    finish(5, y, "blind/temporal reports    /    video-lab/stress-summary.json")


def coexistence():
    cases = load("nano/detector")["cases"]
    metrics = load("nano/metrics")
    survival = load("nano/survival")
    assert len({c["sha256"] for c in cases}) == 5
    assert [c["google_ai_synthid"] for c in cases] == [True] * 4 + [None]
    assert [c["content_credentials"] for c in cases] == [True, False, False, False, None]
    assert [c["bp1_default"] for c in cases] == ["absent", "absent", "exact", "exact", "absent"]
    assert all(c["bp1_default"] == c["bp1_recovery"] for c in cases)
    assert metrics["bp1"]["on_exact"] and survival["after_vae"]["recovery"] == "missing"
    counts = [load("nano/nano-" + n)["counts"] for n in ("standard", "extra", "crops", "geometry", "tilts", "shear")]
    for mode, expected in [("default", 85), ("recover", 120)]:
        assert sum(c[mode]["on"]["E"] for c in counts) == expected
        assert sum(c[mode]["off"]["N"] for c in counts) == 150
        assert all(c[mode]["on"]["W"] == c[mode]["off"]["F"] == 0 for c in counts)
    y = begin(
        6,
        "Independent checker",
        "SynthID and BP1 on the same image",
        "Google detected SynthID on one Nano Banana 3 image after ComfyUI reconstructed it and added BP1. The local reader recovered the complete BP1 record on that same PNG.",
    )
    y = section(y + 13, "Individual checks", "One source    /    2048 × 2048")
    status = {True: "Detected", False: "None detected", None: "Unknown"}
    rows = [
        [c["sample"], status[c["google_ai_synthid"]], status[c["content_credentials"]],
         "Exact" if c["bp1_default"] == "exact" else "No record"] for c in cases
    ]
    y = table(y, ["INPUT", "SYNTHID", "CONTENT CREDENTIALS", "BP1"], [191, 99, 142, 92], rows)
    y = para(
        y + 9,
        "Google’s public SynthID Detector supplied the two middle columns. The last column reports "
        "matching results from both local BP1 modes. For the last file, the detector returned an error "
        "and Gemini reported a similar-image quota. No Google verdict was available.",
    )
    y = section(y + 14, "What the matched pair isolates", "RTX 4090    /    SD 1.5 VAE")
    y = para(
        y,
        f"ComfyUI encoded the original JPEG once and decoded the saved latent twice. The unmarked "
        f"reconstruction measured {metrics['source_to_off']['psnr_db']:.2f} dB against the source. The pair measured "
        f"<b>{metrics['off_to_on']['psnr_db']:.2f} dB</b> against each other. BP1 changed a channel by at most 3 out of 255 "
        f"and grew the PNG by {metrics['png_bytes']['growth_pct']:.2f}%. Both PNGs were saved with metadata disabled. "
        "The unmarked branch also lacked detectable Content Credentials.",
    )
    y = para(
        y + 8,
        "A separate control added BP1 to the source pixels before encoding. Reconstructing that new latent "
        "with the writer disabled lost the record. Writing after reconstruction can disclose the new edit "
        "without preserving an earlier claim.",
    )
    y = section(y + 14, "Local edit tests", "BP1 only")
    y = para(
        y,
        "The two matched PNGs underwent 150 paired edits. Default reads recovered 85 records and optional "
        "recovery found 120, with no wrong records or false detections. "
        "Recovery passed all eight full-image shears but only three of eight sheared JPEG crops.",
    )
    y = note(
        y + 13,
        "Scope of the result",
        "One successful export shows coexistence. It cannot establish general noninterference, preservation "
        "of signed history or relative robustness. Google was not used to score the local edit suite.",
    )
    finish(6, y, "nano/detector.json    /    metrics.json    /    survival.json")


def main():
    pdf.setTitle("Pixel provenance in ComfyUI | BP1 v3 technical study")
    pdf.setAuthor("VAE provenance proposal")
    pdf.setCreator("BP1 technical study")
    pdf.setProducer("ReportLab")
    pdf.setSubject("Matched still and video measurements, limits and blind replays")
    for fn in (overview, sky, stills, video, replays, coexistence):
        fn()
    pdf.save()
    doc = PdfReader(OUTPUT)
    assert len(doc.pages) == len(doc.outline) == 6 and not doc.attachments
    imgs = []
    for i, page in enumerate(doc.pages, 1):
        assert f"{i} / 6" in page.extract_text() and "/Users/" not in page.extract_text()
        assert page["/Annots"][0].get_object()["/A"]["/URI"] == PR
        for obj in page["/Resources"].get("/XObject", {}).values():
            imgs.append(obj.get_object().get_data())
    with Image.open(GRAPHIC) as image:
        assert imgs == [image.tobytes()]


if __name__ == "__main__":
    main()
