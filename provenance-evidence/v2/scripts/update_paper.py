# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.6.0", "reportlab==5.2.0", "pypdf==7.4.2"]
# ///
"""Rebuild with uv run scripts/update_paper.py. Requires FFmpeg on PATH for luma extraction."""

import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np
import reportlab
from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "output"
PDF = OUT / "pdf" / "v2-whitepaper.pdf"
DATA = OUT / "data"
BLIND = BASE / "blind"
W, H = letter
M = 44
R = W - M
SPAN = R - M
INK, BODY, MUTED = "#132D3C", "#213944", "#425D6B"
TEAL, PALE, RULE = "#006A65", "#EEF5F4", "#C3D2D6"
FONTS = Path(reportlab.__file__).parent / "fonts"


def load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


quality = load(DATA, "quality.json")
replay = load(DATA, "replay.json")
clips = load(DATA, "clips.json")
expected = load(DATA, "expected.json")
first = load(BLIND / "first", "results.json")
repeat = load(BLIND, "results.json")
video = load(BLIND, "video-results.json")
edits = load(BLIND, "video-edits.json")


def check_evidence():
    sides = [704, 1000, 1416]
    assert (
        [s["size"] for s in replay] == [s["size"] for s in quality["results"]] == sides
    )
    assert quality["sky_box_xyxy_exclusive"] == [16, 16, 208, 208]
    assert [len(s["crops"]) for s in replay] == [6, 12, 18]
    for shot, row in zip(replay, quality["results"], strict=True):
        assert shot["record"]["uid"] and shot["record"]["system"] == "Stable Diffusion"
        assert all(c["exact"] and c["control_clear"] for c in shot["crops"])
        assert row["off_pixels_identical"] and row["off_files_identical"]
        assert row["sha256"]["v1_off"] == row["sha256"]["v2_off"]
        for version in ("v1", "v2"):
            for prefix in ("", "sky_"):
                mse = row[version][prefix + "mse"]
                assert math.isclose(
                    10 * math.log10(255**2 / mse), row[version][prefix + "psnr_db"]
                )
    for a, b in zip(first["rows"], repeat["rows"], strict=True):
        assert all(a[key] == b[key] for key in ("edit", "value", "default"))
    for stills in (first, repeat):
        assert stills["size_order_px"] == sides and len(stills["rows"]) == 34
        for mode in ("default", "recover"):
            counts = Counter()
            for i, size in enumerate(sides):
                tally = Counter(
                    row[mode][flag][i]
                    for row in stills["rows"]
                    for flag in ("on", "off")
                )
                assert tally == Counter(stills["counts_by_size"][str(size)][mode])
                counts.update(tally)
            assert counts == Counter(stills["counts_excluding_originals"][mode])
            assert counts["N"] == 102 and counts["W"] == counts["F"] == 0
    assert set(expected) == set(video["rows"]) == set(edits["rows"])
    assert sum(value is not None for value in expected.values()) == 16
    assert len(expected) == 22
    assert set(clips["sources"]) == {"pan", "wan"}
    assert clips["sources"]["pan"]["shape"] == [24, 576, 1024, 3]
    assert clips["sources"]["wan"]["shape"] == [17, 400, 704, 3]
    assert len({r["uid"] for r in expected.values() if r}) == 6
    assert edits["edits"]["h264"] == [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
    ]
    assert edits["edits"]["remux"] == ["-c:v", "copy"]
    trials = [t for src in clips["sources"].values() for t in src["trials"]]
    assert len(trials) == len(expected) and {t["file"] for t in trials} == set(expected)
    for trial in trials:
        name = trial["file"]
        data = (OUT / "video" / name).read_bytes()
        assert (
            hashlib.sha256(data).hexdigest() == trial["sha256"]
            and len(data) == trial["bytes"]
        )
        assert (
            trial["record"] == expected[name]
            and trial["exact"]
            and not trial["incorrect_frames"]
        )
        present = expected[name] is not None
        assert (
            video["rows"][name]
            == edits["rows"][name]["remux"]
            == ("E" if present else "N")
        )
        if present:
            assert trial["frame_exact"] == trial["frame_records"]
            assert edits["rows"][name]["h264"] == (
                "M" if name.startswith("wan-") and trial["crf"] == 28 else "E"
            )
        else:
            assert trial["frame_records"] == 0 and edits["rows"][name]["h264"] == "N"


def y_plane(trial, source):
    # FFmpeg extracts the original 8-bit Y samples without conversion to RGB or range expansion.
    path = OUT / "video" / trial["file"]
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            "extractplanes=y",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(source["shape"][:3])


def temporal_rms(trial, reference, source):
    residual = y_plane(trial, source).astype(np.int16) - reference
    change = np.diff(residual, axis=0)
    return math.sqrt(np.square(change, dtype=np.float32).mean(dtype=np.float64))


def video_rows():
    rows = []
    for label in ("pan", "wan"):
        source = clips["sources"][label]
        for crf in [0, 18, 23, 28]:
            group = [r for r in source["trials"] if r["crf"] == crf]
            marked = [r for r in group if expected[r["file"]] is not None]
            off = [r for r in group if expected[r["file"]] is None]
            assert len(marked) == (3 if crf >= 23 else 1) and len(off) == int(crf > 0)
            frames = sum(r["frame_exact"] for r in marked)
            n = len(marked)
            exact = sum(video["rows"][r["file"]] == "E" for r in marked)
            second = sum(edits["rows"][r["file"]]["h264"] == "E" for r in marked)
            size = median(r["bytes"] for r in marked)
            growth = rms = "-"
            if off:
                reference = y_plane(off[0], source)
                growth = f"+{100 * (size / off[0]['bytes'] - 1):.1f}%"
                rms = (
                    f"{median(temporal_rms(r, reference, source) for r in marked):.2f}"
                )
            rows.append(
                [
                    f"{label.title()} / {crf}",
                    f"{frames} / {n * source['shape'][0]}",
                    f"{exact} / {n}",
                    f"{second} / {n}",
                    f"{size / 1000:,.1f}",
                    growth,
                    rms,
                ]
            )
    return rows


def text(x, y, value, size=9.3, color=BODY, font="Vera", align="left"):
    width = pdfmetrics.stringWidth(value, font, size)
    left = x - {"left": 0, "center": width / 2, "right": width}[align]
    assert left >= M - 0.1 and left + width <= R + 0.1, value
    pdf.setFont(font, size)
    pdf.setFillColor(HexColor(color))
    pdf.drawString(left, H - y - size, value)
    return left + width


def line(x, y, end, color=RULE, weight=0.65):
    pdf.setLineWidth(weight)
    pdf.setStrokeColor(HexColor(color))
    pdf.line(x, H - y, end, H - y)


def rect(x, y, width, height, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, H - y - height, width, height, fill=1, stroke=0)


def para(y, value, x=M, width=SPAN, size=10.4, lead=14.7, color=BODY):
    style = ParagraphStyle(
        "text",
        fontName="Vera",
        fontSize=size,
        leading=lead,
        textColor=HexColor(color),
        splitLongWords=False,
    )
    p = Paragraph(value, style)
    _, height = p.wrap(width, H)
    p.drawOn(pdf, x, H - y - height)
    return y + height


def heading(y, title, aside=""):
    end = text(M, y, title, 14, INK, "VeraBold")
    if aside:
        assert end + 8 < R - pdfmetrics.stringWidth(aside, "Vera", 8.9)
        text(R, y + 4, aside, 8.9, MUTED, align="right")
    return y + 23


def begin(n, section, title, subtitle):
    key = f"paper-{n}"
    pdf.bookmarkPage(key)
    pdf.addOutlineEntry(section, key)
    rect(M, 31, 4, 13, TEAL)
    text(M + 12, 31, "COMFYUI    /    VAE DECODE", 9, INK, "VeraBold")
    text(
        R,
        31,
        "TECHNICAL ADDENDUM    /    V2    /    29 DEC 2026",
        8.7,
        MUTED,
        align="right",
    )
    line(M, 55, R)
    text(M, 72, f"{n:02}    {section.upper()}", 9.2, TEAL, "VeraBold")
    text(M, 90, title, 30, INK, "Times-Bold")
    return para(136, subtitle, size=11.7, lead=16.2, color=INK)


def finish(n, y, references):
    assert y <= 725, f"Page {n} overflows to {y:.1f} pt"
    line(M, 738, R)
    text(M, 751, "EVIDENCE", 8, MUTED, "VeraBold")
    end = text(M + 57, 750.5, references, 8.55, TEAL)
    assert end < R - 35
    text(R, 750.5, f"{n} / 3", 8.5, MUTED, "VeraBold", "right")
    pdf.showPage()


def table(y, headers, widths, rows, *, first_left=1, height=23, size=9.65):
    assert sum(widths) == SPAN
    rect(M, y, SPAN, height, PALE)
    for index, row in enumerate([headers, *rows]):
        assert len(row) == len(widths)
        left = M
        for i, (value, width) in enumerate(zip(row, widths)):
            font, pt, color = (
                ("VeraBold", 8.35, TEAL) if not index else ("Vera", size, BODY)
            )
            if index and i == 0:
                font, color = "VeraBold", INK
            assert pdfmetrics.stringWidth(value, font, pt) < width - 10, value
            right = i >= first_left
            text(
                left + (width - 7 if right else 7),
                y + (height - pt) / 2 - 1,
                value,
                pt,
                color,
                font,
                "right" if right else "left",
            )
            left += width
        y += height
        line(M, y, R, weight=0.45)
    return y


def image_results():
    sky = quality["results"][1]["v2"]
    top = begin(
        1,
        "Matched image study",
        "BP1 v2 in still images and video",
        f"At one megapixel, v2 left {sky['sky_unchanged_fraction']:.2%} of the tested sky patch unchanged. "
        "The video reader recovered all 16 marked clips on first export. A second H.264 encode "
        "reduced recovery to 13 of 16 clips.",
    )
    top = para(
        top + 13,
        "<b>Scope.</b> All runs use one Stable Diffusion 1.5 lighthouse scene. "
        "The still tests replayed the original public records on byte-identical unmarked PNGs. "
        "The video tests used two sequences derived from the same scene. These are paired "
        "comparisons, with no estimate of accuracy on other content.",
    )
    top = heading(
        top + 17, "Less patterning in smooth sky", "Higher PSNR means less pixel error"
    )
    rows = []
    for row in quality["results"]:
        a, b = row["v1"], row["v2"]
        rows.append(
            [
                f"{row['size']:,} px",
                f"{a['psnr_db']:.2f}",
                f"{b['psnr_db']:.2f}",
                f"{a['sky_psnr_db']:.2f}",
                f"{b['sky_psnr_db']:.2f}",
                f"{b['sky_unchanged_fraction']:.2%}",
            ]
        )
    top = table(
        top,
        ["SIDE", "IMAGE v1", "IMAGE v2", "SKY v1", "SKY v2", "SKY UNCHANGED v2"],
        [76, 78, 78, 68, 68, 156],
        rows,
    )
    top = para(
        top + 8,
        "The first four measures use RGB peak signal-to-noise ratio in dB, computed as "
        "10 log10(255² / mean squared error). The 192 × 192 sky patch starts 16 pixels from the "
        "top and left. A pixel counts as unchanged only when all three channels match.",
        size=9.8,
        lead=13.6,
        color=MUTED,
    )
    old = quality["results"][1]["v1"]
    top = para(
        top + 10,
        "At 1,000 px, the eight-pixel vertical stripe component fell from "
        f"<b>{old['stripe8_vertical_rms']:.3f} to {sky['stripe8_vertical_rms']:.5f}</b> RMS luma levels. "
        "This measures the horizontal fundamental in aligned blocks of the signed sky difference. "
        "The largest v2 channel change in all three sky patches was one 8-bit level.",
    )
    top = heading(
        top + 16, "Can the reader recover the full record?", "Matched PNG controls"
    )
    rows = []
    for item in replay:
        size = str(item["size"])
        n = len(item["crops"])
        count = first["counts_by_size"][size]
        rerun = repeat["counts_by_size"][size]["recover"]["E"]
        rows.append(
            [
                f"{item['size']:,} px",
                f"{n} / {n}",
                f"{count['default']['E']} / 34",
                f"{count['recover']['E']} / 34",
                f"{rerun} / 34",
            ]
        )
    top = table(
        top,
        ["SIDE", "PLAIN CROPS", "DEFAULT", "RECOVERY", "TUNED REPEAT"],
        [76, 103, 82, 128, 135],
        rows,
        height=21.5,
    )
    counts = first["counts_excluding_originals"]
    revised = repeat["counts_excluding_originals"]["recover"]["E"]
    top = para(
        top + 8,
        "<b>First blind run.</b> All 36 unscaled crops matched. For 34 edits per size, "
        f"the reader saw only fresh RGB pixels. It recovered <b>{counts['default']['E']} of 102</b> records by "
        f"default and <b>{counts['recover']['E']} of 102</b> with sharpening and scale retries. "
        "All 36 crop controls and 102 edited controls stayed clear. No wrong record appeared.",
    )
    top = para(
        top + 7,
        "<b>Tuned repeat.</b> The first run informed six extra recovery settings. The reader recovered "
        f"<b>{revised} of 102</b> on the same images. It separately tried texture "
        "thresholds of 144, 288 and 432 and step multipliers of 0.75, 1.25 and 1.5. The default "
        "score and controls stayed unchanged.",
    )
    finish(
        1,
        top,
        "quality.json    /    replay.json    /    First and repeated blind image results",
    )


def codec():
    top = begin(
        2,
        "Encoder and reader",
        "How the profiles work",
        "The v2 codec keeps the BP1 record format. It marks smooth blocks less aggressively "
        "and lets a video reader combine weak evidence across frames of one clip.",
    )
    top = heading(top + 16, "Choose a profile before flattening the batch")
    top = table(
        top,
        ["PROFILE", "STEP S", "GATE", "SELECTION"],
        [91, 67, 55, 311],
        [
            ["Still", "1,471", "72", "Independent images or a one-frame decode"],
            ["Video", "3,400", "72", "Multiple frames sharing one clip record"],
            ["Legacy", "1,471", "0", "Read v1 images using the coefficient alone"],
        ],
        first_left=4,
        height=21,
    )
    top = para(
        top + 9,
        "Both VAE decoders read T from a B × T × H × W × C result before flattening B and T. "
        "Each batch item gets a separate UUID and UTC time shared by its T frames. A four-dimensional "
        "result gets one record per image. For an assembled sequence, disable earlier embedding and "
        "use Embed Video Provenance on one clip of at least two frames.",
    )
    top = para(
        top + 8,
        "BP1 stores public provider, system, version and model labels, content ID, timestamp, "
        "action and assistive flag. The 184-byte packet includes CRC-32 and 40 Reed-Solomon parity "
        "bytes. It shares a repeating 40 × 40 grid with 128 known synchronization bits, the pilot.",
    )
    top = heading(
        top + 15,
        "One bit per complete 8 × 8 block",
        "Minimum 320 × 320    /    8-bit RGB or RGBA",
    )
    top = para(
        top,
        "<b>Texture gate.</b> Sum the 56 absolute vertical green-channel differences. At 72 "
        "or above, shift the horizontal luminance coefficient toward even or odd multiples of S to "
        "encode zero or one. The coefficient weights each row by [12, 5, -5, -12, -12, -5, 5, 12]. "
        "Both v2 profiles also set the low blue bit at zero-based row 3, column 3 of every block. "
        "In smooth blocks this is the sole change. Lossy encoding can erase it.",
    )
    top = para(
        top + 8,
        "<b>Reading.</b> Recompute the gate. A smooth block votes +16 or -16 from blue. "
        "For texture, take the distance to the nearest multiple of 2S and subtract floor(S/2). "
        "Sum repeated cells. Positive means one. Reject over 30 pilot errors. Try error correction, "
        "then erase 12, 24 or 36 low-confidence bytes and retry. Check the checksum and fields.",
    )
    top = heading(top + 15, "Align the pilot and combine one clip")
    top = para(
        top,
        "For frame i (from zero), shift the grid by 7i rows and 13i columns modulo 40. "
        "Score all 40 shifts by summing the 128 pilot signs times their vote signs. Undo the best shift. "
        "A single image tries still and legacy first, then video for scores of 68 or more. Crop search "
        "uses only still and legacy.",
    )
    top = para(
        top + 8,
        "Read Video Provenance accepts aligned frames scoring at least 40 and sums "
        "their signed votes before decoding. A readable individual claim can stand if the sum fails. "
        "Conflicting readable claims return null. The score measures correlation only.",
    )
    finish(
        2,
        top,
        "lib.blood    /    portable.py    /    watermark.py    /    ComfyUI decoder and provenance nodes",
    )


def video_results():
    top = begin(
        3,
        "Video measurements",
        "Reading frames and complete clips",
        "The reader recovered all eight Wan clips and only one of 136 individual frames. "
        "A second H.264 pass prevented recovery in the three Wan clips first encoded at CRF 28.",
    )
    top = para(
        top + 12,
        "<b>Sources.</b> A 24-frame, 1,024 × 576 pan used the explicit video node. "
        "The Wan 2.1 VAE re-encoded 17 frames of the same unmarked pan at 704 × 400. "
        "Each source had three records. Wan used automatic temporal "
        "embedding once and the explicit node twice. Every raw frame matched.",
    )
    top = heading(
        top + 14,
        "H.264 exports at 12 fps",
        "8-bit 4:2:0    /    16 marked files    /    6 controls",
    )
    top = table(
        top,
        ["SOURCE / CRF", "FRAMES", "CLIPS", "RE-ENCODE", "SIZE (kB)", "GROWTH", "RMS"],
        [96, 75, 62, 89, 77, 73, 52],
        video_rows(),
        height=19.5,
        size=9.55,
    )
    top = para(
        top + 8,
        "Each fraction counts exact full-record matches. Frames were read independently "
        "without crop search. Clip reads used the full sequence. Re-encode adds one FFmpeg libx264 "
        "pass at constant rate factor (CRF) 23, medium preset, 4:2:0. Copying the stream into a new "
        "container preserved all 16 claims. The six controls remained clear in all three tests.",
        size=9.7,
        lead=13.6,
        color=MUTED,
    )
    top = heading(top + 15, "The cost of changing the pattern every frame")
    ranges = []
    for key in ("pan", "wan"):
        marks = clips["sources"][key]["marks"]
        values = [m["psnr_db"] for m in marks]
        ranges.append(f"{min(values):.2f} to {max(values):.2f}")
    top = para(
        top,
        f"Before encoding, video PSNR ranged from <b>{ranges[0]} dB</b> for the pan and "
        f"<b>{ranges[1]} dB</b> for Wan. Moving the stronger pattern can produce flicker. "
        "Root mean square (RMS) measures the frame-to-frame change in marked minus unmarked decoded luma at fixed "
        "pixels, in 8-bit levels. It includes encoder effects. No viewer study measured visibility.",
    )
    top = para(
        top + 8,
        "Growth compares median marked MP4 size in decimal kB with the "
        "same source unmarked at the same CRF. RMS also uses the median. CRF 0 had no "
        "matching control. Other footage may behave differently.",
    )
    top = para(
        top + 8,
        "<b>Trust limit.</b> Anyone can copy or fabricate an unsigned BP1 claim. A null "
        "result is inconclusive. A read cannot establish authorship or compliance.",
    )
    top = para(
        top + 9,
        f"Video study revision    {clips['commit']}",
        size=8.7,
        lead=12.1,
        color=MUTED,
    )
    finish(
        3,
        top,
        "clips.json    /    expected.json    /    video-results.json    /    video-edits.json",
    )


def main():
    global pdf
    check_evidence()
    PDF.parent.mkdir(parents=True, exist_ok=True)
    date = datetime.fromisoformat(
        replay[1]["record"]["timestamp"].replace("Z", "+00:00")
    )
    os.environ["SOURCE_DATE_EPOCH"] = str(int(date.timestamp()))
    rl_config.useA85 = False
    for name, filename in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(FONTS / filename)))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold")
    pdf = Canvas(str(PDF), pagesize=letter, invariant=1, pageCompression=1)
    pdf.setTitle("BP1 v2 in ComfyUI VAE Decode | Technical addendum")
    pdf.setAuthor("VAE provenance proposal")
    pdf.setSubject("Matched still and video measurements for one lighthouse scene")
    pdf.setCreator("BP1 v2 evidence generator")
    pdf.setProducer("ReportLab")
    for draw_page in (image_results, codec, video_results):
        draw_page()
    pdf.save()
    doc = PdfReader(PDF)
    assert len(doc.pages) == len(doc.outline) == 3
    for n, page in enumerate(doc.pages, 1):
        assert f"{n} / 3" in page.extract_text()
    assert clips["commit"] in doc.pages[2].extract_text()


if __name__ == "__main__":
    main()
