# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab==5.2.0", "pypdf==7.4.2", "pillow==13.0.0"]
# ///
"""Rebuild the decoder study with uv run evidence/scripts/whitepaper.py."""

import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles

import reportlab
from PIL import Image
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
OUTPUT = BASE / "output"
PDF = OUTPUT / "pdf" / "technical-whitepaper.pdf"
BENCH = json.loads((OUTPUT / "data" / "benchmark.json").read_text(encoding="utf-8"))
BLIND = json.loads((BASE / "blind" / "results.json").read_text(encoding="utf-8"))
VIDEO = json.loads((OUTPUT / "data" / "video.json").read_text(encoding="utf-8"))
WAN = json.loads((OUTPUT / "data" / "wan-video.json").read_text(encoding="utf-8"))
EXPORTS = [
    json.loads((OUTPUT / "data" / name).read_text(encoding="utf-8"))
    for name in ("export.json", "upscale.json")
]
RESULTS = BENCH["results"]
SAMPLE = RESULTS[1]
CLAIM = SAMPLE["on_claim"]
EDIT_ROWS = BLIND["rows"]
VIDEO_ROWS = VIDEO["trials"]
IMAGES = [OUTPUT / "images" / f"1000-{mode}.png" for mode in ("off", "on")]
W, H = letter
M = 44
R = W - M
SPAN = R - M
INK, BODY, MUTED = "#132D3C", "#213944", "#425D6B"
TEAL, PALE, RULE = "#006A65", "#EEF5F4", "#C3D2D6"
RUST, WHITE = "#9C3D1B", "#FFFFFF"
FONTS = Path(reportlab.__file__).parent / "fonts"


def check_evidence():
    # This commentary interprets a specific experiment. Revisit it if the inputs change.
    assert BENCH["commit"] == "d4fa1d7c6a0a9b335161e668d74e57381a40f941"
    assert BENCH["trials"] == 20
    assert [r["size"] for r in RESULTS] == BLIND["size_order_px"] == [704, 1000, 1416]
    assert [len(r["crops"]) for r in RESULTS] == [6, 12, 18]
    for row in RESULTS:
        assert row["off_claim"] is None and row["on_claim"]
        assert all(c["exact"] and c["control_clear"] for c in row["crops"])
        assert len(row["on_ms"]) == len(row["off_ms"]) == BENCH["trials"]
        assert math.isclose(median(row["on_ms"]), row["on_median"])
        assert math.isclose(median(row["off_ms"]), row["off_median"])
        assert math.isclose(median(deltas(row)), row["paired_delta_median"])
        assert math.isclose(10 * math.log10(255**2 / row["mse"]), row["psnr_db"])
    assert len(EDIT_ROWS) == 34
    for mode, count in (("default", 75), ("recover", 79)):
        observed = Counter("".join(row[mode][f] for row in EDIT_ROWS for f in ("off", "on")))
        assert observed == Counter(E=count, M=102 - count, N=102)
        assert observed == Counter(BLIND["counts_excluding_originals"][mode])
    assert [v["name"] for v in VIDEO_ROWS] == [
        "off-18.mp4",
        "on-0.mp4",
        "on-18.mp4",
        "on-23.mp4",
        "on-28.mp4",
    ]
    assert [v["undetected"] for v in VIDEO_ROWS] == [24, 0, 0, 18, 23]
    assert WAN["commit"] == "6c22754a4c380a6cb99f9136d3c3ad9268c4dc04"
    assert WAN["input_video"] == "off-18.mp4" and WAN["latent_shape"] == [1, 16, 5, 50, 88]
    assert [row["undetected"] for row in WAN["trials"]] == [17, 0, 0, 16, 17]
    assert all(r["action"] == "altered" for r in WAN["records"])
    for clip, frames in ((VIDEO, 24), (WAN, 17)):
        expected = [r["uid"] for r in clip["records"]]
        assert len(set(expected)) == clip["frames"] == frames
        assert [v["crf"] for v in clip["trials"]] == [18, 0, 18, 23, 28]
        for i, row in enumerate(clip["trials"]):
            assert row["codec"] == "h264" and row["incorrect"] == 0
            ids = row["decoded_ids"]
            assert len(ids) == len(expected)
            assert all(uid is None or uid == expected[j] for j, uid in enumerate(ids))
            assert ids.count(None) == row["undetected"]
            assert row["exact_matches"] == (frames - ids.count(None) if i else frames)
    for test, method in zip(EXPORTS, ("bicubic", "4x_foolhardy_Remacri.pth")):
        assert test["commit"] == WAN["commit"] and test["disable_metadata"]
        assert test["latent_sha256"] == BENCH["source"]["latents"]["1000"]["sha256"]
        assert method in test["resample"] and len(test["runs"]) == 2
        assert len({run["on"]["original"]["uid"] for run in test["runs"]}) == 2
        for run in test["runs"]:
            for flag in ("on", "off"):
                arm = run[flag]
                assert bool(arm["original"]) == (flag == "on")
                assert arm["after_resize"] is None and arm["export_pixels_identical"]
                assert arm["original"] == arm["save"] == arm["preview"]


def deltas(row):
    return [on - off for on, off in zip(row["on_ms"], row["off_ms"])]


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
    text(R, 31, "TECHNICAL WHITEPAPER     /     29 DEC 2026", 8.7, MUTED, align="right")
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
    text(R, 750.5, f"{n} / 7", 8.5, MUTED, "VeraBold", "right")
    pdf.showPage()


def table(y, headers, widths, rows, *, first_left=1, height=23, size=9.65):
    assert sum(widths) == SPAN
    rect(M, y, SPAN, height, PALE)
    for index, row in enumerate([headers, *rows]):
        assert len(row) == len(widths)
        left = M
        for i, (value, width) in enumerate(zip(row, widths)):
            font, pt, color = ("VeraBold", 8.35, TEAL) if not index else ("Vera", size, BODY)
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


def summary():
    y = begin(
        1,
        "Decoder study",
        "Pixel provenance in VAE Decode",
        "The experimental BP1 watermark survived PNG export and all 36 unscaled crops "
        "in this study. The same reader lost records after some common edits and at higher "
        "video compression settings.",
    )
    y += 15
    for i, (label, result) in enumerate(
        (("Provenance off", "No record detected"), ("Provenance on", "Record recovered"))
    ):
        x = M + 270 * i
        text(x, y, label, 10, TEAL if i else INK, "VeraBold")
        text(x + 254, y + 1, result, 8.65, MUTED, align="right")
        pdf.drawImage(str(IMAGES[i]), x, H - y - 18 - 254, width=254, height=254)
    y = para(
        y + 280,
        "Figure 1. Two 1,000 × 1,000 PNGs from the same Stable Diffusion 1.5 latent. "
        "A faint vertical pattern is visible in the marked sky. Both images retain the original RGB samples in this PDF.",
        size=9.15,
        lead=12.5,
        color=MUTED,
    )
    y += 13
    line(M, y, R)
    for x, value, label in [
        (M, f"{SAMPLE['psnr_db']:.2f} dB", "RGB PSNR at 1 megapixel"),
        (M + 174, f"+{SAMPLE['paired_delta_median']:.2f} ms", "Median added decode time"),
        (M + 357, "79 / 102", "Edited images read with recovery"),
    ]:
        text(x, y + 8, value, 22.5, INK, "Times-Bold")
        text(x, y + 36, label, 8.9, MUTED)
    y += 58
    line(M, y, R)
    y = para(
        y + 13,
        "<b>What the experiment covers.</b> One generated lighthouse scene, three related resolutions, "
        "20 timing pairs per resolution on an RTX 4090 and a two-second camera pan. "
        "Page 7 reports separate tests with the Wan 2.1 temporal VAE and PNG export repair. "
        "These observations cannot predict recovery across other subjects, models or devices.",
    )
    y = para(
        y + 9,
        "<b>What a read means.</b> Anyone can write or copy the public record. No signature binds "
        "the provider or the claim to the file. A missing record is inconclusive. Treat BP1 as a "
        "disclosure experiment, with no claim of legal compliance.",
    )
    finish(
        1,
        y,
        "Paired PNGs at 1,000 px    /    benchmark.json    /    results.json    /    video.json",
    )


def encoding():
    y = begin(
        2,
        "Encoder design",
        "How BP1 marks an image",
        "BP1 repeats a 40 × 40 grid of bits every 320 pixels along each axis. Each complete "
        "8 × 8 block carries one bit in a low-frequency luminance coefficient.",
    )
    y = heading(y + 17, "A fixed 184-byte record", "All integer fields use big-endian order")
    y = table(
        y,
        ["OFFSET", "BYTES", "CONTENTS"],
        [75, 60, 389],
        [
            ["0-27", "28", "BP1, flags, Unix seconds, UUIDv4 and four label lengths"],
            ["28-139", "112", "Provider, system, version and model ID, then zero padding"],
            ["140-143", "4", "CRC-32 over the first 140 bytes"],
            ["144-183", "40", "Reed-Solomon parity over the first 144 bytes"],
        ],
        first_left=3,
        height=21,
        size=9.75,
    )
    y = para(
        y + 9,
        "The three-byte tag precedes a flag byte, four timestamp bytes, 16 UUID bytes and four "
        "one-byte lengths. Bit 0 is set for alterations. Bit 1 flags an assistive system. The four "
        "NFC-normalized UTF-8 labels share a 111-byte limit.",
    )
    y = para(
        y + 8,
        "A public permutation places 128 synchronization bits and 1,472 payload bits. "
        "Use the stable sort indices of 1,600 little-endian 32-bit words from SHAKE256 of <b>BP1/order</b>. Set all cells "
        "to the 200-byte <b>BP1/mask</b> SHAKE256 stream, then XOR the record into the last 1,472 "
        "permuted cells. Both bit streams start at the most significant bit of each byte.",
    )
    y = heading(y + 16, "The shift applied to each RGB channel")
    y += 2
    basis = (12, 5, -5, -12, -12, -5, 5, 12)
    for i, weight in enumerate(basis):
        x = M + i * 24
        h = abs(weight) * 1.25
        rect(x, y + 16 - max(0, weight) * 1.25, 21, h, TEAL if weight > 0 else RUST)
        text(x + 10.5, y + 35, str(weight), 8.8, INK, "VeraBold", "center")
    line(M, y + 16, M + 189)
    end = para(
        y,
        "Each block row uses the same eight weights <b>w</b>, an integer approximation "
        "of the horizontal frequency-2 cosine basis. Its squared norm over all 64 pixels is 5,408.",
        x=M + 206,
        width=SPAN - 206,
        size=10,
        lead=13.5,
    )
    y = max(y + 46, end) + 12
    rect(M, y, SPAN, 72, PALE)
    formulas = [
        "Y[x,y] = floor((77 R + 150 G + 29 B + 128) / 256)",
        "P      = sum over x,y of w[x] * Y[x,y]",
        "d      = ((1471 * bit - P + 1471) mod 2942) - 1471",
        "s[x]   = round(w[x] * d / 5408)",
    ]
    for i, formula in enumerate(formulas):
        text(M + 12, y + 6 + i * 15, formula, 10.15, INK, "Courier-Bold")
    y = para(
        y + 84,
        "Add s[x] equally to red, green and blue, rounding ties away from zero and clipping to "
        "0-255. Recompute the projection and stop when |d| is at most 300, with a limit of six passes. "
        "If |d| is at least 735 on pass four, switch to the adjacent target of the same bit value. "
        "This gives saturated blocks room to move in the opposite direction.",
    )
    y = para(
        y + 8,
        "The native Blood library exports two C functions for marking and reading. "
        "The fork uses NumPy for the same integer operations on platforms without a bundled binary.",
    )
    finish(2, y, "payload.py    /    watermark.py    /    lib.blood    /    portable.py")


def reading():
    y = begin(
        3,
        "Reader and node behavior",
        "What the reader can recover",
        "The reader works from decoded RGB samples alone. It returns a full record or a "
        "null result for each frame. A checksum can detect damage, but anyone can recreate it.",
    )
    y = heading(y + 17, "From block votes to a candidate record")
    y = para(
        y,
        "<b>Combine repeats.</b> For each projection P, compute the distance to the nearest "
        "multiple of 2,942 and subtract 735. Add the scores of all blocks in the same grid cell. "
        "A positive sum means one. Undo the mask and read the cells in permutation order.",
    )
    y = para(
        y + 8,
        "<b>Check the record.</b> Reject candidates with more than 30 mismatches among the 128 "
        "synchronization bits. Correct the packet using Reed-Solomon and validate its checksum, tag, "
        "padding and fields. If decoding fails, retry with 12, 24 and 36 uncertain bytes marked as "
        "erasures. Each byte’s weakest absolute bit score sets its confidence.",
    )
    y = para(
        y + 8,
        "<b>Locate a shifted grid.</b> If the aligned read fails, search all 64 block offsets "
        "on up to 640 × 640 pixels at the upper left. Circular correlation with the synchronization "
        "pattern identifies one grid shift per offset. Retry the full image on the eight strongest "
        "candidates that score at least 67.",
    )
    y = para(
        y + 8,
        "<b>Optional recovery.</b> For images up to 8 megapixels, try unsharp masking at 150% "
        "and 40% with a one-pixel radius. Then try Lanczos scales of 2, 4/3, 1.25, 0.5, 2/3 and 0.8 "
        "on the original. These retries skip crop search and limit each result to 8 megapixels.",
    )
    y = heading(y + 16, "Example recovered from the marked PNG", "Unsigned    /    1,000 px")
    y = table(
        y,
        ["FIELD", "DECODED VALUE"],
        [147, 377],
        [
            ["Provider", CLAIM["provider"]],
            ["System and version", f"{CLAIM['system']} {CLAIM['version']}"],
            ["Model ID", CLAIM["model_id"]],
            ["Content UUID", CLAIM["uid"]],
            ["UTC timestamp", CLAIM["timestamp"]],
            [
                "Action / assistive flag",
                f"{CLAIM['action']}    /    {str(CLAIM['assistive']).lower()}",
            ],
        ],
        first_left=2,
        height=19.5,
        size=9.7,
    )
    y = para(
        y + 13,
        "<b>Operator input matters.</b> Each new frame gets a random content UUID and the "
        "current UTC time. A cached image retains its existing record. Without settings the fork "
        "assumes ComfyUI as provider and system, the backend version, an unspecified model, creation "
        "and a false assistive flag. The VAE cannot infer who ran the system or whether the input "
        "was edited. Exclude personal data.",
    )
    finish(3, y, "Read Image Provenance    /    watermark.py    /    benchmark.json")


def benchmark():
    y = begin(
        4,
        "Paired measurements",
        "Decode time and pixel changes",
        "The timed operation was a standard VAE Decode call, including CPU watermarking "
        "and immediate readback when enabled. Sampling, file output and later recovery "
        "were outside the timer.",
    )
    y = heading(y + 15, "Median decode times", f"{BENCH['gpu']}    /    20 pairs per size")
    timings, fidelity = [], []
    for row in RESULTS:
        lo, _, hi = quantiles(deltas(row), n=4, method="inclusive")
        size = f"{row['size']:,} px"
        timings.append(
            [
                size,
                f"{row['off_median']:.2f}",
                f"{row['on_median']:.2f}",
                f"+{row['paired_delta_median']:.2f}",
                f"{lo:.2f} - {hi:.2f}",
            ]
        )
        fidelity.append(
            [
                size,
                f"{row['psnr_db']:.2f} dB",
                str(row["max_delta"]),
                f"{row['changed_pixels'] / row['size'] ** 2:.1%}",
                f"{len(row['crops'])} / {len(row['crops'])}",
            ]
        )
    y = table(
        y,
        ["SIDE", "OFF (ms)", "ON (ms)", "ADDED (ms)", "ADDED, P25-P75 (ms)"],
        [79, 83, 83, 106, 173],
        timings,
        height=22,
        size=10.2,
    )
    y = para(
        y + 8,
        "Three warm-up calls per mode preceded each run. The test alternated which mode ran first "
        "and synchronized CUDA before and after each call. Added time uses the median of the paired "
        "differences. The last column gives their 25th and 75th percentiles.",
        size=10.1,
        lead=14,
    )
    y = heading(y + 15, "Saved RGB pixels", "8-bit PNGs with metadata disabled")
    y = table(
        y,
        ["SIDE", "PSNR", "MAX. SHIFT", "PIXELS CHANGED", "CROPS READ"],
        [79, 89, 101, 146, 109],
        fidelity,
        height=22,
        size=10.2,
    )
    y = para(
        y + 8,
        "Peak signal-to-noise ratio uses 10 log10(255² / MSE) over all RGB samples. The maximum "
        "shift measures one channel. A pixel counts as changed if any channel differs. At each size, "
        "two decodes with embedding off matched exactly. Embedding the recovered record in the unmarked PNG "
        "reproduced the marked PNG pixel for pixel.",
        size=10.1,
        lead=14,
    )
    y = para(
        y + 8,
        "<b>Crop controls.</b> Each smaller square of side 500, 704 or 1,000 px was cut from all "
        "four corners, the center and one offset position without resizing. Every marked crop "
        "matched its full original claim. All 36 control crops and all three original controls "
        "returned null.",
        size=10.1,
        lead=14,
    )
    y = heading(y + 15, "How the three inputs were made")
    y = para(
        y,
        "Stable Diffusion 1.5 used seed 431220, DPM++ 2M, Karras scheduling and CFG 7. "
        "The 704 px source used 30 steps at full denoise. Bislerp upscaling and refinement produced "
        "1,000 px in 18 steps at 0.29, then 1,416 px in 16 steps at 0.24. Each pair used the same "
        "saved latent, with its digest checked before and after decoding.",
        size=10.1,
        lead=14,
    )
    y = para(
        y + 10,
        f"Python {BENCH['python']}   /   PyTorch {BENCH['torch']}   /   Windows x64   /   Blood 0.0.26 native library",
        size=9.15,
        lead=12.5,
        color=MUTED,
    )
    finish(4, y, "generate.py    /    measure.py    /    benchmark.json")


def symbol(x, y, state):
    if state == "E":
        rect(x - 3, y - 3, 6, 6, TEAL)
    elif state == "R":
        pdf.setLineWidth(1.45)
        pdf.setStrokeColor(HexColor(TEAL))
        pdf.circle(x, H - y, 3, fill=0, stroke=1)
    elif state == "M":
        pdf.setLineWidth(1.35)
        pdf.setStrokeColor(HexColor(RUST))
        for sign in (-1, 1):
            pdf.line(x - 2.6, H - y + sign * 2.6, x + 2.6, H - y - sign * 2.6)
    elif state == "N":
        line(x - 3, y, x + 3, MUTED, 1.35)
    else:
        raise ValueError(state)


def edit_name(row):
    name, value = row["edit"], row["value"]
    if name == "Mono grain sigma":
        return f"Monochrome grain, standard deviation {value}"
    if name == "Unsharp mask (radius, %, threshold)":
        return f"Unsharp mask, radius {value[0]} / {value[1]}% / threshold {value[2]}"
    if name == "Lanczos down then up %":
        return f"Resize to {value}%, then restore original dimensions"
    if name == "Lanczos down only %":
        return f"Resize to {value}% and keep the smaller size"
    if name == "Center crop retained %, restored":
        return f"Center crop to {value}% of each side, then restore size"
    if name == "Autocontrast cutoff %":
        return f"Autocontrast, {value}% cutoff"
    if name in {"Warm RGB gains", "Cool RGB gains", "Duotone"}:
        return name + "    " + " / ".join(map(str, value))
    return name if value is None else f"{name} {value}"


def blind():
    y = begin(
        5,
        "Blind edit test",
        "Which edits preserved the record?",
        "The default reader recovered 75 of 102 marked samples. Optional recovery added "
        "four exact matches. Neither mode returned a wrong record or a claim on any of the "
        "102 edited controls.",
    )
    y += 12
    for dx, state, label in [
        (6, "E", "Exact by default"),
        (159, "R", "Exact only with recovery"),
        (363, "M", "Missing in both modes"),
    ]:
        symbol(M + dx, y + 5.3, state)
        text(M + dx + 10, y, label, 8.65, INK, "VeraBold")
    y += 19
    rect(M, y, SPAN, 17, PALE)
    text(M + 6, y + 3.2, "EDIT APPLIED TO THE ORIGINAL PNG PAIR", 8.25, TEAL, "VeraBold")
    centers = (410, 473, 536)
    for x, side in zip(centers, BLIND["size_order_px"]):
        text(x, y + 3.2, f"{side:,} PX", 8.25, TEAL, "VeraBold", "center")
    y += 17
    pitch = 11.65
    for i, row in enumerate(EDIT_ROWS):
        if i in {1, 6, 10, 17, 20, 23, 29, 33}:
            line(M, y - 0.15, R, weight=0.45)
        end = text(M + 6, y + 0.55, edit_name(row), 8.85)
        assert end < centers[0] - 31
        for x, normal, extra in zip(centers, row["default"]["on"], row["recover"]["on"]):
            assert normal != "E" or extra == "E"
            symbol(x, y + pitch / 2, "R" if normal == "M" and extra == "E" else normal)
        y += pitch
    rect(M, y, SPAN, 19, PALE)
    text(
        M + 6, y + 4, "EXACT OUT OF 34    /    DEFAULT, THEN WITH RECOVERY", 8.15, TEAL, "VeraBold"
    )
    for i, x in enumerate(centers):
        a, b = [
            sum(row[mode]["on"][i] == "E" for row in EDIT_ROWS) for mode in ("default", "recover")
        ]
        text(x, y + 3.3, f"{a} / {b}", 8.7, TEAL, "VeraBold", "center")
    y = para(
        y + 26,
        "Each edit started from the original pair. The reader received only a fresh RGB PNG "
        "without metadata, including after JPEG or WebP conversion. An exact match required every "
        "field. Resizing used Lanczos. Grain used a single noise field per size, shared across RGB "
        "channels. The mixed export combined saturation, contrast, sharpening and JPEG quality 85. "
        "These correlated cases cannot establish a population error rate.",
        size=9.35,
        lead=12.65,
        color=MUTED,
    )
    finish(5, y, "Blind evaluation    /    evaluate.py    /    results.json")


def frame_chart(y, clip):
    label_x = M + 105
    frames = clip["frames"]
    pitch = 317.4 / (frames - 1)
    rect(M, y, SPAN, 20, PALE)
    text(M + 6, y + 4, "MODE / CRF", 8.6, TEAL, "VeraBold")
    for j in sorted({0, *range(3, frames, 4), frames - 1}):
        if frames - 2 == j:
            continue
        text(label_x + j * pitch, y + 4, str(j + 1), 8.6, TEAL, "VeraBold", "center")
    text(R - 7, y + 4, "EXACT", 8.6, TEAL, "VeraBold", "right")
    y += 20
    for i, row in enumerate(clip["trials"]):
        text(M + 6, y + 5, f"{'On' if i else 'Off'}    /    {row['crf']}", 9.4, INK, "VeraBold")
        for j, uid in enumerate(row["decoded_ids"]):
            symbol(label_x + j * pitch, y + 10.7, "N" if not i else "E" if uid else "M")
        value = f"{row['exact_matches']} / {frames}" if i else "Control"
        text(R - 7, y + 5, value, 9.3, BODY, align="right")
        y += 21
        line(M, y, R, weight=0.45)
    for dx, state, label in [
        (6, "E", "Full record matched"),
        (170, "M", "Missing record"),
        (315, "N", "Unmarked frame returned null"),
    ]:
        symbol(M + dx, y + 15.4, state)
        text(M + dx + 10, y + 10, label, 8.65, INK)
    return y + 33


def video():
    y = begin(
        6,
        "Video and integration",
        "Compression changes the result",
        "All 24 marked frames were readable at H.264 CRF 18. At CRF 23, six survived. "
        "At CRF 28, only the first frame did. No frame returned a different claim.",
    )
    y = heading(
        y + 17,
        "Frame-by-frame extraction",
        "1,024 × 576    /    12 fps    /    H.264    /    4:2:0",
    )
    y = frame_chart(y, VIDEO)
    y = para(
        y,
        "The test moved a 128 × 72 window across the 177 × 177 latent by one column "
        "per frame. Standard VAE Decode processed groups of three. All 24 marked frames had distinct "
        "UUIDs before export. ComfyUI encoded each sequence as 8-bit H.264 in MP4. PyAV decoded it "
        "to RGB for comparison with the corresponding pre-export record.",
    )
    y = para(
        y + 8,
        "The animation is a pan across a still scene. The test used no temporal diffusion "
        "model, shared video identifier or audio. One two-second sequence cannot establish a safe "
        "constant rate factor (CRF) for other footage.",
    )
    y = heading(y + 17, "Implications for the decoder")
    y = para(
        y,
        "<b>Pixel precision.</b> In the tested fork, both regular and tiled VAE Decode enable "
        "embedding by default, after frame assembly. Each eligible frame passes through 8-bit RGB "
        "on CPU and returns as float32 on the original device. Alpha retains its quantized value. "
        "Disable embedding to preserve the original precision for subsequent processing.",
    )
    y = para(
        y + 8,
        "<b>Coverage.</b> The decoder warns and skips small or unsupported frames. BP1 requires "
        "RGB or RGBA with at least 320 pixels on each side. Workflows that call a VAE directly can "
        "bypass the node. Test the final encoded file after resizing, compositing or compression. "
        "The supplemental PNG repair test on page 7 used a later revision.",
    )
    y = para(
        y + 8,
        "<b>Before deployment.</b> Evaluate diverse images and real video, including flat skies, "
        "text and faces. Test unmarked controls, copied records and forged labels. For authoritative "
        "attribution, bind trusted generation data to the final asset with a verifiable signature.",
    )
    y = para(
        y + 11,
        f"Decoder study revision    {BENCH['commit']}",
        size=8.75,
        lead=12,
        color=MUTED,
    )
    finish(
        6,
        y,
        "video.py    /    video.json    /    Paired H.264 exports    /    Decoder implementation",
    )


def supplemental():
    y = begin(
        7,
        "Supplemental tests",
        "Temporal decoding and PNG repair",
        "A later revision tested the same lighthouse scene in two more workflows. These "
        "results are separate from the decoder timings and edit tests on pages 4 and 5.",
    )
    y = heading(
        y + 15, "Wan 2.1 temporal VAE", "704 × 400    /    12 fps    /    H.264    /    4:2:0"
    )
    y = frame_chart(y, WAN)
    y = para(
        y,
        "The first 17 frames of the unmarked CRF 18 pan were resized and encoded together "
        "with the Wan 2.1 VAE. The same five-dimensional latent fed both decodes. Each marked frame "
        "received a unique UUID and the action <b>altered</b>. This tests temporal re-encoding of an "
        "existing clip. The source scene still came from Stable Diffusion 1.5.",
    )
    y = para(
        y + 7,
        "Every marked frame matched at CRF 0 and 18. Only frame 1 matched at CRF 23. "
        "None matched at CRF 28. All 17 control frames returned null. No read yielded an incorrect record.",
    )
    y = heading(y + 15, "PNG export after 4× upscaling", "Two graph runs per method")
    rows = []
    for test, method in zip(EXPORTS, ("Bicubic", "Remacri 4×")):
        matches = [
            sum(run["on"][key] == run["on"]["original"] for run in test["runs"])
            for key in ("after_resize", "save", "preview")
        ]
        rows.append([method, *(f"{n} / 2" for n in matches)])
    y = table(
        y,
        ["METHOD", "BEFORE EXPORT", "SAVE IMAGE", "PREVIEW IMAGE"],
        [128, 130, 126, 140],
        rows,
        height=21,
    )
    y = para(
        y + 9,
        "The graph reduced each 1,000 px image to 250 px by area averaging and restored it "
        "to 1,000 px. The reader found no record in any resized image. On permitted graph paths, "
        "Save Image and Preview Image could reuse the cached upstream record and embed it again. "
        "Both PNGs matched the full original record on all four marked runs.",
    )
    y = para(
        y + 7,
        "Metadata was disabled. Saved and previewed pixels matched in each pair. All four "
        "unmarked runs stayed clear. The repair depends on an allowed path and an available cached "
        "record. It cannot recover a lost claim from an arbitrary external file. This revision "
        "has no geofence and does not authenticate the claimed provider.",
    )
    y = para(
        y + 10, f"Supplemental test revision    {WAN['commit']}", size=8.75, lead=12, color=MUTED
    )
    finish(
        7,
        y,
        "wan-video.json    /    export.json    /    upscale.json    /    wan_video.py    /    export_check.py",
    )


def verify():
    doc = PdfReader(PDF)
    assert len(doc.pages) == 7 and len(doc.outline) == 7
    text_content = "\n".join(page.extract_text() for page in doc.pages)
    for value in (
        CLAIM["uid"],
        CLAIM["timestamp"],
        BENCH["commit"],
        WAN["commit"],
        "79 / 102",
        "44.67 dB",
        "Remacri",
    ):
        assert value in text_content, value
    for n, page in enumerate(doc.pages, 1):
        assert f"{n} / 7" in page.extract_text()
    images = list(doc.pages[0]["/Resources"]["/XObject"].values())
    assert len(images) == len(IMAGES)
    for path in IMAGES:
        with Image.open(path) as img:
            assert any(image.get_object().get_data() == img.tobytes() for image in images)


if __name__ == "__main__":
    check_evidence()
    date = datetime.fromisoformat(CLAIM["timestamp"].replace("Z", "+00:00"))
    os.environ["SOURCE_DATE_EPOCH"] = str(int(date.timestamp()))
    rl_config.useA85 = False
    for name, filename in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(FONTS / filename)))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold")
    PDF.parent.mkdir(exist_ok=True, parents=True)
    pdf = Canvas(str(PDF), pagesize=letter, invariant=1, pageCompression=1)
    pdf.setTitle("Pixel provenance in ComfyUI VAE Decode")
    pdf.setAuthor("VAE provenance proposal")
    pdf.setSubject("BP1 watermark design and decoder measurements")
    pdf.setCreator("Technical whitepaper generator")
    pdf.setProducer("ReportLab")
    for draw_page in (summary, encoding, reading, benchmark, blind, video, supplemental):
        draw_page()
    pdf.save()
    verify()
