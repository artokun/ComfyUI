# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.6.0", "reportlab==5.2.0", "pypdf==7.4.2", "pillow==13.0.0"]
# ///
"""Render one model's comparison from existing PNGs and metrics using Poppler."""

import argparse
import json
import math
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import reportlab
from PIL import Image
from pypdf import PdfReader
from quality import BODY, BOX, INK, MUTED, RULE, SIDE, TEAL, V2, measure, read_png, sky
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

PAGE = 1308
LEFT, RIGHT = 54, PAGE - 54
FULL, TOP = 512, 160
CROPS = (LEFT, 462, 870)
CROP_TOP = 786


def load(slug):
    data = json.loads((V2 / "data" / f"{slug}.json").read_text(encoding="utf-8"))
    if data["model"] != slug or tuple(data["sky_box"]) != BOX:
        raise ValueError("Unexpected model or crop coordinates")
    frames = [
        read_png(V2 / "images" / f"{slug}-{suffix}.png", data["size"])[0]
        for suffix in ("off", "v1", "on")
    ]
    for version, marked in zip(("v1", "v2"), frames[1:], strict=True):
        stats, _ = measure(frames[0], marked)
        for field, value in stats.items():
            expected = data[version][field]
            if value != expected and (
                None in (value, expected) or not math.isclose(value, expected)
            ):
                raise ValueError(f"{version} {field} disagrees with supplied metrics")
    crops = [np.repeat(np.repeat(sky(frame), 2, axis=0), 2, axis=1) for frame in frames]
    return data, frames[0], crops


def draw(data, original, crops):
    for name, file in (("Vera", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
        pdfmetrics.registerFont(
            TTFont(name, str(Path(reportlab.__file__).parent / "fonts" / file))
        )
    rl_config.useA85 = False
    buffer = BytesIO()
    page = Canvas(buffer, pagesize=(PAGE / 2, PAGE / 2), invariant=1, pageCompression=1)
    model = f"{data['record']['system']} {data['record']['version']}"
    if data["model"] == "minimax-h3":
        model = data["record"]["system"]
    title = f"{model} watermark comparison"
    page.setTitle(title)
    page.setAuthor("ComfyUI VAE provenance proposal")
    page.scale(0.5, 0.5)

    def text(x, y, label, size=18, color=BODY, font="Vera", right=False):
        width = pdfmetrics.stringWidth(label, font, size)
        start = x - width if right else x
        if start < LEFT - 0.01 or start + width > RIGHT + 0.01:
            raise ValueError(f"Text outside report margins: {label}")
        page.setFillColor(HexColor(color))
        page.setFont(font, size)
        page.drawString(start, PAGE - y, label)

    def rule(y, x=LEFT):
        page.setStrokeColor(HexColor(RULE))
        page.setLineWidth(1)
        page.line(x, PAGE - y, RIGHT, PAGE - y)

    def panel(x, y, pixels, side):
        page.drawImage(
            ImageReader(Image.fromarray(pixels)), x, PAGE - y - side, side, side
        )

    size = data["size"]
    first, second = data["v1"], data["v2"]
    text(LEFT, 46, "COMFYUI    /    VAE DECODE", 17, TEAL, "Bold")
    text(
        RIGHT,
        46,
        f"AI-GENERATED    /    {size:,} × {size:,} PX    /    RGB PNG",
        16,
        MUTED,
        right=True,
    )
    rule(64)
    text(LEFT, 123, title, 52, INK, "Times-Bold")
    panel(LEFT, TOP, original, FULL)
    # A vector outline locates the sample on the overview without modifying its embedded RGB values.
    x, y, x2, y2 = BOX
    scale = FULL / size
    for color, weight in ((INK, 4), ("#FFFFFF", 2)):
        page.setStrokeColor(HexColor(color))
        page.setLineWidth(weight)
        page.rect(
            LEFT + x * scale,
            PAGE - TOP - y2 * scale,
            (x2 - x) * scale,
            (y2 - y) * scale,
            stroke=1,
            fill=0,
        )
    text(LEFT, 700, "Unmarked image", 17, INK, "Bold")
    text(
        LEFT + FULL,
        700,
        f"Box marks the {SIDE} × {SIDE} px sample",
        17,
        MUTED,
        right=True,
    )

    start = 618
    text(start, 181, "SKY PIXELS UNCHANGED", 17, TEAL, "Bold")
    text(
        start,
        252,
        f"{second['sky_unchanged_fraction']:.2%} with v2",
        67,
        INK,
        "Times-Bold",
    )
    text(
        start,
        293,
        f"v1 preserved {first['sky_unchanged_fraction']:.2%} of the same {SIDE**2:,} pixels.",
        21,
    )
    text(start, 357, "Measurement", 19, MUTED, "Bold")
    text(1086, 357, "v1", 19, MUTED, "Bold", right=True)
    text(RIGHT, 357, "v2", 19, TEAL, "Bold", right=True)
    rule(374, start)
    for i, (label, key, fmt) in enumerate(
        (
            ("Whole image PSNR", "psnr_db", "{:.2f} dB"),
            ("Sky PSNR", "sky_psnr_db", "{:.2f} dB"),
            ("Vertical stripe RMS", "stripe8_vertical_rms", "{:.4f}"),
            ("Largest sky channel change", "sky_max_channel_delta", "{} / 255"),
        )
    ):
        line = 413 + 50 * i
        text(start, line, label, 20)
        for column, row, color in ((1086, first, BODY), (RIGHT, second, TEAL)):
            value = row[key]
            text(
                column,
                line,
                fmt.format(value) if value is not None else "Exact",
                20,
                color,
                right=True,
            )
    rule(588, start)
    text(start, 624, "Higher PSNR means less RGB error. Lower stripe RMS means", 18)
    text(start, 652, "weaker vertical bands repeating every 8 pixels in the sky.", 18)
    text(start, 680, "A pixel is unchanged when all three RGB channels match.", 18)

    rule(723)
    for x, label, crop in zip(
        CROPS, ("Original", "Watermark v1", "Watermark v2"), crops, strict=True
    ):
        text(x, 765, label, 21, TEAL if label.endswith("v2") else INK, "Bold")
        panel(x, CROP_TOP, crop, SIDE * 2)
    text(
        LEFT,
        1210,
        "Each panel shows the same patch at 2× magnification. No smoothing or contrast enhancement was applied.",
        19,
        MUTED,
    )
    checks = data["crops"]
    if checks and len({row["side"] for row in checks}) == 1:
        n, edge = len(checks), checks[0]["side"]
        recovered = sum(row["exact"] for row in checks)
        clear = sum(row["control_clear"] for row in checks)
        text(LEFT, 1258, f"Separate {edge} × {edge} px crop test", 19, TEAL, "Bold")
        text(
            CROPS[1],
            1258,
            f"The v2 record matched in {recovered}/{n} crops. {clear}/{n} unmarked controls were clear.",
            19,
        )
    page.showPage()
    page.save()
    return buffer.getvalue()


def verify_and_render(pdf, original, crops):
    reader = PdfReader(BytesIO(pdf))
    if len(reader.pages) != 1:
        raise ValueError("Expected one comparison page")
    embedded = {
        obj.get_object().get_data()
        for obj in reader.pages[0]["/Resources"]["/XObject"].values()
    }
    if any(pixels.tobytes() not in embedded for pixels in [original, *crops]):
        raise ValueError("PDF image samples do not match the inputs")
    png = subprocess.check_output(
        ["pdftocairo", "-png", "-singlefile", "-r", "144", "-", "-"], input=pdf
    )
    with Image.open(BytesIO(png)) as page:
        if page.size != (PAGE, PAGE):
            raise ValueError("Unexpected raster dimensions")
        for x, expected in zip(CROPS, crops, strict=True):
            actual = page.crop((x, CROP_TOP, x + SIDE * 2, CROP_TOP + SIDE * 2))
            if not np.array_equal(actual, expected):
                raise ValueError(f"Rendered crop changed at x={x}")
    return png


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", nargs="?", default="krea2", choices=("krea2", "minimax-h3")
    )
    slug = parser.parse_args().model
    data, original, crops = load(slug)
    pdf = draw(data, original, crops)
    png = verify_and_render(pdf, original, crops)
    (V2 / "pdf" / f"{slug}-comparison.pdf").write_bytes(pdf)
    (V2 / f"{slug}-comparison.png").write_bytes(png)
