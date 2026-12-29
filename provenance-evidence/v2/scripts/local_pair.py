# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab==5.2.0", "pypdf==7.4.2", "pillow==13.0.0"]
# ///
"""Run with uv run scripts/local_pair.py krea2 and Poppler's pdftoppm on PATH."""

import json
import sys
import math
import os
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median

import reportlab
from PIL import Image, ImageChops
from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUTPUT = Path(__file__).resolve().parents[1] / "output"
SLUG = sys.argv[1]
assert SLUG in ("krea2", "minimax-h3")
PDF = OUTPUT / "pdf" / f"{SLUG}-pair.pdf"
WIDTH, HEIGHT = landscape(letter)
LEFT, RIGHT = 32, 406
SIDE = WIDTH - RIGHT - LEFT
INK, BODY, MUTED = "#132D3C", "#213944", "#425D6B"
TEAL, RULE = "#006A65", "#C3D2D6"
FONT_DIR = Path(reportlab.__file__).parent / "fonts"


def inputs():
    meta = json.loads((OUTPUT / "data" / f"{SLUG}.json").read_text())
    root = OUTPUT.parent / "models"
    data = json.loads(
        (
            root / ("timing" if SLUG == "krea2" else "h3-timing") / "benchmark.json"
        ).read_text()
    )
    row = dict(
        data,
        on_claim=meta["record"],
        psnr_db=meta["v2"]["psnr_db"],
        sky=meta["v2"]["sky_unchanged_fraction"],
    )
    paths = [OUTPUT / "images" / f"{SLUG}-{suffix}.png" for suffix in ("off", "on")]
    assert (
        data["identical_to_original"] and data["on_claim"] and data["off_claim"] is None
    )
    assert len(row["on_ms"]) == len(row["off_ms"]) == data["trials"] == 20
    for state in ("off", "on"):
        assert median(row[state + "_ms"]) == row[state + "_median"]
    paired = [on - off for on, off in zip(row["on_ms"], row["off_ms"])]
    assert math.isclose(median(paired), row["paired_delta_median"])
    with Image.open(paths[0]) as a, Image.open(paths[1]) as b:
        assert (
            a.size == b.size == (data["size"], data["size"])
            and a.mode == b.mode == "RGB"
        )
        diff = ImageChops.difference(a, b)
        row["max_delta"] = max(hi for _, hi in diff.getextrema())
        mse = sum((i % 256) ** 2 * n for i, n in enumerate(diff.histogram())) / (
            3 * a.width * a.height
        )
        assert math.isclose(10 * math.log10(255**2 / mse), row["psnr_db"])
    return data, row, paths


def draw(data, row, paths):
    claim = row["on_claim"]
    date = datetime.fromisoformat(claim["timestamp"].replace("Z", "+00:00"))
    os.environ["SOURCE_DATE_EPOCH"] = str(int(date.timestamp()))
    for name, file in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
    PDF.parent.mkdir(parents=True, exist_ok=True)
    rl_config.useA85 = False
    page = Canvas(str(PDF), pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1)
    page.setTitle("ComfyUI VAE Decode | One image, with and without a watermark")
    page.setAuthor("VAE provenance proposal")
    page.setSubject(
        "Matched PNG exports and the unsigned record recovered from the marked image"
    )

    def text(x, top, value, size=9.4, color=BODY, font="Vera", right=False):
        width = pdfmetrics.stringWidth(value, font, size)
        start = x - width if right else x
        assert start >= LEFT - 0.01 and start + width <= WIDTH - LEFT + 0.01, value
        page.setFont(font, size)
        page.setFillColor(HexColor(color))
        page.drawString(start, HEIGHT - top, value)
        return start + width

    def line(x, y, width):
        page.setStrokeColor(HexColor(RULE))
        page.setLineWidth(0.65)
        page.line(x, HEIGHT - y, x + width, HEIGHT - y)

    page.setFillColor(HexColor(TEAL))
    page.rect(LEFT, HEIGHT - 29, 4, 12, stroke=0, fill=1)
    text(LEFT + 12, 27, "COMFYUI    /    VAE DECODE", 9, INK, "VeraBold")
    text(
        WIDTH - LEFT,
        27,
        f"SEED {data['seed']}    /    {row['size']:,} × {row['size']:,} PX    /    RGB PNG",
        8.5,
        MUTED,
        right=True,
    )
    line(LEFT, 37, WIDTH - 2 * LEFT)
    text(
        LEFT,
        68,
        f"{data['model']}   /   Texture-aware watermark",
        26,
        INK,
        "Times-Bold",
    )
    for x, path, state, message in (
        (LEFT, paths[0], "Off", "No pixel record detected"),
        (RIGHT, paths[1], "On", "Pixel record recovered"),
    ):
        text(
            x,
            91,
            f"Provenance {state.lower()}",
            11,
            INK if state == "Off" else TEAL,
            "VeraBold",
        )
        text(x + SIDE, 91, message, 9.4, MUTED, right=True)
        page.drawImage(str(path), x, HEIGHT - 100 - SIDE, width=SIDE, height=SIDE)

    text(LEFT, 477, "MEASURED DIFFERENCES", 9.3, TEAL, "VeraBold")
    text(RIGHT, 477, "DECODED PIXEL RECORD", 9.3, TEAL, "VeraBold")
    text(RIGHT + SIDE, 477, "Unsigned", 9.3, MUTED, right=True)
    line(LEFT, 485, SIDE)
    line(RIGHT, 485, SIDE)

    for x, number, label in (
        (LEFT, f"{row['psnr_db']:.2f} dB", "RGB PSNR"),
        (LEFT + 111, f"{row['max_delta']} / 255", "Max. channel change"),
        (LEFT + 240, f"+{row['paired_delta_median']:.2f} ms", "Median added time"),
    ):
        text(x, 508, number, 20, INK, "Times-Bold")
        text(x, 523, label, 8.8, MUTED)

    text(LEFT, 546, f"{row['sky']:.2%} of the 192 × 192 sky sample was unchanged.")
    text(
        LEFT,
        562,
        f"Median decode time was {row['off_median']:.2f} ms off and {row['on_median']:.2f} ms on.",
    )
    text(
        LEFT,
        578,
        f"{data['trials']} paired trials used the same latent on an {data['gpu']}.",
        color=MUTED,
    )

    fields = [
        ("Provider", claim["provider"]),
        ("System", f"{claim['system']}      /      Version   {claim['version']}"),
        ("Model ID", claim["model_id"]),
        ("Content UID", claim["uid"]),
        ("Timestamp", claim["timestamp"]),
        (
            "Action",
            f"{claim['action']}     /     Assistive technology flag   {str(claim['assistive']).lower()}",
        ),
    ]
    for i, (name, value) in enumerate(fields):
        text(RIGHT, 502 + i * 15.2, name, 8.9, MUTED, "VeraBold")
        size = min(9.4, (SIDE - 79) / pdfmetrics.stringWidth(value, "Vera", 1))
        text(RIGHT + 79, 502 + i * 15.2, value, size, INK)
    page.showPage()
    page.save()


def verify_and_render(paths):
    pdf = PdfReader(PDF)
    assert len(pdf.pages) == 1
    objects = pdf.pages[0]["/Resources"]["/XObject"]
    embedded = [obj.get_object() for obj in objects.values()]
    assert len(embedded) == 2
    for path in paths:
        with Image.open(path) as image:
            assert any(
                (obj["/Width"], obj["/Height"]) == image.size
                and obj["/ColorSpace"] == "/DeviceRGB"
                and obj.get_data() == image.tobytes()
                for obj in embedded
            ), f"Mismatch in embedded pixels for {path.name}"
    subprocess.run(
        [
            "pdftoppm",
            "-singlefile",
            "-png",
            "-scale-to",
            "1480",
            str(PDF),
            str(OUTPUT / f"{SLUG}-pair"),
        ],
        check=True,
    )


if __name__ == "__main__":
    benchmark, result, images = inputs()
    draw(benchmark, result, images)
    verify_and_render(images)
