# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.6.0", "reportlab==5.2.0", "pypdf==7.4.2", "pillow==13.0.0"]
# ///
"""Run with the evidence Python environment and Poppler's pdftocairo on PATH.

--baseline-only reads just v1 and prints its metrics without writing report files.
The full run refuses mismatched controls. It never rewrites source PNGs.
"""

import argparse
import hashlib
import json
import math
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import reportlab
from PIL import Image
from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[2]
V1, V2 = ROOT / "output", ROOT / "v2" / "output"
SIZES = (704, 1000, 1416)
# This square lies entirely above the horizon and to the left of the headland in all three controls.
BOX = (16, 16, 208, 208)
SIDE = BOX[2] - BOX[0]
GAIN = 16
LUMA = np.array([0.299, 0.587, 0.114])
WIDTH, HEIGHT = 1260, 1252
X = (150, 360, 570, 800, 1010)
Y = (240, 448, 656)
INK, BODY, MUTED = "#132D3C", "#213944", "#425D6B"
TEAL, RULE = "#006A65", "#C3D2D6"


def read_png(path, size):
    source = path.read_bytes()
    with Image.open(BytesIO(source)) as image:
        if (
            image.format != "PNG"
            or image.mode != "RGB"
            or image.size != (size, size)
            or source[24] != 8
        ):
            raise ValueError(f"Expected {size} x {size} 8-bit RGB PNG at {path}")
        return np.array(image), hashlib.sha256(source).hexdigest()


def sky(pixels):
    x, y, right, bottom = BOX
    return pixels[y:bottom, x:right]


def psnr(mse):
    return 10 * math.log10(255**2 / mse) if mse else None


def stripe_rms(plane):
    # Each aligned 8x8 tile has its own sign and phase. Pool powers, never complex amplitudes.
    tiles = plane.reshape(SIDE // 8, 8, SIDE // 8, 8).mean(axis=1)
    fundamental = np.fft.rfft(tiles, axis=-1)[..., 1] / 8
    return float(np.sqrt(2 * np.mean(np.abs(fundamental) ** 2)))


def measure(off, marked):
    delta = marked.astype(np.int16) - off
    mse = float(np.square(delta, dtype=np.float64).mean())
    patch = sky(delta)
    sky_mse = float(np.square(patch, dtype=np.float64).mean())
    dy = patch @ LUMA
    power = float(np.mean(dy**2))
    vertical = stripe_rms(dy)
    stats = {
        "mse": mse,
        "psnr_db": psnr(mse),
        "sky_mse": sky_mse,
        "sky_psnr_db": psnr(sky_mse),
        "sky_unchanged_fraction": float(np.mean(np.all(patch == 0, axis=2))),
        "sky_max_channel_delta": int(np.max(np.abs(patch))),
        "sky_luma_rms": math.sqrt(power),
        "stripe8_vertical_rms": vertical,
        "stripe8_horizontal_rms": stripe_rms(dy.T),
        "stripe8_vertical_energy_fraction": min(1.0, vertical**2 / power)
        if power
        else None,
    }
    residual = np.clip(np.rint(128 + GAIN * dy), 0, 255).astype(np.uint8)
    return stats, np.repeat(residual[..., None], 3, axis=2)


def collect(baseline_only=False):
    rows, panels = [], []
    for size in SIZES:
        off, off_hash = read_png(V1 / "images" / f"{size}-off.png", size)
        first, first_hash = read_png(V1 / "images" / f"{size}-on.png", size)
        stats, residual = measure(off, first)
        row = {
            "size": size,
            "v1": stats,
            "sha256": {"v1_off": off_hash, "v1_on": first_hash},
        }
        if not baseline_only:
            control, control_hash = read_png(V2 / "images" / f"{size}-off.png", size)
            if not np.array_equal(off, control):
                count = np.count_nonzero(np.any(off != control, axis=2))
                raise ValueError(
                    f"{size}: off controls differ at {count} pixels. Comparison stopped."
                )
            second, second_hash = read_png(V2 / "images" / f"{size}-on.png", size)
            row["off_pixels_identical"] = True
            row["off_files_identical"] = off_hash == control_hash
            row["sha256"].update(v2_off=control_hash, v2_on=second_hash)
            row["v2"], second_residual = measure(control, second)
            panels.append(
                [sky(off), sky(first), sky(second), residual, second_residual]
            )
        rows.append(row)
    return {
        "sky_box_xyxy_exclusive": BOX,
        "method": {
            "psnr_db": "10 log10(255² / mean RGB squared error) in 8-bit PNG samples. Null means exact.",
            "sky_unchanged_fraction": "Fraction of crop pixels with zero error in all three channels.",
            "signed_residual": "Marked minus off, projected onto encoded RGB with weights 0.299, 0.587, 0.114.",
            "stripe8_vertical_rms": "Average the eight rows of each aligned 8x8 residual tile. For normalized horizontal DFT bin 1, report sqrt(2 * mean(abs(bin)^2)) over tiles, in 8-bit luma levels.",
            "stripe8_horizontal_rms": "Same calculation with x and y swapped.",
            "stripe8_vertical_energy_fraction": "Squared vertical stripe RMS divided by mean squared luma residual, null for zero total energy.",
            "residual_display": f"Grayscale, 128 + {GAIN} times signed residual, rounded and clipped to [0,255]. No gain is applied to the RGB panels or metrics.",
        },
        "results": rows,
    }, panels


def draw(pdf, rows, panels):
    fonts = Path(reportlab.__file__).parent / "fonts"
    for name, file in (("Vera", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    rl_config.useA85 = False
    page = Canvas(
        str(pdf), pagesize=(WIDTH / 2, HEIGHT / 2), invariant=1, pageCompression=1
    )
    page.setTitle("ComfyUI VAE Decode | Watermark quality in smooth sky")
    page.setAuthor("VAE provenance proposal")
    page.scale(0.5, 0.5)

    def text(x, y, label, size=18, color=BODY, font="Vera", right=False):
        length = pdfmetrics.stringWidth(label, font, size)
        left = x - length if right else x
        if left < 57.99 or left + length > WIDTH - 57.99:
            raise ValueError(f"Text outside report margins: {label!r}")
        page.setFillColor(HexColor(color))
        page.setFont(font, size)
        page.drawString(left, HEIGHT - y, label)

    def rule(y, x=58, end=1202):
        page.setStrokeColor(HexColor(RULE))
        page.setLineWidth(1)
        page.line(x, HEIGHT - y, end, HEIGHT - y)

    text(58, 47, "COMFYUI    /    VAE DECODE", 17, TEAL, "Bold")
    text(1202, 47, "IMAGE QUALITY    /    RGB PNG", 16, MUTED, right=True)
    rule(64)
    text(58, 120, "How the watermark changes smooth sky", 49, INK, "Times-Bold")
    text(
        58,
        155,
        "Both versions share a pixel-identical control in each row. Crops start 16 px from the top and left.",
    )
    text(X[0], 195, "192 × 192 PX    /    100% SCALE", 15, TEAL, "Bold")
    text(X[3], 195, f"SIGNED LUMA CHANGE    /    {GAIN}×", 15, TEAL, "Bold")
    for x, name in zip(X, ("Off", "v1", "v2", "v1 minus off", "v2 minus off")):
        text(x, 224, name, 19, INK, "Bold")
    for y, row, crops in zip(Y, rows, panels, strict=True):
        text(58, y + 24, f"{row['size']:,}", 21, INK, "Bold")
        text(58, y + 49, "px wide", 16, MUTED)
        for x, crop in zip(X, crops, strict=True):
            page.drawImage(
                ImageReader(Image.fromarray(crop)), x, HEIGHT - y - SIDE, SIDE, SIDE
            )
    text(
        58,
        880,
        "Midgray means no luma change. Lighter pixels gained brightness and darker pixels lost it.",
        17,
        MUTED,
    )
    rule(903)
    text(58, 943, "Frame", 18, INK, "Bold")
    groups = (
        (186, "Image PSNR (dB)", "psnr_db"),
        (452, "Sky PSNR (dB)", "sky_psnr_db"),
        (718, "Sky unchanged", "sky_unchanged_fraction"),
        (984, "Sky stripe RMS", "stripe8_vertical_rms"),
    )
    for start, title, _ in groups:
        text(start, 943, title, 18, INK, "Bold")
        text(start + 92, 975, "v1", 16, MUTED, "Bold", right=True)
        text(start + 218, 975, "v2", 16, TEAL, "Bold", right=True)
    rule(987)
    for i, row in enumerate(rows):
        y = 1019 + i * 40
        text(58, y, f"{row['size']:,} px", 18, INK)
        for start, _, key in groups:
            for version, dx, color in (("v1", 92, BODY), ("v2", 218, TEAL)):
                number = row[version][key]
                if number is None:
                    value = "Exact"
                elif key.endswith("fraction"):
                    value = f"{number:.2%}"
                else:
                    value = f"{number:.3f}" if key.endswith("rms") else f"{number:.2f}"
                text(start + dx, y, value, 19, color, right=True)
    rule(1120)
    text(
        58,
        1156,
        "Higher PSNR means less RGB error. An unchanged pixel matches the control in all three channels.",
        17,
    )
    text(
        58,
        1184,
        "Stripe RMS measures vertical bands repeating every 8 pixels in 8-bit luma levels. Lower means weaker stripes.",
        17,
    )
    text(
        58,
        1212,
        "We measure this frequency in each 8 × 8 block and average its power before taking the square root.",
        17,
    )
    page.showPage()
    page.save()


def verify_and_render(pdf, png, panels):
    reader = PdfReader(pdf)
    if len(reader.pages) != 1:
        raise ValueError("Expected one comparison page")
    objects = reader.pages[0]["/Resources"]["/XObject"].values()
    embedded = {obj.get_object().get_data() for obj in objects}
    subprocess.run(
        [
            "pdftocairo",
            "-png",
            "-singlefile",
            "-r",
            "144",
            str(pdf),
            str(png.with_suffix("")),
        ],
        check=True,
    )
    with Image.open(png) as page:
        if page.size != (WIDTH, HEIGHT):
            raise ValueError("Report rendered at the wrong resolution")
        for y, row in zip(Y, panels, strict=True):
            for x, expected in zip(X, row, strict=True):
                crop = page.crop((x, y, x + SIDE, y + SIDE))
                if expected.tobytes() not in embedded or not np.array_equal(
                    crop, expected
                ):
                    raise ValueError(f"PDF or rendered pixels differ at ({x}, {y})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    data, panels = collect(args.baseline_only)
    raw = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.baseline_only:
        print(raw, end="")
        return
    with TemporaryDirectory(dir=V2) as temp:
        pdf, png = Path(temp) / "quality.pdf", Path(temp) / "quality.png"
        draw(pdf, data["results"], panels)
        verify_and_render(pdf, png, panels)
        for subdir in ("pdf", "data"):
            (V2 / subdir).mkdir(exist_ok=True)
        pdf.replace(V2 / "pdf" / pdf.name)
        png.replace(V2 / png.name)
        (V2 / "data" / "quality.json").write_text(raw, encoding="utf-8")


if __name__ == "__main__":
    main()
