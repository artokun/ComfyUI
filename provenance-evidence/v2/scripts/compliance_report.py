# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab==4.4.4"]
# ///
"""Rebuild with 'uv run evidence/v2/scripts/compliance_report.py'. No network calls at runtime."""

import os
from datetime import datetime, timezone
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

OUTPUT = Path(__file__).resolve().parents[1] / "output/pdf/compliance-report.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
DATE = datetime(2026, 12, 29, 12, tzinfo=timezone.utc)
os.environ["SOURCE_DATE_EPOCH"] = str(int(DATE.timestamp()))

LEG = "https://leginfo.legislature.ca.gov/faces/"
CODE = LEG + "codes_displayText.xhtml?chapter=25.&division=8.&lawCode=BPC"
BILL = LEG + "billNavClient.xhtml?bill_id=202520260"
C2PA = "https://spec.c2pa.org/specifications/specifications/2.5/specs/C2PA_Specification.html"
LINKS = {
    "Act": CODE,
    "SB 942": LEG + "billNavClient.xhtml?bill_id=202320240SB942",
    "SB 1000": BILL + "SB1000",
    "AB 853": BILL + "AB853",
    "AB 2713": BILL + "AB2713",
    "C2PA": C2PA + "#_soft_binding_algorithm_list",
}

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
pdf.setTitle("California AI Transparency Act as amended by SB 1000 | ComfyUI VAE Decode v2")
pdf.setAuthor("VAE provenance proposal")
pdf.setSubject("Technical gaps and provider obligations under the California AI Transparency Act")
pdf.setCreator("Compliance assessment generator")
pdf.setProducer("ReportLab")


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
    text(M + 12, 31, "COMFYUI    /    VAE DECODE    /    BP1 v2", 9, INK, "VeraBold")
    text(W - M, 31, "CALIFORNIA SB 1000     /     29 DEC 2026", 8.7, MUTED, right=True)
    line(55)
    text(M, 72, f"0{number}    {heading.upper()}", 9.2, TEAL, "VeraBold")
    text(M, 90, title, 32, INK, "Times-Bold")
    return para(137, subtitle, size=11.9, lead=16.4, color=INK)


def finish(num, stop, refs):
    print(f"page {num}: content ends at {stop:.1f} pt")
    assert stop <= 725, f"Page {num} overlaps the footer"
    line(738)
    x = text(M, 751, "SOURCES", 8.0, MUTED, "VeraBold") + 15
    for label, key in refs:
        x = text(x, 750.5, label, 8.5, TEAL, url=LINKS[key]) + 13
    assert x <= W - M - 35
    text(W - M, 750.5, f"{num} / 3", 8.5, MUTED, "VeraBold", right=True)
    pdf.showPage()


def section(top, name, statute=""):
    end = text(M, top, name, 14.4, INK, "VeraBold")
    if statute:
        assert W - M - pdfmetrics.stringWidth(statute, "Vera", 8.9) > end + 5
        text(W - M, top + 4, statute, 8.9, MUTED, right=True)
    return top + 25


def matrix(top, labels, widths, rows, *, pad=9, size=9.7, lead=13.4):
    assert sum(widths) == WIDTH
    rect(M, top, WIDTH, 24, INK)
    for col, label in enumerate(labels):
        text(M + 8 + sum(widths[:col]), top + 6, label, 8.2, "#FFFFFF", "VeraBold")
    top += 24
    for row in rows:
        bottom = top
        for col, value in enumerate(row):
            end = para(
                top + pad,
                value,
                x=M + 8 + sum(widths[:col]),
                width=widths[col] - 15,
                size=size,
                lead=lead,
                font="Vera" if col else "VeraBold",
                color=BODY if col else INK,
            )
            bottom = max(bottom, end + pad)
        line(bottom)
        top = bottom
    return top


def note(top, heading, value):
    opts = dict(x=M + 14, width=WIDTH - 28, size=10.25, lead=14.2)
    end = para(top + 30, value, draw=False, **opts) + 12
    rect(M, top, WIDTH, end - top, PALE)
    rect(M, top, 3, end - top, TEAL)
    text(M + 14, top + 10, heading, 10.2, TEAL, "VeraBold")
    para(top + 30, value, **opts)
    return end


def scope():
    top = begin(
        1,
        "Scope and decision",
        "California AI Transparency Act",
        "<b>The proposed watermark does not establish compliance.</b> The public claim "
        "on an image or clip cannot authenticate its source.",
    )
    top = section(top + 17, "Which outputs get a watermark?")
    top = para(
        top,
        "Both VAE decoders default to BP1 v2. Users can disable it. Stills use a texture-aware "
        "mark. Each image in a 4D batch gets its own record. A native 5D decode shares one record "
        "per clip. <b>Embed Video Provenance</b> does the same for an assembled clip. "
        "<b>SaveImage</b> and <b>PreviewImage</b> restore missing PNG marks only on a single supported "
        "image path with a cached claim. Ambiguous paths leave pixels unchanged.",
    )
    top = section(
        top + 17,
        "Which rules apply?",
        "Cal. Bus. & Prof. Code §§ 22757.1, 22757.3.1-3.3, 22757.5-6",
    )
    top = para(
        top,
        "SB 942 enacted the Act. AB 853 set its operative date to August 2, 2026. "
        "<b>SB 1000 amended the Act on September 30, 2026</b>, removing the million-user "
        "threshold for providers and the requirement to offer a visible label.",
    )
    top = matrix(
        top + 13,
        ["ROLE", "WHEN THE ACT APPLIES", "WHAT TO CHECK"],
        [116, 196, 212],
        [
            (
                "GenAI provider",
                "Creates, codes or otherwise produces a generative AI system publicly accessible in California.",
                "Identify the actual producer and system. Private use alone does not establish this role. There is no blanket open-source exemption.",
            ),
            (
                "Source or<br/>weights host",
                "Makes GenAI source code or model weights available for California residents to download.",
                "From January 1, 2027, do not knowingly offer a GenAI system that lacks the required disclosures.",
            ),
            (
                "Large online<br/>platform",
                "A qualifying distribution service exceeded 2 million unique monthly users during the preceding 12 months.",
                "From January 1, 2027, detect, display, allow inspection of and preserve qualifying provenance under § 22757.3.1.",
            ),
            (
                "Capture device<br/>manufacturer",
                "First produces a capture device for sale in California on or after January 1, 2028.",
                "Offer capture disclosures and enable them by default within the statutory feasibility and standards limits.",
            ),
        ],
        pad=6.5,
        size=9.3,
        lead=12.6,
    )
    top = note(
        top + 15,
        "Open decision for maintainers and deployment operators",
        "The proposal makes no location checks and applies no California geofence. The Act does "
        "not prescribe geofencing. Decide with counsel where to enforce disclosure and "
        "whether to restrict the toggle for covered exports.",
    )
    finish(
        1,
        top,
        [
            ("Cal. BPC, ch. 25", "Act"),
            ("SB 942 (2024)", "SB 942"),
            ("AB 853 (2025)", "AB 853"),
            ("SB 1000 (2026)", "SB 1000"),
            ("AB 2713 (2026)", "AB 2713"),
        ],
    )


def risks():
    top = begin(
        2,
        "Technical risk matrix",
        "What the pixels can establish",
        "BP1 embeds an unsigned record with a random content UUID and UTC timestamp. "
        "Anyone can copy or fabricate a record that passes the local checks.",
    )
    top = section(top + 20, "Required latent disclosure", "§§ 22757.1(l), 22757.3(a), 22757.5")
    top = para(
        top,
        "Where technically feasible, mark generated media and edits beyond minor changes "
        "such as cropping or resizing. Supply <b>provider name, system name and "
        "version, event date and time, unique ID</b> and <b>created or altered</b> status "
        "directly or via a permanent website link. On January 1, 2029, the assistive "
        "technology exemption ends. From that date, state whether the system primarily serves that purpose.",
    )
    top = matrix(
        top + 15,
        ["CONTROL", "REMAINING RISK", "OWNER AND NEXT ACTION"],
        [111, 200, 213],
        [
            (
                "Attribution<br/><font color='#9C3D1B'>Partial</font>",
                "Without operator settings, BP1 names ComfyUI, leaves the model unspecified and assumes creation. The decoder cannot infer the actual provider or edit history.",
                "<b>Generation service</b><br/>Set labels from trusted run data. Keep the random ID independent of users. Match the UTC timestamp to the creation or alteration event.",
            ),
            (
                "Output coverage<br/><font color='#9C3D1B'>Partial</font>",
                "Other exporters lack PNG repair. Existing conflicting claims stay in place. No video repair or audio watermarking is available.",
                "<b>Export team</b><br/>Verify final image, video, audio and mixed exports. Test disabled settings, missing source data and frames under 320 pixels on either side.",
            ),
            (
                "Durability<br/><font color='#9C3D1B'>Unproven</font>",
                "On two sequences of one scene, the clip reader recovered 6/6 records at each H.264 setting (CRF 23 and 28). Re-encoding Wan from 28 to 23 left 0/3 readable.",
                "<b>Quality and security teams</b><br/>Test more scenes, edits and codecs. The law calls for permanence or extraordinary difficulty of removal or tampering. Check for false matches.",
            ),
            (
                "Interoperability<br/><font color='#9C3D1B'>Open</font>",
                "BP1 uses a custom format. The core proposal ships no C2PA signing or independent verification of the claim's origin.",
                "<b>Provenance team</b><br/>Show interoperability with recognized standards and the provider's verifier. Test with independent readers.",
            ),
        ],
        pad=6.5,
        size=9.4,
        lead=12.75,
    )
    top = note(
        top + 17,
        "Recommended architecture",
        "Sign the final file under a trusted provider credential. A C2PA manifest can bind "
        "the claim to that file. Use a listed watermark or fingerprint to retrieve a stored "
        "manifest after metadata loss, then verify the match. California specifies no "
        "particular algorithm or signing standard.",
    )
    finish(
        2,
        top,
        [
            ("California code, ch. 25", "Act"),
            ("SB 1000, §§ 2, 4, 7", "SB 1000"),
            ("C2PA 2.5, §§ 16.3.7.4-5", "C2PA"),
        ],
    )


def operations():
    top = begin(
        3,
        "Operational duties",
        "What providers still need to do",
        "A local reader is useful for inspection. The core proposal provides no public "
        "verification service, privacy process or licensee response program.",
    )
    top = section(top + 21, "Public verification", "§ 22757.2(a)-(e)")
    top = para(
        top,
        "<b>Product and API owners.</b> Offer free public verification by upload or URL "
        "and off-site access including an API. Assess whether the system generated or "
        "altered the media. Return detected system provenance. A missing mark is inconclusive. "
        "Collect feedback on accuracy and use relevant reports to improve the tool.",
    )
    top = para(
        top + 9,
        "<b>Privacy team.</b> Require and process only strictly necessary personal "
        "data, apart from opt-in contact. Withhold personal details from results without "
        "specific, express consent and plain notice of what will appear and why exported "
        "copies cannot be recalled. Exclude personal details from BP1 labels.",
    )
    top = para(
        top + 9,
        "<b>Integration option.</b> Providers may link to a compatible third-party "
        "tool that meets § 22757.2. Make it conspicuously accessible in the GenAI interface.",
    )
    top = section(top + 21, "Licensing and escalation", "§ 22757.3(b)-(c)")
    top = matrix(
        top,
        ["TRIGGER OR DEADLINE", "RESPONSIBLE PARTY AND ACTION"],
        [151, 373],
        [
            (
                "License grant",
                "The provider must notify each licensee of its obligations under the Act. There is no general monitoring duty here.",
            ),
            (
                "Within 72 hours<br/>of discovery",
                "If the provider learns an identifiable licensee modified the system out of compliance, it must terminate authorization or notify the licensee of the breach and the reporting obligation.",
            ),
            (
                "Within 96 hours<br/>of receiving notice",
                "The notified licensee must restore compliance or stop using and making the system available, including copies and modifications. It must report its action to the provider in the same period.",
            ),
            (
                "Missing or adverse<br/>response",
                "The provider must report to the California Attorney General if the licensee fails to reply or reports taking neither action.",
            ),
        ],
        pad=6.6,
        size=9.5,
        lead=12.6,
    )
    top = section(top + 20, "Enforcement", "§§ 22757.4 and 22757.4.1")
    top = para(
        top,
        "The Attorney General, a city attorney or county counsel can seek $5,000 per "
        "violation. Each day counts separately for providers. False "
        "assistive-technology claims carry a separate $50,000 penalty per violation until "
        "January 1, 2029.",
    )
    finish(3, top, [("California code, ch. 25", "Act"), ("SB 1000, §§ 3-6", "SB 1000")])


if __name__ == "__main__":
    scope()
    risks()
    operations()
    pdf.save()
