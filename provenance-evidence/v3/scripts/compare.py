"""Build the v3 sky figures and offline viewer from the v2 and v3 PNG exports.

Run with Python 3.12 in the evidence environment and pdftocairo on PATH.
    python -B scripts/compare.py --backend /path/to/ComfyUI
The backend supplies the BP1 reader. Other requirements are NumPy 2.6.0,
Pillow 13.0.0 and ReportLab 5.2.0. Keep the H3 figure and review.html private.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import reportlab
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / "output"
PREVIOUS = ROOT.parent / "v2" / "output"
MODELS = {"krea2": "Krea 2 Turbo", "minimax-h3": "MiniMax H3 Image"}
SKY = np.s_[16:208, 16:208]
GAIN = 24
WIDTH, HEIGHT = 1360, 1224
COLUMNS = (56, 488, 920)
TOP, BOTTOM = 220, 680
LEFT, RIGHT = 56, 1304
INK, BODY, MUTED = "#132D3C", "#213944", "#425D6B"
TEAL, RULE, RUST = "#006A65", "#C3D2D6", "#9C3D1B"


def load(path, side):
    with Image.open(path) as source:
        assert source.mode == "RGB" and source.size == (side, side)
        assert source.format == "PNG" and not source.info
        return np.array(source)


def measure(source, marked):
    diff = marked.astype(np.int16) - source
    crop = diff[SKY]
    # Compute signed luma in floating point before creating the display image.
    y = crop @ np.array([0.299, 0.587, 0.114])
    # Average rows within each 8x8 block. Pool fundamental powers, not phases.
    columns = y.reshape(24, 8, 24, 8).mean(axis=1)
    vertical = np.fft.rfft(columns, axis=2)[..., 1] / 8
    metrics = {
        "psnr_db": 10 * math.log10(255**2 / np.square(diff, dtype=np.float64).mean()),
        "sky_psnr_db": 10 * math.log10(255**2 / np.square(crop, dtype=np.float64).mean()),
        "sky_rms": float(np.sqrt(np.square(y).mean())),
        "vertical_rms": float(np.sqrt(2 * np.square(abs(vertical)).mean())),
        "sky_unchanged": float(np.all(crop == 0, axis=2).mean()),
        "sky_max": int(abs(crop).max()),
        "max_change": int(abs(diff).max()),
    }
    preview = np.rint(128 + GAIN * y)
    assert preview.min() >= 0 and preview.max() <= 255, (
        "Reduce common display gain to avoid clipping"
    )
    return metrics, np.repeat(preview.astype(np.uint8)[..., None], 3, axis=2)


def metric_rows(v2, v3):
    rows = []
    for name, key, fmt in (
        ("Image PSNR", "psnr_db", "{:.2f} dB"),
        ("Sky PSNR", "sky_psnr_db", "{:.2f} dB"),
        ("Sky luma RMS", "sky_rms", "{:.5f}"),
        ("Vertical RMS", "vertical_rms", "{:.5f}"),
        ("Sky intact", "sky_unchanged", "{:.2%}"),
        ("Sky max change", "sky_max", "{} / 255"),
        ("Image max change", "max_change", "{} / 255"),
    ):
        values = [fmt.format(row[key]) for row in (v2, v3)]
        if key == "vertical_rms" and v3[key] < 1e-5:
            values[1] = "<0.00001"
        rows.append([name, *values])
    return rows


def figure(slug, side, rows, panels):
    # Use a vector layout in memory. Rasterize at the exact dimensions of the
    # pixel arrays, then check every displayed RGB sample after rendering.
    buffer = BytesIO()
    page = Canvas(buffer, pagesize=(WIDTH / 2, HEIGHT / 2), invariant=True)
    page.scale(0.5, 0.5)

    def text(x, y, value, pt=19, color=BODY, font="Vera", right=False, max_width=1248):
        width = pdfmetrics.stringWidth(value, font, pt)
        start = x - width if right else x
        assert LEFT - 0.01 <= start and start + width <= RIGHT + 0.01 and width <= max_width, value
        page.setFillColor(HexColor(color))
        page.setFont(font, pt)
        page.drawString(start, HEIGHT - y, value)

    def line(y, x=LEFT, x2=RIGHT):
        page.setStrokeColor(HexColor(RULE))
        page.setLineWidth(1)
        page.line(x, HEIGHT - y, x2, HEIGHT - y)

    text(LEFT, 43, "COMFYUI    /    VAE DECODE", 18, TEAL, "Bold")
    local = slug == "minimax-h3"
    scope = "LOCAL REVIEW ONLY" if local else "AI-GENERATED"
    text(
        RIGHT,
        43,
        f"{scope}    /    {side:,} × {side:,} PX    /    RGB PNG",
        17,
        RUST if local else MUTED,
        right=True,
    )
    line(63)
    text(LEFT, 119, f"{MODELS[slug]} sky comparison", 52, INK, "Times-Bold")
    text(
        LEFT,
        157,
        "In this patch, v3 lowers vertical banding but changes more pixels and increases the overall luma error.",
        21,
    )
    for x, name in zip(COLUMNS, ("Unmarked original", "v2 watermark", "v3 watermark"), strict=True):
        text(x, 203, name, 22, TEAL if name.startswith("v3") else INK, "Bold")
    text(LEFT, 661, "Pixel measurements", 22, INK, "Bold")
    text(COLUMNS[1], 661, f"v2 luma difference    /    {GAIN}×", 21, INK, "Bold")
    text(COLUMNS[2], 661, f"v3 luma difference    /    {GAIN}×", 21, TEAL, "Bold")

    locations = [(x, TOP) for x in COLUMNS] + [(x, BOTTOM) for x in COLUMNS[1:]]
    enlarged = [np.repeat(np.repeat(p, 2, axis=0), 2, axis=1) for p in panels]
    for (x, y), pixels in zip(locations, enlarged, strict=True):
        page.drawImage(ImageReader(Image.fromarray(pixels)), x, HEIGHT - y - 384, 384, 384)

    text(LEFT, 709, "MEASURE", 16, MUTED, "Bold")
    text(338, 709, "v2", 18, MUTED, "Bold", right=True)
    text(440, 709, "v3", 18, TEAL, "Bold", right=True)
    line(725, LEFT, 440)
    for i, (name, old, new) in enumerate(rows):
        y = 757 + i * 48
        text(LEFT, y, name, 17, BODY, max_width=184)
        text(338, y, old, 17, INK, right=True, max_width=92)
        text(440, y, new, 17, TEAL, right=True, max_width=96)
        line(y + 17, LEFT, 440)
    line(1094)
    text(
        LEFT,
        1128,
        "Each 192 × 192 crop starts at (16, 16) and is shown at 2× with no smoothing. Intact pixels match in all RGB channels.",
        19,
    )
    text(
        LEFT,
        1162,
        f"Gray is zero change. Each difference shows 128 + {GAIN} × (marked luma − original luma). Luma uses 0.299 R + 0.587 G + 0.114 B.",
        18,
        MUTED,
    )
    text(
        LEFT,
        1196,
        "RMS uses 8-bit luma levels. Vertical RMS isolates stripes repeating every 8 pixels. Higher PSNR means less RGB error.",
        18,
        MUTED,
    )
    page.showPage()
    page.save()
    raw = subprocess.check_output(
        ["pdftocairo", "-png", "-singlefile", "-r", "144", "-", "-"], input=buffer.getvalue()
    )
    with Image.open(BytesIO(raw)) as output:
        assert output.size == (WIDTH, HEIGHT) and output.mode == "RGB"
        for (x, y), expected in zip(locations, enlarged, strict=True):
            assert np.array_equal(np.asarray(output.crop((x, y, x + 384, y + 384))), expected)
    return raw


def model(slug, watermark):
    current = json.loads((CURRENT / "data" / f"{slug}.json").read_text())
    previous = json.loads((PREVIOUS / "data" / f"{slug}.json").read_text())
    assert current["name"] == previous["model"] == slug
    assert current["sky_box"] == previous["sky_box"] == [16, 16, 208, 208]
    assert current["record"] == previous["record"]
    side = current["side"]
    assert side == previous["size"]
    paths = [
        CURRENT / "images" / f"{slug}-off.png",
        PREVIOUS / "images" / f"{slug}-on.png",
        CURRENT / "images" / f"{slug}-on.png",
    ]
    assert paths[0].read_bytes() == (PREVIOUS / "images" / paths[0].name).read_bytes()
    orig, old, new = images = [load(path, side) for path in paths]
    claims = [watermark.extract(image) for image in images]
    assert claims == [None, previous["record"], current["record"]]
    v2, old_delta = measure(orig, old)
    v3, new_delta = measure(orig, new)
    fields = {
        "sky_rms": "sky_luma_rms",
        "vertical_rms": "stripe8_vertical_rms",
        "sky_unchanged": "sky_unchanged_fraction",
        "sky_max": "sky_max_channel_delta",
    }
    for k, v in v3.items():
        assert math.isclose(v, current[k], abs_tol=1e-12), (slug, k, v)
        if k != "max_change":
            assert math.isclose(v2[k], previous["v2"][fields.get(k, k)], abs_tol=1e-12)
    assert v3["vertical_rms"] < v2["vertical_rms"] and v3["sky_rms"] > v2["sky_rms"]
    assert v3["sky_unchanged"] < v2["sky_unchanged"]
    rows = metric_rows(v2, v3)
    panels = [image[SKY] for image in images] + [old_delta, new_delta]
    raw = figure(slug, side, rows, panels)
    target = f"{slug}-sky.png"
    (CURRENT / target).write_bytes(raw)
    print(f"{slug}: matched both records, null original, exact rendered pixels, {len(raw):,} bytes")
    return {
        "label": MODELS[slug],
        "side": side,
        "step": current["profile"][0],
        "paths": [Path(os.path.relpath(p, CURRENT)).as_posix() for p in paths],
        "figure": target,
        "record": claims[2],
        "rows": rows,
    }


VIEWER = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Still image review · ComfyUI VAE Decode</title>
<style>
:root{--ink:#132d3c;--body:#223c48;--dim:#486572;--teal:#006a65;--line:#ccdadc;--paper:#fff;--mist:#edf6f4}
*{box-sizing:border-box}
body{margin:0 auto;padding:24px 3.2vw;max-width:1740px;background:var(--paper);color:var(--body);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header,.title,.tools,.group,.status,.legend{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{font-size:12px;font-weight:700;letter-spacing:.11em;color:var(--ink);padding-bottom:16px;border-bottom:1px solid var(--line)}
header span:first-child{border-left:5px solid var(--teal);padding-left:10px}
header span:last-child{color:#933913}
.title{margin:16px 0 21px}
h1{margin:0;font:600 clamp(30px,3vw,43px)/1.1 Georgia,"Times New Roman",serif;color:var(--ink);letter-spacing:-.03em}
h2{font-size:17px;margin:0;color:var(--ink)}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(340px,29%);gap:30px}
section,aside{min-width:0}
.tools{margin:0 0 12px}
.group{display:inline-flex;gap:0;justify-content:flex-start;flex-wrap:nowrap}
button{color:var(--ink);border:1px solid var(--line);background:var(--paper);font-family:inherit;font-size:13px;font-weight:600;line-height:1.2;cursor:pointer;min-height:36px;padding:7px 12px}
button+button{margin-left:-1px}
button:first-child{border-radius:6px 0 0 6px}
button:last-child{border-radius:0 6px 6px 0}
button:hover{background:var(--mist)}
button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal);position:relative}
:focus-visible{outline:3px solid #ce7738;outline-offset:2px;z-index:10}
#frame{overflow:hidden;height:clamp(485px,calc(100vh - 275px),990px);position:relative;touch-action:none;background:#132936;cursor:grab;user-select:none}
#frame.drag{cursor:grabbing}
#frame img{position:absolute;top:0;left:0;pointer-events:none;max-width:none}
#frame img[hidden]{display:none}
#frame.sharp img{image-rendering:pixelated}
#problem{position:absolute;inset:30px;color:white;pointer-events:none;text-align:center}
.status{font-size:13px;color:var(--dim);margin:10px 0 4px;font-variant-numeric:tabular-nums}
#counter{color:var(--teal);font-weight:700}
p{font-size:13px;color:var(--dim);margin:5px 0}
.legend{margin:0 0 11px}
.legend span{color:var(--teal);font-size:13px;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.3;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 6px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{font-size:12px;color:var(--dim)}
th.active,td.active{background:var(--mist);color:var(--teal);font-weight:600}
a{display:inline-block;color:var(--teal);font-size:13px;font-weight:600;text-decoration:underline;text-underline-offset:3px;margin-top:10px}
#disclosure{margin-top:23px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.55 ui-monospace,"SFMono-Regular",Consolas,monospace;background:#f3f7f7;margin:0 0 9px;padding:13px;color:#153e4b;border-left:3px solid var(--teal)}
@media(max-width:1010px){main{grid-template-columns:1fr}#frame{height:min(70vh,80vw)}aside{display:grid;grid-template-columns:1fr 1fr;gap:24px}#disclosure{margin:0}}
@media(max-width:700px){body{padding:17px 14px}header{font-size:10px}.title{margin:15px 0}h1{width:100%}button{padding:8px 10px}#frame{height:88vw}aside{display:block}#disclosure{margin-top:21px}main{gap:18px}.tools{gap:9px}.status{gap:3px}}
@media(max-width:350px){#zooms button{padding:8px 6px}}
</style>
</head>
<body>
<header><span>COMFYUI　 /　 VAE DECODE</span><span>LOCAL REVIEW ONLY</span></header>
<div class="title"><h1>Still image review</h1>
<div id="models" class="group" role="group" aria-label="Select image">
<button>Krea 2 Turbo</button><button>MiniMax H3 Image</button>
</div></div>
<main>
<section aria-label="Compare at the same position">
<div class="tools">
<div class="group" id="versions" role="group" aria-label="Watermark version">
<button>Original</button><button>v2</button><button>v3</button></div>
<div class="group" id="zooms" role="group" aria-label="View and zoom">
<button>Fit</button><button>100%</button><button>200%</button><button>400%</button><button>800%</button><button>Sky</button></div>
</div>
<div id="frame" tabindex="0" aria-label="Drag to pan. Use keys 1 through 3 to switch versions. Hold space to see the original.">
<div id="problem" hidden>Could not load the image. Keep the v2 and v3 output folders together.</div>
</div>
<div class="status"><span id="counter" aria-live="polite"></span><span id="zoom"></span></div>
<p>Drag to pan. Scroll to zoom. Press 1, 2 or 3 to switch versions. Hold Space to see the original.</p>
</section>
<aside>
<div><div class="legend"><h2>Pixel measurements</h2><span id="step"></span></div>
<table><thead><tr><th>Measure</th><th>v2</th><th>v3</th></tr></thead><tbody></tbody></table>
<a id="comparison" target="_blank" rel="noopener">Open the 192 × 192 sky comparison ↗</a>
<p>Higher PSNR means less RGB error. Vertical RMS isolates the eight-pixel stripe component in the sky.</p></div>
<div id="disclosure"><div class="legend"><h2>Decoded BP1 record</h2><span id="result"></span></div>
<pre id="record"></pre>
<p>Decoded from the saved PNG pixels when this page was built. Both marked versions returned the same record. This unsigned claim does not verify authorship.</p></div>
</aside>
</main>
<script>
const models=__MODEL_DATA__;
const $=s=>document.querySelector(s), frame=$('#frame');
const versions=['Original','v2','v3'], levels=['fit',1,2,4,8,'sky'];
let model, images=[], selected=2, mode='fit', scale=1, x=0, y=0, holding=false, drag=null;
function pressed(id,n){
  [...document.getElementById(id).children].forEach((b,i)=>b.setAttribute('aria-pressed',i===n));
}
function bind(id,fn){
  [...document.getElementById(id).children].forEach((b,i)=>b.addEventListener('click',e=>{fn(i);if(e.detail>0)frame.focus({preventScroll:true})}));
}
function layout(){
  const w=frame.clientWidth,h=frame.clientHeight,edge=Math.round(model.side*scale);
  const place=(v,length)=>edge<=length?Math.floor((length-edge)/2):Math.round(Math.min(0,Math.max(length-edge,v)));
  x=place(x,w); y=place(y,h);
  frame.classList.toggle('sharp',scale>=1);
  for(const img of images){
    img.style.width=img.style.height=edge+'px';
    img.style.transform='translate('+x+'px, '+y+'px)';
  }
  $('#zoom').textContent=Math.round(scale*100)+'%  ·  '+model.side+' × '+model.side+' px  ·  RGB PNG';
  pressed('zooms',levels.indexOf(mode));
}
function zoom(next,cx=frame.clientWidth/2,cy=frame.clientHeight/2){
  const w=frame.clientWidth,h=frame.clientHeight,old=scale;
  mode=next;
  if(next==='fit'){scale=Math.min(w,h)/model.side;x=y=0}
  else if(next==='sky'){
    scale=Math.max(1,Math.floor(Math.min(w,h)/216));
    x=w/2-112*scale; y=h/2-112*scale;
  }else{
    scale=next; x=cx-(cx-x)*scale/old; y=cy-(cy-y)*scale/old;
  }
  layout();
}
function show(){
  const n=holding?0:selected;
  images.forEach((img,i)=>img.hidden=i!==n);
  pressed('versions',n);
  document.querySelectorAll('th,td').forEach(t=>t.classList.toggle('active',n>0 && t.cellIndex===n));
  $('#counter').textContent=model.label+'  /  '+versions[n];
  $('#record').textContent=JSON.stringify(n?model.record:null,null,2);
  $('#result').textContent=n?'Unsigned':'No record';
  const img=images[n];
  $('#problem').hidden=!(img.complete && !img.naturalWidth);
}
function load(i){
  model=models[i]; pressed('models',i); holding=false;
  for(const img of images) img.remove();
  images=model.paths.map((path,n)=>{
    const img=new Image(); img.alt=model.label+' '+versions[n];
    img.onload=img.onerror=show; img.src=path; frame.append(img);
    return img;
  });
  const body=$('tbody'); body.replaceChildren();
  for(const row of model.rows){
    const tr=body.insertRow();
    for(const value of row) tr.insertCell().textContent=value;
  }
  $('#comparison').href=model.figure;
  $('#step').textContent='v3 step '+model.step;
  show(); zoom('fit');
}
bind('models',load);
bind('versions',i=>{selected=i;holding=false;show()});
bind('zooms',i=>zoom(levels[i]));
frame.addEventListener('pointerdown',e=>{
  if(e.button!==0)return;
  drag=[e.clientX-x,e.clientY-y];frame.setPointerCapture(e.pointerId);
  frame.classList.add('drag');frame.focus({preventScroll:true});
});
frame.addEventListener('pointermove',e=>{
  if(!drag)return;
  x=e.clientX-drag[0];y=e.clientY-drag[1];
  if(mode==='sky')mode=scale;
  layout();
});
frame.addEventListener('lostpointercapture',()=>{drag=null;frame.classList.remove('drag')});
frame.addEventListener('wheel',e=>{
  if(e.ctrlKey || !e.deltaY)return;
  e.preventDefault();
  const r=frame.getBoundingClientRect(),min=Math.min(frame.clientWidth,frame.clientHeight)/model.side;
  const newScale=Math.max(min,Math.min(12,scale*Math.exp(-0.002*e.deltaY)));
  zoom(newScale===min?'fit':newScale,e.clientX-r.left,e.clientY-r.top);
},{passive:false});
document.addEventListener('keydown',e=>{
  if(e.altKey||e.metaKey||e.ctrlKey)return;
  if(['1','2','3'].includes(e.key)){selected=Number(e.key)-1;show()}
  if(e.code==='Space' && !e.target.matches('button,a')){
    e.preventDefault();holding=true;show();
  }
});
function release(){if(holding){holding=false;show()}}
document.addEventListener('keyup',e=>{if(e.code==='Space')release()});
window.addEventListener('blur',release);
new ResizeObserver(()=>{if(mode==='fit'||mode==='sky')zoom(mode);else layout()}).observe(frame);
load(0);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, default=ROOT.parents[2] / "ComfyUI-vae-provenance")
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    sys.path.insert(0, str(args.backend.resolve()))
    from comfy_extras.image_provenance import watermark

    for name, file in [("Vera", "Vera.ttf"), ("Bold", "VeraBd.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(Path(reportlab.__file__).parent / "fonts" / file)))
    if args.model:
        model(args.model, watermark)
        return
    models = [model(slug, watermark) for slug in MODELS]
    data = json.dumps(models, ensure_ascii=False).replace("<", r"\u003c")
    (CURRENT / "review.html").write_text(VIEWER.replace("__MODEL_DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
