"""Recompute per-trial size overhead, benchmark quality and suite totals."""

from pathlib import Path
from statistics import median
import json, math, hashlib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
DATA = OUT / "data"
PREV = ROOT.parent / "v2" / "output" / "data"
BLIND = ROOT / "blind"


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip_table():
    before = load(PREV / "clips.json")["sources"]
    clips = load(DATA / "clips.json")["sources"]
    exp = load(DATA / "expected.json")
    assert len(exp) == 22
    assert load(DATA / "server.json")["records"] == exp
    result = []
    for name in ("pan", "wan"):
        a, b = before[name], clips[name]
        for key in ("source_rgb_sha256", "latent_sha256", "shape"):
            assert a[key] == b[key]
        assert [x["record"] for x in a["marks"]] == [x["record"] for x in b["marks"]]
        for r in b["trials"]:
            path = OUT / "video" / r["file"]
            assert r["record"] == exp[path.name] and r["exact"] and r["incorrect_frames"] == 0
            assert r["bytes"] == path.stat().st_size and r["sha256"] == digest(path)
        for q in (23, 28):
            row = dict(clip=name, crf=q)
            for version, s in [("v2", a), ("v3", b)]:
                trials = [item for item in s["trials"] if item["crf"] == q]
                (off,) = [t for t in trials if "-off-" in t["file"]]
                if version == "v2":
                    ref = off["sha256"]
                else:
                    assert ref == off["sha256"]
                row["off"] = off["bytes"]
                sizes = [t["bytes"] for t in trials if "-on" in t["file"]]
                assert len(sizes) == 3
                row[version] = sizes
                row[version + "_growth_pct"] = 100 * (sum(sizes) / (3 * row["off"]) - 1)
            result.append(row)
    totals = dict(off=sum(r["off"] * 3 for r in result))
    for version in ("v2", "v3"):
        totals[version] = sum(sum(r[version]) for r in result)
        totals[version + "_growth_pct"] = 100 * (totals[version] / totals["off"] - 1)
    return dict(cases=result, totals=totals)


def timing():
    sd = load(DATA / "benchmark.json")
    rows = []

    def check(b, name, path, prefix):
        delta = [y - x for x, y in zip(b["off_ms"], b["on_ms"], strict=True)]
        assert len(delta) == 20 and math.isclose(median(delta), b["paired_delta_median"])
        for flag in ("off", "on"):
            assert median(b[flag + "_ms"]) == b[flag + "_median"]
        psnr = None
        if (path / (prefix + "-off.png")).exists():
            off, on = [
                np.array(Image.open(path / (prefix + "-" + flag + ".png")), float)
                for flag in ("off", "on")
            ]
            psnr = 10 * math.log10(255**2 / np.square(on - off).mean())
            assert np.array_equal(off, np.asarray(Image.open(OUT / "images" / (name + "-off.png"))))
            if "psnr_db" in b:
                assert abs(psnr - b["psnr_db"]) < 1e-4
        rows.append(
            dict(
                name=name,
                side=b["size"],
                off_ms=b["off_median"],
                on_ms=b["on_median"],
                paired_ms=median(delta),
                rgb_psnr_db=psnr,
            )
        )

    for b in sd["results"]:
        check(b, str(b["size"]), OUT / "timing", str(b["size"]))
    for name, dir in [("krea2", "timing"), ("minimax-h3", "h3-timing")]:
        folder = ROOT / "models" / dir
        b = load(folder / "benchmark.json")
        assert b["identical_to_original"] and b["sha256_binary"] == sd["sha256_binary"]
        for file, sha in b["sha256"].items():
            if (folder / file).exists():
                assert digest(folder / file) == sha
        check(b, name, folder, name + "-timed")
    return rows


def jpeg():
    result = {}
    for q in range(95, 69, -5):
        rows = [
            load(BLIND / f"crops-{name}-q{q}.json")["counts_by_group"]
            for name in ("krea2", "minimax-h3")
        ]
        for groups in rows:
            for group, counts in groups.items():
                for v in counts.values():
                    assert not v["F"] and not v["W"] and v["E"] + v["M"] == v["N"]
        result[str(q)] = {
            mode: sum(c[mode]["E"] for r in rows for c in r.values())
            for mode in ("default", "recover")
        }
    return result


def counts():
    result = {k: 0 for k in ("default", "recover", "controls")}
    for key in (
        "results",
        "krea2-results",
        "minimax-h3-results",
        "krea2-extra-results",
        "minimax-h3-extra-results",
        "h3-holdout",
    ):
        report = load(BLIND / (key + ".json"))["counts_excluding_originals"]
        for mode, v in report.items():
            assert not v["F"] and not v["W"] and v["E"] + v["M"] == v["N"]
            result[mode] += v["E"]
        result["controls"] += report["default"]["N"]
    return result


if __name__ == "__main__":
    d = dict(clips=clip_table(), timings=timing(), jpeg_per_20=jpeg(), other_edits=counts())
    print(json.dumps(d, indent=2))
    path = DATA / "summary.json"
    if path.exists():
        previous = load(path)
        for r in d["timings"]:
            if r["name"] == "minimax-h3" and not r["rgb_psnr_db"]:
                print(
                    "H3 PSNR omitted from the local rerun because the authorized pixel pair is absent."
                )
                r["rgb_psnr_db"] = previous["timings"][-1]["rgb_psnr_db"]
        assert d == previous
    else:
        path.write_text(json.dumps(d, indent=2) + "\n")
