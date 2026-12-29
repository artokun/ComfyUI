"""Verify independent stress runs and summarize first-pass file growth by source."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = ("stress", "replay-stress", "stress-new")


def load(name):
    d = json.loads((ROOT / f"{name}.json").read_text())
    script = ROOT / ("stress.py" if name == "stress" else "stress_extended.py")
    assert sha256(script.read_bytes()).hexdigest() == d["script_sha256"]
    assert len(d["rows"]) == 42
    assert all(
        Counter(r["reads"][key] for r in d["rows"]) == Counter(stats)
        for key, stats in d["summary"].items()
    )
    return d


def cases(d):
    return {(row["source"], row["source_crf"], row["record_index"]): row for row in d["rows"]}


def summarize(rows):
    summary = []
    for name in ("wan", "pan", "weave"):
        for crf in (23, 28):
            off = rows[(name, crf, None)]
            marked = [rows[(name, crf, idx)] for idx in range(6)]
            baseline = off["bytes"] * len(marked)
            total = sum(r["bytes"] for r in marked)
            summary.append(
                dict(
                    source=name,
                    source_crf=crf,
                    off_bytes=off["bytes"],
                    marked_total_bytes=total,
                    marked_count=len(marked),
                    growth_pct=round(100 * (total / baseline - 1), 3),
                    peak_growth_pct=round(
                        100 * (max(r["bytes"] for r in marked) / off["bytes"] - 1), 3
                    ),
                    reads={
                        key: dict(Counter(m["reads"][key] for m in marked)) for key in off["reads"]
                    },
                    control_reads=off["reads"],
                )
            )
    return summary


if __name__ == "__main__":
    old, replay, fresh = map(load, NAMES)
    assert old["sources"] == replay["sources"] == fresh["sources"]
    assert old["records"] == replay["records"]
    assert replay["code_sha256"] == fresh["code_sha256"]
    assert replay["binary_sha256"] == fresh["binary_sha256"]
    assert (
        len(
            {r["uid"] for data in (old, fresh) for batch in data["records"].values() for r in batch}
        )
        == 36
    )
    baseline, a, b = map(cases, (old, replay, fresh))
    assert baseline.keys() == a.keys() == b.keys() and len(baseline) == 42
    matched = Counter()
    for key, row in baseline.items():
        name, _, rec = key
        identical = row["mp4_sha256"] == a[key]["mp4_sha256"]
        if rec is None:
            assert identical and row["mp4_sha256"] == b[key]["mp4_sha256"]
        if identical:
            matched[name] += 1
    summary = dict(
        inputs={k: sha256((ROOT / (k + ".json")).read_bytes()).hexdigest() for k in NAMES},
        method="Growth compares summed first-pass MP4 bytes over six records against six copies of the control for that source and CRF. Each match compares an entire first-pass MP4 SHA-256 with its paired original-run value.",
        same_control_hashes=6,
        same_replay_hashes_out_of_14_per_source=dict(matched),
        results={k: summarize(rows) for k, rows in zip(NAMES, (baseline, a, b))},
    )
    (ROOT / "stress-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Same first-pass hashes", matched)
    for k, table in summary["results"].items():
        print(
            k,
            [(r["source"], r["source_crf"], r["growth_pct"], r["peak_growth_pct"]) for r in table],
        )
