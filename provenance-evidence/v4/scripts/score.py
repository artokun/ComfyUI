"""Run after the blind file is sealed. Do not pass templates or expected data to the reader."""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from comfy_extras.image_provenance import payload, portable, watermark

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab"
BLIND = ROOT / "independent"
OUTPUT = ROOT / "results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(votes, claim):
    expected = payload.encode(claim)
    observed = np.packbits(
        ((votes.ravel() > 0).astype(np.uint8) ^ watermark._MASK)[watermark._ORDER[128:]]
    ).tobytes()
    # Oracle boundaries make this an upper bound on recoverable fields.
    ranges = {"timestamp": (4, 8), "uid": (8, 24)}
    offset = 28
    for name, length in zip(payload._FIELDS, expected[24:28], strict=True):
        ranges[name] = (offset, offset + length)
        offset += length
    flags = expected[3] ^ observed[3]
    errs = {"action": int(bool(flags & 1)), "assistive": int(bool(flags & 2))}
    for name, (lo, hi) in ranges.items():
        errs[name] = sum(
            (a ^ b).bit_count() for a, b in zip(observed[lo:hi], expected[lo:hi], strict=True)
        )
    return dict(
        bit_errors=int(np.count_nonzero((votes.ravel() > 0) != watermark._bits(claim))),
        field_bit_errors=errs,
        lengths_match=observed[24:28] == expected[24:28],
    )


def main():
    answers = BLIND / "reads.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-hash", default="5903b5ec557d6a00039cc5881f139f5da324546570044720728c171c84e09617")
    assert digest(answers) == parser.parse_args().frozen_hash
    key = json.loads((LAB / "key.json").read_text())
    blinded = json.loads(answers.read_text())
    assert len(blinded) == len(key["rows"]) == 36
    report = {k: v for k, v in key.items() if k != "rows"}
    report.update(independent_read_hash=digest(answers), trials=[], counts={})
    for t in key["rows"]:
        source = t["source"]
        before = ROOT.parent / "v3"
        original = before / (
            "nano/original.png" if source == "nano" else "output/images/" + source + "-off.png"
        )
        assert digest(original) == t["before_sha256"]
        file = BLIND / "sealed" / t["file"]
        entry = blinded.pop(t["file"])
        assert digest(file) == entry["sha256"] == t["sha256"]
        ref = t["expected"]
        result = dict(
            source=source,
            seed=t["seed"],
            marked=bool(ref),
            sha256=t["sha256"],
            source_sha256=t["before_sha256"],
            reconstruction_psnr=t["rgb_psnr"],
        )
        for mode in ("default", "recover"):
            match = ref == entry[mode]
            outcome = (
                ("exact" if ref else "null") if match else ("wrong" if entry[mode] else "missing")
            )
            assert outcome != "wrong"
            result[mode] = outcome
            report["counts"].setdefault(source, {}).setdefault(mode, Counter())[outcome] += 1
        if ref:
            decoded = np.asarray(Image.open(file))
            estimate, _ = portable.reconstruction_votes(decoded)
            result["before_ecc"] = compare(estimate, ref)
            result["pilot_bits_correct"] = int(np.sum(estimate.ravel() * watermark._PILOT > 0))
            result["baseline"] = compare(
                watermark._votes(
                    decoded,
                    profile=portable.still_profile(np.asarray(Image.open(original).convert("RGB"))),
                ),
                ref,
            )
        report["trials"].append(result)
    assert not blinded
    for group in ("missing", "all"):
        trials = [
            t
            for t in report["trials"]
            if t["marked"] and (group == "all" or t["recover"] == "missing")
        ]
        good = Counter()
        for t in trials:
            err = t["before_ecc"]["field_bit_errors"]
            good.update({k: int(v == 0) for k, v in err.items()})
        summary = dict(
            total=len(trials),
            exact_raw_fields=good,
            exact_lengths=sum(t["before_ecc"]["lengths_match"] for t in trials),
        )
        print(group, summary)
        report["fields_" + group] = summary
    for row in report["trials"]:
        if row["marked"]:
            print(
                row["source"],
                row["seed"],
                row["recover"],
                row["baseline"]["bit_errors"],
                row["before_ecc"]["bit_errors"],
            )
    (OUTPUT / "independent.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
