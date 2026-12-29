"""Read every PNG in one directory with both modes of the public image reader.

Run with read_public on PYTHONPATH. Outputs are marked read-only. The
result SHA-256 sidecar can be checked with shasum -a 256 -c in the output folder.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

from read_public import inspect_image


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_one(path):
    digest = sha256(path)
    default = inspect_image(path)
    recover = inspect_image(path, recover=True)
    if sha256(path) != digest:
        raise RuntimeError(f"Input changed during reading: {path.name}")
    return path.name, {"default": default, "recover": recover, "sha256": digest}


def pngs(directory):
    return sorted(path for path in directory.iterdir()
                  if path.suffix.lower() == ".png" and path.is_file())


def freeze(path, payload):
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o444)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reads.json"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    output = args.output
    checksum = output.with_name(output.name + ".sha256")
    if output.exists() or checksum.exists():
        parser.error("Choose a fresh output file to preserve previous results.")
    inputs = pngs(args.directory)
    if not inputs:
        parser.error("No PNG inputs.")
    readings = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, record in pool.map(inspect_one, inputs):
            readings[name] = record
            print(f"Read {len(readings)}/{len(inputs)}", flush=True)
    if inputs != pngs(args.directory) or any(sha256(p) != readings[p.name]["sha256"] for p in inputs):
        raise RuntimeError("Input set changed before results were frozen.")
    data = (json.dumps(readings, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    freeze(output, data)
    digest = hashlib.sha256(data).hexdigest()
    if sha256(output) != digest:
        raise RuntimeError("Output checksum mismatch.")
    freeze(checksum, f"{digest}  {output.name}\n".encode())
    print(f"Frozen {len(readings)} records in {output} (sha256 {digest})")


if __name__ == "__main__":
    main()
