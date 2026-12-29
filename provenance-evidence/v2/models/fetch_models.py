"""Fetch pinned public checkpoints into the selected scratch folder. Run only on the test GPU host."""

import concurrent.futures
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import requests

work = Path(__file__).resolve().parent
chunksize = 32 * 1024 * 1024
start = time.time()


def fetch(a):
    target = work / a["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".part")
    size = a["size"]
    if not target.exists():
        url = (
            "https://huggingface.co/"
            + a["repo"]
            + "/resolve/"
            + a["revision"]
            + "/"
            + a["file"]
        )
        if not temp.exists():
            if shutil.disk_usage(work).free < size + 8 * 1024**3:
                raise RuntimeError("insufficient free space")
            with open(temp, "wb") as f:
                f.truncate(size)

        def read(i):
            first = i * chunksize
            last = min(first + chunksize, size) - 1
            for attempt in range(5):
                try:
                    with requests.get(
                        url,
                        headers={"Range": f"bytes={first}-{last}"},
                        stream=True,
                        timeout=(10, 40),
                    ) as r:
                        if (
                            r.status_code != 206
                            or r.headers.get("Content-Range")
                            != f"bytes {first}-{last}/{size}"
                        ):
                            raise ValueError(
                                str(r.status_code)
                                + " "
                                + str(r.headers.get("Content-Range"))
                            )
                        with open(temp, "r+b") as f:
                            f.seek(first)
                            for data in r.iter_content(1024 * 1024):
                                f.write(data)
                            if f.tell() != last + 1:
                                raise ValueError("incomplete response")
                    return i
                except Exception as e:
                    print("retry", i, type(e).__name__, str(e)[:35], flush=True)
                    time.sleep(2 + attempt * 3)
            raise RuntimeError(f"chunk {i} unavailable")

        print("start", target.name, flush=True)
        t = time.time()
        done = temp.with_suffix(".done")
        seen = set(map(int, done.read_text().split())) if done.exists() else set()
        count = (size + chunksize - 1) // chunksize
        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool,
            done.open("a") as log,
        ):
            futures = [pool.submit(read, i) for i in range(count) if i not in seen]
            for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
                i = future.result()
                print(i, file=log, flush=True)
                if n == 1 or n % 12 == 0 or n == len(futures):
                    print(
                        target.name,
                        len(seen) + n,
                        "/",
                        count,
                        round(n * chunksize / (time.time() - t) / 1e6, 1),
                        "MB/s",
                        round(time.time() - start, 1),
                        "s",
                        flush=True,
                    )
        temp.replace(target)
        done.unlink(missing_ok=True)
    with target.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    if sha != a["sha256"]:
        raise ValueError("hash mismatch " + target.name)
    print("verified", target.name, sha, flush=True)


if __name__ == "__main__":
    data = json.loads((work / "checkpoints.json").read_text())
    assert sum(a["size"] for a in data) < 75 * 10**9
    requested = set(sys.argv[1:])
    if not requested or not requested <= {item["repo"].split("/")[1] for item in data}:
        raise SystemExit(
            "Specify the exact model repository name, e.g. python fetch_models.py Krea-2"
        )
    for item in data:
        if item["repo"].split("/")[1] in requested:
            fetch(item)
