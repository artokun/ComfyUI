"""Open the delivered MP4 files over the stock ComfyUI video nodes on loopback."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

results = Path(os.getenv("BP_RESULTS", Path(__file__).resolve().parents[1] / "output"))
expected = json.loads((results / "data" / "expected.json").read_text())
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def api(path, data=None):
    req = Request(
        f"http://127.0.0.1:{port}" + path,
        None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=15) as response:
        return json.load(response)


def graph(name):
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": name}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "ReadVideoProvenance", "inputs": {"images": ["2", 0]}},
        "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
    }


def read(name):
    pid = api("/prompt", {"prompt": graph(name)})["prompt_id"]
    for _ in range(300):
        item = api("/history/" + pid).get(pid)
        if item:
            assert item["status"]["status_str"] == "success", str(item["status"])[-440:]
            return json.loads(item["outputs"]["4"]["text"][0])
        time.sleep(0.2)
    raise TimeoutError(name)


with tempfile.TemporaryDirectory() as tmp:
    proc = subprocess.Popen(
        [
            sys.executable,
            "main.py",
            "--cpu",
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--base-directory",
            tmp,
            "--disable-all-custom-nodes",
            "--offline",
            "--disable-auto-launch",
            "--disable-assets",
            "--disable-metadata",
            "--input-directory",
            str(results / "video"),
        ]
    )
    try:
        for _ in range(80):
            if proc.poll() is not None:
                raise RuntimeError("Test server exited")
            try:
                api("/system_stats")
                break
            except OSError:
                time.sleep(1)
        for cls in (
            "VAEDecode",
            "VAEDecodeTiled",
            "EmbedVideoProvenance",
            "ReadVideoProvenance",
        ):
            info = api("/object_info/" + cls)[cls]
            if cls.startswith("VAE"):
                assert (
                    info["input"]["optional"]["embed_provenance"][1]["default"] is True
                )
        actual = {}
        for name in sorted(expected):
            actual[name] = read(name)
            print("CHECK", name, actual[name] == expected[name], flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)
    report = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        example=graph("wan-on1-28.mp4"),
        records=actual,
        exact=(actual == expected),
    )
    (results / "data" / "server.json").write_text(json.dumps(report, indent=2))
    assert actual == expected
