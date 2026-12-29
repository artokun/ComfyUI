"""Read unsigned pixel records only. No file metadata or reference values are consulted."""

import argparse
import json

import av
import numpy as np
from PIL import Image

from comfy_extras.image_provenance import watermark


def inspect_image(path, recover=False):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    return watermark.recover(pixels)[0] if recover else watermark.extract(pixels)


def inspect_video(path):
    with av.open(str(path)) as video:
        return watermark.extract_video(
            frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("medium", choices=["image", "video"])
    parser.add_argument("path")
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    record = (
        inspect_video(args.path)
        if args.medium == "video"
        else inspect_image(args.path, args.recover)
    )
    print(json.dumps(record, indent=2))
