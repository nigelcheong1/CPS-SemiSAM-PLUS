"""Export a registered scan atlas and independent transparent mask atlases."""

from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


MASK_COLOURS = {
    "baseline": (112, 183, 247),
    "cps": (115, 234, 193),
    "reference": (255, 202, 103),
}


def write_atlases(destination: Path, image: np.ndarray, masks: dict[str, np.ndarray], axis: int) -> dict:
    scans = np.moveaxis(image, axis, 0)
    count, height, width = scans.shape
    columns = min(count, max(10, ceil(count / (8192 // height))))
    size = (columns * width, ceil(count / columns) * height)

    # A single intensity window and layout are shared by the scan and every mask.
    low, high = np.percentile(image[image != 0].astype(np.float64), [1, 99.5])
    if high <= low:
        low, high = float(image.min()), float(image.max())
    windowed = np.empty((height, width), dtype=np.float64)
    source = Image.new("L", size)
    for index, scan in enumerate(scans):
        offset = (index % columns * width, index // columns * height)
        np.subtract(scan, low, out=windowed, dtype=np.float64)
        np.clip(windowed / (high - low), 0, 1, out=windowed)
        source.paste(Image.fromarray((windowed * 255).astype(np.uint8)), offset)
    source.save(destination / "input.webp", quality=89, method=2)

    activity = np.zeros(count, dtype=np.int64)
    for kind, mask in masks.items():
        atlas = Image.new("RGBA", size)
        slices = np.moveaxis(mask, axis, 0)
        colour = MASK_COLOURS[kind]
        for index, layer in enumerate(slices):
            offset = (index % columns * width, index // columns * height)
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
            pixels[layer] = (*colour, 78)
            pixels[layer & ~binary_erosion(layer)] = (*colour, 255)
            atlas.paste(Image.fromarray(pixels), offset)
        atlas.save(destination / f"{kind}.png", compress_level=4)
        activity += slices.sum(axis=(1, 2))

    return {
        "count": count, "width": width, "height": height, "columns": columns,
        "focus": int(activity.argmax()) if activity.any() else count // 2,
    }
