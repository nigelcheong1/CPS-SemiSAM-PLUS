"""Build bounded display surfaces on the same voxel grid as the slice atlas."""

from pathlib import Path
from struct import pack

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes


MAX_FACES = 320_000


def brain_outline(scan: np.ndarray) -> np.ndarray | None:
    # Skull-stripped FLAIR has a constant exterior, even after z-normalisation.
    border = np.concatenate([np.take(scan, (0, -1), axis=axis).ravel() for axis in range(3)])
    values, counts = np.unique(border, return_counts=True)
    index = counts.argmax()
    if counts[index] < border.size * 0.35:
        return None
    foreground = scan != values[index]
    if not foreground.any():
        return None
    regions, _ = ndimage.label(foreground)
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(regions == sizes.argmax())


def write_surface(path: Path, mask: np.ndarray) -> bool:
    """Store positions and triangle indices for Three.js. Return whether stride changed."""
    transitions = sum(np.count_nonzero(np.diff(mask, axis=axis)) for axis in range(3))
    stride = 1 if transitions <= MAX_FACES // 2 else 2
    while True:
        vertices, faces, *_ = marching_cubes(
            np.pad(mask, stride), level=0.5, step_size=stride, allow_degenerate=False,
        )
        if len(faces) <= MAX_FACES:
            break
        stride *= 2
    # Slice-major array coordinates map to Y up, with image rows going toward -Z.
    # Half-voxel edges and slice centres share the same origin and uniform scale.
    midpoint = (np.asarray(mask.shape) - 1) / 2
    centred = (vertices - stride - midpoint) / max(mask.shape)
    positions = np.ascontiguousarray(centred[:, (2, 0, 1)] * [1, 1, -1], dtype="<f4")
    triangles = np.ascontiguousarray(faces, dtype="<u4")
    with path.open("wb") as stream:
        stream.write(pack("<II", len(positions), triangles.size))
        stream.write(memoryview(positions).cast("B"))
        stream.write(memoryview(triangles).cast("B"))
    return stride != 1


def write_surfaces(
    destination: Path, image: np.ndarray, masks: dict[str, np.ndarray], axis: int, task: str, base: str,
) -> dict:
    volumes = dict(masks)
    if task == "brain":
        outline = brain_outline(image)
        if outline is not None:
            volumes["brain"] = outline

    surfaces = {}
    for kind, mask in volumes.items():
        if not mask.any():
            surfaces[kind] = {"empty": True}
            continue
        name = f"surface-{kind}.bin"
        simplified = write_surface(destination / name, np.moveaxis(mask, axis, 0))
        surfaces[kind] = {"url": f"{base}/{name}", "simplified": simplified}
    return surfaces
