"""Apply an independently verified crop to a known original LA challenge volume."""

import hashlib
import json
from pathlib import Path

import numpy as np

from server.volumes import UploadError


CROP_REGISTRY = Path(__file__).with_name("la_crops.json")


def raw_digest(array: np.ndarray) -> str:
    if array.dtype.kind not in "iu" or int(array.min()) < 0 or int(array.max()) > 255:
        raise UploadError("LA NIfTI requires the original 8-bit cardiac MRI voxel values.")
    # Normalize storage layout and dtype so a lossless NIfTI export can match the NRRD.
    values = np.ascontiguousarray(array, dtype=np.uint8)
    return hashlib.sha256(memoryview(values).cast("B")).hexdigest()


def crop_la(array: np.ndarray, record: dict) -> np.ndarray:
    x0, x1, y0, y1 = record["crop_xy"]
    return array[x0:x1, y0:y1, :]


def normalize_crop(array: np.ndarray, record: dict) -> np.ndarray:
    cropped = crop_la(array, record)
    return ((cropped - record["mean"]) / record["std"]).astype(np.float32)


def prepare_la_pair(
    array: np.ndarray, label: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if not CROP_REGISTRY.exists():
        raise UploadError("The local LA crop registry is missing. Use a prepared H5 for this case.")
    records = json.loads(CROP_REGISTRY.read_text(encoding="utf-8"))
    record = records.get(raw_digest(array))
    if record is None or record["source_shape"] != list(array.shape):
        raise UploadError("This LA scan has no verified crop. Use a registered original LA NRRD or NIfTI, or a prepared H5.")
    reference = None if label is None else crop_la(label, record)
    return normalize_crop(array, record), reference
