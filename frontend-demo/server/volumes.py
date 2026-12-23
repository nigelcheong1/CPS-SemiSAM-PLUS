"""Validate the prepared H5 input without following HDF5 links."""

from math import prod
from pathlib import Path

import h5py
import numpy as np


MAX_UPLOAD_BYTES = 80 * 1024 * 1024
MAX_AXIS = 512
MAX_VOXELS = 16 * 1024 * 1024
MAX_SOURCE_AXIS = 768
MAX_SOURCE_VOXELS = 48 * 1024 * 1024
SOURCE_EXTENSIONS = (".nii.gz", ".nrrd")


class UploadError(ValueError):
    """Validation message that can be shown to the presenter."""


def embedded_array(file: h5py.File, name: str) -> h5py.Dataset:
    if not isinstance(file.get(name, getlink=True), h5py.HardLink):
        raise UploadError(f"The H5 needs an embedded {name} dataset.")
    dataset = file[name]
    if not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external:
        raise UploadError(f"The H5 needs an embedded {name} dataset.")
    if dataset.dtype.kind not in "fiub" or dataset.dtype.itemsize > 8:
        raise UploadError(f"The {name} dataset must contain numeric values.")

    creation = dataset.id.get_create_plist()
    filters = [creation.get_filter(index)[0] for index in range(creation.get_nfilters())]
    if any(identifier not in range(1, 7) for identifier in filters):
        raise UploadError(f"The {name} dataset uses an unsupported HDF5 filter.")
    if dataset.chunks and prod(dataset.chunks) > MAX_VOXELS:
        raise UploadError(f"The {name} dataset has oversized HDF5 chunks.")
    return dataset


def load_volume(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        with h5py.File(path, "r") as file:
            dataset = embedded_array(file, "image")
            if dataset.ndim != 3 or any(not 2 <= size <= MAX_AXIS for size in dataset.shape):
                raise UploadError("Use a prepared H5 with a 3D image array of 2–512 voxels per axis.")
            if dataset.size > MAX_VOXELS:
                raise UploadError("The prepared volume exceeds 16 million voxels.")
            with np.errstate(over="ignore", invalid="ignore"):
                image = np.asarray(dataset, dtype=np.float32)
            if not np.isfinite(image).all() or image.min() == image.max():
                raise UploadError("The image needs finite, nonconstant MRI intensities.")

            if "label" not in file:
                return image, None
            dataset = embedded_array(file, "label")
            if dataset.shape != image.shape:
                raise UploadError("The label grid must match the image grid.")
            labels = dataset[:]
            if not np.all((labels == 0) | (labels == 1)):
                raise UploadError("The label must be a binary mask with values 0 and 1.")
            return image, labels.astype(bool)
    except (OSError, TypeError, OverflowError) as error:
        raise UploadError("This file could not be read as a prepared MRI H5 volume.") from error
