"""Reproduce the archived BraTS 2019 FLAIR preparation on the raw source grid."""

import numpy as np

from server.volumes import UploadError


def prepare_brats(array: np.ndarray) -> np.ndarray:
    return prepare_brats_pair(array, None)[0]


def prepare_brats_pair(
    array: np.ndarray, label: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if array.shape != (240, 240, 155):
        raise UploadError("Use a skull-stripped BraTS 2019 FLAIR volume on the 240 × 240 × 155 source grid.")

    # The archived SimpleITK reader hands the preparation code Z, Y, X.
    volume = np.ascontiguousarray(array.transpose(2, 1, 0))
    foreground = np.nonzero(volume)
    if not foreground[0].size:
        raise UploadError("The BraTS FLAIR volume needs a nonzero brain region.")
    # The historical crop uses each largest foreground index as the exclusive end.
    bounds = tuple(slice(int(axis.min()), int(axis.max())) for axis in foreground)
    cropped = np.ascontiguousarray(volume[bounds])
    if any(length < 2 for length in cropped.shape):
        raise UploadError("The nonzero BraTS region is too small to preprocess.")

    values, counts = np.unique(cropped, return_counts=True)
    cumulative = counts.cumsum() / cropped.size
    ceiling = values[np.searchsorted(cumulative, 0.999)]
    clipped = np.clip(cropped, cropped.min(), ceiling)
    positive = clipped[clipped > 0]
    if not positive.size:
        raise UploadError("Use an original BraTS FLAIR volume with positive brain intensities.")
    mean, deviation = positive.mean(), positive.std()
    if not np.isfinite(deviation) or deviation == 0:
        raise UploadError("The BraTS brain region needs varying FLAIR intensities.")
    image = ((clipped - mean) / deviation).astype(np.float32)
    reference = None if label is None else label.transpose(2, 1, 0)[bounds]
    return image, reference
