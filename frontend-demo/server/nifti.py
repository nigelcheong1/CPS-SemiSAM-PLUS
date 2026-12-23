"""Load source scans and prepared exports onto the established model voxel grids."""

import gzip
from math import prod
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal
import zlib

import nibabel as nib
import numpy as np

from server.brats_nifti import prepare_brats_pair
from server.la_nifti import prepare_la_pair
from server.nrrd import read_nrrd
from server.volumes import MAX_AXIS, MAX_SOURCE_AXIS, MAX_SOURCE_VOXELS, MAX_VOXELS, UploadError


MAX_DECODED_BYTES = 4 * MAX_SOURCE_VOXELS + 1024 * 1024
CHUNK = 1024 * 1024
PREPARED_NIFTI_DESCRIPTION = {
    "brain": b"CPS-SemiSAM+ prepared/v1 brain",
    "atrium": b"CPS-SemiSAM+ prepared/v1 atrium",
}


def read_source_nifti(path: Path) -> np.ndarray:
    """Decode a single-file NIfTI-1 and return its raw voxels in LPS index order."""
    return read_nifti_grid(path)[0]


def lps_orientation(affine: np.ndarray, format_name: str, prepared_task: str | None = None) -> np.ndarray:
    if not np.isfinite(affine).all():
        raise UploadError(f"The {format_name} orientation transform is invalid.")
    directions = np.abs(affine[:3, :3])
    spacing = np.linalg.norm(directions, axis=0)
    aligned = directions > 1e-4
    if not np.all(aligned.sum(axis=0) == 1) or not np.all(aligned.sum(axis=1) == 1):
        raise UploadError(f"Use an axis-aligned {format_name} export of the original dataset.")
    if prepared_task is None and not np.allclose(spacing, 1.0, atol=1e-4, rtol=0):
        raise UploadError(f"Use the original 1 mm voxel grid for this demo's {format_name} preprocessing.")
    target = nib.orientations.axcodes2ornt(("L", "P", "S"))
    return nib.orientations.ornt_transform(nib.orientations.io_orientation(affine), target)


def read_nifti_grid(path: Path, *, is_label: bool = False) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Return canonically ordered LPS voxels, their affine and any prepared task."""
    try:
        with TemporaryFile(dir=path.parent) as source, gzip.open(path, "rb") as compressed:
            stored_bytes = 0
            while chunk := compressed.read(CHUNK):
                stored_bytes += len(chunk)
                if stored_bytes > MAX_DECODED_BYTES:
                    raise UploadError("The expanded NIfTI exceeds the local MRI size limit.")
                source.write(chunk)
            source.seek(0)
            block = source.read(348)
            if len(block) != 348:
                raise UploadError("The compressed file has no complete NIfTI-1 header.")
            header = nib.Nifti1Header(block, check=False)
            if header["magic"].item() != b"n+1" or int(header["dim"][0]) != 3:
                raise UploadError("Use a single-file, single-channel 3D NIfTI-1 volume.")
            if int(header["sizeof_hdr"]) != 348:
                raise UploadError("The NIfTI header is invalid.")
            shape = header.get_data_shape()
            dtype = header.get_data_dtype()
            description = header["descrip"].item()
            prepared_task = next(
                (task for task, marker in PREPARED_NIFTI_DESCRIPTION.items() if description == marker), None,
            )
            if any(not 2 <= size <= MAX_SOURCE_AXIS for size in shape) or prod(shape) > MAX_SOURCE_VOXELS:
                raise UploadError("The NIfTI source grid exceeds the local MRI size limit.")
            if is_label and (dtype.kind not in "iuf" or dtype.itemsize > 4):
                raise UploadError("Use a label volume with scalar voxel values of up to 32 bits.")
            if not is_label:
                if prepared_task is not None and (dtype.kind != "f" or dtype.itemsize != 4):
                    raise UploadError("A prepared NIfTI MRI must preserve its float32 model input values.")
                if prepared_task is None and (dtype.kind not in "iu" or dtype.itemsize > 4):
                    raise UploadError("Use the original integer-intensity MRI or a prepared NIfTI export from the demo.")
            offset = float(header["vox_offset"])
            if not np.isfinite(offset) or not offset.is_integer() or not 352 <= offset <= stored_bytes - prod(shape) * dtype.itemsize:
                raise UploadError("The NIfTI voxel data are missing or truncated.")
            slope, intercept = header.get_slope_inter()
            if slope not in (None, 1.0) or intercept not in (None, 0.0):
                raise UploadError("Use an unscaled NIfTI export that preserves the original voxel values.")
            if not (header["qform_code"] or header["sform_code"]):
                raise UploadError("The NIfTI needs an orientation transform from its source MRI.")
            affine = header.get_best_affine()
            orientation = lps_orientation(affine, "NIfTI", prepared_task)
            proxy = nib.arrayproxy.ArrayProxy(source, header, mmap=False)
            voxels = nib.orientations.apply_orientation(proxy.get_unscaled(), orientation)
            return voxels, affine @ nib.orientations.inv_ornt_aff(orientation, shape), prepared_task
    except (OSError, EOFError, zlib.error, ValueError, nib.spatialimages.HeaderDataError) as error:
        if isinstance(error, UploadError):
            raise
        raise UploadError("This file could not be read as a supported 3D .nii.gz volume.") from error


def read_volume_grid(path: Path, *, is_label: bool = False) -> tuple[np.ndarray, np.ndarray, str | None]:
    if path.suffix.lower() != ".nrrd":
        return read_nifti_grid(path, is_label=is_label)
    voxels, affine = read_nrrd(path, is_label=is_label)
    orientation = lps_orientation(affine, "NRRD")
    canonical = nib.orientations.apply_orientation(voxels, orientation)
    return canonical, affine @ nib.orientations.inv_ornt_aff(orientation, voxels.shape), None


def read_reference(
    path: Path, volume: np.ndarray, affine: np.ndarray, task: Literal["brain", "atrium"],
    prepared_task: str | None = None,
) -> np.ndarray:
    try:
        label, label_affine, reference_task = read_volume_grid(path, is_label=True)
    except UploadError as error:
        raise UploadError(f"Expert label: {error}") from error
    if reference_task != prepared_task:
        raise UploadError("Expert label must come from the matching scan export.")
    if label.shape != volume.shape or not np.allclose(label_affine, affine, atol=1e-3, rtol=0):
        raise UploadError("Expert label must match the MRI's original grid, spacing and position.")
    values = set(np.unique(label))
    allowed = {0, 1, 2, 4} if task == "brain" else {0, 1}
    if not (values <= allowed or values <= {0, 255}):
        if task == "brain":
            raise UploadError("Expert label must be a binary mask or use BraTS 2019 labels 0, 1, 2 and 4.")
        raise UploadError("Expert label must be a binary left atrial cavity mask.")
    return label != 0


def prepare_nifti(path: Path, task: Literal["brain", "atrium"]) -> np.ndarray:
    return prepare_nifti_pair(path, task)[0]


def prepare_nifti_pair(
    path: Path, task: Literal["brain", "atrium"], reference_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    return prepare_volume_pair(path, task, reference_path)


def prepare_volume_pair(
    path: Path, task: Literal["brain", "atrium"], reference_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if task not in PREPARED_NIFTI_DESCRIPTION:
        raise UploadError("Choose BraTS or left atrial segmentation for the MRI volume.")
    volume, affine, prepared_task = read_volume_grid(path)
    if prepared_task is not None and prepared_task != task:
        raise UploadError("Choose the matching segmentation task for this prepared NIfTI MRI.")
    label = None
    if reference_path is not None:
        label = read_reference(reference_path, volume, affine, task, prepared_task)
    if prepared_task == "brain":
        # The export stores physical XYZ indices. The brain model consumes ZYX.
        prepared = volume.transpose(2, 1, 0)
        reference = None if label is None else label.transpose(2, 1, 0)
    elif prepared_task == "atrium":
        prepared, reference = volume, label
    elif task == "brain":
        prepared, reference = prepare_brats_pair(volume, label)
    else:
        prepared, reference = prepare_la_pair(volume, label)
    if (prepared.ndim != 3 or any(not 2 <= axis <= MAX_AXIS for axis in prepared.shape)
            or prepared.size > MAX_VOXELS):
        raise UploadError("The prepared MRI grid exceeds the supported model volume size.")
    if not np.isfinite(prepared).all() or prepared.min() == prepared.max():
        raise UploadError("The prepared MRI needs finite, nonconstant intensities.")
    return np.ascontiguousarray(prepared, dtype=np.float32), reference
