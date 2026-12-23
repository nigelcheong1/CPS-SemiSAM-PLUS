"""Decode self-contained 3D NRRD scans and label maps with SimpleITK."""

from math import prod
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from server.volumes import MAX_SOURCE_AXIS, MAX_SOURCE_VOXELS, UploadError


MAX_HEADER_BYTES = 64 * 1024
INTEGER_PIXELS = {sitk.sitkInt8, sitk.sitkUInt8, sitk.sitkInt16, sitk.sitkUInt16, sitk.sitkInt32, sitk.sitkUInt32}
ANATOMICAL_SPACES = {b"lps", b"ras", b"las", b"left-posterior-superior", b"right-anterior-superior", b"left-anterior-superior"}


def check_header(path: Path) -> None:
    with path.open("rb") as stream:
        magic = stream.readline(MAX_HEADER_BYTES).strip()
        if len(magic) != 8 or not magic.startswith(b"NRRD000") or magic[-1:] not in b"12345":
            raise UploadError("This file could not be read as a supported 3D .nrrd volume.")
        fields: dict[bytes, bytes] = {}
        while stream.tell() < MAX_HEADER_BYTES:
            line = stream.readline(MAX_HEADER_BYTES - stream.tell())
            if line in (b"\n", b"\r\n"):
                break
            if not line.endswith(b"\n"):
                raise UploadError("The NRRD header is incomplete or too large.")
            if line.startswith(b"#"):
                continue
            name, delimiter, value = line.partition(b":")
            if delimiter and not value.startswith(b"="):
                field = name.strip().lower()
                if b"".join(field.split()) == b"datafile":
                    raise UploadError("Use a self-contained .nrrd with its voxel data in the same file.")
                fields[field] = value.strip().lower()
        else:
            raise UploadError("The NRRD header is incomplete or too large.")
    if fields.get(b"encoding") not in (b"raw", b"gzip", b"gz"):
        raise UploadError("Use a .nrrd with raw or gzip-encoded voxel data.")
    if fields.get(b"space") not in ANATOMICAL_SPACES or not {b"space directions", b"space origin"} <= fields.keys():
        raise UploadError("The NRRD needs an LPS, RAS or LAS coordinate space, axis directions and origin from its source MRI.")
    units = fields.get(b"space units")
    if units is not None and units.split() != [b'"mm"'] * 3:
        raise UploadError("Use a NRRD with spatial coordinates in millimetres.")


def read_nrrd(path: Path, *, is_label: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return stored XYZ voxels and their voxel-to-RAS affine."""
    try:
        check_header(path)
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.SetImageIO("NrrdImageIO")
        reader.ReadImageInformation()
        if reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1:
            raise UploadError("Use a single-channel 3D NRRD volume.")
        shape = reader.GetSize()
        if any(not 2 <= size <= MAX_SOURCE_AXIS for size in shape) or prod(shape) > MAX_SOURCE_VOXELS:
            raise UploadError("The NRRD source grid exceeds the local MRI size limit.")
        pixel = reader.GetPixelID()
        if pixel not in INTEGER_PIXELS:
            if not is_label:
                raise UploadError("Use an original integer-intensity MRI saved as NRRD.")
            if pixel != sitk.sitkFloat32:
                raise UploadError("Use a label volume with scalar voxel values of up to 32 bits.")
        image = reader.Execute()
        affine = np.eye(4)
        affine[:3, :3] = np.asarray(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
        affine[:3, 3] = image.GetOrigin()
        # SimpleITK reports physical coordinates in LPS. NiBabel orientation utilities use RAS.
        affine[:2] *= -1
        return sitk.GetArrayFromImage(image).transpose(2, 1, 0), affine
    except (OSError, RuntimeError) as error:
        raise UploadError("This file could not be read as a supported 3D .nrrd volume.") from error
