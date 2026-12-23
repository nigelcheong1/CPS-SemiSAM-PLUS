"""Write a synthetic H5 volume for exercising the Live Demo upload workflow."""

from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    z, y, x = np.ogrid[-1:1:72j, -1:1:80j, -1:1:72j]
    body = (x / 0.80) ** 2 + (y / 0.90) ** 2 + (z / 0.78) ** 2
    lesion = ((x - 0.24) / 0.22) ** 2 + ((y + 0.18) / 0.18) ** 2 + (z / 0.28) ** 2
    image = np.where(body < 1, 1.25 - body + 2 * np.exp(-lesion), 0)
    output = Path(__file__).resolve().parent / "run" / "synthetic-demo.h5"
    output.parent.mkdir(exist_ok=True)
    if not output.exists():
        with h5py.File(output, "x") as sample:
            sample.create_dataset("image", data=image.astype(np.float32), compression="gzip")
    print(output)


if __name__ == "__main__":
    main()
