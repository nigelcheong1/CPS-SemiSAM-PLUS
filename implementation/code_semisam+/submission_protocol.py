"""Shared paths and validation for the portable submission entry points."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "Dataset Protocol"
DATASETS = {"BraTS2019": (250, 25, 60), "LA": (75, 5, 20)}
SPLITS = ("train", "val", "test")


def sha256(path):
    hash_ = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(block)
    return hash_.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_ids(path):
    return [
        line.split(",")[0].strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def check_dataset(dataset, data_root, required):
    partitions = {s: read_ids(PROTOCOL / dataset / f"{s}.txt") for s in SPLITS}
    if tuple(map(len, partitions.values())) != DATASETS[dataset]:
        raise ValueError("Unexpected bundled split sizes")
    all_ids = sum(partitions.values(), [])
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Overlapping or duplicate split entries")
    for split in required:
        cases = partitions[split]
        if read_ids(data_root / f"{split}.txt") != cases:
            raise ValueError(f"{dataset} {split} case IDs/order differ from the thesis split")
        for case in cases:
            if not (data_root / "data" / f"{case}.h5").is_file():
                raise FileNotFoundError(f"Missing prepared H5 for {case} in {data_root / 'data'}")
    return partitions
