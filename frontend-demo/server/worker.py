"""Evaluate one frozen checkpoint in a fresh Python process."""

import argparse
import importlib
import json
from math import ceil, prod
from pathlib import Path
import sys
import time

import numpy as np
import torch

from server.archive import FROZEN, checked, checkpoint_path, read_protocol


def emit(**event) -> None:
    print(json.dumps(event), flush=True)


def run(model_id: str, image_path: Path, mask_path: Path) -> None:
    protocol = read_protocol()
    settings = protocol["inference"]
    job = next(job for job in protocol["jobs"] if job["id"] == model_id and job["kind"] == "main")
    family = job["family"]
    for relative, digest in protocol["source_files"].items():
        if relative.startswith(f"sources/{family}/") or relative == "evaluation_metrics.py":
            checked(FROZEN / relative, digest)
    weight = checked(checkpoint_path(job), job["checkpoint"]["sha256"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the local PyTorch environment")
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    # This worker runs in a fresh process for each model. The two source trees
    # use the same top-level module names.
    code = FROZEN / "sources" / family
    sys.path[:0] = [str(code), str(FROZEN)]
    model = importlib.import_module(f"networks.{job['model']}")
    inference = importlib.import_module("val_3D")
    net = getattr(model, job["model"])(n_classes=2, in_channels=1).cuda()
    state = torch.load(weight, weights_only=True, map_location="cpu")
    net.load_state_dict(state, strict=True)
    net.eval()
    del state

    image = np.load(image_path, allow_pickle=False)
    patch = tuple(settings["patch_size"])
    xy, z = settings["stride_xy"], settings["stride_z"]
    total = prod(1 + ceil(max(0, length - tile) / stride)
                 for length, tile, stride in zip(image.shape, patch, (xy, xy, z), strict=True))
    finished = 0

    def report_patch(_module, _inputs):
        nonlocal finished
        finished += 1
        # Report completion when the next forward starts, after the frozen loop
        # has copied the previous patch to CPU and accumulated its probabilities.
        emit(done=finished - 1, total=total)

    hook = net.register_forward_pre_hook(report_patch)
    torch.cuda.synchronize()
    start = time.monotonic()
    try:
        prediction = inference.test_single_case(
            net, image, xy, z, patch, num_classes=settings["num_classes"],
        )
        torch.cuda.synchronize()
    finally:
        hook.remove()
    seconds = time.monotonic() - start
    if finished != total or prediction.shape != image.shape or not np.isin(prediction, [0, 1]).all():
        raise RuntimeError("The frozen worker returned an invalid prediction")
    np.save(mask_path, prediction.astype(bool), allow_pickle=False)
    emit(done=total, total=total, seconds=round(seconds, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id")
    parser.add_argument("image", type=Path)
    parser.add_argument("mask", type=Path)
    options = parser.parse_args()
    run(options.model_id, options.image, options.mask)
