"""Evaluate a supplied CPS specialist on an ordered thesis test split."""

import argparse
import csv
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code_semisam+"))

from submission_protocol import check_dataset, read_json, sha256, write_json
from heldout_metrics import diagnostics, metric_self_test, summarise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Source run ID from protocol.json")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Validation-selected CPS student state dictionary")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--original-only", action="store_true", help="Require the original recorded checkpoint hash")
    parser.add_argument("--save-predictions", action="store_true", help="Write optional unit-grid NIfTI masks")
    args = parser.parse_args()

    import h5py
    import numpy as np
    import torch
    from networks.cps_unet_3D import cps_unet_3D
    from val_3D import test_single_case
    from heldout_metrics import save_prediction

    protocol = read_json(HERE / "protocol.json")
    jobs = {job["source_run"]: job for job in protocol["jobs"]}
    if args.run not in jobs:
        parser.error(f"Unknown CPS run {args.run}")
    job = jobs[args.run]
    cases = check_dataset(job["dataset"], args.data_root, ("test",))["test"]
    checkpoint_sha = sha256(args.checkpoint)
    is_original = checkpoint_sha == job["original_checkpoint_sha256"]
    if args.original_only and not is_original:
        raise ValueError("This is not the original thesis checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen sliding-window path requires CUDA")
    metric_self_test()
    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = cps_unet_3D(in_channels=1, n_classes=2).cuda().eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or not all(
        isinstance(value, torch.Tensor) and torch.isfinite(value).all().item() for value in state.values()
    ):
        raise ValueError("Expected a finite specialist state dictionary")
    model.load_state_dict(state, strict=True)
    del state
    args.output.mkdir(parents=True, exist_ok=False)
    if args.save_predictions:
        (args.output / "predictions").mkdir()
    records = []
    for case in cases:
        with h5py.File(args.data_root / "data" / f"{case}.h5", "r") as handle:
            image, label = handle["image"][:], handle["label"][:]
        if (image.ndim != 3 or image.shape != label.shape or not np.isfinite(image).all()
                or not np.isin(label, [0, 1]).all()):
            raise ValueError(f"Invalid prepared image/binary mask: {case}")
        with torch.no_grad():
            pred = test_single_case(model, image, stride_xy=64, stride_z=64, patch_size=(128, 128, 128), num_classes=2)
        records.append(dict(case_id=case, **diagnostics(pred, label)))
        if args.save_predictions:
            save_prediction(args.output / "predictions" / f"{case}_pred.nii.gz", pred)
    with (args.output / "per_case_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(args.output / "summary.json", dict(
        complete=True, experiment=job, supplied_checkpoint_sha256=checkpoint_sha,
        original_checkpoint=is_original, test_cases=cases, inference=protocol["inference"],
        metric_policy=protocol["metric_policy"], **summarise(records, cases)))


if __name__ == "__main__":
    main()
