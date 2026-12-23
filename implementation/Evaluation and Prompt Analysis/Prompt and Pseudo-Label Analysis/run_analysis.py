"""Recreate the thesis validation-patch prompt and pseudo-label measurements."""

import argparse
import csv
from pathlib import Path
import random
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code_semisam+"))

from submission_protocol import check_dataset, read_json, sha256, write_json
from prompt_targets import cpu, generate_targets


def save_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=["PA-B2", "PA-L2"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Validation-selected CPS specialist")
    parser.add_argument("--sam-checkpoint", type=Path, required=True, help="Original SAM-Med3D-Turbo weights")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--figures", action="store_true", help="Write optional figures containing dataset slices")
    args = parser.parse_args()
    import h5py
    import numpy as np
    import torch
    import figures
    import measurements
    import semisam_plus
    from networks.cps_unet_3D import cps_unet_3D
    from utils import cps_utils as utils

    protocol = read_json(HERE / "protocol.json")
    job = next(job for job in protocol["jobs"] if job["id"] == args.job)
    cases = check_dataset(job["dataset"], args.data_root, ("val",))["val"]
    checkpoint_sha = sha256(args.checkpoint)
    is_original = checkpoint_sha == job["original_checkpoint_sha256"]
    if args.original_only and not is_original:
        raise ValueError("This is not the original thesis checkpoint")
    if sha256(args.sam_checkpoint) != protocol["sam_sha256"]:
        raise ValueError("SAM-Med3D-Turbo does not match the thesis checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("Prompt analysis requires CUDA")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(1337)
    np.random.seed(1337)
    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)
    model = cps_unet_3D(in_channels=1, n_classes=2).cuda()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().requires_grad_(False)
    sam = semisam_plus.load_sam_model_3d(checkpoint_path=str(args.sam_checkpoint))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.figures:
        (args.output / "figures").mkdir()
    records = {k: [] for k in ("targets", "pairs", "reliability", "boundary", "counterfactual", "crops")}
    for case in cases:
        with h5py.File(args.data_root / "data" / f"{case}.h5", "r") as handle:
            image, label, crop = measurements.centre_patch(handle["image"][:], handle["label"][:])
        targets = generate_targets(
            model, torch.from_numpy(image)[None, None].cuda(), utils, semisam_plus, sam, job["parameters"])
        with torch.no_grad():
            band = cpu(utils.compute_boundary_target(torch.from_numpy(label)[None, None].cuda())) > 0
        result = measurements.measure_case(targets, label, band, list(utils.VALID_CPS_PROMPT_ORDER))
        for key in ("targets", "pairs", "reliability", "boundary"):
            records[key].extend(dict(case=case, **row) for row in result[key])
        records["counterfactual"].append(dict(case=case, **result["counterfactual"]))
        records["crops"].append(dict(case=case, **crop))
        if args.figures:
            figures.case_figures(args.output / "figures" / case, image, label, targets, result["masks"], case)
    for key in ("targets", "pairs", "reliability", "boundary", "counterfactual"):
        save_csv(args.output / f"{key}.csv", records[key])
    write_json(args.output / "crops.json", records["crops"])
    summary = measurements.aggregate(records, cases)
    summary.update(job=job["id"], complete=True, cases=cases, scope=protocol["scope"],
                   supplied_checkpoint_sha256=checkpoint_sha, original_checkpoint=is_original,
                   no_training=True, no_test_volume_reads=True)
    if args.figures:
        figures.summary_figures(args.output, summary)
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
