"""Launch a recorded CPS experiment without account-specific Slurm paths."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code_semisam+"
sys.path.insert(0, str(CODE))
from submission_protocol import PROTOCOL, check_dataset, read_ids, read_json, sha256


def command_for(config, data_root, ckpt_dir):
    p = config["parameters"]
    if p["patch_size"] != [128, 128, 128] or p["cps_fragile_weight"] != 0:
        raise ValueError("Expected the thesis patch size and inactive fragile loss")
    if p["model"] != "cps_unet_3D" or p["generalist"] != "SAM-Med3D-turbo":
        raise ValueError("Invalid specialist or generalist for this submission")
    cases = PROTOCOL / config["dataset"] / "Labelled Cases" / f"R0_{p['labeled_num']}l.txt"
    exp = "Thesis_Submission/" + config["source_run"]
    opts = ["--root_path", str(data_root), "--ckpt_dir", str(ckpt_dir),
            "--labeled_cases_file", str(cases), "--exp", exp]
    for key, value in p.items():
        if key == "patch_size" or value is None:
            continue
        if key == "cps_counterfactual":
            opts.append("--cps_counterfactual" if value else "--no_cps_counterfactual")
        elif key == "cps_uniform_reliability_base":
            if value:
                opts.append("--cps_uniform_reliability_base")
        else:
            opts.extend((f"--{key}", str(value)))
    output = ROOT / "model" / f"{exp}_{p['labeled_num']}" / p["model"]
    return [sys.executable, "-B", str(CODE / "CPS_SemiSAM_train_MT_3D.py"), *opts], output, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Packaged run's config.json")
    parser.add_argument("--data-root", type=Path, required=True, help="External prepared dataset root")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="External directory with sam_med3d_turbo.pth")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without accessing data or weights")
    args = parser.parse_args()
    path = args.config.resolve()
    if not path.is_relative_to(ROOT / "Experiments and Ablation Studies") or path.name != "config.json":
        parser.error("Select an experiment config.json from this submission")
    config = read_json(path)
    data_root, ckpt_dir = args.data_root.resolve(), args.ckpt_dir.resolve()
    command, output, cases = command_for(config, data_root, ckpt_dir)
    if args.dry_run:
        print(json.dumps({"command": command, "cwd": str(CODE), "output": str(output)}, indent=2))
        return
    partitions = check_dataset(config["dataset"], data_root, ("train", "val"))
    ids = read_ids(cases)
    if len(ids) != config["labelled"] or len(set(ids)) != len(ids) or not set(ids) <= set(partitions["train"]):
        raise ValueError("Invalid labelled case selection")
    if sha256(ckpt_dir / "sam_med3d_turbo.pth") != config["generalist_sha256"]:
        raise ValueError("SAM-Med3D-Turbo does not match the recorded training checkpoint")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Training output already exists: {output}")
    subprocess.run(command, cwd=CODE, check=True)


if __name__ == "__main__":
    main()
