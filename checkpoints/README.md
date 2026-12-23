# Specialist checkpoints

This directory contains the original validation-selected weights for the 16 main runs and six ablations. Each file is approximately 22.46 MiB. The live-demo files total 359.40 MiB and all 22 files total 494.18 MiB. The [demo manifest](../frontend-demo/server/frozen/protocol.json) records the live checkpoint hashes. The [held-out CSV](../docs/results/held-out.csv) records all hashes and selected iterations.

## Live demo and main experiments

| Task | Labelled training cases | CPS-SemiSAM+ | SemiSAM+ baseline | CPS evaluation `--run` |
| --- | ---: | --- | --- | --- |
| BraTS 2019 | 1 | `T-CPS-B1.pth` | `T-BASE-B1.pth` | `NF-B1` |
| BraTS 2019 | 2 | `T-CPS-B2.pth` | `T-BASE-B2.pth` | `E18` |
| BraTS 2019 | 3 | `T-CPS-B3.pth` | `T-BASE-B3.pth` | `NF-B3` |
| BraTS 2019 | 5 | `T-CPS-B5.pth` | `T-BASE-B5.pth` | `NF-B5` |
| Left Atrium | 1 | `T-CPS-L1.pth` | `T-BASE-L1.pth` | `NF-L1` |
| Left Atrium | 2 | `T-CPS-L2.pth` | `T-BASE-L2.pth` | `NF-L2` |
| Left Atrium | 3 | `T-CPS-L3.pth` | `T-BASE-L3.pth` | `NF-L3` |
| Left Atrium | 5 | `T-CPS-L5.pth` | `T-BASE-L5.pth` | `NF-L5` |

The default **Compare both** setting loads the two checkpoints for the selected task at the two-label budget. The demo verifies the selected weights before each run. The original CPS checkpoints also work with the [held-out evaluator](<../implementation/Evaluation and Prompt Analysis/Held-out Evaluation/README.md>).

## Ablation evaluation

| Checkpoint | CPS evaluation `--run` |
| --- | --- |
| `T-ABL-A1.pth` | `NF-A1` |
| `T-ABL-A2.pth` | `NF-A2` |
| `T-ABL-A3.pth` | `NF-A3` |
| `T-ABL-A4.pth` | `NF-A4` |
| `T-ABL-A5.pth` | `D08` |
| `T-ABL-JOINT.pth` | `D20` |

Obtain the separate frozen SAM-Med3D-Turbo generalist for training and prompt diagnostics using the [data and weight guide](../implementation/DATASET_LINKS.md).
