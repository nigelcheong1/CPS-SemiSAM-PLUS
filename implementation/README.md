# CPS-SemiSAM+ Thesis Code

This submission contains the CPS-SemiSAM+ specialist, cross-prompt training
implementation, the 14 reported CPS experiment configurations, and code for
held-out evaluation and prompt analysis. Original specialist weights are in
[`../checkpoints/`](../checkpoints/README.md). Obtain MRI data and frozen SAM weights
through [data and weight access](DATASET_LINKS.md). The showcase includes the
frozen SemiSAM+ comparator for inference. Its standalone training implementation
is linked in the [third-party notices](THIRD_PARTY_NOTICES.md).

## Set up the environment

The experiments used Python 3.10.21, PyTorch 2.7.1+cu118, torchvision
0.22.1+cu118 and an NVIDIA RTX 4090. For GPU reproduction, create an isolated
Python 3.10 environment with a compatible NVIDIA driver and install the matching
CUDA build:

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Run the lightweight component checks from the root of this submission:

```sh
python -B -m unittest discover -s code_semisam+/tests -v
```

## Experiments and ablation studies

The two experiment groups live under [Experiments and Ablation Studies](<Experiments and Ablation Studies>).
Open a run's README to see the original ID, the condition and its launch command.
The shared launcher passes every recorded scalar/flag setting to the original
CPS trainer and leaves the fixed 128-cubed patch size at its recorded default.
Add `--dry-run` to inspect the command without accessing data, weights or CUDA.
The launcher validates training and validation case order and the frozen SAM
checkpoint hash before starting. Training writes to a new
`model/Thesis_Submission/<run_id>_<label_count>/cps_unet_3D/` folder and refuses
to overwrite an existing run.

All eight main runs use the same final CPS method with the fragile-loss
coefficient set to zero. The six controls use BraTS 2019 with two labelled cases.
Expert-labelled boundary supervision is independent of the zero fragile-loss
coefficient. Select checkpoints by the highest mean validation Dice before
using the test split.

## Evaluation and analysis

- [Held-out evaluation](<Evaluation and Prompt Analysis/Held-out Evaluation>):
  evaluates only the supplied specialist using the ordered test split. SAM is
  not loaded. The protocol records the original evaluated checkpoint hash and
  selected iteration for each CPS run.
- [Prompt and pseudo-label analysis](<Evaluation and Prompt Analysis/Prompt and Pseudo-Label Analysis>):
  runs the two diagnostic jobs on image-centred validation patches. It requires
  both the validation-selected specialist and the frozen generalist. It reads
  validation cases only and does not train or update either model.

## Submission provenance

The active CPS model, loss, trainer and sliding-window source were carried over
from the completed experiments. The submission removes earlier BUPR and alternate
model entry points from the shared SAM wrapper and network factory. The portable
launchers replace account-specific paths and scheduler guards; the held-out
metrics and prompt-target computations are retained. Historical hashes in the
protocol files identify original experiment inputs, not revised packaging files.
This package does not include the original checkpoints and does not guarantee
bitwise reproduction across GPU drivers or library builds.

Third-party source retained as CPS dependencies is credited in
[Third-party notices](THIRD_PARTY_NOTICES.md).
