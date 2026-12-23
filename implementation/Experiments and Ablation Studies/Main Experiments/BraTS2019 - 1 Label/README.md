# BraTS2019 - 1 Label

Original run: `NF-B1`. Held-out evaluation: `T-CPS-B1`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 1/249.

Train the final proposed CPS-SemiSAM+ configuration at this annotation budget.

Original validation-selected checkpoint: iteration 25,600.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Main Experiments/BraTS2019 - 1 Label/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
