# BraTS2019 - 5 Labels

Original run: `NF-B5`. Held-out evaluation: `T-CPS-B5`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 5/245.

Train the final proposed CPS-SemiSAM+ configuration at this annotation budget.

Original validation-selected checkpoint: iteration 12,600.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Main Experiments/BraTS2019 - 5 Labels/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
