# BraTS2019 - 2 Labels

Original run: `E18`. Held-out evaluation: `T-CPS-B2`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 2/248.

Train the final proposed CPS-SemiSAM+ configuration at this annotation budget.

Original validation-selected checkpoint: iteration 29,600.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Main Experiments/BraTS2019 - 2 Labels/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
