# 01 - Labelled Boundary Loss Off

Original run: `NF-A1`. Held-out evaluation: `T-ABL-A1`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 2/248.

Disable expert-labelled boundary supervision; retain the boundary head and its other uses.

Original validation-selected checkpoint: iteration 18,400.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Ablation Studies/01 - Labelled Boundary Loss Off/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
