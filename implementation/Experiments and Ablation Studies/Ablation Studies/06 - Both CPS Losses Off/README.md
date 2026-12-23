# 06 - Both CPS Losses Off

Original run: `D20`. Held-out evaluation: `T-ABL-JOINT`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 2/248.

Set both active CPS loss weights to zero; keep prompt computation and labelled supervision.

Original validation-selected checkpoint: iteration 29,600.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Ablation Studies/06 - Both CPS Losses Off/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
