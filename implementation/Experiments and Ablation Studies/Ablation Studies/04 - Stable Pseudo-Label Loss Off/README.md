# 04 - Stable Pseudo-Label Loss Off

Original run: `NF-A4`. Held-out evaluation: `T-ABL-A4`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 2/248.

Disable stable pseudo-label supervision; retain counterfactual suppression.

Original validation-selected checkpoint: iteration 29,600.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Ablation Studies/04 - Stable Pseudo-Label Loss Off/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
