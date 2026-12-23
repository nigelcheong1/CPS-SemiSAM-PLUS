# 05 - Counterfactual Pathway Off

Original run: `D08`. Held-out evaluation: `T-ABL-A5`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 2/248.

Disable counterfactual prompting, reliability attenuation and the suppression loss.

Original validation-selected checkpoint: iteration 29,800.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Ablation Studies/05 - Counterfactual Pathway Off/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
