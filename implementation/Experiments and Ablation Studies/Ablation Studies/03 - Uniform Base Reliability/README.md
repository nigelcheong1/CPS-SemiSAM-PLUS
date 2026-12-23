# 03 - Uniform Base Reliability

Original run: `NF-A3`. Held-out evaluation: `T-ABL-A3`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 2/248.

Use a uniform base reliability. Counterfactual attenuation remains enabled.

Original validation-selected checkpoint: iteration 10,400.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Ablation Studies/03 - Uniform Base Reliability/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
