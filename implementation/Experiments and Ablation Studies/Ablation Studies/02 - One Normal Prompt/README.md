# 02 - One Normal Prompt

Original run: `NF-A2`. Held-out evaluation: `T-ABL-A2`.

Dataset: BraTS2019. Labelled/unlabelled training cases: 2/248.

Keep one normal prompt. The counterfactual prompt remains enabled.

Original validation-selected checkpoint: iteration 28,400.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Ablation Studies/02 - One Normal Prompt/config.json" --data-root "/path/to/BraTS2019" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
