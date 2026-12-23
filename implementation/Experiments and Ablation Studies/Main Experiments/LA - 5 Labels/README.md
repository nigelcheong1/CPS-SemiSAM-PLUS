# LA - 5 Labels

Original run: `NF-L5`. Held-out evaluation: `T-CPS-L5`.

Dataset: LA. Labelled/unlabelled training cases: 5/70.

Train the final proposed CPS-SemiSAM+ configuration at this annotation budget.

Original validation-selected checkpoint: iteration 21,800.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Main Experiments/LA - 5 Labels/config.json" --data-root "/path/to/LA" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
