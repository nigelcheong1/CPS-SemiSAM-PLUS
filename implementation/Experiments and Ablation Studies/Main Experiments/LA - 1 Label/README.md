# LA - 1 Label

Original run: `NF-L1`. Held-out evaluation: `T-CPS-L1`.

Dataset: LA. Labelled/unlabelled training cases: 1/74.

Train the final proposed CPS-SemiSAM+ configuration at this annotation budget.

Original validation-selected checkpoint: iteration 18,200.

From the submission root, with external data and weights configured:

```sh
python -B "Experiments and Ablation Studies/run_experiment.py" "Experiments and Ablation Studies/Main Experiments/LA - 1 Label/config.json" --data-root "/path/to/LA" --ckpt-dir "/path/to/sam_weights"
```

Append `--dry-run` to print the full command without launching training.
