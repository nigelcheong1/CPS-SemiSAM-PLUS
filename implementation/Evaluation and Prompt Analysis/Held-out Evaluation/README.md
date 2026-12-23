# Held-out Evaluation

Run from the submission root after placing the external dataset and obtaining
the validation-selected specialist:

```sh
python -B "Evaluation and Prompt Analysis/Held-out Evaluation/evaluate.py" --run E18 --data-root "/path/to/BraTS19" --checkpoint "/path/to/cps_unet_3D_best_model.pth" --output "/path/to/new/E18-test"
```

`protocol.json` lists eight main and six ablation conditions, their original
checkpoint hashes, selected iterations and the frozen evaluation settings.
Use `--original-only` to require the original hash. Otherwise a retrained
specialist can be supplied; the summary reports whether its hash matched.
Select the checkpoint by validation Dice before evaluating. The script checks
patient IDs and ordering, but does not certify externally prepared H5 contents
against the original dataset bytes. It retains the same sliding-window and
patient-macro metric calculations; surface distances are unit-grid voxels.
Outputs contain metrics, with NIfTI predictions optional via
`--save-predictions`. It does not use SAM, update the model or select checkpoints.
