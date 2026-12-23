# Prompt and Pseudo Label Analysis

The two validation diagnostics are `PA-B2` (BraTS 2019, `E18`) and `PA-L2`
(Left Atrium, `NF-L2`). Run from the submission root:

```sh
python -B "Evaluation and Prompt Analysis/Prompt and Pseudo-Label Analysis/run_analysis.py" --job PA-B2 --data-root "/path/to/BraTS19" --checkpoint "/path/to/cps_unet_3D_best_model.pth" --sam-checkpoint "/path/to/sam_med3d_turbo.pth" --output "/path/to/new/PA-B2"
```

This recreates the centre-crop target generation and measurements from the
reported validation diagnostics. It writes per-case and aggregate statistics
without exporting scan arrays. Optional `--figures` writes figures that include
the relevant dataset slices. Use `--original-only` to require the exact
historical specialist hash in addition to the mandatory frozen generalist hash.
This analysis uses validation volumes only; it is separate from held-out testing.
