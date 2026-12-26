# CPS-SemiSAM+ showcase

The [repository quick start](../README.md#quick-start) builds the TypeScript frontend and starts the FastAPI service on your machine. The live worker uses the frozen specialist sources in `server/frozen/` and reads weights from [`../checkpoints/`](../checkpoints/README.md). The app checks source and weight hashes before inference.

## Start live inference on Linux

From the repository root, run the following with Node.js 24 and Python 3.11 installed:

```sh
cd frontend-demo
npm ci
npm run build
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r server/requirements.txt
```

Use the [PyTorch installer](https://pytorch.org/get-started/locally/) to select Linux, Pip and a compatible NVIDIA CUDA build. Run the generated installation command in the activated environment, then run:

```sh
python -c 'import torch; print(torch.cuda.is_available())'
python create_demo_volume.py
python -m server.app --port 4764
```

The synthetic sample is written to `run/synthetic-demo.h5` for exercising the upload workflow. Visit [the local showcase](http://127.0.0.1:4764/) after the server starts.

## Run a segmentation

1. Start the service and open [Live demo](http://127.0.0.1:4764/#live).
2. Select **BraTS · Whole tumour** or **LA · Left atrial cavity**.
3. Select a model and training budget that match the checkpoint files you have installed.
4. Upload a compatible scan, optionally provide the expert label, and select **Run segmentation**.
5. Inspect the linked slices or open the 3D view. A compatible reference enables volume Dice.

| Upload | Requirements |
| --- | --- |
| Prepared H5 | Scalar 3D `image` array in the thesis preprocessing format. An optional binary `label` array must have the same shape. |
| BraTS source NIfTI or NRRD | Skull-stripped, single-channel BraTS 2019 FLAIR on its original axis-aligned 1 mm grid. |
| LA source NIfTI or NRRD | LA 2018 challenge LGE volume recognized by the historical crop registry. Other cases require preparation as H5 or a compatible prepared NIfTI. |
| Optional reference for source volumes | Matching NIfTI or NRRD mask with the same physical grid after orientation is aligned. BraTS accepts original labels or a binary whole-tumour mask. LA expects a binary cavity mask. |

The browser accepts `.h5`, `.nii.gz` and self-contained raw or gzip `.nrrd`. Use MRI cases obtained through the [dataset providers](../implementation/DATASET_LINKS.md). The demo runs on loopback and is intended for research and demonstration.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `node` or `npm` is missing | Install Node.js 24, open a new terminal, then run `node --version`. Use `npm.cmd` in Windows PowerShell. |
| Python launcher cannot find 3.11 | Install Python 3.11 and reopen your terminal. On Windows, run `py -3.11 --version`. |
| PyTorch installation fails with a long path or a missing file inside `torch\include` on Windows | Create the environment under `$env:LOCALAPPDATA\CPS-SemiSAM\demo-venv` as shown in the [Windows quick start](../README.md#run-live-segmentation-locally). |
| Live inference reports that CUDA is unavailable | Run the CUDA check from the same environment that starts FastAPI. Install the PyTorch build that matches the GPU and driver. |
| Checkpoint is missing | Extract or clone the complete repository. Keep the `checkpoints/` folder next to `frontend-demo/`. |
| Site or port will not open | Stop an earlier showcase or preview with Ctrl+C. Run the build from `frontend-demo/`, then restart the service. |
| MRI is rejected | Match the selected task to the input. For a first run, use the generated H5 sample with BraTS or follow the [prepared sample guide](../samples/README.md). |

## Asset credits

The frozen SemiSAM+ comparator source is included for the live comparison. See the [third-party notices](../implementation/THIRD_PARTY_NOTICES.md) for upstream code attribution.

The 3D live LA view includes the Human Reference Atlas male heart v1.2 for anatomical context under CC BY 4.0. The heart placement is illustrative. [Atlas attribution](https://3d.nih.gov/entries/3DPX-021000) · [HRA asset library](https://github.com/hubmapconsortium/ccf-3d-reference-object-library)

The bundled fonts include their SIL Open Font License files in [`public/fonts/`](public/fonts/).
