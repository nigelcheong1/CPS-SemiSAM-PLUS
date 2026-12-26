# CPS-SemiSAM+

**Cross-Prompt Stability for Annotation-Efficient 3D Medical Image Segmentation**

CPS-SemiSAM+ trains a 3D segmentation specialist from a small labelled subset and a larger unlabelled MRI collection. A frozen medical foundation model responds to several prompts per unlabelled patch, and cross-prompt agreement helps the specialist learn from those responses. The thesis evaluates whole-tumour segmentation on BraTS 2019 FLAIR and left atrial cavity segmentation on the 2018 Left Atrium challenge.

- **Open the online showcase** to compare five precomputed MRI examples in linked slices and 3D. You only need a browser. [Open Public Show Case](https://nigelcheong1.github.io/CPS-SemiSAM-PLUS/#explore)
- **Run live segmentation locally** to predict masks from a supplied sample or a compatible scan on an NVIDIA GPU. [Local live demo setup](#run-live-segmentation-locally)
- **Reproduce the experiments** to train a model, evaluate original checkpoints, or run the prompt diagnostics. [Experiment setup](#reproduce-the-experiments)

[Architecture](#architecture) · [Results](#results) · [Rebuild and deploy the showcase](#rebuild-and-deploy-the-public-showcase) · [Citation](#citation)

![Evidence Atlas showing the input MRI, SemiSAM+ prediction, CPS-SemiSAM+ prediction and expert reference on the same slice](docs/images/evidence-atlas.png)

## Quick start

### Open the online showcase

1. Open the site and select **Explore examples**. [Public showcase](https://nigelcheong1.github.io/CPS-SemiSAM-PLUS/#explore)
2. Choose a dataset and case. You can compare two models or label budgets with the defaults or choose your own pair.
3. Select **Open comparison** and wait for the loading indicator to finish. Drag **Linked slice** to browse the MRI and masks. Select **Open 3D view** to rotate the segmentations and toggle layers.

The online viewer opens saved results. Use the [local live demo](#run-live-segmentation-locally) to upload a scan and run a model.

### Download the repository

For local use, choose **Code → Download ZIP** on GitHub and extract it. Open a terminal in the extracted folder that contains this README. On Windows, open the folder in File Explorer and choose **Open in Terminal**. [Download ZIP](https://github.com/nigelcheong1/CPS-SemiSAM-PLUS/archive/refs/heads/main.zip)

If you have Git installed, you can clone the repository instead.

```sh
git clone https://github.com/nigelcheong1/CPS-SemiSAM-PLUS.git
cd CPS-SemiSAM-PLUS
```

The download includes the source for the public showcase, 22 specialist checkpoints, and sample inputs for the local live demo. [Checkpoint guide](checkpoints/README.md) · [Sample input guide](samples/README.md)

### Preview the public showcase locally

Install Node.js 24. From the repository root, run these commands in PowerShell. [Node.js downloads](https://nodejs.org/en/download)

```powershell
cd public-showcase
npm.cmd ci
npm.cmd run build
npm.cmd run preview
```

On Linux or macOS, use `npm` in place of `npm.cmd`. Keep the terminal open while you browse. Press **Ctrl+C** to stop the preview. [Open the local public showcase](http://127.0.0.1:4175/#explore)

If Vite reports that port 4175 is already in use, run `npm.cmd run preview -- --port 4176` (or use `npm` on Linux or macOS). If 4176 is also busy, choose another free port and open the address Vite prints. [Open the preview on port 4176](http://127.0.0.1:4176/#explore)

### Run live segmentation locally

You need Node.js 24, Python 3.11, and an NVIDIA GPU with a compatible driver. Open a new PowerShell window at the repository root and build the upload demo. [Python downloads](https://www.python.org/downloads/)

```powershell
cd frontend-demo
npm.cmd ci
npm.cmd run build
```

In the same PowerShell window, create a Python 3.11 environment in your local app data. This keeps PyTorch's installation path short even if the ZIP is extracted several folders deep.

```powershell
$venv = Join-Path $env:LOCALAPPDATA "CPS-SemiSAM\demo-venv"
py -3.11 -m venv $venv
$python = Join-Path $venv "Scripts\python.exe"
& $python -m pip install -r server/requirements.txt
```

Install a CUDA-enabled PyTorch build compatible with your GPU and NVIDIA driver. The following Windows example uses a roughly 1.9 GB PyTorch download and was tested with an RTX 5060 Laptop GPU:

```powershell
& $python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

For other hardware, use the [PyTorch installer](https://pytorch.org/get-started/locally/). Select your operating system, **Pip**, and a compatible CUDA build. In its command, replace `pip`, `pip3` or `python -m pip` with `& $python -m pip` to install into this environment. Then run:

```powershell
& $python -c "import torch; print(torch.cuda.is_available())"
& $python create_demo_volume.py
& $python -m server.app --port 4764
```

The first command should print `True`. The second prints the full path of a synthetic H5 file. To test the upload and inference workflow with that file, choose **BraTS · Whole tumour**, leave **Compare both** and **2 labelled cases** selected, drop in the H5, and select **Run segmentation**. [Open the local live demo](http://127.0.0.1:4764/#live)

To try real MRI samples, choose **BraTS · Whole tumour** for the UCSF-PDGM sample or **LA · Left atrial cavity** for the cDEMRIS sample. The supplied H5 files include the expert mask. For NIfTI, upload the MRI and add its paired mask under **Expert label (optional)**. [Download the sample files and follow the upload steps](samples/README.md)

For Linux setup, supported input formats and troubleshooting, use the local demo guide. [Live demo guide](frontend-demo/README.md)

## Rebuild and deploy the public showcase

The editable TypeScript source is in `public-showcase/src/`. Its case catalogue and precomputed images, masks, and 3D meshes are in `public-showcase/public/`. The local preview above builds the same static application that GitHub Pages serves. Maintainers with write access can publish the build to `gh-pages` by running `npm run deploy` inside `public-showcase/`. [Full GitHub Pages instructions](public-showcase/README.md#publish-on-github-pages)

## Showcase

| View | What you can inspect |
| --- | --- |
| **Method** | A walkthrough of prompt responses, pseudo-label construction and specialist inference |
| **Evidence** | Synchronized MRI, baseline, CPS and expert reference panels for a brain example and an atrial example |
| **Labels** | All four annotation budgets, cohort means and paired case-level Dice |
| **Explore examples** | Public case and model selectors, linked slices and 3D views for five precomputed comparisons |
| **Live demo** | Local CUDA prediction from a compatible H5, NIfTI or NRRD scan, with linked slices and a 3D view |

![Live Demo controls for uploading a volume and choosing the task, models and label budget](docs/images/live-demo.png)

## Architecture

![CPS-SemiSAM+ training architecture showing the 3D specialist, frozen SAM-Med3D-Turbo and cross-prompt reliability](docs/images/architecture.png)

[Open the full-size drawing](docs/images/architecture.png) · [Download the editable draw.io source](docs/images/architecture.drawio)

1. A CPS 3D U-Net specialist predicts foreground and boundaries. Labelled volumes provide segmentation and auxiliary boundary supervision.
2. For unlabelled volumes, the specialist prediction produces five normal prompt variants and a counterfactual challenge. Frozen SAM-Med3D-Turbo generates responses for these prompts.
3. Agreement across the normal responses and specialist uncertainty contribute to a weighted pseudo-label. Counterfactual responses help attenuate unreliable supervision.
4. At inference time, the validation-selected specialist segments overlapping 128³ patches. The local live demo runs this worker and sends slice overlays and 3D surfaces to the browser.

## Results

The tables compare the archived SemiSAM+ reproduction with CPS-SemiSAM+ at matched label budgets. Each value is the mean across held-out patients. BraTS uses 60 test scans and LA uses 20. Dice, Jaccard, precision and recall are percentages. HD95 and ASD are measured in voxels on the prepared grid. **Bold** marks the better score in each pair. The [aggregate CSV](docs/results/held-out.csv) contains all 22 model records, including patient standard deviations, checkpoint hashes and selected iterations.

### Main experiments

| Dataset | Labelled / unlabelled | SemiSAM+ Dice % ↑ | CPS Dice % ↑ | SemiSAM+ Jaccard % ↑ | CPS Jaccard % ↑ | SemiSAM+ HD95 ↓ | CPS HD95 ↓ | SemiSAM+ ASD ↓ | CPS ASD ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BraTS 2019 | 1/249 | 74.93 | **75.35** | **62.74** | 62.29 | 26.45 | **18.12** | 9.82 | **5.81** |
| BraTS 2019 | 2/248 | 75.48 | **77.34** | 63.06 | **65.32** | **20.38** | 20.93 | 7.12 | **6.72** |
| BraTS 2019 | 3/247 | 75.46 | **78.02** | 63.86 | **66.51** | 20.50 | **17.80** | 7.28 | **5.38** |
| BraTS 2019 | 5/245 | 77.08 | **77.99** | 65.72 | **66.85** | 19.32 | **16.23** | 6.73 | **5.66** |
| Left Atrium | 1/74 | 49.91 | **75.19** | 36.36 | **61.24** | 38.09 | **25.81** | 14.27 | **7.67** |
| Left Atrium | 2/73 | 72.52 | **75.78** | 58.36 | **62.14** | 35.10 | **32.01** | 11.11 | **9.70** |
| Left Atrium | 3/72 | 75.60 | **78.11** | 62.54 | **65.43** | 24.39 | **23.57** | 8.11 | **7.53** |
| Left Atrium | 5/70 | 75.62 | **79.21** | 62.68 | **66.64** | 24.03 | **23.40** | 7.68 | **7.11** |

### Precision and recall

| Dataset | Labelled / unlabelled | SemiSAM+ Precision % ↑ | CPS Precision % ↑ | SemiSAM+ Recall % ↑ | CPS Recall % ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BraTS 2019 | 1/249 | 72.21 | **78.30** | **84.69** | 77.89 |
| BraTS 2019 | 2/248 | 80.87 | **83.73** | **76.70** | 76.68 |
| BraTS 2019 | 3/247 | 83.55 | **86.60** | 74.02 | **75.43** |
| BraTS 2019 | 5/245 | 83.96 | **86.67** | **76.14** | 75.50 |
| Left Atrium | 1/74 | 53.21 | **73.84** | 49.31 | **78.74** |
| Left Atrium | 2/73 | 68.76 | **71.87** | 79.55 | **82.31** |
| Left Atrium | 3/72 | 74.86 | **77.62** | 78.55 | **80.56** |
| Left Atrium | 5/70 | 76.01 | **78.91** | 77.36 | **81.37** |

### Ablations

All six controls use BraTS 2019 with two labelled training cases and the same 60 held-out scans. Bold marks the best value in each metric column.

| Condition | Run | Dice % ↑ | Jaccard % ↑ | HD95 ↓ | ASD ↓ | Precision % ↑ | Recall % ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Final CPS-SemiSAM+ | `E18` | 77.34 | 65.32 | 20.93 | 6.72 | 83.73 | 76.68 |
| Labelled boundary loss off | `NF-A1` | 75.03 | 62.51 | 23.41 | 7.91 | 82.11 | 74.38 |
| One normal prompt | `NF-A2` | 77.07 | 65.05 | **18.34** | **5.72** | 85.79 | 74.78 |
| Uniform base reliability | `NF-A3` | 76.46 | 64.44 | 18.55 | 5.75 | **87.28** | 72.81 |
| Stable pseudo-label loss off | `NF-A4` | **77.79** | **65.99** | 20.79 | 7.14 | 81.64 | 79.37 |
| Counterfactual pathway off | `D08` | 77.23 | 65.27 | 20.69 | 6.60 | 84.08 | 76.21 |
| Both CPS losses off | `D20` | 73.16 | 61.29 | 32.22 | 12.97 | 70.68 | **83.26** |

CPS-SemiSAM+ leads on Dice at all eight budgets. SemiSAM+ has higher Jaccard at one label and lower HD95 at two labels on BraTS. The one-factor ablations show metric-specific trade-offs. The joint loss control has lower Dice and larger surface errors than the final BraTS two-label model.

### Validation prompt diagnostics

These values are mean Dice on one 128³ validation patch per patient for the two-label CPS runs. This diagnostic measures target construction on validation crops. The held-out tables above measure the trained specialists on full test volumes.

| Output | BraTS, 25 validation cases | LA, 5 validation cases |
| --- | ---: | ---: |
| Specialist prediction | 72.43 | 79.47 |
| SAM response to confident prompt | 13.36 | 76.87 |
| SAM response to eroded prompt | 10.32 | 76.91 |
| SAM response to dilated prompt | 15.91 | 77.35 |
| SAM response to uncertainty-suppressed prompt | 13.06 | 76.86 |
| SAM response to boundary-shifted prompt | 13.48 | 77.12 |
| Majority-vote pseudo-label | 13.02 | 76.95 |
| Rectified pseudo-label | 13.83 | 77.16 |

## Reproduce the experiments

The [implementation](implementation/README.md) includes eight main CPS training configurations, six ablations, held-out evaluation and two validation diagnostics. Start with [data and weight access](implementation/DATASET_LINKS.md). Use the exact prepared H5 arrays and the supplied split files. Raw challenge scans and prepared training H5 volumes have different layouts.

### 1. Set up the training environment

The thesis used Python 3.10.21, PyTorch 2.7.1 with CUDA 11.8, torchvision 0.22.1 and an RTX 4090. The commands below use the recorded PyTorch versions on compatible hardware. A newer GPU may require a newer CUDA build. Record any changes to your environment when reporting reproduced results.

```powershell
# From the repository root
cd implementation
$venv = Join-Path $env:LOCALAPPDATA "CPS-SemiSAM\training-venv"
py -3.10 -m venv $venv
$python = Join-Path $venv "Scripts\python.exe"
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
& $python -m pip install -r requirements.txt
& $python -c "import torch; print(torch.cuda.is_available())"
& $python -B -m unittest discover -s "code_semisam+/tests" -v
```

On Linux, use `python3.10 -m venv .venv`, then `source .venv/bin/activate` and replace `& $python` with `python` in the commands. Training and GPU evaluation require the CUDA check to print `True`.

### 2. Prepare data and the frozen generalist

1. Obtain the prepared BraTS 2019 or LA H5 data using the [data guide](implementation/DATASET_LINKS.md). Put it in an external folder with one `data/<case_id>.h5` per case.
2. Copy the matching `train.txt`, `val.txt`, and `test.txt` from [Dataset Protocol](<implementation/Dataset Protocol>) into that external folder. Keep the case order. The launcher uses the packaged label lists.
3. Download [SAM-Med3D-Turbo](https://github.com/uni-medical/SAM-Med3D#-checkpoint) into a separate folder as `sam_med3d_turbo.pth`. The launcher checks its published [thesis hash](implementation/DATASET_LINKS.md#frozen-generalist-and-specialist-weights).

### 3. Train one configuration

From `implementation/`, replace the two example directories with your own. This example is the two-label BraTS run `E18`.

```powershell
$data = "C:\thesis-data\BraTS19"
$sam = "C:\thesis-models\sam"
$launcher = "Experiments and Ablation Studies/run_experiment.py"
$config = "Experiments and Ablation Studies/Main Experiments/BraTS2019 - 2 Labels/config.json"

& $python -B $launcher $config --data-root $data --ckpt-dir $sam --dry-run
& $python -B $launcher $config --data-root $data --ckpt-dir $sam
```

The dry run prints the exact command and output path. The real run saves the validation-best checkpoint under `implementation/model/Thesis_Submission/`. To train another condition, use its `config.json` from the [main experiments](<implementation/Experiments and Ablation Studies/Main Experiments>) or [ablation studies](<implementation/Experiments and Ablation Studies/Ablation Studies>) and set the matching dataset path. The launcher refuses to overwrite an existing run.

### 4. Evaluate or inspect the original checkpoints

You can evaluate an original checkpoint without retraining or downloading SAM. From `implementation/`, use the same prepared data directory and an output path that does not yet exist:

```powershell
& $python -B "Evaluation and Prompt Analysis/Held-out Evaluation/evaluate.py" --run E18 --data-root $data --checkpoint "../checkpoints/T-CPS-B2.pth" --output "evaluation-output/E18-test" --original-only
```

Open `evaluation-output/E18-test/summary.json` for aggregate results and `per_case_metrics.csv` for case scores. To evaluate a retrained model, pass the validation-best checkpoint and omit `--original-only`. See the [evaluation protocol](<implementation/Evaluation and Prompt Analysis/Held-out Evaluation/README.md>) and [checkpoint map](checkpoints/README.md) for run IDs across both tasks and all ablations.

To reproduce the BraTS validation prompt diagnostics, use the frozen generalist as well:

```powershell
& $python -B "Evaluation and Prompt Analysis/Prompt and Pseudo-Label Analysis/run_analysis.py" --job PA-B2 --data-root $data --checkpoint "../checkpoints/T-CPS-B2.pth" --sam-checkpoint "$sam/sam_med3d_turbo.pth" --output "evaluation-output/PA-B2" --original-only
```

For LA, select `PA-L2`, point `--data-root` at the prepared LA dataset, and use `T-CPS-L2.pth`. See the [diagnostic guide](<implementation/Evaluation and Prompt Analysis/Prompt and Pseudo-Label Analysis/README.md>) for optional figures.

## Project map

| Path | Contents |
| --- | --- |
| [`implementation/`](implementation/) | Training source, prepared-data protocols, experiment configs, evaluation and diagnostics |
| [`public-showcase/`](public-showcase/) | Editable static site, case catalogue and precomputed viewer assets |
| [`frontend-demo/`](frontend-demo/) | TypeScript and Three.js showcase, FastAPI service and frozen specialist source |
| [`samples/`](samples/) | Prepared MRI scans and masks for trying the local live demo |
| [`checkpoints/`](checkpoints/) | Original validation-selected specialist and comparator weights |
| [`docs/`](docs/) | Architecture drawing, demo screenshots and machine-readable benchmark results |

## Limitations

- The experiments cover two MRI tasks with predefined splits and label subsets. Patient-level variation and generalization to other institutions or preprocessing pipelines require separate evaluation.
- In the validation diagnostics, prompt agreement sometimes coincided with extensive missed tumour foreground. Agreement weights are heuristic reliability signals.
- Interpret the research showcase overlays and metrics in the prepared voxel grid. The LA 3D context placement is illustrative.

## Citation

Nigel Cheong Tze Hock. (2027). *CPS-SemiSAM+: Cross-Prompt Stability for Annotation-Efficient 3D Medical Image Segmentation*. Final Year Project Report, Xiamen University Malaysia.

CPS-SemiSAM+ builds on [SemiSAM and SemiSAM+](https://github.com/YichiZhang98/SemiSAM), [Segment Anything](https://github.com/facebookresearch/segment-anything) and [SAM-Med3D](https://github.com/uni-medical/SAM-Med3D). See the [third-party notices](implementation/THIRD_PARTY_NOTICES.md) and [data sources](implementation/DATASET_LINKS.md).
