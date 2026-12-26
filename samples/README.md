# Sample inputs for local live segmentation

These two prepared external cases let you test both tasks in the local CUDA demo. Each H5 contains an MRI and its aligned binary expert mask. Each NIfTI pair contains the same prepared MRI and reference in separate files.

| Case | Task in the demo | One-file upload | Two-file upload |
| --- | --- | --- | --- |
| UCSF-PDGM case 0005 | BraTS · Whole tumour | [H5](ucsf-pdgm/case-0005.h5) | [MRI](ucsf-pdgm/case-0005-mri.nii.gz) · [Expert mask](ucsf-pdgm/case-0005-expert-label.nii.gz) |
| cDEMRIS post-ablation p3 | LA · Left atrial cavity | [H5](cdemris/post-ablation-p3.h5) | [MRI](cdemris/post-ablation-p3-mri.nii.gz) · [Expert mask](cdemris/post-ablation-p3-expert-label.nii.gz) |

1. Download and extract the repository ZIP to get all six files. To get one file from GitHub, open its link above and select **Download raw file**. [Download the repository ZIP](https://github.com/nigelcheong1/CPS-SemiSAM-PLUS/archive/refs/heads/main.zip)
2. Start the local CUDA demo and select the task in the table. Leave **Compare both** and **2 labelled cases** selected for the default comparison. [Local setup](../README.md#run-live-segmentation-locally)
3. Drop in either the H5 or the chosen MRI NIfTI. With the NIfTI option, add its paired label under **Expert label (optional)**. Skip the label to try an image-only NIfTI run.
4. Select **Run segmentation**, then use the linked slice slider or open the 3D view. With a reference mask, the results also show case Dice. [Open the local live demo](http://127.0.0.1:4764/#live)

You can also see the saved comparisons for these cases in the public viewer. Choose **UCSF-PDGM → Case 0005** or **cDEMRIS → Post-ablation p3**. [Public examples](https://nigelcheong1.github.io/CPS-SemiSAM-PLUS/#explore)

## Attribution

- **UCSF-PDGM case 0005.** Calabrese et al. (2022), *The University of California San Francisco Preoperative Diffuse Glioma MRI*, Version 5, The Cancer Imaging Archive. The prepared files use the cropped and standardized FLAIR MRI and a binary whole-tumour reference. [Dataset DOI](https://doi.org/10.7937/tcia.bdgf-8v37) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **cDEMRIS post-ablation p3.** Karim, Rashed (2016), *CDEMRIS fibrosis scar challenge dataset*, Version 5, Figshare. The prepared files use resampled and standardized LGE MRI and a binary endocardial cavity reference. [Dataset DOI](https://doi.org/10.6084/m9.figshare.4214532.v5) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

For the BraTS 2019 and LA 2018 challenge volumes, use the dataset providers' access routes. Their display examples are available in the online showcase. [Dataset access guide](../implementation/DATASET_LINKS.md)
