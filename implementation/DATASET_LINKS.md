# Dataset and Weight Access

## BraTS 2019

- [Processed BraTS 2019 archive](https://pan.baidu.com/s/1CrMNP8hUExGuQNrHPuGb7w)
  (public BaiduDisk extraction code: `code`), as referenced by the upstream
  [SSL4MIS BraTS 2019 data directory](https://github.com/HiLab-git/SSL4MIS/tree/master/data/BraTS2019).
- [Official BraTS 2019 data access and citation information](https://www.med.upenn.edu/cbica/brats2019/registration.html).
- The thesis uses FLAIR and binary whole-tumour masks, with 250 training,
  25 validation and 60 held-out test cases. The original prepared split uses
  the folder name `BraTS19`; the name of the external local root is configurable.

## Left Atrium

- [UA-MT processed Left Atrium H5 data](https://github.com/yulequan/UA-MT/tree/master/data).
- [Official 2018 Atria Segmentation Challenge](https://www.cardiacatlas.org/atriaseg2018-challenge/atria-seg-data/).
- Use the unchanged UA-MT prepared H5 arrays and the thesis's 75 training,
  5 validation and 20 held-out test cases. The original UA-MT split is different.
  If the downloaded layout uses `<case_id>/mri_norm2.h5`, place a byte-identical
  copy at `data/<case_id>.h5` under the external LA dataset root.

## Expected external dataset layout

For each dataset, arrange the prepared volumes so that the trainer can read
`<dataset-root>/data/<case_id>.h5` with keys `image` and `label`. Place the
matching `train.txt`, `val.txt` and `test.txt` from
`Dataset Protocol/<dataset>/` immediately under that root. Keep the supplied
ordering and use the packaged `Labelled Cases` text lists for the four
annotation budgets. The case-list files contain identifiers only.

A raw NIfTI or NRRD download is not an interchangeable input. The archived
repository contains a BraTS NIfTI preprocessing example, but that example
does not produce the thesis H5 layout. Use the referenced prepared dataset for
the documented experiments.

## Frozen generalist and specialist weights

Obtain [SAM-Med3D-Turbo](https://github.com/uni-medical/SAM-Med3D#-checkpoint)
separately and supply the directory containing `sam_med3d_turbo.pth`. Expected
SHA-256 for the thesis generalist:
`899a46d04d3b70f723282ceb489149373558bf0aaba389a346f5ab57da5cdd3c`.
The repository includes the [original validation-selected specialists](../checkpoints/README.md).
Use the checkpoint matching the evaluation run, or train from a packaged
configuration and pass the new validation-selected specialist to evaluation.
