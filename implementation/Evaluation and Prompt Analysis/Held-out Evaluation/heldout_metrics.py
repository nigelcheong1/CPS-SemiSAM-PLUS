"""Metric calculations retained from the frozen held-out evaluator."""
import math


METRIC_NAMES = ('dice', 'jaccard', 'hd95_voxels', 'asd_voxels', 'precision', 'recall')


def validate_coverage(rows, cases):
    if [row['case_id'] for row in rows] != cases or len(cases) != len(set(cases)):
        raise ValueError('Missing, reordered, duplicate or unexpected test cases')


def metric_self_test():
    import numpy as np
    from evaluation_metrics import binary_metrics
    first = np.zeros((4,4,4), dtype=np.uint8)
    first[1,1,1] = 1
    second = np.zeros_like(first)
    second[2,1,1] = 1
    empty = np.zeros_like(first)
    for pred, label, expected in ((first,first,[1,1,0,0]),
            (first,second,[0,0,1,1]), (empty,empty,[1,1,0,0]),
            (first,empty,[0,0,math.sqrt(27),math.sqrt(27)])):
        if not np.allclose(binary_metrics(pred,label), expected, rtol=0, atol=1e-10):
            raise RuntimeError('Shared metric self-test failed before patient inference')


def diagnostics(prediction, label):
    import numpy as np
    from evaluation_metrics import binary_metrics
    if prediction.shape != label.shape or prediction.ndim != 3:
        raise ValueError('Expected matching 3D prediction/reference arrays')
    if not np.isin(prediction, [0, 1]).all() or not np.isin(label, [0, 1]).all():
        raise ValueError('Expected binary foreground/background arrays')
    pred, target = prediction.astype(bool), label.astype(bool)
    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))
    overlap = dict(zip(METRIC_NAMES[:4], map(float, binary_metrics(pred, target))))
    return dict(**overlap, precision=tp/(tp+fp) if tp+fp else (1. if not target.any() else 0.),
        recall=tp/(tp+fn) if tp+fn else 1., tp_voxels=tp, fp_voxels=fp, fn_voxels=fn,
        predicted_voxels=tp+fp, reference_voxels=tp+fn, prediction_empty=not bool(pred.any()),
        reference_empty=not bool(target.any()), surface_distance_defined=bool(pred.any() and target.any()),
        raw_medpy_hd95_voxels=overlap['hd95_voxels'] if pred.any() and target.any() else None,
        raw_medpy_asd_voxels=overlap['asd_voxels'] if pred.any() and target.any() else None)


def summarise(rows, cases):
    import numpy as np
    validate_coverage(rows, cases)
    for row in rows:
        if not all(math.isfinite(row[name]) for name in METRIC_NAMES):
            raise ValueError('Nonfinite metric')
        if (row['predicted_voxels'] != row['tp_voxels'] + row['fp_voxels']
                or row['reference_voxels'] != row['tp_voxels'] + row['fn_voxels']):
            raise ValueError('Inconsistent foreground counts')
    return dict(case_count=len(cases),
        means={name: float(np.mean([r[name] for r in rows])) for name in METRIC_NAMES},
        patient_sd={name: float(np.std([r[name] for r in rows], ddof=1)) for name in METRIC_NAMES},
        medians={name: float(np.median([r[name] for r in rows])) for name in METRIC_NAMES},
        empty_prediction_cases=[r['case_id'] for r in rows if r['prediction_empty']],
        empty_reference_cases=[r['case_id'] for r in rows if r['reference_empty']],
        penalised_one_empty_cases=[r['case_id'] for r in rows if r['prediction_empty'] != r['reference_empty']],
        raw_medpy_nonempty_distance_means={name:float(np.mean([r[name] for r in rows if r[name] is not None]))
            if any(r[name] is not None for r in rows) else None
            for name in ('raw_medpy_hd95_voxels','raw_medpy_asd_voxels')},
        foreground_totals={name: sum(r[name] for r in rows) for name in
            ('tp_voxels','fp_voxels','fn_voxels','predicted_voxels','reference_voxels')})


def save_prediction(path, prediction):
    import nibabel as nib
    import numpy as np
    if path.exists() or path.is_symlink():
        raise FileExistsError('Prediction already exists: ' + str(path))
    image = nib.Nifti1Image(prediction.astype(np.uint8), np.eye(4))
    image.header.set_xyzt_units('unknown')
    image.header['descrip'] = b'H5 array axes; unit-grid only; NOT original MRI patient/world geometry'
    nib.save(image, str(path))
