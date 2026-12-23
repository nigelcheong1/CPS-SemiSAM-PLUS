"""Binary overlap and directed surface distances on the unit voxel grid."""
import numpy as np
from medpy import metric


def binary_metrics(pred, gt):
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError('Prediction and reference shapes differ')
    if not pred.any() and not gt.any():
        return np.array([1.0, 1.0, 0.0, 0.0])
    if not pred.any() or not gt.any():
        # Undefined empty-surface distances receive a declared finite FOV penalty.
        diagonal = max(float(np.linalg.norm(np.asarray(pred.shape) - 1)), 1.0)
        return np.array([0.0, 0.0, diagonal, diagonal])
    return np.array([metric.binary.dc(pred, gt), metric.binary.jc(pred, gt),
                     metric.binary.hd95(pred, gt), metric.binary.asd(pred, gt)])
