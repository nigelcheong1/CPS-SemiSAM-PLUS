"""Descriptive patch measurements, not replacement CPS targets or losses."""

from collections import defaultdict
from itertools import combinations

import numpy as np


def centre_patch(image, label, size=128):
    image, label = np.asarray(image), np.asarray(label)
    if image.ndim != 3 or image.shape != label.shape or min(image.shape) < 1:
        raise ValueError("Expected matching nonempty three-dimensional image and label")
    if not np.isfinite(image).all() or not np.isin(label, [0, 1]).all():
        raise ValueError("Nonfinite image or nonbinary reference mask")
    original = list(image.shape)
    padding = [[max(size - n, 0) // 2, max(size - n, 0) - max(size - n, 0) // 2] for n in image.shape]
    image = np.pad(image, padding, mode="constant")
    padded_label = np.pad(label, padding, mode="constant")
    start = [(n - size) // 2 for n in image.shape]
    slices = tuple(slice(s, s + size) for s in start)
    target = np.ascontiguousarray(padded_label[slices], dtype=np.uint8)
    total = int(np.count_nonzero(label))
    edges = np.zeros(target.shape, dtype=bool)
    edges[0] = edges[-1] = True
    edges[:, 0] = edges[:, -1] = True
    edges[:, :, 0] = edges[:, :, -1] = True
    return np.ascontiguousarray(image[slices], dtype=np.float32), target, {
        "original_shape": original, "padding": padding, "crop_start": start,
        "patch_size": [size] * 3, "full_foreground_voxels": total,
        "patch_foreground_voxels": int(target.sum()),
        "foreground_retained_fraction": float(target.sum() / total) if total else None,
        "reference_foreground_on_patch_faces": int(np.count_nonzero(target & edges)),
    }


def binary_scores(prediction, reference):
    p, y = np.asarray(prediction), np.asarray(reference)
    if p.shape != y.shape or not np.isin(p, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite, binary, matching diagnostic masks")
    p, y = p.astype(bool), y.astype(bool)
    tp = int(np.count_nonzero(p & y))
    fp = int(np.count_nonzero(p & ~y))
    fn = int(np.count_nonzero(~p & y))
    predicted, actual = tp + fp, tp + fn
    return {
        "dice": 2 * tp / (predicted + actual) if predicted + actual else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / predicted if predicted else None,
        "recall": tp / actual if actual else None,
        "tp": tp, "fp": fp, "fn": fn, "voxel_count": int(p.size),
        "predicted_voxels": predicted, "reference_voxels": actual,
        "prediction_empty": predicted == 0, "reference_empty": actual == 0,
        "both_empty": predicted + actual == 0,
    }


def selection_scores(prediction, reference, selection):
    p, y, selected = np.asarray(prediction, dtype=bool), np.asarray(reference, dtype=bool), np.asarray(selection, dtype=bool)
    if not (p.shape == y.shape == selected.shape):
        raise ValueError("Selection and mask shapes differ")
    n = int(selected.sum())
    result = binary_scores(p[selected], y[selected])
    if n == 0:
        result.update(dice=None, iou=None, precision=None, recall=None)
    fg = int(np.count_nonzero(selected & y))
    bg = n - fg
    result.update(
        selected_voxels=n, coverage=float(n / p.size),
        error_rate=float(np.count_nonzero(selected & (p != y)) / n) if n else None,
        gt_foreground_selected=fg, gt_background_selected=bg,
        gt_foreground_total=int(y.sum()),
        pseudo_foreground_selected=int(np.count_nonzero(selected & p)),
        foreground_retained_fraction=float(fg / y.sum()) if y.any() else None,
        foreground_miss_rate=float(np.count_nonzero(selected & y & ~p) / fg) if fg else None,
        background_false_positive_rate=float(np.count_nonzero(selected & ~y & p) / bg) if bg else None,
    )
    return result


def reliability_rows(prediction, reference, weight):
    p, y, w = np.asarray(prediction), np.asarray(reference), np.asarray(weight)
    if p.shape != y.shape or p.shape != w.shape or not np.isfinite(w).all() or (w < 0).any() or (w > 1).any():
        raise ValueError("Invalid reliability map")
    choices = [("all_voxels", None, np.ones(w.shape, dtype=bool)),
               ("weight_gt_zero", 0, w > 0)]
    choices += [(f"weight_ge_{t}", t, w >= t) for t in (.25, .5, .75)]
    return [dict(selection=name, threshold=t, **selection_scores(p, y, selected)) for name, t, selected in choices]


def counterfactual_scores(failure, reference, pseudo_label):
    q, y, p = (np.asarray(x, dtype=bool) for x in (failure, reference, pseudo_label))
    if q.shape != y.shape or q.shape != p.shape:
        raise ValueError("Counterfactual mask shapes differ")
    count = int(q.sum())
    true_fg = int(np.count_nonzero(q & y))
    return {
        "failure_voxels": count, "failure_coverage": float(q.mean()),
        "true_foreground_voxels": true_fg, "true_background_voxels": count - true_fg,
        "true_foreground_fraction": true_fg / count if count else None,
        "pseudo_foreground_overlap_voxels": int(np.count_nonzero(q & p)),
        "empty_failure_map": count == 0,
    }


def pack_masks(masks):
    shapes = {tuple(np.asarray(mask).shape) for mask in masks.values()}
    if len(shapes) != 1:
        raise ValueError("Packed masks must share a shape")
    return {"shape": np.asarray(next(iter(shapes)), dtype=np.int32),
            **{name: np.packbits(np.asarray(mask, dtype=bool).ravel()) for name, mask in masks.items()}}


def describe(values):
    present = [float(x) for x in values if x is not None]
    if not present:
        return {"n": 0, "mean": None, "patient_sd": None}
    return {"n": len(present), "mean": float(np.mean(present)),
            "patient_sd": float(np.std(present, ddof=1)) if len(present) > 1 else None}


def target_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["target"]].append(row)
    result = {}
    for name, subset in grouped.items():
        foreground = [r for r in subset if not r["reference_empty"]]
        result[name] = {
            "cases": len(subset), "foreground_present_cases": len(foreground),
            "empty_reference_cases": len(subset) - len(foreground),
            "empty_prediction_cases": sum(r["prediction_empty"] for r in subset),
            "all_cases": {k: describe([r[k] for r in subset]) for k in ("dice", "iou", "precision", "recall")},
            "foreground_present": {k: describe([r[k] for r in foreground]) for k in ("dice", "iou", "precision", "recall")},
        }
    return result


def measure_case(targets, reference, boundary_target, normal_names):
    maps = targets["maps"]
    masks = {"student": targets["student"].astype(bool),
             **{"SAM_" + n: a >= .5 for n, a in targets["outputs"].items()},
             "vote_majority": maps["vote_prob"] >= .5,
             "rectified": maps["rectified_pseudo_label"] >= .5}
    scores = [dict(target=n, **binary_scores(a, reference)) for n, a in masks.items()]
    weights = reliability_rows(masks["rectified"], reference, maps["reliability_weight"])
    pairs = [dict(left=a, right=b, **binary_scores(masks["SAM_" + a], masks["SAM_" + b]))
             for a, b in combinations(normal_names, 2)]
    band = np.asarray(boundary_target, dtype=bool)
    boundary = [dict(target=n, region="reference_boundary_band", **selection_scores(a, reference, band))
                for n, a in masks.items()]
    boundary += [dict(target="boundary_head", region="full_patch_boundary_detection",
                      **binary_scores(targets["boundary"] >= .5, band))]
    cf = counterfactual_scores(maps["counterfactual_failure"], reference, masks["rectified"])
    fg = maps["stable_foreground"] >= .5
    bg = maps["stable_background"] >= .5
    cf.update(stable_foreground_voxels=int(fg.sum()), stable_background_voxels=int(bg.sum()),
              stable_foreground_precision=float(np.mean(reference[fg])) if fg.any() else None,
              stable_background_accuracy=float(np.mean(reference[bg] == 0)) if bg.any() else None,
              mean_reliability=float(maps["reliability_weight"].mean()))
    masks.update(reference=np.asarray(reference, dtype=bool),
                 counterfactual_failure=maps["counterfactual_failure"] >= .5,
                 reference_boundary_band=band,
                 stable_foreground=fg, stable_background=bg)
    return dict(targets=scores, reliability=weights, pairs=pairs, boundary=boundary, counterfactual=cf, masks=masks)


def aggregate(rows, cases):
    targets = target_summary(rows["targets"])
    if not targets or any(item["cases"] != len(cases) for item in targets.values()):
        raise ValueError("Incomplete per-target case coverage")
    pair_groups, weight_groups = defaultdict(list), defaultdict(list)
    for row in rows["pairs"]:
        pair_groups[(row["left"], row["right"])].append(row)
    for row in rows["reliability"]:
        weight_groups[row["selection"]].append(row)
    pairs = []
    for (left, right), subset in pair_groups.items():
        informative = [r for r in subset if not r["both_empty"]]
        pairs.append(dict(left=left, right=right, cases=len(subset),
                          both_empty_cases=len(subset) - len(informative),
                          dice_all=describe([r["dice"] for r in subset]),
                          dice_nonempty_union=describe([r["dice"] for r in informative])))
    reliability = {name: {k: describe([r[k] for r in subset]) for k in
                         ("coverage", "error_rate", "foreground_retained_fraction", "foreground_miss_rate", "background_false_positive_rate")}
                   for name, subset in weight_groups.items()}
    return {"targets": targets, "prompt_pairs": pairs, "reliability": reliability,
            "counterfactual": {k: describe([r[k] for r in rows["counterfactual"]]) for k in
                               ("failure_coverage", "true_foreground_fraction", "stable_foreground_precision", "stable_background_accuracy")}}
