import math

import torch
import torch.nn.functional as F


VALID_CPS_PROMPT_ORDER = [
    "confident",
    "eroded",
    "dilated",
    "uncertainty_suppressed",
    "boundary_shifted",
]
COUNTERFACTUAL_PROMPT_NAME = "counterfactual"


def _ensure_channel_dim(x):
    if x.dim() == 4:
        return x.unsqueeze(1)
    return x


def _dilate3d(x, kernel_size=3):
    padding = kernel_size // 2
    return F.max_pool3d(x, kernel_size=kernel_size, stride=1, padding=padding)


def _erode3d(x, kernel_size=3):
    return 1.0 - _dilate3d(1.0 - x, kernel_size=kernel_size)


def _safe_weighted_mean(loss, weight, eps=1e-6):
    return torch.sum(loss * weight) / (torch.sum(weight) + eps)


def compute_entropy_uncertainty(probs, eps=1e-6):
    """Return normalized voxel entropy in [0, 1] for class probabilities."""
    probs = torch.clamp(probs.float(), eps, 1.0)
    entropy = -torch.sum(probs * torch.log(probs), dim=1, keepdim=True)
    normalizer = math.log(probs.shape[1])
    return torch.clamp(entropy / normalizer, 0.0, 1.0)


def compute_cps_loss_weight(base_weight, iter_num, warmup_iterations=0):
    """Return an independent CPS loss weight with optional linear warmup."""
    if warmup_iterations <= 0:
        return float(base_weight)
    progress = min(max(float(iter_num) / float(warmup_iterations), 0.0), 1.0)
    return float(base_weight) * progress


def compute_boundary_target(labels, dilation=1):
    """Create a binary 3D boundary target from foreground labels."""
    labels = _ensure_channel_dim(labels).float()
    foreground = (labels > 0).float()
    kernel_size = 2 * dilation + 1
    dilated = _dilate3d(foreground, kernel_size=kernel_size)
    eroded = _erode3d(foreground, kernel_size=kernel_size)
    return torch.clamp(dilated - eroded, 0.0, 1.0)


def boundary_dice_loss(pred, target, eps=1e-6):
    pred = pred.float()
    target = target.float()
    intersection = torch.sum(pred * target)
    denominator = torch.sum(pred * pred) + torch.sum(target * target)
    return 1.0 - (2.0 * intersection + eps) / (denominator + eps)


def supervised_boundary_loss(boundary_logits, boundary_target):
    boundary_target = boundary_target.float()
    boundary_prob = torch.sigmoid(boundary_logits)
    return F.binary_cross_entropy_with_logits(
        boundary_logits,
        boundary_target,
    ) + boundary_dice_loss(boundary_prob, boundary_target)


def generate_cps_prompt_variants(
    foreground_prob,
    uncertainty,
    boundary_prob,
    confidence_threshold=0.55,
    uncertainty_threshold=0.35,
    morphology_kernel=3,
    boundary_shift_strength=0.35,
):
    """Generate controlled mask-prompt variants for CPS prompt stress testing."""
    foreground_prob = torch.clamp(foreground_prob.float(), 0.0, 1.0)
    uncertainty = torch.clamp(uncertainty.float(), 0.0, 1.0)
    boundary_prob = torch.clamp(boundary_prob.float(), 0.0, 1.0)

    reliable = (
        (foreground_prob >= confidence_threshold)
        & (uncertainty <= uncertainty_threshold)
    ).float()
    confidence = torch.clamp((1.0 - uncertainty) * foreground_prob, 0.0, 1.0)

    confident = torch.clamp(foreground_prob * reliable, 0.0, 1.0)
    eroded = torch.clamp(_erode3d((confident >= 0.5).float(), morphology_kernel), 0.0, 1.0)
    dilated = torch.clamp(_dilate3d((confident >= 0.5).float(), morphology_kernel), 0.0, 1.0)
    uncertainty_suppressed = torch.clamp(foreground_prob * (1.0 - uncertainty), 0.0, 1.0)

    outward_boundary = torch.clamp(dilated - eroded, 0.0, 1.0)
    boundary_shifted = torch.clamp(
        confident + boundary_shift_strength * outward_boundary * boundary_prob,
        0.0,
        1.0,
    )

    background_candidate = (
        (foreground_prob <= (1.0 - confidence_threshold))
        & (uncertainty <= uncertainty_threshold)
    ).float()
    counterfactual = torch.clamp(
        _erode3d(background_candidate, morphology_kernel) * (1.0 - confidence),
        0.0,
        1.0,
    )

    return {
        "confident": confident,
        "eroded": eroded,
        "dilated": dilated,
        "uncertainty_suppressed": uncertainty_suppressed,
        "boundary_shifted": boundary_shifted,
        COUNTERFACTUAL_PROMPT_NAME: counterfactual,
    }


def analyze_prompt_stability(
    sam_outputs,
    foreground_prob,
    uncertainty,
    boundary_prob=None,
    agreement_threshold=0.75,
    disagreement_threshold=0.25,
    mask_threshold=0.5,
    counterfactual_name=COUNTERFACTUAL_PROMPT_NAME,
    uniform_reliability_base=False,
):
    """Convert SAM prompt-response agreement into CPS supervision maps."""
    foreground_prob = torch.clamp(foreground_prob.float(), 0.0, 1.0)
    uncertainty = torch.clamp(uncertainty.float(), 0.0, 1.0)
    if boundary_prob is None:
        boundary_prob = torch.zeros_like(foreground_prob)
    boundary_prob = torch.clamp(boundary_prob.float(), 0.0, 1.0)

    valid_names = [name for name in VALID_CPS_PROMPT_ORDER if name in sam_outputs]
    if not valid_names:
        raise ValueError("CPS stability analysis requires at least one valid SAM prompt output.")

    valid_stack = torch.stack(
        [torch.clamp(sam_outputs[name].float(), 0.0, 1.0) for name in valid_names],
        dim=0,
    )
    valid_binary = (valid_stack >= mask_threshold).float()

    mean_prob = torch.mean(valid_stack, dim=0)
    vote_prob = torch.mean(valid_binary, dim=0)
    agreement = torch.maximum(vote_prob, 1.0 - vote_prob)
    stability = torch.clamp((agreement - 0.5) * 2.0, 0.0, 1.0)

    stable_foreground = (vote_prob >= agreement_threshold).float()
    stable_background = (vote_prob <= (1.0 - agreement_threshold)).float()
    fragile_boundary = (
        (vote_prob > disagreement_threshold)
        & (vote_prob < (1.0 - disagreement_threshold))
    ).float()
    fragile_boundary = torch.clamp(
        torch.maximum(fragile_boundary, fragile_boundary * boundary_prob),
        0.0,
        1.0,
    )

    rectified_pseudo_label = (vote_prob >= 0.5).float()
    any_valid_foreground = torch.max(valid_binary, dim=0).values
    thin_structure_support = (
        (any_valid_foreground > 0.0)
        & (foreground_prob >= 0.35)
        & (boundary_prob >= 0.5)
    ).float()
    rectified_pseudo_label = torch.maximum(rectified_pseudo_label, thin_structure_support)

    reliability_weight = torch.clamp(stability * (1.0 - uncertainty), 0.0, 1.0)
    reliability_weight = torch.maximum(reliability_weight, 0.25 * stable_foreground)
    if uniform_reliability_base:
        reliability_weight = torch.ones_like(reliability_weight)

    if counterfactual_name in sam_outputs:
        counterfactual_prob = torch.clamp(sam_outputs[counterfactual_name].float(), 0.0, 1.0)
        counterfactual_failure = (
            (counterfactual_prob >= mask_threshold)
            & (stable_foreground < 0.5)
        ).float()
    else:
        counterfactual_prob = torch.zeros_like(foreground_prob)
        counterfactual_failure = torch.zeros_like(foreground_prob)

    reliability_weight = torch.clamp(
        reliability_weight * (1.0 - 0.75 * counterfactual_failure),
        0.0,
        1.0,
    )

    return {
        "mean_prob": torch.clamp(mean_prob, 0.0, 1.0),
        "vote_prob": torch.clamp(vote_prob, 0.0, 1.0),
        "stability": stability,
        "stable_foreground": stable_foreground,
        "stable_background": stable_background,
        "rectified_pseudo_label": torch.clamp(rectified_pseudo_label, 0.0, 1.0),
        "reliability_weight": reliability_weight,
        "fragile_boundary": torch.clamp(fragile_boundary, 0.0, 1.0),
        "counterfactual_probability": counterfactual_prob,
        "counterfactual_failure": counterfactual_failure,
    }


def stable_pseudo_label_loss(pred_foreground, pseudo_label, reliability_weight, eps=1e-6):
    pred_foreground = torch.clamp(pred_foreground.float(), 0.0, 1.0)
    pseudo_label = torch.clamp(pseudo_label.float(), 0.0, 1.0)
    reliability_weight = torch.clamp(reliability_weight.float(), 0.0, 1.0)
    loss = (pred_foreground - pseudo_label) ** 2
    return _safe_weighted_mean(loss, reliability_weight, eps=eps)


def fragile_boundary_loss(boundary_logits, fragile_boundary_target):
    fragile_boundary_target = torch.clamp(fragile_boundary_target.float(), 0.0, 1.0)
    return F.binary_cross_entropy_with_logits(boundary_logits, fragile_boundary_target)


def counterfactual_suppression_loss(pred_foreground, counterfactual_failure, eps=1e-6):
    pred_foreground = torch.clamp(pred_foreground.float(), 0.0, 1.0)
    counterfactual_failure = torch.clamp(counterfactual_failure.float(), 0.0, 1.0)
    return _safe_weighted_mean(pred_foreground ** 2, counterfactual_failure, eps=eps)
