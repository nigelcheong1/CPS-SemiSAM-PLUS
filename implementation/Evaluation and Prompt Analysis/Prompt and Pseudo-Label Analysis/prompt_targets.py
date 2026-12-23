"""CPS target generation retained from the frozen validation diagnostic."""


def cpu(value):
    import numpy as np
    if value.ndim != 5 or tuple(value.shape[:2]) != (1, 1):
        raise ValueError("Unexpected diagnostic tensor shape")
    result = value.detach().float().cpu().numpy()[0, 0].copy()
    if not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise ValueError("Nonfinite or out-of-range guidance map")
    return result


def generate_targets(net, image, utils, sam_module, sam_model, parameters):
    import torch
    with torch.no_grad():
        logits, boundary_logits = net(image, return_boundary=True)
        probabilities = torch.softmax(logits, dim=1)
        foreground = probabilities[:, 1:2]
        uncertainty = utils.compute_entropy_uncertainty(probabilities)
        boundary = torch.sigmoid(boundary_logits)
        prompts = utils.generate_cps_prompt_variants(
            foreground.detach(), uncertainty.detach(), boundary.detach(),
            confidence_threshold=parameters["cps_confidence_min"],
            uncertainty_threshold=parameters["cps_uncertainty_threshold"])
        outputs = sam_module.cps_semisam_branch(
            image, prompts, generalist="SAM-Med3D-turbo", sam_model_tune=sam_model,
            device="cuda", max_valid_prompts=parameters["cps_max_valid_prompts"],
            include_counterfactual=True)
        expected = list(utils.VALID_CPS_PROMPT_ORDER) + [utils.COUNTERFACTUAL_PROMPT_NAME]
        if list(outputs) != expected:
            raise ValueError("Unexpected normal/counterfactual response coverage")
        maps = utils.analyze_prompt_stability(
            outputs, foreground.detach(), uncertainty.detach(), boundary.detach(),
            agreement_threshold=parameters["cps_agreement_threshold"],
            disagreement_threshold=parameters["cps_disagreement_threshold"],
            uniform_reliability_base=False)
    retained = ("mean_prob", "vote_prob", "stability", "stable_foreground", "stable_background",
                "rectified_pseudo_label", "reliability_weight", "counterfactual_probability", "counterfactual_failure")
    return {"student": cpu(probabilities.argmax(dim=1, keepdim=True)),
            "foreground": cpu(foreground), "uncertainty": cpu(uncertainty), "boundary": cpu(boundary),
            "prompts": {k: cpu(v) for k, v in prompts.items()},
            "outputs": {k: cpu(v) for k, v in outputs.items()},
            "maps": {k: cpu(maps[k]) for k in retained}}
