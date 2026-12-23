"""Explicit experiment controls shared by the two primary trainers."""
from pathlib import Path


def resolve_stop_iterations(horizon, stop=None):
    result = horizon if stop is None else stop
    if not isinstance(result, int) or not 1 <= result <= horizon:
        raise ValueError('stop_iterations must be between 1 and max_iterations')
    return result


def select_training_indices(image_list, labelled_num, labelled_file=None):
    if len(image_list) != len(set(image_list)):
        raise ValueError('Training case IDs must be unique')
    if not 1 <= labelled_num < len(image_list):
        raise ValueError('Semi-supervised training requires a nonempty labelled and unlabelled pool')
    if labelled_file is None:
        labelled = list(range(labelled_num))
    else:
        selected = [s.strip() for s in Path(labelled_file).read_text().splitlines() if s.strip()]
        if len(selected) != labelled_num or len(set(selected)) != len(selected):
            raise ValueError('Labelled-case file must contain exactly labelled_num unique IDs')
        lookup = {name: i for i, name in enumerate(image_list)}
        unknown = set(selected) - set(lookup)
        if unknown:
            raise ValueError('Labelled cases are not in the training partition: ' + str(sorted(unknown)))
        labelled = [lookup[name] for name in selected]
    labelled_set = set(labelled)
    return labelled, [i for i in range(len(image_list)) if i not in labelled_set]


def sam_guidance_loss(student_prob, sam_prob, uncertainty=None):
    """Preserve the repository's uncertainty weighting without scalar self-normalisation."""
    import torch
    distance = (student_prob - sam_prob.detach()) ** 2
    if uncertainty is None:
        return torch.mean(distance)
    uncertainty = uncertainty.detach()
    return torch.mean(distance * uncertainty) / (torch.mean(uncertainty) + 1e-8) + torch.mean(uncertainty)
