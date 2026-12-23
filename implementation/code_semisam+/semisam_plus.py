"""Frozen SAM-Med3D loader and the CPS multi-prompt inference path."""
from segment_anything.build_sam3D import sam_model_registry3D

import os
import torch
import torch.nn.functional as F

from utils.cps_utils import COUNTERFACTUAL_PROMPT_NAME, VALID_CPS_PROMPT_ORDER


GENERALIST_CHECKPOINTS = {
    'SAM-Med3D': 'sam_med3d.pth',
    'SAM-Med3D-turbo': 'sam_med3d_turbo.pth',
    'SegAnyPET': 'sa_pet.pth',
}


def resolve_generalist_checkpoint(generalist, ckpt_dir='../ckpt', checkpoint_path=None):
    if checkpoint_path is not None:
        return checkpoint_path
    if generalist not in GENERALIST_CHECKPOINTS:
        raise ValueError(
            "Unsupported generalist '{}'. Choose one of: {}".format(
                generalist, ', '.join(sorted(GENERALIST_CHECKPOINTS.keys()))))
    return os.path.join(ckpt_dir, GENERALIST_CHECKPOINTS[generalist])


def load_sam_model_3d(
    generalist='SAM-Med3D-turbo',
    device='cuda',
    ckpt_dir='../ckpt',
    checkpoint_path=None,
):
    checkpoint_path = resolve_generalist_checkpoint(
        generalist,
        ckpt_dir=ckpt_dir,
        checkpoint_path=checkpoint_path,
    )
    sam_model_tune = sam_model_registry3D['vit_b_ori'](checkpoint=None).to(device)
    model_dict = torch.load(checkpoint_path, map_location=device)
    state_dict = model_dict['model_state_dict']
    sam_model_tune.load_state_dict(state_dict)
    sam_model_tune.eval()
    for param in sam_model_tune.parameters():
        param.requires_grad_(False)
    return sam_model_tune


def select_cps_prompt_names(
    prompt_variants,
    max_valid_prompts=None,
    include_counterfactual=True,
):
    """Select CPS prompt variants in a stable order.

    Valid prompts are always placed before the counterfactual prompt so the
    stability analysis can treat the counterfactual response separately.
    """
    names = [name for name in VALID_CPS_PROMPT_ORDER if name in prompt_variants]
    if max_valid_prompts is not None and max_valid_prompts > 0:
        names = names[:max_valid_prompts]
    if include_counterfactual and COUNTERFACTUAL_PROMPT_NAME in prompt_variants:
        names.append(COUNTERFACTUAL_PROMPT_NAME)
    return names


def finetune_model_predict3D_mask_variants(
    img3D,
    prompt_variants,
    sam_model_tune,
    prompt_names=None,
    device='cuda',
):
    """Run frozen SAM-Med3D mask decoding for multiple CPS mask prompts."""
    if prompt_names is None:
        prompt_names = select_cps_prompt_names(prompt_variants)
    if not prompt_names:
        raise ValueError("At least one CPS prompt variant is required for SAM inference.")

    batch_size, ch, width, height, depth = img3D.shape
    pred_batches = {
        name: torch.zeros((batch_size, ch, width, height, depth), device=device)
        for name in prompt_names
    }

    sam_model_tune.eval()
    for b in range(batch_size):
        img3D_single = img3D[b:b + 1, ...]
        crop_size = img3D_single.shape[-1]

        with torch.no_grad():
            image_embedding = sam_model_tune.image_encoder(img3D_single.to(device))

            for name in prompt_names:
                prompt_single = prompt_variants[name][b:b + 1, ...].float()
                low_res_prompt = F.interpolate(
                    prompt_single,
                    size=(crop_size // 4, crop_size // 4, crop_size // 4),
                    mode='trilinear',
                    align_corners=False,
                )
                sparse_embeddings, dense_embeddings = sam_model_tune.prompt_encoder(
                    points=None,
                    boxes=None,
                    masks=low_res_prompt.to(device),
                )
                low_res_masks, _ = sam_model_tune.mask_decoder(
                    image_embeddings=image_embedding.to(device),
                    image_pe=sam_model_tune.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                )
                masks = F.interpolate(
                    low_res_masks,
                    size=img3D_single.shape[-3:],
                    mode='trilinear',
                    align_corners=False,
                )
                pred_batches[name][b:b + 1, :, :, :, :] = torch.sigmoid(masks)

    return pred_batches


def cps_semisam_branch(
    volume_batch,
    prompt_variants,
    generalist='SAM-Med3D-turbo',
    sam_model_tune=None,
    device='cuda',
    max_valid_prompts=None,
    include_counterfactual=True,
    ckpt_dir='../ckpt',
    checkpoint_path=None,
):
    """Return SAM-Med3D-turbo responses for CPS prompt-stability analysis."""
    prompt_names = select_cps_prompt_names(
        prompt_variants,
        max_valid_prompts=max_valid_prompts,
        include_counterfactual=include_counterfactual,
    )
    if sam_model_tune is None:
        sam_model_tune = load_sam_model_3d(
            generalist=generalist,
            device=device,
            ckpt_dir=ckpt_dir,
            checkpoint_path=checkpoint_path,
        )

    return finetune_model_predict3D_mask_variants(
        volume_batch,
        prompt_variants,
        sam_model_tune,
        prompt_names=prompt_names,
        device=device,
    )
