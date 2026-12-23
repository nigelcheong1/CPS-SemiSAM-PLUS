import os
import sys
import unittest

import torch


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class CPSComponentTests(unittest.TestCase):
    def test_cps_unet_returns_segmentation_and_boundary_logits(self):
        from networks.net_factory_3d import net_factory_3d

        model = net_factory_3d(
            net_type="cps_unet_3D",
            in_chns=1,
            class_num=2,
            use_cuda=False,
        )
        model.eval()

        x = torch.randn(1, 1, 32, 32, 32)
        with torch.no_grad():
            seg_logits, boundary_logits = model(x, return_boundary=True)
            plain_logits = model(x)

        self.assertEqual(tuple(seg_logits.shape), (1, 2, 32, 32, 32))
        self.assertEqual(tuple(boundary_logits.shape), (1, 1, 32, 32, 32))
        self.assertEqual(tuple(plain_logits.shape), (1, 2, 32, 32, 32))

    def test_cps_prompt_variants_and_stability_outputs(self):
        from utils.cps_utils import (
            analyze_prompt_stability,
            compute_cps_loss_weight,
            compute_boundary_target,
            compute_entropy_uncertainty,
            counterfactual_suppression_loss,
            fragile_boundary_loss,
            generate_cps_prompt_variants,
            stable_pseudo_label_loss,
        )

        labels = torch.zeros(1, 1, 16, 16, 16)
        labels[:, :, 4:12, 4:12, 4:12] = 1

        probs = torch.zeros(1, 2, 16, 16, 16)
        probs[:, 0] = 0.2
        probs[:, 1] = 0.8

        foreground_prob = probs[:, 1:2]
        uncertainty = compute_entropy_uncertainty(probs)
        boundary = compute_boundary_target(labels)
        boundary_prob = torch.clamp(boundary + 0.1, 0.0, 1.0)

        variants = generate_cps_prompt_variants(
            foreground_prob,
            uncertainty,
            boundary_prob,
            confidence_threshold=0.55,
            uncertainty_threshold=0.9,
        )

        expected_names = {
            "confident",
            "eroded",
            "dilated",
            "uncertainty_suppressed",
            "boundary_shifted",
            "counterfactual",
        }
        self.assertEqual(set(variants.keys()), expected_names)
        for prompt in variants.values():
            self.assertEqual(tuple(prompt.shape), (1, 1, 16, 16, 16))
            self.assertGreaterEqual(float(prompt.min()), 0.0)
            self.assertLessEqual(float(prompt.max()), 1.0)

        sam_outputs = {
            "confident": labels.clone(),
            "eroded": labels.clone(),
            "dilated": torch.clamp(labels + boundary, 0.0, 1.0),
            "uncertainty_suppressed": labels.clone(),
            "boundary_shifted": torch.clamp(labels + 0.5 * boundary, 0.0, 1.0),
            "counterfactual": torch.zeros_like(labels),
        }
        stability = analyze_prompt_stability(
            sam_outputs,
            foreground_prob,
            uncertainty,
            boundary_prob,
            agreement_threshold=0.75,
            disagreement_threshold=0.25,
        )

        for name in [
            "mean_prob",
            "vote_prob",
            "stability",
            "rectified_pseudo_label",
            "reliability_weight",
            "fragile_boundary",
            "counterfactual_failure",
        ]:
            self.assertEqual(tuple(stability[name].shape), (1, 1, 16, 16, 16))
            self.assertGreaterEqual(float(stability[name].min()), 0.0)
            self.assertLessEqual(float(stability[name].max()), 1.0)

        pseudo_loss = stable_pseudo_label_loss(
            foreground_prob,
            stability["rectified_pseudo_label"],
            stability["reliability_weight"],
        )
        boundary_loss_value = fragile_boundary_loss(
            torch.zeros_like(foreground_prob),
            stability["fragile_boundary"],
        )
        suppression_loss = counterfactual_suppression_loss(
            foreground_prob,
            stability["counterfactual_failure"],
        )

        self.assertEqual(pseudo_loss.dim(), 0)
        self.assertEqual(boundary_loss_value.dim(), 0)
        self.assertEqual(suppression_loss.dim(), 0)
        self.assertTrue(torch.isfinite(pseudo_loss))
        self.assertTrue(torch.isfinite(boundary_loss_value))
        self.assertTrue(torch.isfinite(suppression_loss))

        self.assertAlmostEqual(
            compute_cps_loss_weight(0.2, iter_num=0, warmup_iterations=0),
            0.2,
        )
        self.assertAlmostEqual(
            compute_cps_loss_weight(0.2, iter_num=50, warmup_iterations=100),
            0.1,
        )
        self.assertAlmostEqual(
            compute_cps_loss_weight(0.2, iter_num=200, warmup_iterations=100),
            0.2,
        )

    def test_cps_prompt_selection_keeps_counterfactual_last(self):
        from semisam_plus import select_cps_prompt_names

        names = select_cps_prompt_names(
            {
                "counterfactual": torch.zeros(1, 1, 4, 4, 4),
                "dilated": torch.zeros(1, 1, 4, 4, 4),
                "confident": torch.zeros(1, 1, 4, 4, 4),
                "eroded": torch.zeros(1, 1, 4, 4, 4),
            },
            max_valid_prompts=2,
            include_counterfactual=True,
        )

        self.assertEqual(names, ["confident", "eroded", "counterfactual"])


if __name__ == "__main__":
    unittest.main()
