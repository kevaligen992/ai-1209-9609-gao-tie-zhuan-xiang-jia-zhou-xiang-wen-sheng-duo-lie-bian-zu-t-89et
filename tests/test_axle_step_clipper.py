"""Unit tests for axle_step_clipper gradient clipping, decay, and epoch check."""

import math
import unittest

from bogie_axle_grad.axle_step_clipper import (
    AxleStepConfig,
    apply_accumulated_gradient,
    clip_gradient_vector,
    compute_effective_lr,
    create_initial_model_state,
    predict_axle_rise,
    reset_model_for_epoch,
)
from bogie_axle_grad.bearing_heat_sum import FIXED_TICK_SCALE, ThermalGradientAccumulator


def _acc(
    rule_epoch: int = 1,
    active_count: int = 4,
    grad_floats: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
    bias_grad: float = 0.5,
) -> ThermalGradientAccumulator:
    ticks = tuple(int(round(g * active_count * FIXED_TICK_SCALE)) for g in grad_floats)
    b_tick = int(round(bias_grad * active_count * FIXED_TICK_SCALE))
    return ThermalGradientAccumulator(
        rule_epoch=rule_epoch,
        feature_dim=len(grad_floats),
        active_count=active_count,
        masked_count=2,
        grad_ticks=ticks,
        bias_grad_tick=b_tick,
        sq_err_tick=0,
        applied_shards=("sh1",),
    )


class TestAxleStepClipper(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AxleStepConfig(lr_base=0.1, decay_rate=0.5, clip_norm=2.0, l2_penalty=0.01)
        self.model = create_initial_model_state(
            rule_epoch=1,
            feature_dim=4,
            initial_weights=(0.5, 0.2, 0.1, 0.0),
            initial_bias=1.0,
        )

    def test_zero_active_samples_leaves_model_unchanged(self) -> None:
        empty_acc = _acc(active_count=0, grad_floats=(0.0, 0.0, 0.0, 0.0), bias_grad=0.0)
        next_state, receipt = apply_accumulated_gradient(self.model, empty_acc, self.cfg)
        self.assertFalse(receipt.applied)
        self.assertEqual(receipt.reason, "zero_active_samples")
        self.assertEqual(next_state, self.model)

    def test_l2_norm_clipping_caps_excessive_gradients(self) -> None:
        clipped_g, clipped_b, raw_norm, eff_norm, was_clipped = clip_gradient_vector(
            (6.0, 8.0, 0.0, 0.0), 0.0, clip_norm=2.5
        )
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 10.0, places=9)
        self.assertAlmostEqual(eff_norm, 2.5, places=9)
        norm_after = math.sqrt(sum(v * v for v in clipped_g) + clipped_b * clipped_b)
        self.assertAlmostEqual(norm_after, 2.5, places=9)

    def test_step_decay_learning_rate_decreases_monotonically(self) -> None:
        lr0 = compute_effective_lr(self.cfg, 0)
        lr1 = compute_effective_lr(self.cfg, 1)
        lr4 = compute_effective_lr(self.cfg, 4)
        self.assertAlmostEqual(lr0, 0.1, places=12)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr4)

    def test_clipped_step_updates_weights_and_step_index(self) -> None:
        big_acc = _acc(active_count=4, grad_floats=(4.0, 4.0, 4.0, 4.0), bias_grad=2.0)
        next_state, receipt = apply_accumulated_gradient(self.model, big_acc, self.cfg)
        self.assertTrue(receipt.applied)
        self.assertEqual(receipt.reason, "clipped_step")
        self.assertEqual(next_state.step_index, 1)
        self.assertEqual(next_state.active_samples, 4)
        self.assertTrue(next_state.last_clipped)

    def test_epoch_mismatch_raises_before_mutating_state(self) -> None:
        stale_acc = _acc(rule_epoch=2)
        with self.assertRaises(ValueError):
            apply_accumulated_gradient(self.model, stale_acc, self.cfg)

    def test_predict_and_reset_for_epoch(self) -> None:
        pred = predict_axle_rise(self.model, (2.0, 1.0, 0.0, 0.0))
        self.assertAlmostEqual(pred, 2.2, places=9)
        reset_state = reset_model_for_epoch(3, (0.1, 0.1, 0.1, 0.1), 0.5, step_index=0)
        self.assertEqual(reset_state.rule_epoch, 3)
        self.assertEqual(reset_state.step_index, 0)


if __name__ == "__main__":
    unittest.main()
