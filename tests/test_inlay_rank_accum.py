"""Unit tests for inlay_rank_accum momentum-damped micro-batch gradient accumulator."""

from __future__ import annotations

import unittest
from decimal import Decimal

from ebony_joinery_select.grain_hue_norm import NormalizedTimberFeature
from ebony_joinery_select.inlay_rank_accum import (
    AccumulatorConfig,
    InlayRankAccumulator,
    StaleGenerationError,
)


def _feat(sku: str, lot: int, hue: str, rel: str = "0.8") -> NormalizedTimberFeature:
    return NormalizedTimberFeature(
        canonical_key=("dragon_crest", sku, lot),
        yard_shard="yard_north",
        shard_id=0,
        epoch_generation=0,
        hue_fit=Decimal(hue),
        grain_fit=Decimal("-0.25"),
        moisture_fit=Decimal("-0.15"),
        density_fit=Decimal("0.40"),
        match_relevance=Decimal(rel),
        sample_weight=Decimal("1.0"),
    )


class TestInlayRankAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.feats = [
            _feat("EB-01", 1, "1.2", "0.9"),
            _feat("EB-02", 2, "-0.5", "0.2"),
            _feat("EB-03", 3, "0.7", "0.6"),
            _feat("EB-04", 4, "0.3", "0.5"),
        ]

    def test_micro_batch_staging_matches_full_batch_step(self) -> None:
        acc_full = InlayRankAccumulator(initial_generation=0)
        acc_full.stage_micro_batch(self.feats, expected_generation=0)
        rep_full = acc_full.step(expected_generation=0, next_generation=1)

        acc_micro = InlayRankAccumulator(initial_generation=0)
        for item in reversed(self.feats):
            acc_micro.stage_micro_batch([item], expected_generation=0)
        rep_micro = acc_micro.step(expected_generation=0, next_generation=1)

        self.assertEqual(rep_full.mean_gradient, rep_micro.mean_gradient)
        self.assertEqual(rep_full.updated_weights, rep_micro.updated_weights)
        self.assertEqual(rep_full.updated_velocity, rep_micro.updated_velocity)

    def test_l2_clipping_bounds_extreme_gradients(self) -> None:
        cfg = AccumulatorConfig(max_grad_norm=Decimal("0.50"))
        acc = InlayRankAccumulator(config=cfg, initial_generation=0)
        extreme = [_feat("EB-EXT", 1, "50.0", "-100.0")]
        acc.stage_micro_batch(extreme, expected_generation=0)
        rep = acc.step(expected_generation=0)
        self.assertTrue(rep.was_clipped)
        self.assertLessEqual(rep.clipped_grad_norm, Decimal("0.500001"))

    def test_workshop_decay_schedule_reduces_lr_over_steps(self) -> None:
        cfg = AccumulatorConfig(base_lr=Decimal("0.10"), decay_rate=Decimal("0.25"))
        acc = InlayRankAccumulator(config=cfg, initial_generation=0)
        acc.stage_micro_batch(self.feats, expected_generation=0)
        r1 = acc.step(expected_generation=0, next_generation=1)
        acc.stage_micro_batch(self.feats, expected_generation=1)
        r2 = acc.step(expected_generation=1, next_generation=2)
        self.assertEqual(r1.effective_lr, Decimal("0.100000000000"))
        self.assertEqual(r2.effective_lr, Decimal("0.080000000000"))

    def test_retract_staged_removes_retracted_timber_gradient(self) -> None:
        acc_retract = InlayRankAccumulator(initial_generation=0)
        acc_retract.stage_micro_batch(self.feats, expected_generation=0)
        removed = acc_retract.retract_staged([self.feats[0].canonical_key])
        self.assertEqual(removed, 1)
        r_retract = acc_retract.step(expected_generation=0)

        acc_clean = InlayRankAccumulator(initial_generation=0)
        acc_clean.stage_micro_batch(self.feats[1:], expected_generation=0)
        r_clean = acc_clean.step(expected_generation=0)
        self.assertEqual(r_retract.updated_weights, r_clean.updated_weights)

    def test_generation_fencing_blocks_stale_stage_and_step(self) -> None:
        acc = InlayRankAccumulator(initial_generation=2)
        with self.assertRaises(StaleGenerationError):
            acc.stage_micro_batch(self.feats, expected_generation=1)
        with self.assertRaises(StaleGenerationError):
            acc.step(expected_generation=1)

    def test_rollback_wipes_staged_buffer_and_restores_state(self) -> None:
        acc = InlayRankAccumulator(initial_generation=0)
        snap0 = acc.snapshot()
        acc.stage_micro_batch(self.feats, expected_generation=0)
        acc.step(expected_generation=0, next_generation=1)
        acc.stage_micro_batch(self.feats[:2], expected_generation=1)
        self.assertEqual(acc.staged_count, 2)

        wiped = acc.rollback_to_snapshot(0, snap0.weights, snap0.velocity, snap0.step_count)
        self.assertEqual(wiped, 2)
        self.assertEqual(acc.staged_count, 0)
        self.assertEqual(acc.current_generation, 0)
        self.assertEqual(acc.current_weights, snap0.weights)


if __name__ == "__main__":
    unittest.main()
