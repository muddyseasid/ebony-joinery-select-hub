"""Unit tests for warp_mismatch_gate drift monitor, shifted softmax, and quarantine."""

from __future__ import annotations

import unittest
from decimal import Decimal

from ebony_joinery_select.timber_cand_slice import CanonicalTimberRecord
from ebony_joinery_select.warp_mismatch_gate import (
    GateVersionMismatchError,
    WarpGateConfig,
    WarpMismatchGate,
    safe_shifted_softmax,
)


def _rec(sku: str, lot: int, yard: str, moisture: str) -> CanonicalTimberRecord:
    return CanonicalTimberRecord(
        carving_zone="dragon_crest",
        timber_sku=sku,
        lot_seq=lot,
        yard_shard=yard,
        shard_id=0,
        recorded_ts=Decimal("100"),
        delta_e_lab=Decimal("1.5"),
        grain_pitch_mm=Decimal("2.4"),
        moisture_pct=Decimal(moisture),
        janka_density=Decimal("1850"),
        match_relevance=Decimal("0.7"),
        sample_weight=Decimal("1.0"),
    )


class TestWarpMismatchGate(unittest.TestCase):
    def test_safe_shifted_softmax_handles_extreme_positive_and_negative_logits(self) -> None:
        pos_w = safe_shifted_softmax({"y1": Decimal("10000"), "y2": Decimal("9999"), "y3": Decimal("9990")})
        self.assertEqual(sum(pos_w.values()), Decimal("1"))
        self.assertTrue(all(v.is_finite() and Decimal("0") <= v <= Decimal("1") for v in pos_w.values()))
        self.assertGreater(pos_w["y1"], pos_w["y2"])

        neg_w = safe_shifted_softmax({"y1": Decimal("-10000"), "y2": Decimal("-10000"), "y3": Decimal("-20000")})
        self.assertEqual(sum(neg_w.values()), Decimal("1"))
        self.assertEqual(neg_w["y3"], Decimal("0"))
        self.assertEqual(neg_w["y1"], neg_w["y2"])

    def test_unstable_moisture_yard_is_quarantined(self) -> None:
        gate = WarpMismatchGate(WarpGateConfig(target_moisture_pct=Decimal("11.5")), initial_generation=0)
        recs = [
            _rec("EB-1", 1, "yard_dry", "11.2"),
            _rec("EB-2", 2, "yard_dry", "11.7"),
            _rec("EB-3", 3, "yard_wet", "22.5"),
            _rec("EB-4", 4, "yard_wet", "23.1"),
        ]
        decision = gate.evaluate_yards(recs, expected_generation=0)
        self.assertIn("yard_wet", decision.quarantined_yards)
        self.assertEqual(decision.yard_weights["yard_wet"], Decimal("0"))
        self.assertEqual(decision.yard_weights["yard_dry"], Decimal("1"))

    def test_high_spread_yard_is_quarantined(self) -> None:
        gate = WarpMismatchGate(WarpGateConfig(quarantine_spread_limit=Decimal("3.0")), initial_generation=0)
        recs = [
            _rec("EB-1", 1, "yard_stable", "11.4"),
            _rec("EB-2", 2, "yard_stable", "11.6"),
            _rec("EB-3", 3, "yard_erratic", "9.0"),
            _rec("EB-4", 4, "yard_erratic", "14.2"),
        ]
        decision = gate.evaluate_yards(recs, expected_generation=0)
        self.assertIn("yard_erratic", decision.quarantined_yards)

    def test_drift_alert_triggers_when_ema_exceeds_threshold(self) -> None:
        cfg = WarpGateConfig(
            target_moisture_pct=Decimal("11.5"),
            quarantine_moisture_delta=Decimal("6.0"),
            drift_alert_threshold=Decimal("1.5"),
        )
        gate = WarpMismatchGate(cfg, initial_generation=0)
        drifted = [_rec("EB-1", 1, "yard_a", "14.0"), _rec("EB-2", 2, "yard_a", "14.2")]
        decision = gate.evaluate_yards(drifted, expected_generation=0)
        self.assertTrue(decision.drift_alert)
        self.assertGreater(decision.ema_drift_score, Decimal("1.5"))

    def test_empty_records_guard(self) -> None:
        gate = WarpMismatchGate(initial_generation=0)
        decision = gate.evaluate_yards([], expected_generation=0)
        self.assertEqual(decision.yard_weights, {})
        self.assertEqual(decision.batch_drift_score, Decimal("0"))
        self.assertFalse(decision.drift_alert)

    def test_version_fencing_and_rollback_restore(self) -> None:
        gate = WarpMismatchGate(initial_generation=0)
        snap0 = gate.snapshot_state()
        gate.evaluate_yards([_rec("EB-1", 1, "yard_a", "13.0")], expected_generation=0)
        gate.advance_generation(1)
        with self.assertRaises(GateVersionMismatchError):
            gate.evaluate_yards([_rec("EB-1", 1, "yard_a", "11.5")], expected_generation=0)
        gate.rollback_to_snapshot(snap0)
        self.assertEqual(gate.active_generation, 0)
        self.assertEqual(gate.ema_drift_score, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
