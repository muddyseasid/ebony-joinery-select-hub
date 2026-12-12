"""Unit tests for joinery_parity_kit six-mode parity, fault replay, and benchmark."""

from __future__ import annotations

import unittest
from decimal import Decimal

from ebony_joinery_select.joinery_parity_kit import (
    EXECUTION_MODES,
    JoineryParityVerifier,
    build_sample_timber_catalog,
)
from ebony_joinery_select.timber_cand_slice import RepairQuerySpec


class TestJoineryParityKit(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = JoineryParityVerifier(radix_buckets=16, top_k=5)

    def test_six_mode_parity_zero_drift(self) -> None:
        report = self.verifier.verify_six_modes()
        self.assertTrue(report.all_passed)
        self.assertEqual(report.max_score_diff, Decimal("0"))
        self.assertEqual(report.max_weight_diff, Decimal("0"))
        self.assertEqual(report.mismatched_modes, ())
        self.assertEqual(tuple(m.mode for m in report.mode_summaries), EXECUTION_MODES)

    def test_six_mode_parity_with_custom_zone_and_cutoff(self) -> None:
        q = RepairQuerySpec(
            query_id="custom-q",
            carving_zone="lotus_pedestal",
            cutoff_ts=1700000100.0,
            shard_count=3,
            batch_key="custom-b",
        )
        cands = build_sample_timber_catalog(16, carving_zone="lotus_pedestal")
        report = self.verifier.verify_six_modes(candidates=cands, query=q)
        self.assertTrue(report.all_passed)
        for summary in report.mode_summaries:
            self.assertEqual(summary.active_count, 11)

    def test_fault_replay_passes_all_invariants(self) -> None:
        rep = self.verifier.run_fault_replay()
        self.assertTrue(rep.passed)
        self.assertTrue(rep.six_mode_parity)
        self.assertTrue(rep.idempotent_replay_ok)
        self.assertTrue(rep.batch_conflict_rejected)
        self.assertTrue(rep.retraction_parity_ok)
        self.assertTrue(rep.stale_generation_blocked)
        self.assertGreaterEqual(len(rep.rollback_fenced_modules), 4)

    def test_bounded_memory_benchmark_metrics(self) -> None:
        bench = self.verifier.run_bounded_benchmark(items=80, batch_size=16)
        self.assertEqual(bench.items, 80)
        self.assertEqual(bench.batches, 5)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertTrue(bench.memory_bounded_ok)

    def test_benchmark_rejects_non_positive_params(self) -> None:
        with self.assertRaises(ValueError):
            self.verifier.run_bounded_benchmark(items=0, batch_size=10)
        with self.assertRaises(ValueError):
            self.verifier.run_bounded_benchmark(items=10, batch_size=0)

    def test_sample_catalog_is_deterministic(self) -> None:
        c1 = build_sample_timber_catalog(12, "phoenix_wing")
        c2 = build_sample_timber_catalog(12, "phoenix_wing")
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), 12)


if __name__ == "__main__":
    unittest.main()
