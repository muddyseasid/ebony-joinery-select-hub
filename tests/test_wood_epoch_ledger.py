"""Unit tests for wood_epoch_ledger SQLite WAL persistence, optimistic locking, and mirror."""

from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from ebony_joinery_select.inlay_rank_accum import VelocityVector
from ebony_joinery_select.mortise_shard_sum import JoineryWeightVector
from ebony_joinery_select.warp_mismatch_gate import WarpGateStateSnapshot
from ebony_joinery_select.wood_epoch_ledger import (
    BatchKeyConflictError,
    OptimisticLockError,
    RollbackTargetError,
    WoodEpochLedger,
)


def _gate_snap(gen: int = 0) -> WarpGateStateSnapshot:
    return WarpGateStateSnapshot(
        active_generation=gen,
        ema_drift_score=Decimal("0.35"),
        evaluations_count=gen,
        quarantine_history={},
    )


class TestWoodEpochLedger(unittest.TestCase):
    def test_wal_mode_and_atomic_json_mirror_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "wood_ledger.sqlite")
            mirror_path = str(Path(tmp) / "ledger_mirror.json")
            ledger = WoodEpochLedger(db_path=db_path, mirror_path=mirror_path)
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                commit = ledger.commit_batch_generation(
                    batch_key="b-disk-1",
                    payload_hash="hash-001",
                    expected_generation=0,
                    weights=JoineryWeightVector(w_hue=Decimal("0.42")),
                    velocity=VelocityVector(v_hue=Decimal("0.01")),
                    step_count=1,
                    norm_profiles={},
                    gate_state=_gate_snap(1),
                    top_k=[{"timber_sku": "EB-101"}],
                    aggregate_digest="dig-001",
                )
                self.assertEqual(commit.generation_id, 1)
                mirror_data = json.loads(Path(mirror_path).read_text(encoding="utf-8"))
                self.assertEqual(mirror_data["journal_mode"], "wal")
                self.assertEqual(mirror_data["active_generation"]["generation_id"], 1)
                self.assertEqual(len(mirror_data["commits"]), 1)
            finally:
                ledger.close()

    def test_idempotent_batch_key_replay_does_not_mutate_generation(self) -> None:
        ledger = WoodEpochLedger(":memory:")
        try:
            c1 = ledger.commit_batch_generation(
                batch_key="b-idem",
                payload_hash="ph-same",
                expected_generation=0,
                weights=JoineryWeightVector(),
                velocity=VelocityVector(),
                step_count=1,
                norm_profiles={},
                gate_state=_gate_snap(1),
                top_k=[],
                aggregate_digest="dig-same",
            )
            c2 = ledger.commit_batch_generation(
                batch_key="b-idem",
                payload_hash="ph-same",
                expected_generation=0,
                weights=JoineryWeightVector(),
                velocity=VelocityVector(),
                step_count=1,
                norm_profiles={},
                gate_state=_gate_snap(1),
                top_k=[],
                aggregate_digest="dig-same",
            )
            self.assertFalse(c1.idempotent_replay)
            self.assertTrue(c2.idempotent_replay)
            self.assertEqual(c1.generation_id, c2.generation_id)
            self.assertEqual(ledger.get_active_generation().generation_id, 1)
        finally:
            ledger.close()

    def test_batch_key_conflict_raises_error(self) -> None:
        ledger = WoodEpochLedger(":memory:")
        try:
            ledger.commit_batch_generation(
                batch_key="b-conflict",
                payload_hash="hash-a",
                expected_generation=0,
                weights=JoineryWeightVector(),
                velocity=VelocityVector(),
                step_count=1,
                norm_profiles={},
                gate_state=_gate_snap(1),
                top_k=[],
                aggregate_digest="dig-a",
            )
            with self.assertRaises(BatchKeyConflictError):
                ledger.commit_batch_generation(
                    batch_key="b-conflict",
                    payload_hash="hash-b",
                    expected_generation=1,
                    weights=JoineryWeightVector(),
                    velocity=VelocityVector(),
                    step_count=2,
                    norm_profiles={},
                    gate_state=_gate_snap(2),
                    top_k=[],
                    aggregate_digest="dig-b",
                )
        finally:
            ledger.close()

    def test_optimistic_generation_lock_rejects_stale_commit(self) -> None:
        ledger = WoodEpochLedger(":memory:")
        try:
            ledger.commit_batch_generation(
                batch_key="b-gen-1",
                payload_hash="h1",
                expected_generation=0,
                weights=JoineryWeightVector(),
                velocity=VelocityVector(),
                step_count=1,
                norm_profiles={},
                gate_state=_gate_snap(1),
                top_k=[],
                aggregate_digest="d1",
            )
            with self.assertRaises(OptimisticLockError):
                ledger.commit_batch_generation(
                    batch_key="b-gen-stale",
                    payload_hash="h2",
                    expected_generation=0,
                    weights=JoineryWeightVector(),
                    velocity=VelocityVector(),
                    step_count=2,
                    norm_profiles={},
                    gate_state=_gate_snap(2),
                    top_k=[],
                    aggregate_digest="d2",
                )
        finally:
            ledger.close()

    def test_record_and_list_retracted_timbers(self) -> None:
        ledger = WoodEpochLedger(":memory:")
        try:
            rec = ledger.record_retraction("dragon_crest", "EB-SC-0101", 2, reason="hollow_pith")
            self.assertEqual(rec.canonical_key, ("dragon_crest", "EB-SC-0101", 2))
            self.assertIn(("dragon_crest", "EB-SC-0101", 2), ledger.list_retracted_keys())
        finally:
            ledger.close()

    def test_rollback_fences_superseded_generations_and_commits(self) -> None:
        ledger = WoodEpochLedger(":memory:")
        try:
            for idx in range(2):
                ledger.commit_batch_generation(
                    batch_key=f"b-rb-{idx}",
                    payload_hash=f"h-{idx}",
                    expected_generation=idx,
                    weights=JoineryWeightVector(w_hue=Decimal("0.40") + Decimal(idx + 1) * Decimal("0.01")),
                    velocity=VelocityVector(),
                    step_count=idx + 1,
                    norm_profiles={},
                    gate_state=_gate_snap(idx + 1),
                    top_k=[],
                    aggregate_digest=f"d-{idx}",
                )
            receipt = ledger.rollback_to_generation(1)
            self.assertEqual(receipt.target_generation, 1)
            self.assertEqual(receipt.fenced_generations, (2,))
            self.assertEqual(receipt.fenced_commit_count, 1)
            self.assertEqual(ledger.get_active_generation().generation_id, 1)
            self.assertEqual(len(ledger.list_commits(include_fenced=False)), 1)
            with self.assertRaises(RollbackTargetError):
                ledger.rollback_to_generation(99)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
