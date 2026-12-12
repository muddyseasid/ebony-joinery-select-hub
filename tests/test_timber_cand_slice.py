"""Unit tests for timber_cand_slice candidate intake, masking, causal cutoff, and sharding."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from ebony_joinery_select.timber_cand_slice import (
    RepairQuerySpec,
    TimberCandidateInput,
    TimberCandidateSlicer,
    TimberIntakeError,
    compute_canonical_shard,
)


def _cand(
    sku: str = "EB-01",
    lot: int = 1,
    ts: float = 100.0,
    zone: str = "crown_knot",
    delta_e: object = "1.5",
    moisture: object = "11.2",
    weight: object = "1.0",
    padded: bool = False,
    cracked: bool = False,
) -> TimberCandidateInput:
    return TimberCandidateInput(
        carving_zone=zone,
        timber_sku=sku,
        lot_seq=lot,
        yard_shard="yard_north",
        recorded_ts=ts,
        delta_e_lab=delta_e,
        grain_pitch_mm="2.4",
        moisture_pct=moisture,
        janka_density="1800",
        match_relevance="0.7",
        sample_weight=weight,
        is_padded=padded,
        is_cracked=cracked,
    )


class TestTimberCandSlice(unittest.TestCase):
    def setUp(self) -> None:
        self.slicer = TimberCandidateSlicer(strict_zone_match=True)
        self.query = RepairQuerySpec(
            query_id="q-slice",
            carving_zone="crown_knot",
            cutoff_ts=200.0,
            shard_count=4,
            batch_key="b-slice",
        )

    def test_causal_cutoff_rejects_future_scans(self) -> None:
        items = [
            _cand("EB-01", 1, ts=199.0),
            _cand("EB-02", 1, ts=200.0),
            _cand("EB-03", 1, ts=200.01),
            _cand("EB-04", 1, ts=500.0),
        ]
        rep = self.slicer.ingest_candidates(items, self.query)
        self.assertEqual([r.timber_sku for r in rep.accepted], ["EB-01", "EB-02"])
        self.assertEqual(rep.dropped_future, 2)

    def test_padding_and_cracked_masks_isolated(self) -> None:
        clean = [_cand("EB-01", 1), _cand("EB-02", 2)]
        noisy = clean + [
            _cand("PAD-1", 9, delta_e="999999", padded=True),
            _cand("CRK-1", 10, delta_e="nan", cracked=True),
        ]
        rep_clean = self.slicer.ingest_candidates(clean, self.query)
        rep_noisy = self.slicer.ingest_candidates(noisy, self.query)
        self.assertEqual(rep_noisy.dropped_masked, 2)
        self.assertEqual(rep_clean.intake_digest, rep_noisy.intake_digest)

    def test_non_finite_and_invalid_weights_rejected(self) -> None:
        items = [
            _cand("EB-OK", 1),
            _cand("EB-NAN", 2, delta_e=float("nan")),
            _cand("EB-INF", 3, delta_e=float("inf")),
            _cand("EB-STR", 4, moisture="-inf"),
            _cand("EB-NEG", 5, weight="0"),
            _cand("EB-NONE", 6, delta_e=None),
        ]
        rep = self.slicer.ingest_candidates(items, self.query)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.accepted[0].timber_sku, "EB-OK")
        self.assertEqual(rep.dropped_non_finite, 5)

    def test_permutation_invariance_and_deduplication(self) -> None:
        a = _cand("EB-02", 2, ts=150.0, delta_e="2.2")
        b = _cand("EB-01", 1, ts=140.0, delta_e="1.8")
        dup_newer = _cand("EB-01", 1, ts=160.0, delta_e="1.4")
        rep1 = self.slicer.ingest_candidates([a, b, dup_newer], self.query)
        rep2 = self.slicer.ingest_candidates([dup_newer, a, b], self.query)
        self.assertEqual(rep1.intake_digest, rep2.intake_digest)
        self.assertEqual(rep1.dropped_duplicate, 1)
        self.assertEqual(rep1.accepted[0].delta_e_lab, Decimal("1.4"))

    def test_canonical_sharding_and_micro_batch_slicing(self) -> None:
        items = [_cand(f"EB-{i:02d}", i) for i in range(1, 10)]
        rep = self.slicer.ingest_candidates(items, self.query)
        shards = self.slicer.partition_by_shard(rep.accepted, 4)
        self.assertEqual(sum(len(v) for v in shards.values()), 9)
        for rec in rep.accepted:
            self.assertEqual(
                rec.shard_id,
                compute_canonical_shard(rec.carving_zone, rec.timber_sku, rec.lot_seq, 4),
            )
        batches = self.slicer.slice_micro_batches(rep.accepted, 4)
        self.assertEqual([len(b) for b in batches], [4, 4, 1])

    def test_invalid_query_and_strict_zone_filtering(self) -> None:
        items = [_cand("EB-01", 1, zone="crown_knot"), _cand("EB-02", 2, zone="other_zone")]
        rep = self.slicer.ingest_candidates(items, self.query)
        self.assertEqual(rep.dropped_wrong_zone, 1)
        self.assertEqual(len(rep.accepted), 1)
        bad_q = RepairQuerySpec(query_id="q", carving_zone="crown_knot", cutoff_ts=math.nan, shard_count=2)
        with self.assertRaises(TimberIntakeError):
            self.slicer.ingest_candidates(items, bad_q)
        with self.assertRaises(TimberIntakeError):
            self.slicer.slice_micro_batches(rep.accepted, 0)


if __name__ == "__main__":
    unittest.main()
