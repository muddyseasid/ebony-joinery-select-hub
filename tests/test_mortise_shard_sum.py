"""Unit tests for mortise_shard_sum radix-bucketed pairwise Decimal merge and ranking."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from ebony_joinery_select.grain_hue_norm import NormalizedTimberFeature
from ebony_joinery_select.mortise_shard_sum import (
    JoineryWeightVector,
    MortiseShardReducer,
    RadixMergeError,
    pairwise_decimal_sum,
)


def _feat(sku: str, lot: int, hue: str, grain: str, yard: str = "yard_north") -> NormalizedTimberFeature:
    return NormalizedTimberFeature(
        canonical_key=("dragon_crest", sku, lot),
        yard_shard=yard,
        shard_id=lot % 4,
        epoch_generation=0,
        hue_fit=Decimal(hue),
        grain_fit=Decimal(grain),
        moisture_fit=Decimal("-0.10"),
        density_fit=Decimal("0.20"),
        match_relevance=Decimal("0.75"),
        sample_weight=Decimal("1.25"),
    )


class TestMortiseShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = MortiseShardReducer(radix_buckets=16)
        self.weights = JoineryWeightVector()
        self.features = [
            _feat("EB-01", 1, "0.90", "-0.10"),
            _feat("EB-02", 2, "0.50", "-0.20"),
            _feat("EB-03", 3, "0.90", "-0.10"),
            _feat("EB-04", 4, "-0.30", "-0.40"),
            _feat("EB-05", 5, "0.70", "-0.05"),
            _feat("EB-06", 6, "0.10", "-0.15"),
        ]

    def test_single_micro_full_and_shuffled_exact_parity(self) -> None:
        full_rank = self.reducer.finalize_ranking(
            self.reducer.build_partial(self.features, self.weights), top_k=5
        )
        single_parts = [self.reducer.build_partial([f], self.weights) for f in self.features]
        single_rank = self.reducer.finalize_ranking(self.reducer.merge_partials(single_parts), top_k=5)

        shuffled = list(self.features)
        random.Random(42).shuffle(shuffled)
        micro_parts = [
            self.reducer.build_partial(shuffled[i : i + 2], self.weights)
            for i in range(0, len(shuffled), 2)
        ]
        micro_rank = self.reducer.finalize_ranking(
            self.reducer.merge_partials(reversed(micro_parts)), top_k=5
        )

        self.assertEqual(full_rank.aggregate_digest, single_rank.aggregate_digest)
        self.assertEqual(full_rank.aggregate_digest, micro_rank.aggregate_digest)
        self.assertEqual(full_rank.total_weighted_score, micro_rank.total_weighted_score)
        self.assertEqual(full_rank.top_k_keys(), micro_rank.top_k_keys())

    def test_deterministic_tie_breaking_on_equal_scores(self) -> None:
        tied = [
            _feat("EB-Z9", 2, "0.80", "-0.10"),
            _feat("EB-A1", 3, "0.80", "-0.10"),
            _feat("EB-A1", 1, "0.80", "-0.10"),
        ]
        r1 = self.reducer.finalize_ranking(self.reducer.build_partial(tied, self.weights), top_k=3)
        r2 = self.reducer.finalize_ranking(
            self.reducer.build_partial(list(reversed(tied)), self.weights), top_k=3
        )
        expected = [("dragon_crest", "EB-A1", 1), ("dragon_crest", "EB-A1", 3), ("dragon_crest", "EB-Z9", 2)]
        self.assertEqual(r1.top_k_keys(), expected)
        self.assertEqual(r2.top_k_keys(), expected)

    def test_late_timber_retraction_matches_clean_run(self) -> None:
        retract_key = ("dragon_crest", "EB-01", 1)
        part_all = self.reducer.build_partial(self.features, self.weights)
        part_retracted = self.reducer.apply_retraction(part_all, [retract_key])
        res_retracted = self.reducer.finalize_ranking(part_retracted, top_k=5)

        clean_feats = [f for f in self.features if f.canonical_key != retract_key]
        res_clean = self.reducer.finalize_ranking(
            self.reducer.build_partial(clean_feats, self.weights), top_k=5
        )
        self.assertEqual(res_retracted.aggregate_digest, res_clean.aggregate_digest)
        self.assertEqual(res_retracted.top_k_keys(), res_clean.top_k_keys())
        self.assertEqual(res_retracted.retracted_count, 1)

    def test_quarantined_yard_excluded_from_partial(self) -> None:
        mixed = [_feat("EB-01", 1, "0.8", "-0.1", "yard_ok"), _feat("EB-02", 2, "9.9", "0.0", "yard_bad")]
        part = self.reducer.build_partial(
            mixed,
            self.weights,
            yard_weights={"yard_ok": Decimal("1"), "yard_bad": Decimal("0")},
            quarantined_yards=frozenset({"yard_bad"}),
        )
        res = self.reducer.finalize_ranking(part, top_k=5)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.top_k_keys(), [("dragon_crest", "EB-01", 1)])

    def test_pairwise_decimal_sum_handles_empty_and_large_cancel(self) -> None:
        self.assertEqual(pairwise_decimal_sum([]), Decimal("0"))
        vals = [Decimal("1e15"), Decimal("0.000000123456"), Decimal("-1e15")]
        total = pairwise_decimal_sum(vals)
        self.assertEqual(total, Decimal("0.000000123456"))

    def test_incompatible_radix_buckets_raises(self) -> None:
        other = MortiseShardReducer(radix_buckets=8)
        p1 = self.reducer.build_partial(self.features[:2], self.weights)
        p2 = other.build_partial(self.features[2:], self.weights)
        with self.assertRaises(RadixMergeError):
            self.reducer.merge_partials([p1, p2])


if __name__ == "__main__":
    unittest.main()
