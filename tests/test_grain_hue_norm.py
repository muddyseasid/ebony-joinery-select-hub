"""Unit tests for grain_hue_norm IQR-midpoint offset-invariant normalization."""

from __future__ import annotations

import unittest
from decimal import Decimal

from ebony_joinery_select.grain_hue_norm import (
    GrainHueNormalizer,
    NormProfileVersionError,
)
from ebony_joinery_select.timber_cand_slice import CanonicalTimberRecord


def _rec(
    sku: str,
    lot: int,
    delta_e: str,
    grain: str,
    moisture: str,
    density: str,
    zone: str = "dragon_crest",
) -> CanonicalTimberRecord:
    return CanonicalTimberRecord(
        carving_zone=zone,
        timber_sku=sku,
        lot_seq=lot,
        yard_shard="yard_north",
        shard_id=0,
        recorded_ts=Decimal("100"),
        delta_e_lab=Decimal(delta_e),
        grain_pitch_mm=Decimal(grain),
        moisture_pct=Decimal(moisture),
        janka_density=Decimal(density),
        match_relevance=Decimal("0.6"),
        sample_weight=Decimal("1.0"),
    )


class TestGrainHueNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            _rec("EB-01", 1, "1.0", "2.0", "10.5", "1700"),
            _rec("EB-02", 2, "2.0", "2.4", "11.0", "1800"),
            _rec("EB-03", 3, "3.0", "2.8", "11.5", "1900"),
            _rec("EB-04", 4, "4.0", "3.2", "12.0", "2000"),
            _rec("EB-05", 5, "5.0", "3.6", "12.5", "2100"),
        ]

    def test_large_offset_shift_invariance(self) -> None:
        offset = Decimal("1000000000")
        shifted = [
            _rec(
                r.timber_sku,
                r.lot_seq,
                str(r.delta_e_lab + offset),
                str(r.grain_pitch_mm + offset),
                str(r.moisture_pct + offset),
                str(r.janka_density + offset),
            )
            for r in self.records
        ]
        norm_base = GrainHueNormalizer(initial_generation=0)
        norm_shift = GrainHueNormalizer(initial_generation=0)
        p_base = norm_base.fit_zone_profile("dragon_crest", self.records, expected_generation=0)
        p_shift = norm_shift.fit_zone_profile("dragon_crest", shifted, expected_generation=0)

        out_base = norm_base.normalize_batch(self.records, p_base, expected_generation=0)
        out_shift = norm_shift.normalize_batch(shifted, p_shift, expected_generation=0)
        for a, b in zip(out_base, out_shift):
            self.assertEqual(a.as_feature_tuple(), b.as_feature_tuple())

    def test_zero_variance_feature_guard(self) -> None:
        constant = [_rec(f"EB-{i}", i, "2.5", "2.5", "11.5", "1850") for i in range(4)]
        norm = GrainHueNormalizer(initial_generation=0)
        prof = norm.fit_zone_profile("dragon_crest", constant, expected_generation=0)
        for stat in prof.stats.values():
            self.assertTrue(stat.zero_variance)
            self.assertEqual(stat.scale, Decimal("1"))
        feats = norm.normalize_batch(constant, prof, expected_generation=0)
        for feat in feats:
            self.assertEqual(feat.as_feature_tuple(), (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")))

    def test_empty_zone_guard(self) -> None:
        norm = GrainHueNormalizer(initial_generation=0)
        prof = norm.fit_zone_profile("missing_zone", self.records, expected_generation=0)
        self.assertTrue(prof.is_empty)
        feat = norm.normalize_record(self.records[0], prof, expected_generation=0)
        self.assertEqual(feat.as_feature_tuple(), (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")))

    def test_mad_fallback_when_iqr_is_zero(self) -> None:
        tied = [
            _rec("EB-01", 1, "2.0", "2.4", "11.5", "1800"),
            _rec("EB-02", 2, "2.0", "2.4", "11.5", "1800"),
            _rec("EB-03", 3, "2.0", "2.4", "11.5", "1800"),
            _rec("EB-04", 4, "2.0", "2.4", "11.5", "1800"),
            _rec("EB-05", 5, "6.0", "2.4", "11.5", "1800"),
        ]
        norm = GrainHueNormalizer(initial_generation=0)
        prof = norm.fit_zone_profile("dragon_crest", tied, expected_generation=0)
        self.assertFalse(prof.stats["delta_e_lab"].zero_variance)
        self.assertGreater(prof.stats["delta_e_lab"].scale, Decimal("0"))

    def test_permutation_invariance_of_profile(self) -> None:
        n1 = GrainHueNormalizer(initial_generation=0)
        n2 = GrainHueNormalizer(initial_generation=0)
        p1 = n1.fit_zone_profile("dragon_crest", self.records, expected_generation=0)
        p2 = n2.fit_zone_profile("dragon_crest", list(reversed(self.records)), expected_generation=0)
        self.assertEqual(p1.to_dict(), p2.to_dict())

    def test_generation_fencing_and_rollback_restore(self) -> None:
        norm = GrainHueNormalizer(initial_generation=0)
        p0 = norm.fit_zone_profile("dragon_crest", self.records, expected_generation=0)
        snap0 = norm.snapshot_profiles()
        norm.advance_generation(1)
        with self.assertRaises(NormProfileVersionError):
            norm.normalize_record(self.records[0], p0, expected_generation=0)
        norm.rollback_to_snapshot(0, snap0)
        self.assertEqual(norm.active_generation, 0)
        restored = norm.get_profile("dragon_crest")
        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(restored.epoch_generation, 0)


if __name__ == "__main__":
    unittest.main()
