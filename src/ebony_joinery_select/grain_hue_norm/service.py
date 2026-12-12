"""Service for IQR-midpoint anchored offset-invariant feature normalization."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Iterable

from ebony_joinery_select.timber_cand_slice.contracts import CanonicalTimberRecord

from .contracts import (
    FeatureAnchorStat,
    NormalizedTimberFeature,
    NormProfileVersionError,
    ZoneNormProfile,
)

PRECISION = 28
QUANT = Decimal("0.000000000001")
FEATURE_NAMES = ("delta_e_lab", "grain_pitch_mm", "moisture_pct", "janka_density")


def _exact_percentile(sorted_vals: list[Decimal], pct_num: int, pct_den: int) -> Decimal:
    count = len(sorted_vals)
    if count == 0:
        return Decimal("0")
    if count == 1:
        return sorted_vals[0]
    with localcontext() as ctx:
        ctx.prec = PRECISION
        pos = (Decimal(count - 1) * Decimal(pct_num)) / Decimal(pct_den)
        lower_idx = int(pos)
        upper_idx = min(lower_idx + 1, count - 1)
        frac = pos - Decimal(lower_idx)
        low_v = sorted_vals[lower_idx]
        high_v = sorted_vals[upper_idx]
        return low_v + (high_v - low_v) * frac


def _compute_feature_anchor(feature_name: str, values: list[Decimal]) -> FeatureAnchorStat:
    if not values:
        return FeatureAnchorStat(
            feature_name=feature_name,
            q25=Decimal("0"),
            q75=Decimal("0"),
            iqr_midpoint=Decimal("0"),
            scale=Decimal("1"),
            zero_variance=True,
            sample_count=0,
        )

    ordered = sorted(values)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        q25 = _exact_percentile(ordered, 1, 4)
        q75 = _exact_percentile(ordered, 3, 4)
        midpoint = (q25 + q75) / Decimal("2")
        shifted = [v - midpoint for v in ordered]
        iqr = q75 - q25

        if iqr > Decimal("0"):
            scale = iqr
            zero_var = False
        else:
            abs_sum = Decimal("0")
            for sv in shifted:
                abs_sum += abs(sv)
            mad = abs_sum / Decimal(len(shifted))
            if mad > Decimal("0"):
                scale = mad
                zero_var = False
            else:
                scale = Decimal("1")
                zero_var = True

    return FeatureAnchorStat(
        feature_name=feature_name,
        q25=q25,
        q75=q75,
        iqr_midpoint=midpoint,
        scale=scale,
        zero_variance=zero_var,
        sample_count=len(ordered),
    )


def _extract_feature_value(record: CanonicalTimberRecord, name: str) -> Decimal:
    if name == "delta_e_lab":
        return record.delta_e_lab
    if name == "grain_pitch_mm":
        return record.grain_pitch_mm
    if name == "moisture_pct":
        return record.moisture_pct
    if name == "janka_density":
        return record.janka_density
    raise KeyError(f"Unknown timber feature: {name}")


class GrainHueNormalizer:
    """Manages version-fenced IQR-midpoint profiles and normalizes timber features."""

    def __init__(self, initial_generation: int = 0) -> None:
        self._active_generation = initial_generation
        self._profiles: dict[str, ZoneNormProfile] = {}

    @property
    def active_generation(self) -> int:
        return self._active_generation

    def get_profile(self, carving_zone: str) -> ZoneNormProfile | None:
        return self._profiles.get(carving_zone)

    def snapshot_profiles(self) -> dict[str, dict[str, object]]:
        return {zone: prof.to_dict() for zone, prof in sorted(self._profiles.items())}

    def fit_zone_profile(
        self,
        carving_zone: str,
        records: Iterable[CanonicalTimberRecord],
        expected_generation: int,
        register: bool = True,
    ) -> ZoneNormProfile:
        if expected_generation != self._active_generation:
            raise NormProfileVersionError(
                f"Stale norm fit generation {expected_generation} != active {self._active_generation}"
            )
        rec_list = [r for r in records if r.carving_zone == carving_zone]
        if not rec_list:
            empty_stats = {
                name: _compute_feature_anchor(name, []) for name in FEATURE_NAMES
            }
            profile = ZoneNormProfile(
                carving_zone=carving_zone,
                epoch_generation=self._active_generation,
                is_empty=True,
                stats=empty_stats,
            )
            if register:
                self._profiles[carving_zone] = profile
            return profile

        stats: dict[str, FeatureAnchorStat] = {}
        for name in FEATURE_NAMES:
            vals = [_extract_feature_value(r, name) for r in rec_list]
            stats[name] = _compute_feature_anchor(name, vals)

        profile = ZoneNormProfile(
            carving_zone=carving_zone,
            epoch_generation=self._active_generation,
            is_empty=False,
            stats=stats,
        )
        if register:
            self._profiles[carving_zone] = profile
        return profile

    def normalize_record(
        self,
        record: CanonicalTimberRecord,
        profile: ZoneNormProfile,
        expected_generation: int | None = None,
    ) -> NormalizedTimberFeature:
        if expected_generation is not None and expected_generation != self._active_generation:
            raise NormProfileVersionError(
                f"Stale normalize generation {expected_generation} != active {self._active_generation}"
            )
        if profile.epoch_generation != self._active_generation:
            raise NormProfileVersionError(
                f"Profile generation {profile.epoch_generation} fenced by active {self._active_generation}"
            )

        with localcontext() as ctx:
            ctx.prec = PRECISION
            normed: dict[str, Decimal] = {}
            for name in FEATURE_NAMES:
                stat = profile.stats.get(name)
                if stat is None or profile.is_empty or stat.zero_variance or stat.scale <= Decimal("0"):
                    normed[name] = Decimal("0").quantize(QUANT)
                else:
                    raw_val = _extract_feature_value(record, name)
                    shifted = raw_val - stat.iqr_midpoint
                    normed[name] = (shifted / stat.scale).quantize(QUANT)

            hue_fit = (-normed["delta_e_lab"]).quantize(QUANT)
            grain_fit = (-abs(normed["grain_pitch_mm"])).quantize(QUANT)
            moisture_fit = (-abs(normed["moisture_pct"])).quantize(QUANT)
            density_fit = normed["janka_density"].quantize(QUANT)

        return NormalizedTimberFeature(
            canonical_key=record.canonical_key,
            yard_shard=record.yard_shard,
            shard_id=record.shard_id,
            epoch_generation=profile.epoch_generation,
            hue_fit=hue_fit,
            grain_fit=grain_fit,
            moisture_fit=moisture_fit,
            density_fit=density_fit,
            match_relevance=record.match_relevance,
            sample_weight=record.sample_weight,
        )

    def normalize_batch(
        self,
        records: Iterable[CanonicalTimberRecord],
        profile: ZoneNormProfile,
        expected_generation: int | None = None,
    ) -> tuple[NormalizedTimberFeature, ...]:
        ordered = sorted(records, key=lambda r: r.canonical_key)
        return tuple(
            self.normalize_record(rec, profile, expected_generation=expected_generation)
            for rec in ordered
        )

    def advance_generation(self, new_generation: int) -> None:
        self._active_generation = new_generation
        updated: dict[str, ZoneNormProfile] = {}
        for zone, prof in self._profiles.items():
            updated[zone] = ZoneNormProfile(
                carving_zone=prof.carving_zone,
                epoch_generation=new_generation,
                is_empty=prof.is_empty,
                stats=prof.stats,
            )
        self._profiles = updated

    def rollback_to_snapshot(
        self,
        target_generation: int,
        snapshot_profiles: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self._active_generation = target_generation
        self._profiles.clear()
        if snapshot_profiles:
            for zone, raw in snapshot_profiles.items():
                if isinstance(raw, dict):
                    loaded = ZoneNormProfile.from_dict(raw)
                    self._profiles[zone] = ZoneNormProfile(
                        carving_zone=loaded.carving_zone,
                        epoch_generation=target_generation,
                        is_empty=loaded.is_empty,
                        stats=loaded.stats,
                    )
