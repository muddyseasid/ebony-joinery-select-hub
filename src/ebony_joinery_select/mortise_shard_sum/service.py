"""Service for radix-bucketed pairwise Decimal merge and deterministic Top-K ranking."""

from __future__ import annotations

import hashlib
from decimal import Decimal, localcontext
from typing import Iterable, Mapping

from ebony_joinery_select.grain_hue_norm.contracts import NormalizedTimberFeature

from .contracts import (
    JoineryWeightVector,
    RadixMergeError,
    RadixShardPartial,
    RankedTimberResult,
    ScoredTimberEntry,
)

DECIMAL_PREC = 28
SCORE_QUANT = Decimal("0.000000000001")


def compute_radix_bucket(canonical_key: tuple[str, str, int], radix_buckets: int) -> int:
    if radix_buckets <= 0:
        raise RadixMergeError("radix_buckets must be positive")
    key_str = f"{canonical_key[0]}|{canonical_key[1]}|{canonical_key[2]}".encode("utf-8")
    digest = hashlib.sha256(key_str).digest()
    return int.from_bytes(digest[:4], "big") % radix_buckets


def pairwise_decimal_sum(values: Iterable[Decimal]) -> Decimal:
    """Balanced binary-tree pairwise summation in Decimal(prec=28)."""
    level = list(values)
    if not level:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        while len(level) > 1:
            next_level: list[Decimal] = []
            idx = 0
            limit = len(level)
            while idx < limit:
                if idx + 1 < limit:
                    next_level.append(level[idx] + level[idx + 1])
                else:
                    next_level.append(level[idx])
                idx += 2
            level = next_level
        return level[0]


def score_timber_feature(
    feat: NormalizedTimberFeature,
    weights: JoineryWeightVector,
    yard_weight: Decimal,
    radix_buckets: int,
) -> ScoredTimberEntry:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        raw_utility = (
            weights.w_hue * feat.hue_fit
            + weights.w_grain * feat.grain_fit
            + weights.w_moisture * feat.moisture_fit
            + weights.w_density * feat.density_fit
        ).quantize(SCORE_QUANT)
        weighted = (raw_utility * feat.sample_weight * yard_weight).quantize(SCORE_QUANT)
    bucket = compute_radix_bucket(feat.canonical_key, radix_buckets)
    return ScoredTimberEntry(
        canonical_key=feat.canonical_key,
        yard_shard=feat.yard_shard,
        radix_bucket=bucket,
        raw_utility=raw_utility,
        weighted_score=weighted,
        sample_weight=feat.sample_weight,
        yard_weight=yard_weight,
    )


class MortiseShardReducer:
    """Radix-bucketed pairwise Decimal reducer with deterministic Top-K and retraction."""

    def __init__(self, radix_buckets: int = 16) -> None:
        if radix_buckets <= 0:
            raise RadixMergeError("radix_buckets must be positive")
        self._radix_buckets = radix_buckets

    @property
    def radix_buckets(self) -> int:
        return self._radix_buckets

    def build_partial(
        self,
        features: Iterable[NormalizedTimberFeature],
        weights: JoineryWeightVector,
        yard_weights: Mapping[str, Decimal] | None = None,
        quarantined_yards: frozenset[str] = frozenset(),
        retracted_keys: frozenset[tuple[str, str, int]] = frozenset(),
    ) -> RadixShardPartial:
        bucket_maps: dict[int, dict[tuple[str, str, int], ScoredTimberEntry]] = {}
        for feat in features:
            if feat.canonical_key in retracted_keys:
                continue
            if feat.yard_shard in quarantined_yards:
                continue
            yw = Decimal("1")
            if yard_weights is not None:
                yw = yard_weights.get(feat.yard_shard, Decimal("0"))
                if yw <= Decimal("0"):
                    continue
            entry = score_timber_feature(feat, weights, yw, self._radix_buckets)
            bmap = bucket_maps.setdefault(entry.radix_bucket, {})
            bmap[entry.canonical_key] = entry

        frozen_buckets = {
            b_idx: tuple(bmap[k] for k in sorted(bmap.keys()))
            for b_idx, bmap in sorted(bucket_maps.items())
        }
        return RadixShardPartial(
            radix_buckets=self._radix_buckets,
            bucket_entries=frozen_buckets,
            retracted_keys=retracted_keys,
        )

    def merge_partials(self, partials: Iterable[RadixShardPartial]) -> RadixShardPartial:
        all_retracted: set[tuple[str, str, int]] = set()
        merged_maps: dict[int, dict[tuple[str, str, int], ScoredTimberEntry]] = {}

        for partial in partials:
            if partial.radix_buckets != self._radix_buckets:
                raise RadixMergeError(
                    f"Radix bucket count mismatch: {partial.radix_buckets} != {self._radix_buckets}"
                )
            all_retracted.update(partial.retracted_keys)
            for b_idx, entries in partial.bucket_entries.items():
                bmap = merged_maps.setdefault(b_idx, {})
                for entry in entries:
                    bmap[entry.canonical_key] = entry

        frozen_buckets: dict[int, tuple[ScoredTimberEntry, ...]] = {}
        for b_idx, bmap in sorted(merged_maps.items()):
            kept = [bmap[k] for k in sorted(bmap.keys()) if k not in all_retracted]
            if kept:
                frozen_buckets[b_idx] = tuple(kept)

        return RadixShardPartial(
            radix_buckets=self._radix_buckets,
            bucket_entries=frozen_buckets,
            retracted_keys=frozenset(all_retracted),
        )

    def apply_retraction(
        self,
        partial: RadixShardPartial,
        retracted_keys: Iterable[tuple[str, str, int]],
    ) -> RadixShardPartial:
        retract_set = partial.retracted_keys | frozenset(retracted_keys)
        filtered_buckets: dict[int, tuple[ScoredTimberEntry, ...]] = {}
        for b_idx, entries in sorted(partial.bucket_entries.items()):
            kept = tuple(e for e in entries if e.canonical_key not in retract_set)
            if kept:
                filtered_buckets[b_idx] = kept
        return RadixShardPartial(
            radix_buckets=partial.radix_buckets,
            bucket_entries=filtered_buckets,
            retracted_keys=retract_set,
        )

    def finalize_ranking(self, partial: RadixShardPartial, top_k: int = 5) -> RankedTimberResult:
        if top_k <= 0:
            raise RadixMergeError("top_k must be >= 1")

        bucket_totals: dict[int, Decimal] = {}
        bucket_weight_sums: list[Decimal] = []
        bucket_score_sums: list[Decimal] = []
        all_entries: list[ScoredTimberEntry] = []

        for b_idx in range(self._radix_buckets):
            entries = partial.bucket_entries.get(b_idx, ())
            active_entries = [e for e in entries if e.canonical_key not in partial.retracted_keys]
            active_entries.sort(key=lambda e: e.canonical_key)
            all_entries.extend(active_entries)
            if active_entries:
                b_score = pairwise_decimal_sum(e.weighted_score for e in active_entries)
                b_weight = pairwise_decimal_sum(e.sample_weight for e in active_entries)
                bucket_totals[b_idx] = b_score.quantize(SCORE_QUANT)
                bucket_score_sums.append(b_score)
                bucket_weight_sums.append(b_weight)

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            total_score = pairwise_decimal_sum(bucket_score_sums).quantize(SCORE_QUANT)
            total_weight = pairwise_decimal_sum(bucket_weight_sums).quantize(SCORE_QUANT)
            if total_weight > Decimal("0"):
                mean_score = (total_score / total_weight).quantize(SCORE_QUANT)
            else:
                mean_score = Decimal("0").quantize(SCORE_QUANT)

        ranked_all = sorted(
            all_entries,
            key=lambda e: (-e.weighted_score, e.canonical_key[0], e.canonical_key[1], e.canonical_key[2]),
        )
        top_items = tuple(ranked_all[:top_k])

        hasher = hashlib.sha256()
        hasher.update(f"total={total_score}|weight={total_weight}|count={len(all_entries)}\n".encode("utf-8"))
        for item in ranked_all:
            hasher.update(
                f"{item.canonical_key[0]}|{item.canonical_key[1]}|{item.canonical_key[2]}|"
                f"{item.weighted_score}|{item.raw_utility}\n".encode("utf-8")
            )

        return RankedTimberResult(
            top_k=top_items,
            total_weighted_score=total_score,
            total_sample_weight=total_weight,
            mean_weighted_score=mean_score,
            active_count=len(all_entries),
            retracted_count=len(partial.retracted_keys),
            bucket_totals=bucket_totals,
            aggregate_digest=hasher.hexdigest(),
        )
