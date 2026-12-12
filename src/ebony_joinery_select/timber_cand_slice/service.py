"""Service for causal candidate timber filtering, masking, and canonical sharding."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, InvalidOperation, localcontext
from typing import Iterable

from .contracts import (
    CanonicalTimberRecord,
    IntakeSliceReport,
    RepairQuerySpec,
    TimberCandidateInput,
    TimberIntakeError,
)

DECIMAL_PRECISION = 28
QUANTIZE_SPEC = Decimal("0.000000000001")


def _to_finite_decimal(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        text = repr(raw)
    elif isinstance(raw, Decimal):
        if not raw.is_finite():
            return None
        text = str(raw)
    elif isinstance(raw, int):
        text = str(raw)
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        lowered = cleaned.lower()
        if lowered in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
            return None
        text = cleaned
    else:
        return None
    try:
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            value = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    if not value.is_finite():
        return None
    return value


def compute_canonical_shard(carving_zone: str, timber_sku: str, lot_seq: int, shard_count: int) -> int:
    if shard_count <= 0:
        raise TimberIntakeError("shard_count must be positive")
    key_bytes = f"{carving_zone}|{timber_sku}|{lot_seq}".encode("utf-8")
    digest = hashlib.sha256(key_bytes).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


def compute_intake_digest(records: Iterable[CanonicalTimberRecord]) -> str:
    hasher = hashlib.sha256()
    for rec in records:
        payload = (
            f"{rec.carving_zone}|{rec.timber_sku}|{rec.lot_seq}|{rec.yard_shard}|"
            f"{rec.shard_id}|{rec.recorded_ts.normalize()}|"
            f"{rec.delta_e_lab.normalize()}|{rec.grain_pitch_mm.normalize()}|"
            f"{rec.moisture_pct.normalize()}|{rec.janka_density.normalize()}|"
            f"{rec.match_relevance.normalize()}|{rec.sample_weight.normalize()}\n"
        )
        hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()


class TimberCandidateSlicer:
    """Filters, masks, deduplicates, and shards bog-wood patch candidates."""

    def __init__(self, strict_zone_match: bool = False) -> None:
        self._strict_zone_match = strict_zone_match

    def validate_query(self, query: RepairQuerySpec) -> None:
        if not query.query_id.strip():
            raise TimberIntakeError("query_id must be non-empty")
        if not query.carving_zone.strip():
            raise TimberIntakeError("carving_zone must be non-empty")
        if query.shard_count <= 0:
            raise TimberIntakeError("shard_count must be >= 1")
        if not math.isfinite(query.cutoff_ts):
            raise TimberIntakeError("cutoff_ts must be finite")

    def ingest_candidates(
        self,
        candidates: Iterable[TimberCandidateInput],
        query: RepairQuerySpec,
    ) -> IntakeSliceReport:
        self.validate_query(query)
        cutoff_dec = _to_finite_decimal(query.cutoff_ts)
        if cutoff_dec is None:
            raise TimberIntakeError("cutoff_ts cannot be converted to finite Decimal")

        dropped_future = 0
        dropped_masked = 0
        dropped_non_finite = 0
        dropped_duplicate = 0
        dropped_wrong_zone = 0
        dedup_map: dict[tuple[str, str, int], CanonicalTimberRecord] = {}

        for item in candidates:
            if item.is_padded or item.is_cracked:
                dropped_masked += 1
                continue

            zone = item.carving_zone.strip() if isinstance(item.carving_zone, str) else ""
            sku = item.timber_sku.strip() if isinstance(item.timber_sku, str) else ""
            yard = item.yard_shard.strip() if isinstance(item.yard_shard, str) else ""
            if not zone or not sku or not yard or isinstance(item.lot_seq, bool) or not isinstance(item.lot_seq, int):
                dropped_non_finite += 1
                continue

            if self._strict_zone_match and zone != query.carving_zone:
                dropped_wrong_zone += 1
                continue

            rec_ts = _to_finite_decimal(item.recorded_ts)
            if rec_ts is None:
                dropped_non_finite += 1
                continue
            if rec_ts > cutoff_dec:
                dropped_future += 1
                continue

            delta_e = _to_finite_decimal(item.delta_e_lab)
            grain = _to_finite_decimal(item.grain_pitch_mm)
            moisture = _to_finite_decimal(item.moisture_pct)
            density = _to_finite_decimal(item.janka_density)
            relevance = _to_finite_decimal(item.match_relevance)
            weight = _to_finite_decimal(item.sample_weight)

            if None in (delta_e, grain, moisture, density, relevance, weight):
                dropped_non_finite += 1
                continue
            assert delta_e is not None and grain is not None and moisture is not None
            assert density is not None and relevance is not None and weight is not None

            if weight <= Decimal("0") or grain < Decimal("0") or moisture < Decimal("0") or density <= Decimal("0"):
                dropped_non_finite += 1
                continue

            shard_id = compute_canonical_shard(zone, sku, item.lot_seq, query.shard_count)
            record = CanonicalTimberRecord(
                carving_zone=zone,
                timber_sku=sku,
                lot_seq=item.lot_seq,
                yard_shard=yard,
                shard_id=shard_id,
                recorded_ts=rec_ts,
                delta_e_lab=delta_e,
                grain_pitch_mm=grain,
                moisture_pct=moisture,
                janka_density=density,
                match_relevance=relevance,
                sample_weight=weight,
            )

            ckey = record.canonical_key
            if ckey in dedup_map:
                dropped_duplicate += 1
                existing = dedup_map[ckey]
                if record.recorded_ts > existing.recorded_ts:
                    dedup_map[ckey] = record
                elif record.recorded_ts == existing.recorded_ts and record.delta_e_lab < existing.delta_e_lab:
                    dedup_map[ckey] = record
                continue
            dedup_map[ckey] = record

        ordered = tuple(dedup_map[k] for k in sorted(dedup_map.keys()))
        shard_dist: dict[int, int] = {idx: 0 for idx in range(query.shard_count)}
        for rec in ordered:
            shard_dist[rec.shard_id] = shard_dist.get(rec.shard_id, 0) + 1

        digest = compute_intake_digest(ordered)
        return IntakeSliceReport(
            query_id=query.query_id,
            batch_key=query.batch_key,
            accepted=ordered,
            dropped_future=dropped_future,
            dropped_masked=dropped_masked,
            dropped_non_finite=dropped_non_finite,
            dropped_duplicate=dropped_duplicate,
            dropped_wrong_zone=dropped_wrong_zone,
            intake_digest=digest,
            shard_distribution=shard_dist,
        )

    def partition_by_shard(
        self,
        records: Iterable[CanonicalTimberRecord],
        shard_count: int,
    ) -> dict[int, tuple[CanonicalTimberRecord, ...]]:
        if shard_count <= 0:
            raise TimberIntakeError("shard_count must be >= 1")
        buckets: dict[int, list[CanonicalTimberRecord]] = {idx: [] for idx in range(shard_count)}
        for rec in records:
            buckets[rec.shard_id % shard_count].append(rec)
        return {
            idx: tuple(sorted(items, key=lambda r: r.canonical_key))
            for idx, items in buckets.items()
        }

    def slice_micro_batches(
        self,
        records: Iterable[CanonicalTimberRecord],
        batch_size: int,
    ) -> list[tuple[CanonicalTimberRecord, ...]]:
        if batch_size <= 0:
            raise TimberIntakeError("batch_size must be >= 1")
        ordered = list(records)
        return [tuple(ordered[i : i + batch_size]) for i in range(0, len(ordered), batch_size)]
