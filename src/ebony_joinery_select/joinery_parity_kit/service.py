"""Service for six-mode parity audit, fault replay, and O(N) tracemalloc benchmarking."""

from __future__ import annotations

import random
import time
import tracemalloc
from decimal import Decimal
from typing import Sequence

from ebony_joinery_select.grain_hue_norm import GrainHueNormalizer, NormProfileVersionError
from ebony_joinery_select.inlay_rank_accum import InlayRankAccumulator, StaleGenerationError
from ebony_joinery_select.mortise_shard_sum import JoineryWeightVector, MortiseShardReducer
from ebony_joinery_select.timber_cand_slice import (
    RepairQuerySpec,
    TimberCandidateInput,
    TimberCandidateSlicer,
)
from ebony_joinery_select.warp_mismatch_gate import GateVersionMismatchError, WarpMismatchGate
from ebony_joinery_select.wood_epoch_ledger import BatchKeyConflictError, WoodEpochLedger

from .contracts import (
    BoundedBenchReport,
    FaultReplayReport,
    ModeExecutionSummary,
    SixModeParityReport,
)

EXECUTION_MODES = ("single", "micro", "full", "shuffled", "sharded", "padded")


def build_sample_timber_catalog(count: int = 18, carving_zone: str = "dragon_crest") -> list[TimberCandidateInput]:
    """Generates deterministic bog-wood candidate timber records across 3 yards."""
    yards = ("yard_north", "yard_river", "yard_kiln_b")
    catalog: list[TimberCandidateInput] = []
    for idx in range(count):
        delta_e = Decimal("1.15") + Decimal(idx % 7) * Decimal("0.42")
        grain = Decimal("2.10") + Decimal((idx * 3) % 5) * Decimal("0.18")
        moisture = Decimal("10.80") + Decimal(idx % 4) * Decimal("0.45")
        density = Decimal("1720") + Decimal((idx * 37) % 310)
        rel = Decimal("0.35") + Decimal((idx * 5) % 9) * Decimal("0.07")
        weight = Decimal("1.0") + Decimal(idx % 3) * Decimal("0.25")
        catalog.append(
            TimberCandidateInput(
                carving_zone, f"EB-SC-{idx + 101:04d}", (idx % 6) + 1, yards[idx % 3],
                1700000000.0 + idx * 10.0, str(delta_e), str(grain), str(moisture), str(density), str(rel), str(weight),
            )
        )
    return catalog


class JoineryParityVerifier:
    """Runs six-mode ranking parity, fault replay, and bounded-memory benchmarks."""

    def __init__(self, radix_buckets: int = 16, top_k: int = 5) -> None:
        self._radix_buckets = radix_buckets
        self._top_k = top_k

    def _run_mode(
        self, mode: str, candidates: Sequence[TimberCandidateInput], query: RepairQuerySpec, micro_size: int = 3
    ) -> ModeExecutionSummary:
        slicer = TimberCandidateSlicer(strict_zone_match=True)
        items = list(candidates)
        if mode == "shuffled":
            random.Random(1521).shuffle(items)
        elif mode == "padded":
            padded = [
                TimberCandidateInput(
                    query.carving_zone, f"PAD-{i}", 999 + i, "yard_north", query.cutoff_ts - 1.0,
                    "nan" if i % 2 == 0 else "999999999.9", "inf", "99.0", "1.0",
                    is_padded=(i % 2 == 0), is_cracked=(i % 2 == 1),
                )
                for i in range(6)
            ]
            items = padded[:3] + items + padded[3:]

        report = slicer.ingest_candidates(items, query)
        normalizer = GrainHueNormalizer(0)
        profile = normalizer.fit_zone_profile(query.carving_zone, report.accepted, expected_generation=0)
        gate = WarpMismatchGate(initial_generation=0)
        decision = gate.evaluate_yards(report.accepted, expected_generation=0, commit_state=True)
        reducer = MortiseShardReducer(self._radix_buckets)
        accum = InlayRankAccumulator(initial_generation=0)
        weights = accum.current_weights

        if mode == "single":
            chunks = slicer.slice_micro_batches(report.accepted, 1)
        elif mode == "micro":
            chunks = slicer.slice_micro_batches(report.accepted, micro_size)
        elif mode == "sharded":
            smap = slicer.partition_by_shard(report.accepted, query.shard_count)
            chunks = [smap[idx] for idx in reversed(sorted(smap.keys())) if smap[idx]]
        else:
            chunks = [report.accepted]

        partials = []
        for chunk in chunks:
            normed = normalizer.normalize_batch(chunk, profile, expected_generation=0)
            partials.append(reducer.build_partial(normed, weights, decision.yard_weights, decision.quarantined_yards))
            accum.stage_micro_batch(normed, 0, decision.yard_weights, decision.quarantined_yards)

        ranked = reducer.finalize_ranking(reducer.merge_partials(partials), top_k=self._top_k)
        step_rep = accum.step(expected_generation=0, next_generation=1)
        return ModeExecutionSummary(
            mode, tuple(e.canonical_key[1] for e in ranked.top_k), ranked.total_weighted_score,
            ranked.mean_weighted_score, ranked.aggregate_digest, step_rep.updated_weights.as_tuple(), ranked.active_count,
        )

    def verify_six_modes(
        self, candidates: Sequence[TimberCandidateInput] | None = None, query: RepairQuerySpec | None = None
    ) -> SixModeParityReport:
        q = query or RepairQuerySpec("parity-q1", "dragon_crest", 1700001000.0, 4, batch_key="parity-batch")
        cands = list(candidates) if candidates is not None else build_sample_timber_catalog(18, q.carving_zone)
        summaries = tuple(self._run_mode(m, cands, q) for m in EXECUTION_MODES)
        ref = summaries[2]
        max_s, max_w, mismatched = Decimal("0"), Decimal("0"), []
        for item in summaries:
            s_diff = abs(item.total_weighted_score - ref.total_weighted_score)
            w_diff = max(abs(a - b) for a, b in zip(item.updated_weights, ref.updated_weights))
            max_s, max_w = max(max_s, s_diff), max(max_w, w_diff)
            if item.top_k_skus != ref.top_k_skus or item.aggregate_digest != ref.aggregate_digest or s_diff != 0 or w_diff != 0:
                mismatched.append(item.mode)
        return SixModeParityReport(len(mismatched) == 0, ref.mode, max_s, max_w, tuple(mismatched), summaries)

    def run_fault_replay(self) -> FaultReplayReport:
        parity = self.verify_six_modes()
        q = RepairQuerySpec("fault-q1", "dragon_crest", 1700001000.0, 4, batch_key="fault-b1")
        intake = TimberCandidateSlicer(True).ingest_candidates(build_sample_timber_catalog(15, q.carving_zone), q)
        ledger = WoodEpochLedger(":memory:")
        normalizer, gate = GrainHueNormalizer(0), WarpMismatchGate(initial_generation=0)
        accum, reducer = InlayRankAccumulator(initial_generation=0), MortiseShardReducer(self._radix_buckets)
        try:
            prof0 = normalizer.fit_zone_profile(q.carving_zone, intake.accepted, 0)
            gate0 = gate.evaluate_yards(intake.accepted, 0, commit_state=True)
            norm0 = normalizer.normalize_batch(intake.accepted, prof0, 0)
            part0 = reducer.build_partial(norm0, accum.current_weights, gate0.yard_weights, gate0.quarantined_yards)
            rank0 = reducer.finalize_ranking(part0, top_k=self._top_k)
            accum.stage_micro_batch(norm0, 0, gate0.yard_weights)
            step1 = accum.step(0, next_generation=1)
            normalizer.advance_generation(1)
            gate.advance_generation(1)

            commit_kw = dict(
                batch_key="fault-b1", payload_hash=intake.intake_digest, expected_generation=0,
                weights=step1.updated_weights, velocity=step1.updated_velocity, step_count=step1.step_count,
                norm_profiles=normalizer.snapshot_profiles(), gate_state=gate.snapshot_state(),
                top_k=[e.to_dict() for e in rank0.top_k], aggregate_digest=rank0.aggregate_digest,
            )
            c1 = ledger.commit_batch_generation(**commit_kw)
            c2 = ledger.commit_batch_generation(**commit_kw)
            idempotent_ok = c2.idempotent_replay and c2.aggregate_digest == c1.aggregate_digest

            conflict_rejected = False
            try:
                ledger.commit_batch_generation(**{**commit_kw, "payload_hash": "tampered", "expected_generation": 1})
            except BatchKeyConflictError:
                conflict_rejected = True

            retract_key = intake.accepted[0].canonical_key
            ledger.record_retraction(*retract_key, reason="internal_heartwood_split")
            ret_rank = reducer.finalize_ranking(reducer.apply_retraction(part0, [retract_key]), self._top_k)
            clean_norm = [f for f in norm0 if f.canonical_key != retract_key]
            clean_rank = reducer.finalize_ranking(
                reducer.build_partial(clean_norm, JoineryWeightVector(), gate0.yard_weights, gate0.quarantined_yards),
                self._top_k,
            )
            retraction_ok = ret_rank.aggregate_digest == clean_rank.aggregate_digest

            accum.stage_micro_batch(norm0[:3], 1, gate0.yard_weights)
            receipt = ledger.rollback_to_generation(0)
            assert receipt.restored_record is not None
            wiped = accum.rollback_to_snapshot(
                0, receipt.restored_record.weights, receipt.restored_record.velocity, receipt.restored_record.step_count
            )
            normalizer.rollback_to_snapshot(0, receipt.restored_record.norm_profiles)
            gate.rollback_to_snapshot(receipt.restored_record.gate_state)

            stale_blocked = True
            for fn in (
                lambda: accum.stage_micro_batch(norm0[:1], 1),
                lambda: normalizer.fit_zone_profile(q.carving_zone, intake.accepted, 1),
                lambda: gate.evaluate_yards(intake.accepted, 1),
            ):
                try:
                    fn()
                    stale_blocked = False
                except (StaleGenerationError, NormProfileVersionError, GateVersionMismatchError):
                    pass

            mods = ("wood_epoch_ledger", "inlay_rank_accum", "grain_hue_norm", "warp_mismatch_gate")
            passed = all((parity.all_passed, idempotent_ok, conflict_rejected, retraction_ok, stale_blocked, wiped == 3))
            return FaultReplayReport(
                passed, parity.all_passed, idempotent_ok, conflict_rejected, retraction_ok, mods, stale_blocked,
                {"wiped_staged_gradients": wiped, "fenced_commits": receipt.fenced_commit_count},
            )
        finally:
            ledger.close()

    def run_bounded_benchmark(self, items: int = 240, batch_size: int = 24) -> BoundedBenchReport:
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        q = RepairQuerySpec("bench-q", "bench_zone", 1700999999.0, 4, batch_key="bench-batch")
        catalog = build_sample_timber_catalog(items, q.carving_zone)
        slicer, normalizer = TimberCandidateSlicer(True), GrainHueNormalizer(0)
        gate, reducer = WarpMismatchGate(initial_generation=0), MortiseShardReducer(self._radix_buckets)
        accum = InlayRankAccumulator(initial_generation=0)

        tracemalloc.start()
        t0 = time.perf_counter()
        latencies: list[float] = []
        partials = []
        intake = slicer.ingest_candidates(catalog, q)
        profile = normalizer.fit_zone_profile(q.carving_zone, intake.accepted, 0)
        decision = gate.evaluate_yards(intake.accepted, 0, commit_state=True)
        chunks = slicer.slice_micro_batches(intake.accepted, batch_size)
        for chunk in chunks:
            bt0 = time.perf_counter()
            normed = normalizer.normalize_batch(chunk, profile, 0)
            partials.append(reducer.build_partial(normed, accum.current_weights, decision.yard_weights, decision.quarantined_yards))
            accum.stage_micro_batch(normed, 0, decision.yard_weights)
            latencies.append((time.perf_counter() - bt0) * 1000.0)
        reducer.finalize_ranking(reducer.merge_partials(partials), top_k=self._top_k)
        accum.step(0, next_generation=1)

        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sorted_lat = sorted(latencies)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0
        bpi = peak_bytes / max(items, 1)
        return BoundedBenchReport(items, batch_size, len(chunks), elapsed_s * 1000.0, items / elapsed_s, p95_ms, peak_bytes / 1024.0, bpi, bpi < 32768.0)
