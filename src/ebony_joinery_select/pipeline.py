"""End-to-end orchestration pipeline for bog-wood joinery patch-timber selection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ebony_joinery_select.grain_hue_norm import GrainHueNormalizer
from ebony_joinery_select.inlay_rank_accum import AccumulatorConfig, InlayRankAccumulator
from ebony_joinery_select.joinery_parity_kit import (
    BoundedBenchReport,
    FaultReplayReport,
    JoineryParityVerifier,
    SixModeParityReport,
    build_sample_timber_catalog,
)
from ebony_joinery_select.mortise_shard_sum import MortiseShardReducer
from ebony_joinery_select.timber_cand_slice import (
    RepairQuerySpec,
    TimberCandidateInput,
    TimberCandidateSlicer,
)
from ebony_joinery_select.warp_mismatch_gate import WarpGateConfig, WarpMismatchGate
from ebony_joinery_select.wood_epoch_ledger import RollbackReceipt, WoodEpochLedger


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime settings for the bog-wood joinery selection pipeline."""

    db_path: str = ":memory:"
    mirror_path: str | None = None
    radix_buckets: int = 16
    default_top_k: int = 5
    default_shard_count: int = 4
    micro_batch_size: int = 4
    strict_zone_match: bool = True

    @classmethod
    def from_json_file(cls, path: str | Path) -> PipelineConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            db_path=str(raw.get("db_path", ":memory:")),
            mirror_path=raw.get("mirror_path"),
            radix_buckets=int(raw.get("radix_buckets", 16)),
            default_top_k=int(raw.get("default_top_k", 5)),
            default_shard_count=int(raw.get("default_shard_count", 4)),
            micro_batch_size=int(raw.get("micro_batch_size", 4)),
            strict_zone_match=bool(raw.get("strict_zone_match", True)),
        )


class EbonyJoineryPipeline:
    """Coordinates intake, normalization, radix merge, gradient update, gating, and WAL ledger."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        accum_config: AccumulatorConfig | None = None,
        gate_config: WarpGateConfig | None = None,
    ) -> None:
        self._config = config or PipelineConfig()
        self._ledger = WoodEpochLedger(
            db_path=self._config.db_path,
            mirror_path=self._config.mirror_path,
        )
        active = self._ledger.get_active_generation()
        self._slicer = TimberCandidateSlicer(strict_zone_match=self._config.strict_zone_match)
        self._normalizer = GrainHueNormalizer(initial_generation=active.generation_id)
        if active.norm_profiles:
            self._normalizer.rollback_to_snapshot(active.generation_id, active.norm_profiles)
        self._reducer = MortiseShardReducer(radix_buckets=self._config.radix_buckets)
        self._accum = InlayRankAccumulator(
            config=accum_config,
            initial_weights=active.weights,
            initial_generation=active.generation_id,
        )
        self._accum.rollback_to_snapshot(
            active.generation_id,
            active.weights,
            active.velocity,
            active.step_count,
        )
        self._gate = WarpMismatchGate(config=gate_config, initial_generation=active.generation_id)
        self._gate.rollback_to_snapshot(active.gate_state)
        self._verifier = JoineryParityVerifier(
            radix_buckets=self._config.radix_buckets,
            top_k=self._config.default_top_k,
        )

    @property
    def config(self) -> PipelineConfig:
        return self._config

    def close(self) -> None:
        self._ledger.close()

    def select_batch(
        self,
        candidates: Sequence[TimberCandidateInput],
        query: RepairQuerySpec,
        top_k: int | None = None,
        micro_batch_size: int | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        active = self._ledger.get_active_generation()
        exp_gen = active.generation_id if expected_generation is None else expected_generation
        k_val = top_k if top_k is not None else self._config.default_top_k
        chunk_sz = micro_batch_size if micro_batch_size is not None else self._config.micro_batch_size

        intake = self._slicer.ingest_candidates(candidates, query)
        retracted = self._ledger.list_retracted_keys()
        profile = self._normalizer.fit_zone_profile(
            query.carving_zone,
            intake.accepted,
            expected_generation=exp_gen,
        )
        gate_decision = self._gate.evaluate_yards(
            intake.accepted,
            expected_generation=exp_gen,
            commit_state=True,
        )

        chunks = self._slicer.slice_micro_batches(intake.accepted, max(chunk_sz, 1))
        partials = []
        weights = self._accum.current_weights
        for chunk in chunks:
            normed = self._normalizer.normalize_batch(chunk, profile, expected_generation=exp_gen)
            partials.append(
                self._reducer.build_partial(
                    normed,
                    weights,
                    yard_weights=gate_decision.yard_weights,
                    quarantined_yards=gate_decision.quarantined_yards,
                    retracted_keys=retracted,
                )
            )
            self._accum.stage_micro_batch(
                normed,
                expected_generation=exp_gen,
                yard_weights=gate_decision.yard_weights,
                quarantined_yards=gate_decision.quarantined_yards,
                retracted_keys=retracted,
            )

        merged = self._reducer.merge_partials(partials)
        ranked = self._reducer.finalize_ranking(merged, top_k=k_val)
        step_report = self._accum.step(expected_generation=exp_gen)

        commit = self._ledger.commit_batch_generation(
            batch_key=query.batch_key,
            payload_hash=intake.intake_digest,
            expected_generation=exp_gen,
            weights=step_report.updated_weights,
            velocity=step_report.updated_velocity,
            step_count=step_report.step_count,
            norm_profiles=self._normalizer.snapshot_profiles(),
            gate_state=self._gate.snapshot_state(),
            top_k=[entry.to_dict() for entry in ranked.top_k],
            aggregate_digest=ranked.aggregate_digest,
        )

        if commit.idempotent_replay:
            refreshed = self._ledger.get_active_generation()
            self._sync_modules_to_generation(refreshed.generation_id)
        else:
            self._accum.rollback_to_snapshot(
                commit.generation_id,
                step_report.updated_weights,
                step_report.updated_velocity,
                step_report.step_count,
            )
            self._normalizer.advance_generation(commit.generation_id)
            self._gate.advance_generation(commit.generation_id)

        return {
            "query_id": query.query_id,
            "batch_key": commit.batch_key,
            "generation_id": commit.generation_id,
            "idempotent_replay": commit.idempotent_replay,
            "intake": {
                "accepted": len(intake.accepted),
                "dropped_future": intake.dropped_future,
                "dropped_masked": intake.dropped_masked,
                "dropped_non_finite": intake.dropped_non_finite,
                "dropped_duplicate": intake.dropped_duplicate,
                "digest": intake.intake_digest,
            },
            "gate": gate_decision.to_dict(),
            "ranking": ranked.to_dict(),
            "weights": step_report.updated_weights.to_dict(),
            "effective_lr": str(step_report.effective_lr),
            "was_clipped": step_report.was_clipped,
        }

    def retract_timber(
        self,
        carving_zone: str,
        timber_sku: str,
        lot_seq: int,
        reason: str = "late_defect_discovered",
    ) -> dict[str, Any]:
        rec = self._ledger.record_retraction(carving_zone, timber_sku, lot_seq, reason=reason)
        wiped = self._accum.retract_staged([rec.canonical_key])
        return {
            "retracted_key": [rec.carving_zone, rec.timber_sku, rec.lot_seq],
            "reason": rec.reason,
            "retracted_at_gen": rec.retracted_at_gen,
            "wiped_staged": wiped,
        }

    def rollback_generation(self, target_generation: int) -> dict[str, Any]:
        receipt: RollbackReceipt = self._ledger.rollback_to_generation(target_generation)
        wiped_staged = self._sync_modules_to_generation(target_generation)
        return {
            "target_generation": receipt.target_generation,
            "previous_generation": receipt.previous_generation,
            "fenced_generations": list(receipt.fenced_generations),
            "fenced_commit_count": receipt.fenced_commit_count,
            "wiped_staged_gradients": wiped_staged,
            "fenced_modules": [
                "wood_epoch_ledger",
                "inlay_rank_accum",
                "grain_hue_norm",
                "warp_mismatch_gate",
            ],
        }

    def _sync_modules_to_generation(self, generation_id: int) -> int:
        rec = self._ledger.get_generation(generation_id)
        if rec is None:
            return 0
        wiped = self._accum.rollback_to_snapshot(
            rec.generation_id,
            rec.weights,
            rec.velocity,
            rec.step_count,
        )
        self._normalizer.rollback_to_snapshot(rec.generation_id, rec.norm_profiles)
        self._gate.rollback_to_snapshot(rec.gate_state)
        return wiped

    def get_state(self) -> dict[str, Any]:
        active = self._ledger.get_active_generation()
        commits = self._ledger.list_commits(include_fenced=False)
        retracted = sorted(self._ledger.list_retracted_keys())
        return {
            "journal_mode": self._ledger.journal_mode,
            "active_generation": active.to_dict(),
            "committed_batches": len(commits),
            "retracted_count": len(retracted),
            "retracted_keys": [[k[0], k[1], k[2]] for k in retracted],
            "accumulator_generation": self._accum.current_generation,
            "normalizer_generation": self._normalizer.active_generation,
            "gate_generation": self._gate.active_generation,
        }

    def run_parity_audit(
        self,
        candidates: Sequence[TimberCandidateInput] | None = None,
        query: RepairQuerySpec | None = None,
    ) -> SixModeParityReport:
        return self._verifier.verify_six_modes(candidates=candidates, query=query)

    def run_fault_replay(self) -> FaultReplayReport:
        return self._verifier.run_fault_replay()

    def run_benchmark(self, items: int = 240, batch_size: int = 24) -> BoundedBenchReport:
        return self._verifier.run_bounded_benchmark(items=items, batch_size=batch_size)

    def run_demo(self) -> dict[str, Any]:
        query = RepairQuerySpec(
            query_id="demo-repair-01",
            carving_zone="dragon_crest",
            cutoff_ts=1700001000.0,
            shard_count=self._config.default_shard_count,
            batch_key="demo-batch-001",
        )
        catalog = build_sample_timber_catalog(18, carving_zone=query.carving_zone)
        selection = self.select_batch(catalog, query, top_k=5)
        parity = self.run_parity_audit(catalog, query)
        return {
            "demo_selection": selection,
            "six_mode_parity": parity.to_dict(),
            "ledger_state": self.get_state(),
        }
