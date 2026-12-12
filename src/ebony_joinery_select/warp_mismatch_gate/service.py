"""Service for moisture-warp drift monitoring, safe softmax weighting, and quarantine."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Iterable, Mapping

from ebony_joinery_select.timber_cand_slice.contracts import CanonicalTimberRecord

from .contracts import (
    GateAuditDecision,
    GateVersionMismatchError,
    WarpGateConfig,
    WarpGateStateSnapshot,
    YardTelemetrySummary,
)

GATE_PREC = 28
GATE_QUANT = Decimal("0.000000000001")
EXP_UNDERFLOW_FLOOR = Decimal("-60")


def _exact_median(values: list[Decimal]) -> Decimal:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return Decimal("0")
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    with localcontext() as ctx:
        ctx.prec = GATE_PREC
        return (ordered[mid - 1] + ordered[mid]) / Decimal("2")


def safe_shifted_softmax(
    logits: Mapping[str, Decimal],
    temperature: Decimal = Decimal("1.0"),
) -> dict[str, Decimal]:
    """Computes overflow/underflow-safe max-shifted softmax in Decimal(prec=28)."""
    if not logits:
        return {}
    keys = sorted(logits.keys())
    temp = temperature if temperature > Decimal("0") else Decimal("1")

    with localcontext() as ctx:
        ctx.prec = GATE_PREC
        scaled = {k: logits[k] / temp for k in keys}
        max_val = max(scaled.values())
        exps: dict[str, Decimal] = {}
        total = Decimal("0")
        for k in keys:
            shifted = scaled[k] - max_val
            if shifted < EXP_UNDERFLOW_FLOOR:
                e_val = Decimal("0")
            else:
                e_val = shifted.exp()
            exps[k] = e_val
            total += e_val

        if total <= Decimal("0"):
            uniform = (Decimal("1") / Decimal(len(keys))).quantize(GATE_QUANT)
            return {k: uniform for k in keys}

        weights: dict[str, Decimal] = {}
        running = Decimal("0")
        for k in keys[:-1]:
            w = (exps[k] / total).quantize(GATE_QUANT)
            weights[k] = w
            running += w
        last_w = (Decimal("1") - running).quantize(GATE_QUANT)
        if last_w < Decimal("0"):
            last_w = Decimal("0").quantize(GATE_QUANT)
        weights[keys[-1]] = last_w
        return weights


class WarpMismatchGate:
    """Monitors seasonal moisture-warp drift, quarantines unstable yards, and fences versions."""

    def __init__(self, config: WarpGateConfig | None = None, initial_generation: int = 0) -> None:
        self._config = config or WarpGateConfig()
        self._active_generation = initial_generation
        self._ema_drift = Decimal("0").quantize(GATE_QUANT)
        self._evaluations_count = 0
        self._quarantine_history: dict[str, int] = {}

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def ema_drift_score(self) -> Decimal:
        return self._ema_drift

    def snapshot_state(self) -> WarpGateStateSnapshot:
        return WarpGateStateSnapshot(
            active_generation=self._active_generation,
            ema_drift_score=self._ema_drift,
            evaluations_count=self._evaluations_count,
            quarantine_history=dict(sorted(self._quarantine_history.items())),
        )

    def evaluate_yards(
        self,
        records: Iterable[CanonicalTimberRecord],
        expected_generation: int,
        commit_state: bool = True,
        external_logits: Mapping[str, Decimal] | None = None,
    ) -> GateAuditDecision:
        if expected_generation != self._active_generation:
            raise GateVersionMismatchError(
                f"Gate generation mismatch: expected {expected_generation}, active {self._active_generation}"
            )

        grouped: dict[str, list[CanonicalTimberRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.yard_shard, []).append(rec)

        summaries: list[YardTelemetrySummary] = []
        active_logits: dict[str, Decimal] = {}
        quarantined: set[str] = set()
        drift_terms: list[Decimal] = []

        with localcontext() as ctx:
            ctx.prec = GATE_PREC
            for yard in sorted(grouped.keys()):
                items = sorted(grouped[yard], key=lambda r: r.canonical_key)
                moistures = [r.moisture_pct for r in items]
                med_m = _exact_median(moistures)
                spread = max(moistures) - min(moistures)
                abs_devs = [abs(m - self._config.target_moisture_pct) for m in moistures]
                mad_target = sum(abs_devs, Decimal("0")) / Decimal(len(abs_devs))
                med_delta = abs(med_m - self._config.target_moisture_pct)

                is_q = False
                reason = ""
                if med_delta > self._config.quarantine_moisture_delta:
                    is_q = True
                    reason = "moisture_equilibrium_exceeded"
                elif spread > self._config.quarantine_spread_limit:
                    is_q = True
                    reason = "moisture_spread_unstable"

                if external_logits is not None and yard in external_logits:
                    logit = external_logits[yard]
                else:
                    logit = -(mad_target + spread * Decimal("0.5"))

                summaries.append(
                    YardTelemetrySummary(
                        yard_shard=yard,
                        sample_count=len(items),
                        median_moisture=med_m.quantize(GATE_QUANT),
                        moisture_spread=spread.quantize(GATE_QUANT),
                        mean_abs_deviation=mad_target.quantize(GATE_QUANT),
                        stability_logit=logit.quantize(GATE_QUANT),
                        quarantined=is_q,
                        quarantine_reason=reason,
                    )
                )
                if is_q:
                    quarantined.add(yard)
                else:
                    active_logits[yard] = logit
                    drift_terms.append(mad_target)

            yard_weights = safe_shifted_softmax(active_logits, self._config.logit_temperature)
            for q_yard in quarantined:
                yard_weights[q_yard] = Decimal("0").quantize(GATE_QUANT)

            if drift_terms:
                batch_drift = (sum(drift_terms, Decimal("0")) / Decimal(len(drift_terms))).quantize(GATE_QUANT)
            else:
                batch_drift = Decimal("0").quantize(GATE_QUANT)

            if self._evaluations_count == 0:
                next_ema = batch_drift
            else:
                alpha = self._config.ema_alpha
                next_ema = (alpha * batch_drift + (Decimal("1") - alpha) * self._ema_drift).quantize(GATE_QUANT)

            drift_alert = next_ema > self._config.drift_alert_threshold

        if commit_state:
            self._ema_drift = next_ema
            self._evaluations_count += 1
            for q_yard in quarantined:
                self._quarantine_history[q_yard] = self._quarantine_history.get(q_yard, 0) + 1

        return GateAuditDecision(
            generation=self._active_generation,
            yard_weights=yard_weights,
            quarantined_yards=frozenset(quarantined),
            yard_summaries=tuple(summaries),
            batch_drift_score=batch_drift,
            ema_drift_score=next_ema,
            drift_alert=drift_alert,
        )

    def advance_generation(self, new_generation: int) -> None:
        self._active_generation = new_generation

    def rollback_to_snapshot(self, snapshot: WarpGateStateSnapshot) -> None:
        self._active_generation = snapshot.active_generation
        self._ema_drift = snapshot.ema_drift_score.quantize(GATE_QUANT)
        self._evaluations_count = snapshot.evaluations_count
        self._quarantine_history = dict(snapshot.quarantine_history)
