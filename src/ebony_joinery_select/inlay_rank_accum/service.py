"""Service for momentum-damped micro-batch ranking gradient accumulation."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Iterable, Mapping

from ebony_joinery_select.grain_hue_norm.contracts import NormalizedTimberFeature
from ebony_joinery_select.mortise_shard_sum.contracts import JoineryWeightVector
from ebony_joinery_select.mortise_shard_sum.service import pairwise_decimal_sum

from .contracts import (
    AccumulatorConfig,
    AccumulatorSnapshot,
    GradientStepReport,
    StaleGenerationError,
    VelocityVector,
)

GRAD_PREC = 28
GRAD_QUANT = Decimal("0.000000000001")


def _vector_l2_norm(vec: tuple[Decimal, Decimal, Decimal, Decimal]) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = GRAD_PREC
        sq = sum((x * x for x in vec), Decimal("0"))
        if sq <= Decimal("0"):
            return Decimal("0")
        return sq.sqrt()


def _quantize_vec(vec: tuple[Decimal, Decimal, Decimal, Decimal]) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    return tuple(v.quantize(GRAD_QUANT) for v in vec)  # type: ignore[return-value]


class InlayRankAccumulator:
    """Accumulates micro-batch ranking gradients with momentum, clipping, and fencing."""

    def __init__(
        self,
        config: AccumulatorConfig | None = None,
        initial_weights: JoineryWeightVector | None = None,
        initial_generation: int = 0,
    ) -> None:
        self._config = config or AccumulatorConfig()
        self._weights = initial_weights or JoineryWeightVector()
        self._velocity = VelocityVector()
        self._step_count = 0
        self._generation = initial_generation
        self._staged_grads: dict[tuple[str, str, int], tuple[Decimal, Decimal, Decimal, Decimal]] = {}
        self._staged_weights: dict[tuple[str, str, int], Decimal] = {}

    @property
    def current_generation(self) -> int:
        return self._generation

    @property
    def current_weights(self) -> JoineryWeightVector:
        return self._weights

    @property
    def current_velocity(self) -> VelocityVector:
        return self._velocity

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def staged_count(self) -> int:
        return len(self._staged_grads)

    def snapshot(self) -> AccumulatorSnapshot:
        return AccumulatorSnapshot(
            generation=self._generation,
            step_count=self._step_count,
            weights=self._weights,
            velocity=self._velocity,
            staged_count=len(self._staged_grads),
        )

    def stage_micro_batch(
        self,
        features: Iterable[NormalizedTimberFeature],
        expected_generation: int,
        yard_weights: Mapping[str, Decimal] | None = None,
        quarantined_yards: frozenset[str] = frozenset(),
        retracted_keys: frozenset[tuple[str, str, int]] = frozenset(),
    ) -> int:
        if expected_generation != self._generation:
            raise StaleGenerationError(
                f"Cannot stage gradients for generation {expected_generation}; active is {self._generation}"
            )
        staged_now = 0
        w_tuple = self._weights.as_tuple()

        with localcontext() as ctx:
            ctx.prec = GRAD_PREC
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

                f_vec = feat.as_feature_tuple()
                pred = (
                    w_tuple[0] * f_vec[0]
                    + w_tuple[1] * f_vec[1]
                    + w_tuple[2] * f_vec[2]
                    + w_tuple[3] * f_vec[3]
                )
                error = pred - feat.match_relevance
                eff_weight = feat.sample_weight * yw
                grad = (
                    (eff_weight * error * f_vec[0]).quantize(GRAD_QUANT),
                    (eff_weight * error * f_vec[1]).quantize(GRAD_QUANT),
                    (eff_weight * error * f_vec[2]).quantize(GRAD_QUANT),
                    (eff_weight * error * f_vec[3]).quantize(GRAD_QUANT),
                )
                self._staged_grads[feat.canonical_key] = grad
                self._staged_weights[feat.canonical_key] = eff_weight.quantize(GRAD_QUANT)
                staged_now += 1
        return staged_now

    def retract_staged(self, retracted_keys: Iterable[tuple[str, str, int]]) -> int:
        removed = 0
        for key in retracted_keys:
            if key in self._staged_grads:
                del self._staged_grads[key]
                self._staged_weights.pop(key, None)
                removed += 1
        return removed

    def compute_staged_mean_gradient(self) -> tuple[tuple[Decimal, Decimal, Decimal, Decimal], int]:
        if not self._staged_grads:
            zero = Decimal("0").quantize(GRAD_QUANT)
            return ((zero, zero, zero, zero), 0)

        ordered_keys = sorted(self._staged_grads.keys())
        with localcontext() as ctx:
            ctx.prec = GRAD_PREC
            total_w = pairwise_decimal_sum(self._staged_weights[k] for k in ordered_keys)
            if total_w <= Decimal("0"):
                zero = Decimal("0").quantize(GRAD_QUANT)
                return ((zero, zero, zero, zero), 0)
            sums = tuple(
                pairwise_decimal_sum(self._staged_grads[k][axis] for k in ordered_keys)
                for axis in range(4)
            )
            mean_g = _quantize_vec(tuple(s / total_w for s in sums))  # type: ignore[arg-type]
        return (mean_g, len(ordered_keys))

    def step(self, expected_generation: int, next_generation: int | None = None) -> GradientStepReport:
        if expected_generation != self._generation:
            raise StaleGenerationError(
                f"Cannot step generation {expected_generation}; active is {self._generation}"
            )

        mean_g, used = self.compute_staged_mean_gradient()
        with localcontext() as ctx:
            ctx.prec = GRAD_PREC
            raw_norm = _vector_l2_norm(mean_g).quantize(GRAD_QUANT)
            was_clipped = raw_norm > self._config.max_grad_norm and raw_norm > Decimal("0")
            if was_clipped:
                scale = self._config.max_grad_norm / raw_norm
                clipped = _quantize_vec(tuple(g * scale for g in mean_g))  # type: ignore[arg-type]
                clipped_norm = _vector_l2_norm(clipped).quantize(GRAD_QUANT)
            else:
                clipped = mean_g
                clipped_norm = raw_norm

            denom = Decimal("1") + self._config.decay_rate * Decimal(self._step_count)
            eff_lr = (self._config.base_lr / denom).quantize(GRAD_QUANT)

            if used > 0:
                old_v = self._velocity.as_tuple()
                new_v_t = _quantize_vec(
                    tuple(self._config.momentum * old_v[i] + clipped[i] for i in range(4))  # type: ignore[arg-type]
                )
                old_w = self._weights.as_tuple()
                new_w_t = _quantize_vec(
                    tuple(old_w[i] - eff_lr * new_v_t[i] for i in range(4))  # type: ignore[arg-type]
                )
                self._velocity = VelocityVector(*new_v_t)
                self._weights = JoineryWeightVector(*new_w_t)
                self._step_count += 1

        self._staged_grads.clear()
        self._staged_weights.clear()
        if next_generation is not None:
            self._generation = next_generation

        return GradientStepReport(
            generation=self._generation,
            step_count=self._step_count,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            used_samples=used,
            mean_gradient=clipped,
            updated_weights=self._weights,
            updated_velocity=self._velocity,
        )

    def rollback_to_snapshot(
        self,
        target_generation: int,
        weights: JoineryWeightVector,
        velocity: VelocityVector,
        step_count: int,
    ) -> int:
        wiped = len(self._staged_grads)
        self._staged_grads.clear()
        self._staged_weights.clear()
        self._generation = target_generation
        self._weights = weights
        self._velocity = velocity
        self._step_count = step_count
        return wiped
