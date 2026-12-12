# Design Architecture — ebony_joinery_select

## Domain Context

Restoring ancient buried bog-wood (ebony and nanmu root carvings) requires selecting replacement patch-timber blocks whose color tone, grain spacing, equilibrium moisture, and hardness match the damaged carving zone. Yard inventories arrive continuously across regional warehouses, often re-scanned after seasonal kiln or air-drying cycles, and scoring jobs run under varying micro-batch sizes, shard topologies, and padded worker queues.

`ebony_joinery_select` guarantees that single-item, micro-batch, full-batch, shuffled, multi-shard, and padded executions yield identical Top-K timber rankings, aggregate scores, and ranking-weight gradient updates.

## Modular Architecture and Dependency DAG

The package is divided into seven isolated subpackages under `src/ebony_joinery_select/`, orchestrated by `pipeline.py`, `http_api.py`, and `cli.py`:

1. `timber_cand_slice`: Validates raw yard scan candidates, enforces causal timestamp cutoffs (`recorded_ts <= cutoff_ts`), filters padded, cracked, and non-finite inputs, deduplicates records, and computes deterministic shard IDs over canonical keys `(carving_zone, timber_sku, lot_seq)`.
2. `grain_hue_norm`: Fits and applies generation-fenced normalization profiles per carving zone using exact order-statistic anchors so large constant calibration offsets cancel cleanly, while empty zones and zero-variance features degrade safely without division errors.
3. `mortise_shard_sum`: Scores normalized candidate features in 28-digit fixed-precision decimal arithmetic, assigns entries into radix buckets by canonical key, merges shard partials commutatively and associatively via balanced pairwise tree summation, enforces deterministic tie-breaking Top-K selection, and supports late-timber retraction.
4. `inlay_rank_accum`: Stages per-candidate ranking gradients in canonical key order, applies L2 norm clipping, step-decayed learning rates, and momentum-damped weight updates, and fences stale generations while wiping staged buffers on rollback.
5. `warp_mismatch_gate`: Monitors cross-batch seasonal moisture-warp drift across storage yards, computes overflow-safe and underflow-safe yard-lot softmax weights, quarantines unstable-moisture yard shards, and fences version mismatches.
6. `wood_epoch_ledger`: Persists epoch generations, idempotent batch commits, and late retractions inside a SQLite WAL database using explicit `BEGIN IMMEDIATE` optimistic generation locks, with an optional atomic JSON mirror written via temporary file replacement.
7. `joinery_parity_kit`: Verifies six-mode execution parity, replays rollback and retraction fault scenarios across modules, and benchmarks micro-batch throughput, P95 latency, and bounded memory usage via `tracemalloc`.

Dependency flow is strictly acyclic:

- `timber_cand_slice` -> stdlib only
- `grain_hue_norm` -> `timber_cand_slice`
- `mortise_shard_sum` -> `grain_hue_norm`
- `inlay_rank_accum` -> `grain_hue_norm`, `mortise_shard_sum`
- `warp_mismatch_gate` -> `timber_cand_slice`
- `wood_epoch_ledger` -> `mortise_shard_sum`, `inlay_rank_accum`, `warp_mismatch_gate`
- `joinery_parity_kit` -> all six domain subpackages
- `pipeline` -> all seven domain subpackages
- `http_api` and `cli` -> `pipeline`

## Numerical and State Consistency Guarantees

- **Causal isolation**: Future yard scans recorded after the repair query cutoff timestamp are discarded prior to feature fitting and scoring.
- **Mask and sentinel isolation**: Padded slots, cracked rejections, and non-finite numbers (`NaN`, `Inf`, negative weights) are removed at intake so they never perturb statistics, yard gating, or gradients.
- **Shift-invariant normalization**: Feature values are centered against exact quartile midpoints before spread calculation in high-precision decimal arithmetic, eliminating precision loss under large constant sensor shifts.
- **Order-invariant reduction**: Radix-bucketed canonical maps combined with balanced binary-tree decimal summation produce bit-identical totals and deterministic tie-broken Top-K lists regardless of batching, shuffling, sharding, or padding.
- **Extreme logit stability**: Yard-lot softmax shifts logits by the active maximum and floors extreme negative exponents, keeping weights finite and normalized across wide dynamic ranges.
- **Transactional rollback fencing**: Rolling back the SQLite WAL ledger atomically restores weights, velocity, normalization profiles, and drift gate state while marking superseded generations and commits fenced and wiping staged micro-batch gradients.

## Phase-2 Extension Hooks

The current implementation intentionally leaves three clean architectural extension points for future milestones:

1. **Multi-zone cross-joinery coupling**: `GrainHueNormalizer` and `RepairQuerySpec` currently scope normalization profiles per independent `carving_zone`. A future phase can introduce hierarchical parent-zone fallback profiles when a sub-zone has sparse yard inventory.
2. **External yard telemetry streaming**: `WarpMismatchGate.evaluate_yards` accepts an optional `external_logits` mapping so an external hygrometer or kiln sensor stream can override computed stability logits without altering reducer or ledger contracts.
3. **Replicated ledger snapshotting**: `WoodEpochLedger` writes an atomic local JSON mirror alongside the SQLite WAL file. Future storage adapters can hook into the mirror snapshot payload to ship signed generation checkpoints to object storage.
