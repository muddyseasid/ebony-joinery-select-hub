> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# ebony_joinery_select

Deterministic bog-wood (ancient buried ebony and nanmu) mortise-and-tenon patch-timber selection, micro-batch ranking gradient accumulation, and numerical parity verification built exclusively on the Python 3.11 standard library.

## Local Development and Verification

All tests, CLI workflows, and HTTP verification run directly with Python 3.11 and zero third-party packages:

```bash
# Run the full standard-library unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Alternatively run with pytest if installed locally
PYTHONPATH=src pytest -q

# Run the end-to-end bog-wood selection and six-mode parity demo
PYTHONPATH=src python3 -m ebony_joinery_select demo

# Run the bounded-memory O(N) micro-batch benchmark
PYTHONPATH=src python3 -m ebony_joinery_select bench --items 240 --batches 10

# Run the fault-replay suite (six-mode parity, retraction, rollback fencing)
PYTHONPATH=src python3 -m ebony_joinery_select fault-replay

# Start the local HTTP API server
PYTHONPATH=src python3 -m ebony_joinery_select serve --host 127.0.0.1 --port 8000
```

## Domain Overview and Core Modules

Root-carving and ancient bog-wood restoration requires matching replacement patch blocks to damaged sculpture zones across CIE L*a*b* color delta, grain pitch, equilibrium moisture, and Janka density. The codebase is structured into seven isolated domain packages under `src/ebony_joinery_select/`:

- `timber_cand_slice`: Causal timestamp cutoff filtering, cracked/padding mask and non-finite rejection, canonical deduplication, and deterministic shard routing.
- `grain_hue_norm`: Quartile-midpoint anchored offset-invariant feature normalization with empty-zone and zero-variance guards and generation fencing.
- `mortise_shard_sum`: Radix-bucketed pairwise 28-digit `Decimal` reduction over canonical keys with deterministic tie-breaking Top-K ranking and late-timber retraction.
- `inlay_rank_accum`: Momentum-damped micro-batch ranking gradient accumulator with L2 clipping, workshop decay schedule, generation fencing, and staged-buffer rollback wipe.
- `warp_mismatch_gate`: Seasonal moisture-warp drift monitor, overflow/underflow-safe shifted softmax yard weighting, unstable yard quarantine, and version fencing.
- `wood_epoch_ledger`: SQLite WAL persistence ledger with `BEGIN IMMEDIATE` optimistic generation locks, idempotent batch-key replay, conflict rejection, late retraction, version rollback, and optional atomic JSON mirror.
- `joinery_parity_kit`: Six-mode execution parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay suite, and `tracemalloc` benchmark.

## HTTP API and Configuration

Default parameters live in `config/defaults.json` and can be passed via `--config`. The standard-library `ThreadingHTTPServer` exposes:

- `GET /healthz`: Health probe reporting service status, active generation, and SQLite journal mode.
- `GET /routes`: Complete JSON list of available routes.
- `POST /api/v1/timber/select`: Submit a repair query and candidate list for deterministic Top-K selection and weight update.
- `GET /api/v1/timber/state`: Inspect active generation, committed batch count, retracted timbers, and synchronized module generations.
- `POST /api/v1/timber/rollback`: Roll back the epoch ledger and fence downstream normalizer, accumulator, and drift gate state.
- `POST /api/v1/timber/parity`: Run six-mode numerical parity checks on supplied or default timber inventory.

See `docs/DESIGN.md` and `docs/SPEC.md` for architecture boundaries, SQLite schema details, and Phase-2 extension hooks.

## Optional Container Deployment

To run the HTTP API inside an isolated container mapped to host port `18590`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18590/healthz
docker compose down
```
