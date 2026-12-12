# Technical Specification — ebony_joinery_select

## Runtime Environment

- **Language**: Python 3.11+
- **Dependencies**: Python standard library only (`sqlite3`, `decimal`, `dataclasses`, `hashlib`, `http.server`, `argparse`, `tracemalloc`, `json`, `threading`, `unittest`).
- **Configuration**: `config/defaults.json` defines default database path, radix bucket count (`16`), Top-K size (`5`), shard count (`4`), micro-batch size (`4`), accumulator hyperparameters, and moisture-warp gate thresholds.

## Data Contracts

### Candidate Record (`TimberCandidateInput`)
- `carving_zone` (`str`): target sculpture repair zone identifier.
- `timber_sku` (`str`): bog-wood timber block SKU.
- `lot_seq` (`int`): drying lot sequence number.
- `yard_shard` (`str`): storage yard identifier.
- `recorded_ts` (`float`): Unix epoch timestamp of scan measurement.
- `delta_e_lab`, `grain_pitch_mm`, `moisture_pct`, `janka_density`: physical and color measurements converted to finite 28-digit `Decimal`.
- `match_relevance`, `sample_weight`: artisan supervision target and positive sample weight.
- `is_padded`, `is_cracked` (`bool`): exclusion masks removed prior to normalization.

### Canonical Key
All deduplication, radix bucketing, tie-breaking, and retraction operations key uniquely on `(carving_zone, timber_sku, lot_seq)`.

## SQLite WAL Persistence Schema

`WoodEpochLedger` initializes SQLite with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`, managing three tables inside explicit `BEGIN IMMEDIATE` transactions:

- `wood_generations`: Stores generation ID, parent generation, serialized ranking weights, momentum velocity, step count, normalization profile snapshots, warp gate state, status (`ACTIVE` or `ROLLED_BACK`), and timestamp.
- `timber_rank_commits`: Stores unique `batch_key`, `payload_hash`, `generation_id`, Top-K JSON list, `aggregate_digest`, and status (`COMMITTED` or `FENCED`). Re-submitting an identical `(batch_key, payload_hash)` returns the existing commit as an idempotent replay; reusing `batch_key` with a different `payload_hash` raises `BatchKeyConflictError`.
- `retracted_timbers`: Persists late-retracted `(carving_zone, timber_sku, lot_seq)` entries with reason and generation metadata.

## CLI Interface

Invoke via `PYTHONPATH=src python3 -m ebony_joinery_select <command>`:

- `demo [--db-path PATH] [--mirror-path PATH]`: Runs a full selection pass on deterministic sample bog-wood inventory, executes a six-mode parity verification, and outputs JSON results.
- `bench [--items N] [--batches B] [--batch-size S]`: Executes a micro-batch benchmark reporting elapsed time, throughput (items/s), P95 batch latency (ms), and `tracemalloc` peak memory (KiB).
- `fault-replay`: Verifies six-mode parity, idempotent replay, batch-key conflict rejection, late-timber retraction parity, and multi-module rollback fencing.
- `serve [--host HOST] [--port PORT] [--db-path PATH] [--mirror-path PATH]`: Starts the `ThreadingHTTPServer` JSON API.

## HTTP API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness check with active generation and SQLite journal mode |
| `GET` | `/routes` | JSON catalog of registered HTTP routes |
| `POST` | `/api/v1/timber/select` | Ingests a query and candidate list, returns Top-K selection, yard gate weights, and updated model weights |
| `GET` | `/api/v1/timber/state` | Returns active epoch generation, commit count, retracted keys, and module version alignment |
| `POST` | `/api/v1/timber/rollback` | Rolls back ledger and downstream modules to `target_generation` |
| `POST` | `/api/v1/timber/parity` | Runs six-mode batch invariance verification and returns exact diff metrics |

## Phase-2 Roadmap Boundaries

- Authentication and multi-tenant API key isolation are deferred to a reverse-proxy or Phase-2 middleware layer.
- Incremental online quantile sketching across multi-million-row yard archives is planned as a Phase-2 storage extension while preserving the `ZoneNormProfile` contract.
- Distributed RPC transport between physical warehouse nodes is out of scope for the standalone single-process reference engine.
