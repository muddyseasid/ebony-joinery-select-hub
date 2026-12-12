"""Service implementing SQLite WAL epoch ledger with optimistic locking and JSON mirror."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ebony_joinery_select.inlay_rank_accum.contracts import VelocityVector
from ebony_joinery_select.mortise_shard_sum.contracts import JoineryWeightVector
from ebony_joinery_select.warp_mismatch_gate.contracts import WarpGateStateSnapshot

from .contracts import (
    BatchKeyConflictError,
    GenerationRecord,
    OptimisticLockError,
    RetractedTimberRecord,
    RollbackReceipt,
    RollbackTargetError,
    TimberCommitRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS wood_generations (generation_id INTEGER PRIMARY KEY, parent_generation INTEGER, "
    "weights_json TEXT NOT NULL, velocity_json TEXT NOT NULL, step_count INTEGER NOT NULL, "
    "norm_profile_json TEXT NOT NULL, gate_state_json TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS timber_rank_commits (commit_id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "batch_key TEXT UNIQUE NOT NULL, payload_hash TEXT NOT NULL, generation_id INTEGER NOT NULL, "
    "top_k_json TEXT NOT NULL, aggregate_digest TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS retracted_timbers (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "carving_zone TEXT NOT NULL, timber_sku TEXT NOT NULL, lot_seq INTEGER NOT NULL, reason TEXT NOT NULL, "
    "retracted_at_gen INTEGER NOT NULL, created_at REAL NOT NULL, UNIQUE(carving_zone, timber_sku, lot_seq));"
)
_INS_GEN = (
    "INSERT INTO wood_generations (generation_id, parent_generation, weights_json, velocity_json, "
    "step_count, norm_profile_json, gate_state_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_INS_COM = (
    "INSERT INTO timber_rank_commits (batch_key, payload_hash, generation_id, top_k_json, "
    "aggregate_digest, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
)
_LATEST_ACT = "SELECT * FROM wood_generations WHERE status = 'ACTIVE' ORDER BY generation_id DESC LIMIT 1"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True)


class WoodEpochLedger:
    """SQLite WAL persistence ledger with BEGIN IMMEDIATE locking and atomic JSON mirror."""

    def __init__(self, db_path: str = ":memory:", mirror_path: str | None = None) -> None:
        self._db_path = db_path
        self._mirror_path = Path(mirror_path) if mirror_path else None
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()
        self._ensure_genesis()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON;")
            row = cur.execute("PRAGMA journal_mode=WAL;").fetchone()
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.executescript(SCHEMA_SQL)
            return str(row[0]).lower() if row else "unknown"

    def _ensure_genesis(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                if cur.execute("SELECT COUNT(*) FROM wood_generations").fetchone()[0] == 0:
                    w0, v0 = JoineryWeightVector(), VelocityVector()
                    g0 = WarpGateStateSnapshot(0, v0.v_hue, 0, {})
                    cur.execute(
                        _INS_GEN, (0, None, _dumps(w0.to_dict()), _dumps(v0.to_dict()), 0, "{}", _dumps(g0.to_dict()), "ACTIVE", time.time())
                    )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
        self._write_atomic_mirror()

    def _row_to_generation(self, row: sqlite3.Row) -> GenerationRecord:
        parent = int(row["parent_generation"]) if row["parent_generation"] is not None else None
        return GenerationRecord(
            int(row["generation_id"]), parent, JoineryWeightVector.from_dict(json.loads(row["weights_json"])),
            VelocityVector.from_dict(json.loads(row["velocity_json"])), int(row["step_count"]),
            json.loads(row["norm_profile_json"]), WarpGateStateSnapshot.from_dict(json.loads(row["gate_state_json"])),
            str(row["status"]), float(row["created_at"]),
        )

    def _row_to_commit(self, row: sqlite3.Row, replay: bool = False) -> TimberCommitRecord:
        return TimberCommitRecord(
            int(row["commit_id"]), str(row["batch_key"]), str(row["payload_hash"]), int(row["generation_id"]),
            json.loads(row["top_k_json"]), str(row["aggregate_digest"]), str(row["status"]), float(row["created_at"]), replay,
        )

    def get_active_generation(self) -> GenerationRecord:
        with self._lock:
            row = self._conn.execute(_LATEST_ACT).fetchone()
            if row is None:
                raise RollbackTargetError("No active generation in ledger")
            return self._row_to_generation(row)

    def get_generation(self, generation_id: int) -> GenerationRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM wood_generations WHERE generation_id = ?", (generation_id,)).fetchone()
            return self._row_to_generation(row) if row else None

    def commit_batch_generation(
        self, *, batch_key: str, payload_hash: str, expected_generation: int,
        weights: JoineryWeightVector, velocity: VelocityVector, step_count: int,
        norm_profiles: dict[str, dict[str, Any]], gate_state: WarpGateStateSnapshot,
        top_k: list[dict[str, Any]], aggregate_digest: str,
    ) -> TimberCommitRecord:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                existing = cur.execute("SELECT * FROM timber_rank_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) == payload_hash:
                        cur.execute("COMMIT")
                        return self._row_to_commit(existing, replay=True)
                    cur.execute("ROLLBACK")
                    raise BatchKeyConflictError(f"batch_key '{batch_key}' conflicts with existing payload_hash")

                latest = cur.execute(_LATEST_ACT).fetchone()
                active_gen = int(latest["generation_id"]) if latest else -1
                if active_gen != expected_generation:
                    cur.execute("ROLLBACK")
                    raise OptimisticLockError(f"Optimistic lock failed: expected {expected_generation}, active {active_gen}")

                mx = cur.execute("SELECT MAX(generation_id) AS mx FROM wood_generations").fetchone()["mx"]
                next_gen = int(mx) + 1 if mx is not None else 1
                now = time.time()
                aligned_gate = WarpGateStateSnapshot(
                    next_gen, gate_state.ema_drift_score, gate_state.evaluations_count, gate_state.quarantine_history
                )
                cur.execute(
                    _INS_GEN,
                    (next_gen, active_gen, _dumps(weights.to_dict()), _dumps(velocity.to_dict()),
                     step_count, _dumps(norm_profiles), _dumps(aligned_gate.to_dict()), "ACTIVE", now),
                )
                cur.execute(_INS_COM, (batch_key, payload_hash, next_gen, _dumps(top_k), aggregate_digest, "COMMITTED", now))
                commit_id = int(cur.lastrowid or 0)
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise

        self._write_atomic_mirror()
        return TimberCommitRecord(commit_id, batch_key, payload_hash, next_gen, top_k, aggregate_digest, "COMMITTED", now, False)

    def record_retraction(
        self, carving_zone: str, timber_sku: str, lot_seq: int, reason: str = "late_defect_discovered"
    ) -> RetractedTimberRecord:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                active_gen = self.get_active_generation().generation_id
                now = time.time()
                cur.execute(
                    "INSERT INTO retracted_timbers (carving_zone, timber_sku, lot_seq, reason, retracted_at_gen, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(carving_zone, timber_sku, lot_seq) "
                    "DO UPDATE SET reason=excluded.reason, retracted_at_gen=excluded.retracted_at_gen",
                    (carving_zone, timber_sku, lot_seq, reason, active_gen, now),
                )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
        self._write_atomic_mirror()
        return RetractedTimberRecord(carving_zone, timber_sku, lot_seq, reason, active_gen, now)

    def list_retracted_keys(self) -> frozenset[tuple[str, str, int]]:
        with self._lock:
            rows = self._conn.execute("SELECT carving_zone, timber_sku, lot_seq FROM retracted_timbers").fetchall()
            return frozenset((str(r["carving_zone"]), str(r["timber_sku"]), int(r["lot_seq"])) for r in rows)

    def list_commits(self, include_fenced: bool = False) -> list[TimberCommitRecord]:
        sql = (
            "SELECT * FROM timber_rank_commits ORDER BY commit_id ASC"
            if include_fenced
            else "SELECT * FROM timber_rank_commits WHERE status = 'COMMITTED' ORDER BY commit_id ASC"
        )
        with self._lock:
            return [self._row_to_commit(r) for r in self._conn.execute(sql).fetchall()]

    def rollback_to_generation(self, target_generation: int) -> RollbackReceipt:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                target = cur.execute("SELECT * FROM wood_generations WHERE generation_id = ?", (target_generation,)).fetchone()
                if target is None:
                    cur.execute("ROLLBACK")
                    raise RollbackTargetError(f"Generation {target_generation} does not exist")
                active = cur.execute(_LATEST_ACT).fetchone()
                prev_gen = int(active["generation_id"]) if active else target_generation
                if target_generation > prev_gen:
                    cur.execute("ROLLBACK")
                    raise RollbackTargetError(f"Cannot roll back forward from {prev_gen} to {target_generation}")
                fenced = cur.execute(
                    "SELECT generation_id FROM wood_generations WHERE generation_id > ? AND status = 'ACTIVE'", (target_generation,)
                ).fetchall()
                fenced_ids = tuple(sorted(int(r["generation_id"]) for r in fenced))
                cur.execute("UPDATE wood_generations SET status = 'ROLLED_BACK' WHERE generation_id > ?", (target_generation,))
                cur.execute("UPDATE wood_generations SET status = 'ACTIVE' WHERE generation_id = ?", (target_generation,))
                upd = cur.execute(
                    "UPDATE timber_rank_commits SET status = 'FENCED' WHERE generation_id > ? AND status = 'COMMITTED'",
                    (target_generation,),
                )
                fenced_commits = int(upd.rowcount)
                restored = cur.execute("SELECT * FROM wood_generations WHERE generation_id = ?", (target_generation,)).fetchone()
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise

        self._write_atomic_mirror()
        return RollbackReceipt(
            target_generation, prev_gen, fenced_ids, fenced_commits, self._row_to_generation(restored) if restored else None
        )

    def _write_atomic_mirror(self) -> None:
        if self._mirror_path is None:
            return
        with self._lock:
            payload = {
                "journal_mode": self._journal_mode,
                "active_generation": self.get_active_generation().to_dict(),
                "commits": [c.to_dict() for c in self.list_commits(include_fenced=True)],
                "retracted_timbers": [
                    {"carving_zone": k[0], "timber_sku": k[1], "lot_seq": k[2]} for k in sorted(self.list_retracted_keys())
                ],
            }
            self._mirror_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".ledger_mirror_", suffix=".json", dir=str(self._mirror_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, sort_keys=True)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, self._mirror_path)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
