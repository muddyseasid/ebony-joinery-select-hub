"""Standard-library ThreadingHTTPServer API for bog-wood joinery timber selection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ebony_joinery_select.grain_hue_norm import NormProfileVersionError
from ebony_joinery_select.inlay_rank_accum import StaleGenerationError
from ebony_joinery_select.pipeline import EbonyJoineryPipeline
from ebony_joinery_select.timber_cand_slice import (
    RepairQuerySpec,
    TimberCandidateInput,
    TimberIntakeError,
)
from ebony_joinery_select.warp_mismatch_gate import GateVersionMismatchError
from ebony_joinery_select.wood_epoch_ledger import (
    BatchKeyConflictError,
    OptimisticLockError,
    RollbackTargetError,
)

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active generation probe"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/timber/select", "summary": "Submit candidate timber batch for selection"},
    {"method": "GET", "path": "/api/v1/timber/state", "summary": "Query active epoch ledger and module versions"},
    {"method": "POST", "path": "/api/v1/timber/rollback", "summary": "Roll back epoch ledger and fence modules"},
    {"method": "POST", "path": "/api/v1/timber/parity", "summary": "Run six-mode batch invariance parity check"},
)


@dataclass(frozen=True)
class ApiResponse:
    """In-process HTTP response envelope for direct handler testing and server replies."""

    status: int
    payload: dict[str, Any]

    def to_json_bytes(self) -> bytes:
        return json.dumps(self.payload, sort_keys=True).encode("utf-8")


def _parse_candidate(raw: dict[str, Any]) -> TimberCandidateInput:
    return TimberCandidateInput(
        carving_zone=str(raw["carving_zone"]),
        timber_sku=str(raw["timber_sku"]),
        lot_seq=int(raw["lot_seq"]),
        yard_shard=str(raw["yard_shard"]),
        recorded_ts=float(raw["recorded_ts"]),
        delta_e_lab=raw["delta_e_lab"],
        grain_pitch_mm=raw["grain_pitch_mm"],
        moisture_pct=raw["moisture_pct"],
        janka_density=raw["janka_density"],
        match_relevance=raw.get("match_relevance", "0.5"),
        sample_weight=raw.get("sample_weight", "1.0"),
        is_padded=bool(raw.get("is_padded", False)),
        is_cracked=bool(raw.get("is_cracked", False)),
    )


def _parse_query(raw: dict[str, Any]) -> RepairQuerySpec:
    return RepairQuerySpec(
        query_id=str(raw.get("query_id", "api-query")),
        carving_zone=str(raw["carving_zone"]),
        cutoff_ts=float(raw["cutoff_ts"]),
        shard_count=int(raw.get("shard_count", 4)),
        target_grain_pitch_mm=Decimal(str(raw.get("target_grain_pitch_mm", "2.4"))),
        target_moisture_pct=Decimal(str(raw.get("target_moisture_pct", "11.5"))),
        target_janka_density=Decimal(str(raw.get("target_janka_density", "1850"))),
        batch_key=str(raw.get("batch_key", "api-batch")),
    )


class JoineryApiRouter:
    """Directly testable HTTP request dispatcher backed by EbonyJoineryPipeline."""

    def __init__(self, pipeline: EbonyJoineryPipeline) -> None:
        self._pipeline = pipeline

    def handle_request(self, method: str, path: str, body: bytes = b"") -> ApiResponse:
        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        upper_method = method.upper()

        try:
            if upper_method == "GET" and clean_path == "/healthz":
                state = self._pipeline.get_state()
                return ApiResponse(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "ebony_joinery_select",
                        "active_generation": state["active_generation"]["generation_id"],
                        "journal_mode": state["journal_mode"],
                    },
                )

            if upper_method == "GET" and clean_path == "/routes":
                return ApiResponse(HTTPStatus.OK, {"routes": list(ROUTES_CATALOG)})

            if upper_method == "GET" and clean_path == "/api/v1/timber/state":
                return ApiResponse(HTTPStatus.OK, self._pipeline.get_state())

            if upper_method == "POST" and clean_path == "/api/v1/timber/select":
                data = self._decode_json_body(body)
                query = _parse_query(data["query"])
                candidates = [_parse_candidate(item) for item in data.get("candidates", [])]
                top_k = int(data["top_k"]) if "top_k" in data else None
                micro_sz = int(data["micro_batch_size"]) if "micro_batch_size" in data else None
                exp_gen = int(data["expected_generation"]) if "expected_generation" in data else None
                result = self._pipeline.select_batch(
                    candidates,
                    query,
                    top_k=top_k,
                    micro_batch_size=micro_sz,
                    expected_generation=exp_gen,
                )
                return ApiResponse(HTTPStatus.OK, result)

            if upper_method == "POST" and clean_path == "/api/v1/timber/rollback":
                data = self._decode_json_body(body)
                if "target_generation" not in data:
                    return ApiResponse(HTTPStatus.BAD_REQUEST, {"error": "target_generation is required"})
                receipt = self._pipeline.rollback_generation(int(data["target_generation"]))
                return ApiResponse(HTTPStatus.OK, receipt)

            if upper_method == "POST" and clean_path == "/api/v1/timber/parity":
                data = self._decode_json_body(body) if body.strip() else {}
                cands = None
                query = None
                if "query" in data and "candidates" in data:
                    query = _parse_query(data["query"])
                    cands = [_parse_candidate(item) for item in data["candidates"]]
                report = self._pipeline.run_parity_audit(candidates=cands, query=query)
                return ApiResponse(HTTPStatus.OK, report.to_dict())

            return ApiResponse(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {upper_method} {clean_path}"})
        except (KeyError, ValueError, TypeError, TimberIntakeError, RollbackTargetError) as exc:
            return ApiResponse(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except (
            BatchKeyConflictError,
            OptimisticLockError,
            StaleGenerationError,
            NormProfileVersionError,
            GateVersionMismatchError,
        ) as exc:
            return ApiResponse(HTTPStatus.CONFLICT, {"error": str(exc)})

    def _decode_json_body(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed


def create_http_server(
    pipeline: EbonyJoineryPipeline,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Builds a ThreadingHTTPServer wired to JoineryApiRouter."""
    router = JoineryApiRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            resp = router.handle_request(method, self.path, raw_body)
            payload = resp.to_json_bytes()
            self.send_response(resp.status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
