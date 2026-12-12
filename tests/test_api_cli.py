"""Integration tests for HTTP API dispatch, ephemeral socket smoke, and CLI commands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from urllib.request import urlopen

from ebony_joinery_select.cli import run_cli
from ebony_joinery_select.http_api import JoineryApiRouter, create_http_server
from ebony_joinery_select.joinery_parity_kit import build_sample_timber_catalog
from ebony_joinery_select.pipeline import EbonyJoineryPipeline, PipelineConfig


def _api_select_payload(batch_key: str = "http-b1") -> bytes:
    cands = build_sample_timber_catalog(10, carving_zone="dragon_crest")
    body = {
        "query": {
            "query_id": "http-q1",
            "carving_zone": "dragon_crest",
            "cutoff_ts": 1700001000.0,
            "shard_count": 4,
            "batch_key": batch_key,
        },
        "top_k": 3,
        "candidates": [
            {
                "carving_zone": c.carving_zone,
                "timber_sku": c.timber_sku,
                "lot_seq": c.lot_seq,
                "yard_shard": c.yard_shard,
                "recorded_ts": c.recorded_ts,
                "delta_e_lab": c.delta_e_lab,
                "grain_pitch_mm": c.grain_pitch_mm,
                "moisture_pct": c.moisture_pct,
                "janka_density": c.janka_density,
                "match_relevance": c.match_relevance,
                "sample_weight": c.sample_weight,
            }
            for c in cands
        ],
    }
    return json.dumps(body).encode("utf-8")


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = EbonyJoineryPipeline(PipelineConfig(db_path=":memory:"))
        self.router = JoineryApiRouter(self.pipe)

    def tearDown(self) -> None:
        self.pipe.close()

    def test_direct_healthz_and_routes_dispatch(self) -> None:
        h = self.router.handle_request("GET", "/healthz")
        self.assertEqual(h.status, 200)
        self.assertEqual(h.payload["status"], "ok")

        r = self.router.handle_request("GET", "/routes")
        self.assertEqual(r.status, 200)
        paths = {item["path"] for item in r.payload["routes"]}
        self.assertIn("/api/v1/timber/select", paths)
        self.assertIn("/api/v1/timber/rollback", paths)

    def test_direct_select_state_rollback_and_conflict(self) -> None:
        sel = self.router.handle_request("POST", "/api/v1/timber/select", _api_select_payload("http-b1"))
        self.assertEqual(sel.status, 200)
        self.assertEqual(sel.payload["generation_id"], 1)
        self.assertEqual(len(sel.payload["ranking"]["top_k"]), 3)

        replay = self.router.handle_request("POST", "/api/v1/timber/select", _api_select_payload("http-b1"))
        self.assertEqual(replay.status, 200)
        self.assertTrue(replay.payload["idempotent_replay"])

        state = self.router.handle_request("GET", "/api/v1/timber/state")
        self.assertEqual(state.status, 200)
        self.assertEqual(state.payload["active_generation"]["generation_id"], 1)

        rb = self.router.handle_request(
            "POST", "/api/v1/timber/rollback", json.dumps({"target_generation": 0}).encode("utf-8")
        )
        self.assertEqual(rb.status, 200)
        self.assertEqual(rb.payload["target_generation"], 0)
        self.assertEqual(rb.payload["fenced_commit_count"], 1)

    def test_direct_parity_and_not_found(self) -> None:
        p = self.router.handle_request("POST", "/api/v1/timber/parity", b"{}")
        self.assertEqual(p.status, 200)
        self.assertTrue(p.payload["all_passed"])

        nf = self.router.handle_request("GET", "/api/v1/unknown")
        self.assertEqual(nf.status, 404)

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server(self.pipe, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "ebony_joinery_select")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_command(self) -> None:
        buf = io.StringIO()
        code = run_cli(["demo"], stream=buf)
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["six_mode_parity"]["all_passed"])

    def test_cli_bench_command(self) -> None:
        buf = io.StringIO()
        code = run_cli(["bench", "--items", "60", "--batches", "6"], stream=buf)
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"], 60)
        self.assertTrue(data["memory_bounded_ok"])

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        code = run_cli(["fault-replay"], stream=buf)
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["passed"])
        self.assertTrue(data["retraction_parity_ok"])


if __name__ == "__main__":
    unittest.main()
