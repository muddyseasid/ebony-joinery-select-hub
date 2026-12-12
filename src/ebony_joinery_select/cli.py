"""Command-line interface for bog-wood joinery selection pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ebony_joinery_select.http_api import create_http_server
from ebony_joinery_select.pipeline import EbonyJoineryPipeline, PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ebony_joinery_select",
        description="Deterministic bog-wood mortise-and-tenon patch-timber selection engine.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to defaults JSON configuration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end sample bog-wood selection and parity demo.")
    demo_p.add_argument("--db-path", type=str, default=":memory:", help="SQLite ledger path.")
    demo_p.add_argument("--mirror-path", type=str, default=None, help="Optional atomic JSON mirror path.")

    bench_p = sub.add_parser("bench", help="Run bounded-memory O(N) micro-batch benchmark.")
    bench_p.add_argument("--items", type=int, default=240, help="Number of candidate timbers.")
    bench_p.add_argument("--batches", type=int, default=10, help="Target micro-batch count.")
    bench_p.add_argument("--batch-size", type=int, default=None, help="Explicit micro-batch size override.")

    sub.add_parser("fault-replay", help="Execute 6-mode parity, retraction, and rollback fencing audit.")

    serve_p = sub.add_parser("serve", help="Start HTTP API service.")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port number.")
    serve_p.add_argument("--db-path", type=str, default=":memory:", help="SQLite WAL database path.")
    serve_p.add_argument("--mirror-path", type=str, default=None, help="Optional atomic JSON mirror path.")
    return parser


def _resolve_config(args: argparse.Namespace) -> PipelineConfig:
    if args.config and Path(args.config).exists():
        base = PipelineConfig.from_json_file(args.config)
    else:
        base = PipelineConfig()
    db_path = getattr(args, "db_path", None) or base.db_path
    mirror_path = getattr(args, "mirror_path", None)
    if mirror_path is None:
        mirror_path = base.mirror_path
    return PipelineConfig(
        db_path=db_path,
        mirror_path=mirror_path,
        radix_buckets=base.radix_buckets,
        default_top_k=base.default_top_k,
        default_shard_count=base.default_shard_count,
        micro_batch_size=base.micro_batch_size,
        strict_zone_match=base.strict_zone_match,
    )


def _cmd_demo(args: argparse.Namespace) -> tuple[int, dict[str, object]]:
    cfg = _resolve_config(args)
    pipe = EbonyJoineryPipeline(cfg)
    try:
        result = pipe.run_demo()
        return 0, result
    finally:
        pipe.close()


def _cmd_bench(args: argparse.Namespace) -> tuple[int, dict[str, object]]:
    cfg = _resolve_config(args)
    items = max(int(args.items), 1)
    if args.batch_size is not None:
        batch_size = max(int(args.batch_size), 1)
    else:
        batches = max(int(args.batches), 1)
        batch_size = max(1, (items + batches - 1) // batches)
    pipe = EbonyJoineryPipeline(cfg)
    try:
        report = pipe.run_benchmark(items=items, batch_size=batch_size)
        return 0, report.to_dict()
    finally:
        pipe.close()


def _cmd_fault_replay(args: argparse.Namespace) -> tuple[int, dict[str, object]]:
    cfg = _resolve_config(args)
    pipe = EbonyJoineryPipeline(cfg)
    try:
        report = pipe.run_fault_replay()
        exit_code = 0 if report.passed else 1
        return exit_code, report.to_dict()
    finally:
        pipe.close()


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args)
    pipe = EbonyJoineryPipeline(cfg)
    server = create_http_server(pipe, host=args.host, port=args.port)
    banner = {
        "event": "server_started",
        "host": args.host,
        "port": server.server_address[1],
        "db_path": cfg.db_path,
    }
    print(json.dumps(banner, sort_keys=True), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        pipe.close()
    return 0


def run_cli(argv: Sequence[str] | None = None, stream: Any = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = stream if stream is not None else sys.stdout

    if args.command == "demo":
        code, payload = _cmd_demo(args)
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return code
    if args.command == "bench":
        code, payload = _cmd_bench(args)
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return code
    if args.command == "fault-replay":
        code, payload = _cmd_fault_replay(args)
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return code
    if args.command == "serve":
        return _cmd_serve(args)
    return 2
