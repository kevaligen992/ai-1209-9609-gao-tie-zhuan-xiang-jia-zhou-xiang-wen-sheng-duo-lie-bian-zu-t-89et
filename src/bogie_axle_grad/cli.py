"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from typing import Sequence

from .bogie_parity_probe import run_memory_and_latency_bench
from .coordinator import BogieGradientCoordinator
from .http_api import create_http_server


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for bogie_axle_grad."""
    parser = argparse.ArgumentParser(
        prog="bogie_axle_grad",
        description="High-speed EMU bogie axle-box thermal gradient reduction CLI",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite WAL ledger file path (defaults to config/defaults.json)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end multi-consist thermal gradient workflow")

    bench_p = sub.add_parser("bench", help="Run linear memory and throughput scaling probe")
    bench_p.add_argument("--items", type=int, default=400, help="Number of readings per pass")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Micro-batch size")

    sub.add_parser("fault-replay", help="Replay topology parity and optimistic lock faults")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint executing demo, bench, fault-replay, or serve."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "demo" and args.db_path is None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            demo_coord = BogieGradientCoordinator(db_path=str(Path(tmp_dir) / "demo_wal.sqlite3"))
            try:
                result = demo_coord.run_demo_workflow()
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0
            finally:
                demo_coord.close()

    coord = BogieGradientCoordinator(db_path=args.db_path)

    try:
        if args.command == "demo":
            result = coord.run_demo_workflow()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "bench":
            first = run_memory_and_latency_bench(
                num_items=args.items, batch_size=args.batch_size
            )
            double = run_memory_and_latency_bench(
                num_items=args.items * 2, batch_size=args.batch_size
            )
            report = {
                "status": "ok",
                "single_scale": asdict(first),
                "double_scale": asdict(double),
                "memory_ratio_2x": round(
                    double.peak_memory_kib / max(first.peak_memory_kib, 1e-6), 3
                ),
            }
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if args.command == "fault-replay":
            result = coord.run_fault_replay()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "serve":
            server = create_http_server(
                host=args.host, port=args.port, coordinator=coord
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
    finally:
        coord.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
