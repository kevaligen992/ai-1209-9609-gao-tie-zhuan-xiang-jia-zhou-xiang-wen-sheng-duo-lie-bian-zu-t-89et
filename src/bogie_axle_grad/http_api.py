"""Standard-library ThreadingHTTPServer API for bogie thermal gradient control."""

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from .bogie_parity_probe import generate_synthetic_consist_samples, verify_topology_parity
from .consist_axle_feed import ConsistIntakePolicy
from .coordinator import BogieGradientCoordinator, sample_from_dict
from .depot_wal_ledger import (
    EpochFenceError,
    IdempotencyConflictError,
    OptimisticLockError,
)

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active epoch check"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API endpoints"},
    {"method": "GET", "path": "/api/v1/ledger/state", "summary": "Active rule epoch and model weights"},
    {"method": "POST", "path": "/api/v1/consists/ingest", "summary": "Ingest, mask, and commit a consist shard"},
    {"method": "POST", "path": "/api/v1/shards/retract", "summary": "Retract a committed shard from ledger"},
    {"method": "POST", "path": "/api/v1/rules/rollback", "summary": "Roll back active baseline rule epoch"},
    {"method": "POST", "path": "/api/v1/parity/verify", "summary": "Verify multi-topology gradient parity"},
)


class BogieApiRouter:
    """Stateless JSON router dispatching HTTP requests onto BogieGradientCoordinator."""

    def __init__(self, coordinator: BogieGradientCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()
        body = payload or {}

        if verb == "GET" and path == "/healthz":
            state = self.coordinator.get_state_summary()
            return HTTPStatus.OK, {
                "status": "healthy",
                "active_epoch": state["active_epoch"],
                "lock_rev": state["lock_rev"],
                "journal_mode": state["journal_mode"],
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and path == "/api/v1/ledger/state":
            return HTTPStatus.OK, self.coordinator.get_state_summary()

        try:
            if verb == "POST" and path == "/api/v1/consists/ingest":
                return self._handle_ingest(body)
            if verb == "POST" and path == "/api/v1/shards/retract":
                return self._handle_retract(body)
            if verb == "POST" and path == "/api/v1/rules/rollback":
                return self._handle_rollback(body)
            if verb == "POST" and path == "/api/v1/parity/verify":
                return self._handle_parity(body)
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (IdempotencyConflictError, EpochFenceError, ValueError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "request_rejected", "detail": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path}

    def _handle_ingest(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        shard_id = str(body.get("shard_id", "")).strip()
        idem_key = str(body.get("idempotency_key", "")).strip()
        raw_samples = body.get("samples")
        if not shard_id or not idem_key or not isinstance(raw_samples, list):
            raise ValueError("shard_id, idempotency_key, and samples list are required")
        head = self.coordinator.ledger.get_head_snapshot()
        samples = [sample_from_dict(item, default_epoch=head.active_epoch) for item in raw_samples]
        cutoff_ts = int(body.get("cutoff_ts", 2_000_000_000))
        cutoff_station = body.get("cutoff_station_seq")
        expected_rev = body.get("expected_lock_rev")
        result = self.coordinator.ingest_and_commit_shard(
            shard_id=shard_id,
            samples=samples,
            idempotency_key=idem_key,
            cutoff_ts=cutoff_ts,
            cutoff_station_seq=int(cutoff_station) if cutoff_station is not None else None,
            expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
        )
        return HTTPStatus.OK, result

    def _handle_retract(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        shard_id = str(body.get("shard_id", "")).strip()
        if not shard_id:
            raise ValueError("shard_id is required")
        expected_rev = body.get("expected_lock_rev")
        result = self.coordinator.retract_shard(
            shard_id=shard_id,
            expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
        )
        return HTTPStatus.OK, result

    def _handle_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_epoch" not in body:
            raise ValueError("target_epoch is required")
        target_epoch = int(body["target_epoch"])
        expected_rev = body.get("expected_lock_rev")
        result = self.coordinator.rollback_epoch(
            target_epoch=target_epoch,
            expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
        )
        return HTTPStatus.OK, result

    def _handle_parity(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        head = self.coordinator.ledger.get_head_snapshot()
        raw_samples = body.get("samples")
        if isinstance(raw_samples, list) and raw_samples:
            samples = tuple(sample_from_dict(item, default_epoch=head.active_epoch) for item in raw_samples)
        else:
            count = int(body.get("num_items", 24))
            samples = generate_synthetic_consist_samples(
                max(4, min(count, 500)),
                seed=int(body.get("seed", 42)),
                include_masked=True,
                rule_epoch=head.active_epoch,
            )
        policy = ConsistIntakePolicy(
            cutoff_ts=int(body.get("cutoff_ts", 2_000_000_000)),
            cutoff_station_seq=int(body.get("cutoff_station_seq", 200)),
            active_rule_epoch=head.active_epoch,
        )
        report = verify_topology_parity(samples, policy, head.rule, head.step_config)
        return HTTPStatus.OK, {
            "active_count": report.active_count,
            "masked_count": report.masked_count,
            "max_weight_diff": report.max_weight_diff,
            "max_bias_diff": report.max_bias_diff,
            "max_grad_diff": report.max_grad_diff,
            "padded_max_diff": report.padded_max_diff,
            "all_equivalent": report.all_equivalent,
            "topologies": [asdict(out) for out in report.outcomes],
        }


def make_http_handler(router: BogieApiRouter) -> type[BaseHTTPRequestHandler]:
    """Create a BaseHTTPRequestHandler class bound to a BogieApiRouter."""

    class BogieHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            code, resp = router.dispatch("GET", self.path)
            self._write_json(int(code), resp)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._write_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
                return
            code, resp = router.dispatch("POST", self.path, parsed)
            self._write_json(int(code), resp)

    return BogieHttpHandler


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    coordinator: BogieGradientCoordinator | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer backed by BogieApiRouter."""
    coord = coordinator if coordinator is not None else BogieGradientCoordinator()
    router = BogieApiRouter(coord)
    handler_cls = make_http_handler(router)
    return ThreadingHTTPServer((host, port), handler_cls)
