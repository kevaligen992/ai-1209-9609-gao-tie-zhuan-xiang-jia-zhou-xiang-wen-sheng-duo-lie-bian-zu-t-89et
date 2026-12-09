"""Unit tests for top-level coordinator, CLI subcommands, and HTTP API routes."""

from dataclasses import asdict
from http import HTTPStatus
import io
import json
from contextlib import redirect_stdout
import threading
import unittest
import urllib.error
import urllib.request

from bogie_axle_grad.bogie_parity_probe import generate_synthetic_consist_samples
from bogie_axle_grad.cli import main as cli_main
from bogie_axle_grad.coordinator import BogieGradientCoordinator
from bogie_axle_grad.http_api import BogieApiRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = BogieGradientCoordinator(db_path=":memory:")
        self.router = BogieApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_healthz_routes_and_404_json(self) -> None:
        code, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code, HTTPStatus.OK)
        self.assertEqual(health["status"], "healthy")

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, HTTPStatus.OK)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/consists/ingest", paths)
        self.assertIn("/api/v1/rules/rollback", paths)

        code_404, missing = self.router.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(code_404, HTTPStatus.NOT_FOUND)
        self.assertEqual(missing["error"], "not_found")

    def test_http_ingest_retract_and_rollback_lifecycle(self) -> None:
        samples = [asdict(s) for s in generate_synthetic_consist_samples(10, seed=3, include_masked=True)]
        code_in, res_in = self.router.dispatch(
            "POST",
            "/api/v1/consists/ingest",
            {"shard_id": "CR400AF-http:0", "idempotency_key": "http-k1", "samples": samples},
        )
        self.assertEqual(code_in, HTTPStatus.OK)
        self.assertEqual(res_in["commit"]["status"], "COMMITTED")

        code_ret, res_ret = self.router.dispatch(
            "POST",
            "/api/v1/shards/retract",
            {"shard_id": "CR400AF-http:0"},
        )
        self.assertEqual(code_ret, HTTPStatus.OK)
        self.assertEqual(res_ret["remaining_active_count"], 0)

        self.coord.publish_epoch(new_epoch=2, ambient_offset_c=3.1)
        code_rb, res_rb = self.router.dispatch(
            "POST",
            "/api/v1/rules/rollback",
            {"target_epoch": 1},
        )
        self.assertEqual(code_rb, HTTPStatus.OK)
        self.assertEqual(res_rb["restored_epoch"], 1)

    def test_http_parity_verify_and_lock_conflict_status(self) -> None:
        code_p, parity = self.router.dispatch("POST", "/api/v1/parity/verify", {"num_items": 16})
        self.assertEqual(code_p, HTTPStatus.OK)
        self.assertTrue(parity["all_equivalent"])

        samples = [asdict(s) for s in generate_synthetic_consist_samples(4, seed=5)]
        code_c, err = self.router.dispatch(
            "POST",
            "/api/v1/consists/ingest",
            {
                "shard_id": "lock-test",
                "idempotency_key": "k-lock",
                "samples": samples,
                "expected_lock_rev": 999,
            },
        )
        self.assertEqual(code_c, HTTPStatus.CONFLICT)
        self.assertEqual(err["error"], "optimistic_lock_conflict")

    def test_cli_demo_and_fault_replay_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["status"], "ok")
        self.assertTrue(demo_out["idempotent_replay_dedup"])

        buf_fr = io.StringIO()
        with redirect_stdout(buf_fr):
            rc_fr = cli_main(["fault-replay"])
        self.assertEqual(rc_fr, 0)
        fr_out = json.loads(buf_fr.getvalue())
        self.assertEqual(fr_out["status"], "ok")
        self.assertTrue(fr_out["parity"]["all_equivalent"])

    def test_cli_bench_outputs_linear_scaling_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "60", "--batch-size", "15"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["single_scale"]["num_items"], 60)
        self.assertEqual(payload["double_scale"]["num_items"], 120)

    def test_live_ephemeral_http_server_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "healthy")

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=2)
            self.assertEqual(ctx.exception.code, 404)
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
