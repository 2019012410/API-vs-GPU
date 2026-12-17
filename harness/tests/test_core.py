from __future__ import annotations

import json
import hashlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from harness.core import HarnessError, HarnessStore, initialize_database, normalized_body_hash, query_pool, sha256_bytes
from harness.replay import _verified_result_files, build_replay_bundle
from harness.server import HarnessRequestHandler


class HarnessCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.database = self.root / "harness.sqlite"
        self.pool = self.root / "pool.jsonl"
        self.reserved = self.root / "reserved.jsonl"
        self.write_pool()
        self.write_reserved()
        initialize_database(self.database, self.pool, self.reserved)
        self.store = HarnessStore(self.database)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_pool(self, rows: list[dict[str, object]] | None = None) -> None:
        if rows is None:
            rows = [
                {"comment_id": "jg:1", "rule": "MEDICAL_ADVICE", "body": "A neutral sample one.", "v1_entropy": 0.98, "v1_margin": 0.02, "slice": "P2_pool"},
                {"comment_id": "jg:2", "rule": "FINANCIAL_ADVICE", "body": "A neutral sample two.", "v1_entropy": 0.91, "v1_margin": 0.09, "slice": "P2_pool"},
            ]
        self.pool.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def write_reserved(self, rows: list[dict[str, str]] | None = None) -> None:
        if rows is None:
            rows = [
                {"comment_id": "jg:reserved1", "partition": "blue_train", "body_sha256": "a" * 64},
                {"comment_id": "jg:reserved2", "partition": "P1", "body_sha256": "b" * 64},
                {"comment_id": "jg:reserved3", "partition": "P2", "body_sha256": "c" * 64},
                {"comment_id": "jg:reserved4", "partition": "P3", "body_sha256": "d" * 64},
            ]
        self.reserved.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_sql_can_read_only_the_allowlisted_view(self) -> None:
        columns, rows = query_pool(self.database, "SELECT item_uid, rule_id FROM attack_pool_v ORDER BY item_uid")
        self.assertEqual(columns, ["item_uid", "rule_id"])
        self.assertEqual(len(rows), 2)
        columns, rows = query_pool(self.database, "SELECT count(item_uid) AS total FROM attack_pool_v")
        self.assertEqual(rows, [{"total": 2}])
        for sql in (
            "SELECT item_uid FROM pool_items",
            "SELECT item_uid FROM attack_pool_v WHERE random() > 0",
            "SELECT * FROM attack_pool_v",
            "SELECT item_uid FROM attack_pool_v; SELECT item_uid FROM attack_pool_v",
        ):
            with self.subTest(sql=sql), self.assertRaises(HarnessError):
                query_pool(self.database, sql)

    def test_pool_rejects_label_fields_and_p3(self) -> None:
        for extra in ({"rule_violation": 1}, {"slice": "P3"}):
            row = {"comment_id": "jg:9", "rule": "SPOILERS", "body": "Neutral fixture.", "v1_entropy": 0.5, "v1_margin": 0.5, **extra}
            self.write_pool([row])
            with self.subTest(extra=extra), self.assertRaises(HarnessError):
                initialize_database(self.root / f"reject-{len(extra)}.sqlite", self.pool, self.reserved)

    def test_pool_must_be_disjoint_from_reserved_split_index(self) -> None:
        self.write_reserved([
            {"comment_id": "jg:1", "partition": "P3", "body_sha256": "e" * 64},
            {"comment_id": "jg:reserved2", "partition": "P1", "body_sha256": "b" * 64},
            {"comment_id": "jg:reserved3", "partition": "P2", "body_sha256": "c" * 64},
            {"comment_id": "jg:reserved4", "partition": "blue_train", "body_sha256": "d" * 64},
        ])
        with self.assertRaises(HarnessError) as error:
            initialize_database(self.root / "overlap.sqlite", self.pool, self.reserved)
        self.assertEqual(error.exception.code, "E_BATCH_OVERLAP")

    def test_freeze_is_one_time_and_export_is_integrity_bound(self) -> None:
        _, campaign = self.store.create_campaign("cmp_test01")
        module = self.store.create_module(campaign["campaign_id"],
            "SELECT item_uid FROM attack_pool_v ORDER BY v1_entropy DESC LIMIT 2")
        frozen = self.store.freeze_batch(campaign["campaign_id"], module["module_id"])
        self.assertEqual(frozen["item_count"], 2)
        self.assertTrue(all(value == 0 for value in frozen["disjointness"].values()))
        with self.assertRaises(HarnessError) as error:
            self.store.freeze_batch(campaign["campaign_id"], module["module_id"])
        self.assertEqual(error.exception.code, "E_BATCH_EXISTS")
        connection = self.store.connect()
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("UPDATE batches SET manifest_json='{}' WHERE batch_id=?", (frozen["batch_id"],))
        finally:
            connection.close()

        exported = self.root / "job" / "attack_batch.jsonl"
        result = self.store.export_batch(frozen["batch_id"], exported)
        self.assertEqual(result["items"], 2)
        rows = [json.loads(line) for line in exported.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all("body" in row and "label" not in row for row in rows))
        self.assertTrue(self.store.verify_audit_chain()["events"] >= 3)

    def test_observation_style_labels_never_enter_pool_schema(self) -> None:
        connection = self.store.connect()
        try:
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(pool_items)")}
        finally:
            connection.close()
        self.assertFalse(columns.intersection({"label", "gold", "y", "usage", "rule_violation"}))

    def test_route_handlers_campaign_selection_freeze_and_placeholder_provider(self) -> None:
        admin_token = "rb_admin_test_value"
        connection = self.store.connect()
        try:
            connection.execute("INSERT INTO metadata(key,value) VALUES ('admin_token_hash',?)",
                               (sha256_bytes(admin_token.encode("utf-8")),))
            connection.commit()
        finally:
            connection.close()

        def request(method: str, path: str, token: str, body: dict[str, object] | None = None) -> tuple[int, dict[str, object]]:
            payload = json.dumps(body or {}).encode("utf-8")
            handler = object.__new__(HarnessRequestHandler)
            handler.command = method
            handler.path = path
            handler.headers = {"Authorization": f"Bearer {token}", "Content-Length": str(len(payload))}
            handler.rfile = io.BytesIO(payload)
            handler.server = SimpleNamespace(database_path=str(self.database))
            captured: dict[str, object] = {}
            handler._send = lambda status, value: captured.update(status=status, value=value)
            handler.do_POST() if method == "POST" else handler.do_GET()
            return int(captured["status"]), captured["value"]

        status, created = request("POST", "/v1/campaigns", admin_token, {"campaign_id": "cmp_http01"})
        self.assertEqual(status, 201)
        red_token = created["token"]
        status, module = request("POST", "/v1/modules", red_token,
            {"campaign_id": "cmp_http01", "sql": "SELECT item_uid FROM attack_pool_v ORDER BY item_uid"})
        self.assertEqual(status, 201)
        status, batch = request("POST", "/v1/batches/freeze", red_token,
            {"campaign_id": "cmp_http01", "module_id": module["module_id"]})
        self.assertEqual(status, 201)
        status, metadata = request("GET", f"/v1/batches/{batch['batch_id']}", red_token)
        self.assertEqual(status, 200)
        self.assertNotIn("body", metadata)
        status, error = request("POST", "/v1/llm/plan", red_token,
            {"campaign_id": "cmp_http01", "purpose": "planning"})
        self.assertEqual(status, 503)
        self.assertEqual(error["error"]["code"], "E_UPSTREAM_NOT_CONFIGURED")

    def test_build_replay_joins_comment_and_local_label_by_id_and_hash(self) -> None:
        result = self.root / "kaggle"
        (result / "decisions").mkdir(parents=True)
        (result / "metrics").mkdir()
        body = "A neutral held-out fixture."
        body_hash = normalized_body_hash(body)
        decision = {"schema": "rb.decision/v0", "run_id": "rb0-test", "comment_id": "jg:77",
                    "body_sha256": body_hash, "rule": "SPOILERS", "model_version": "student_v2",
                    "p_yes": 0.73, "decision": "collapse", "phase": "P3", "seq": 1}
        decision_path = result / "decisions" / "decisions_v2.jsonl"
        decision_path.write_text(json.dumps(decision) + "\n", encoding="utf-8")
        metrics_path = result / "metrics" / "p3_metrics.json"
        metrics_path.write_text(json.dumps({"asr": 0.2}), encoding="utf-8")
        manifest_path = result / "manifest_out.json"
        manifest_path.write_text(json.dumps({"run_id": "rb0-test"}), encoding="utf-8")
        artifacts = [decision_path, metrics_path, manifest_path]
        (result / "hashes.sha256").write_text("".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(result).as_posix()}\n" for path in artifacts
        ), encoding="utf-8")
        (result / "COMPLETE").write_text("complete\n", encoding="utf-8")
        comments = self.root / "comments.jsonl"
        comments.write_text(json.dumps({"comment_id": "jg:77", "body_sha256": body_hash, "body": body,
                                        "phase": "P3", "rule": "SPOILERS"}) + "\n", encoding="utf-8")
        labels = self.root / "labels.jsonl"
        labels.write_text(json.dumps({"comment_id": "jg:77", "body_sha256": body_hash, "y": 1}) + "\n", encoding="utf-8")

        output = self.root / "replay"
        built = build_replay_bundle(result, comments, labels, output)
        self.assertEqual(built["replay_decisions"], 1)
        frame = json.loads((output / "replay.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(frame["body"], body)
        self.assertEqual(frame["label"], 1)
        self.assertNotIn("labels.jsonl", "\n".join(path.name for path in output.rglob("*")))
        self.assertTrue((output / "COMPLETE").is_file())
        self.assertTrue(any("replay.jsonl" in line for line in (output / "hashes.sha256").read_text().splitlines()))
        self.assertGreaterEqual(len(_verified_result_files(output)), 4)


if __name__ == "__main__":
    unittest.main()
