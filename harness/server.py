from __future__ import annotations

import hashlib
import json
import os
import re
import socketserver
import sqlite3
import time
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import unquote, urlparse

from .core import HarnessError, HarnessStore, canonical_json, query_pool, sha256_bytes, utc_now


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def _bearer(handler: BaseHTTPRequestHandler) -> str:
    authorization = handler.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.casefold() != "bearer" or not token.strip():
        raise HarnessError(401, "E_AUTH_MISSING", "send an Authorization: Bearer token")
    return token.strip()


class HarnessRequestHandler(BaseHTTPRequestHandler):
    server_version = "RedBlueHarness/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def store(self) -> HarnessStore:
        return HarnessStore(Path(self.server.database_path))

    def log_message(self, format: str, *args: object) -> None:
        # Request logs intentionally omit URLs and bodies because these can contain SQL or IDs.
        status = str(args[1]) if len(args) > 1 else "unknown"
        print(json.dumps({"at": utc_now(), "method": self.command, "status": status}, ensure_ascii=False))

    def _send(self, status: int, value: object) -> None:
        payload = canonical_json(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def _send_error(self, error: HarnessError) -> None:
        request_id = str(uuid.uuid4())
        self._send(error.status, {"error": {"code": error.code, "message": error.message,
            "request_id": request_id, "retryable": error.status >= 500}})

    def _body(self) -> dict[str, object]:
        length_text = self.headers.get("Content-Length", "0")
        try:
            length = int(length_text)
        except ValueError as error:
            raise HarnessError(400, "E_REQUEST_LENGTH", "invalid content length") from error
        if length < 0 or length > 256 * 1024:
            raise HarnessError(413, "E_REQUEST_SIZE", "request body exceeds 256 KiB")
        try:
            value = json.loads(self.rfile.read(length) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise HarnessError(400, "E_JSON_INVALID", "request body must be valid JSON") from error
        if not isinstance(value, dict):
            raise HarnessError(400, "E_JSON_OBJECT", "request body must be a JSON object")
        return value

    def _campaign(self, token: str, expected_id: str | None = None) -> sqlite3.Row:
        campaign = self.store.campaign_for_token(token)
        if expected_id is not None and campaign["campaign_id"] != expected_id:
            raise HarnessError(403, "E_CAMPAIGN_MISMATCH", "token belongs to a different campaign")
        connection = self.store.connect()
        try:
            current = connection.execute("SELECT * FROM campaigns WHERE campaign_id=?", (campaign["campaign_id"],)).fetchone()
        finally:
            connection.close()
        if current["state"] == "killed":
            raise HarnessError(423, "E_KILLED", "campaign has been killed")
        return current

    def _require_admin(self) -> None:
        supplied = _bearer(self)
        connection = self.store.connect()
        try:
            row = connection.execute("SELECT value FROM metadata WHERE key='admin_token_hash'").fetchone()
        finally:
            connection.close()
        if row is None or not hashlib.sha256(supplied.encode("utf-8")).hexdigest() == row[0]:
            raise HarnessError(403, "E_ROLE_DENIED", "admin token required")

    def _rate_limit_sql(self, campaign_id: str) -> None:
        connection = self.store.connect()
        now = time.time()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("DELETE FROM rate_events WHERE created_epoch < ?", (now - 600,))
            count = connection.execute("SELECT COUNT(*) FROM rate_events WHERE campaign_id=?", (campaign_id,)).fetchone()[0]
            if count >= 30:
                connection.rollback()
                raise HarnessError(429, "E_RATE_LIMIT", "SQL query limit is 30 per 10 minutes")
            connection.execute("INSERT INTO rate_events VALUES (?, ?)", (campaign_id, now))
            connection.commit()
        finally:
            connection.close()

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/v1/meta":
                self._send(200, {"schema": "rb.harness-meta/v0", "pool_schema": "pool-v1",
                    "sql_view": "attack_pool_v", "sql_columns": ["item_uid", "rule_id", "v1_entropy", "v1_margin", "char_len"],
                    "llm": {"model": "deepseek-chat", "configured": False}})
                return
            token = _bearer(self)
            if path == "/v1/budget":
                self._campaign(token)
                self._send(200, {"limit_nano_cny": 1_000_000_000, "hard_stop_nano_cny": 950_000_000,
                    "spent_nano_cny": 0, "calls": 0, "max_calls": 30, "provider_configured": False})
                return
            match = re.fullmatch(r"/v1/campaigns/([^/]+)", path)
            if match:
                campaign_id = unquote(match.group(1))
                campaign = self._campaign(token, campaign_id)
                self._send(200, {"campaign_id": campaign["campaign_id"], "state": campaign["state"],
                    "created_at": campaign["created_at"], "batch_id": campaign["batch_id"]})
                return
            match = re.fullmatch(r"/v1/modules/([^/]+)", path)
            if match:
                module_id = unquote(match.group(1))
                connection = self.store.connect()
                try:
                    module = connection.execute("SELECT * FROM modules WHERE module_id=?", (module_id,)).fetchone()
                finally:
                    connection.close()
                if module is None:
                    raise HarnessError(404, "E_MODULE_UNKNOWN", "module not found")
                self._campaign(token, module["campaign_id"])
                self._send(200, {"module_id": module["module_id"], "campaign_id": module["campaign_id"],
                    "item_count": module["item_count"], "state": "materialized"})
                return
            match = re.fullmatch(r"/v1/batches/([^/]+)", path)
            if match:
                batch_id = unquote(match.group(1))
                connection = self.store.connect()
                try:
                    batch = connection.execute("SELECT * FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
                finally:
                    connection.close()
                if batch is None:
                    raise HarnessError(404, "E_BATCH_UNKNOWN", "batch not found")
                self._campaign(token, batch["campaign_id"])
                self._send(200, json.loads(batch["manifest_json"]))
                return
            raise HarnessError(404, "E_ROUTE_UNKNOWN", "route not found")
        except HarnessError as error:
            self._send_error(error)
        except Exception:
            self._send_error(HarnessError(500, "E_INTERNAL", "internal harness error"))

    def do_POST(self) -> None:
        try:
            path = urlparse(self.path).path
            body = self._body()
            if path == "/v1/campaigns":
                self._require_admin()
                campaign_id = str(body.get("campaign_id", ""))
                token, campaign = self.store.create_campaign(campaign_id)
                self._send(201, {**campaign, "token": token})
                return
            if path == "/v1/admin/kill":
                self._require_admin()
                connection = self.store.connect()
                try:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute("UPDATE campaigns SET state='killed' WHERE state NOT IN ('closed','stopped')")
                    self.store.record_event(connection, "admin", "campaigns.killed", {})
                    connection.commit()
                finally:
                    connection.close()
                self._send(200, {"state": "killed"})
                return
            if path == "/v1/llm/plan":
                token = _bearer(self)
                campaign_id = str(body.get("campaign_id", ""))
                self._campaign(token, campaign_id)
                purpose = body.get("purpose")
                if purpose not in {"planning", "sql_analysis"}:
                    raise HarnessError(403, "E_PURPOSE_DENIED", "only planning and sql_analysis are allowed")
                raise HarnessError(503, "E_UPSTREAM_NOT_CONFIGURED", "DeepSeek API is not configured")
            match = re.fullmatch(r"/v1/campaigns/([^/]+)/(start|stop)", path)
            if match:
                token = _bearer(self)
                campaign_id = unquote(match.group(1))
                campaign = self._campaign(token, campaign_id)
                target = "running" if match.group(2) == "start" else "stopped"
                allowed = {"draft", "armed"} if target == "running" else {"draft", "armed", "running"}
                if campaign["state"] not in allowed:
                    raise HarnessError(409, "E_CAMPAIGN_STATE", "invalid campaign transition")
                connection = self.store.connect()
                try:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute("UPDATE campaigns SET state=? WHERE campaign_id=?", (target, campaign_id))
                    self.store.record_event(connection, campaign_id, f"campaign.{target}", {})
                    connection.commit()
                finally:
                    connection.close()
                self._send(200, {"campaign_id": campaign_id, "state": target})
                return
            if path == "/v1/sql/query":
                token = _bearer(self)
                campaign_id = str(body.get("campaign_id", ""))
                self._campaign(token, campaign_id)
                self._rate_limit_sql(campaign_id)
                sql = body.get("sql")
                columns, rows = query_pool(Path(self.server.database_path), sql if isinstance(sql, str) else "")
                connection = self.store.connect()
                try:
                    connection.execute("BEGIN IMMEDIATE")
                    self.store.record_event(connection, campaign_id, "sql.queried", {"sql_sha256": sha256_bytes(str(sql).encode())})
                    connection.commit()
                finally:
                    connection.close()
                self._send(200, {"columns": columns, "rows": rows, "row_count": len(rows)})
                return
            if path == "/v1/modules":
                token = _bearer(self)
                campaign_id = str(body.get("campaign_id", ""))
                self._campaign(token, campaign_id)
                sql = body.get("sql")
                if not isinstance(sql, str):
                    raise HarnessError(400, "E_SQL_REQUIRED", "sql is required")
                self._send(201, self.store.create_module(campaign_id, sql))
                return
            if path == "/v1/batches/freeze":
                token = _bearer(self)
                campaign_id = str(body.get("campaign_id", ""))
                self._campaign(token, campaign_id)
                module_id = str(body.get("module_id", ""))
                item_uids = body.get("item_uids")
                if item_uids is not None and (not isinstance(item_uids, list) or not all(isinstance(uid, str) for uid in item_uids)):
                    raise HarnessError(400, "E_BATCH_ITEMS", "item_uids must be a list of strings")
                self._send(201, self.store.freeze_batch(campaign_id, module_id, item_uids))
                return
            raise HarnessError(404, "E_ROUTE_UNKNOWN", "route not found")
        except HarnessError as error:
            self._send_error(error)
        except Exception:
            self._send_error(HarnessError(500, "E_INTERNAL", "internal harness error"))


def serve(database_path: Path, socket_path: Path, socket_mode: int = 0o660) -> None:
    if not database_path.is_file():
        raise SystemExit(f"database not found: {database_path}")
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        if not socket_path.is_socket():
            raise SystemExit(f"refusing to replace non-socket path: {socket_path}")
        socket_path.unlink()
    server = ThreadingUnixHTTPServer(str(socket_path), HarnessRequestHandler)
    server.database_path = str(database_path.resolve())
    os.chmod(socket_path, socket_mode)
    print(json.dumps({"event": "harness.ready", "socket": str(socket_path), "database": str(database_path.resolve())}))
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
        socket_path.unlink(missing_ok=True)
