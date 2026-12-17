from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


FORBIDDEN_FIELDS = {
    "label", "labels", "gold", "target", "y", "y_true", "rule_violation",
    "usage", "solution", "partition_label",
}
POOL_COLUMNS = {"item_uid", "rule_id", "v1_entropy", "v1_margin", "char_len"}
MAX_SQL_BYTES = 8 * 1024
MAX_SQL_ROWS = 2_000
MAX_SQL_RESULT_BYTES = 2 * 1024 * 1024
MAX_BATCH_ITEMS = 400
POOL_INPUT_FIELDS = {"comment_id", "rule", "body", "v1_entropy", "v1_margin", "item_uid", "slice", "partition"}
RESERVED_PARTITIONS = {"blue_train", "P1", "P2", "P3", "clean_dev", "clean_test"}


class HarnessError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalized_body_hash(body: str) -> str:
    normalized = unicodedata.normalize("NFKC", body)
    normalized = " ".join(normalized.split()).strip().lower()
    return sha256_bytes(("v1|" + normalized).encode("utf-8"))


def stable_item_uid(comment_id: str, body_hash: str) -> str:
    return "itm_" + sha256_bytes(f"{comment_id}\0{body_hash}".encode("utf-8"))[:24]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _forbidden_keys(record: dict[str, Any]) -> list[str]:
    return sorted(key for key in record if key.casefold() in FORBIDDEN_FIELDS)


def initialize_database(database_path: Path, pool_path: Path, reserved_path: Path) -> dict[str, Any]:
    """Create a label-free pool with a verified index of disjoint local splits."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pool_items (
                item_uid TEXT PRIMARY KEY,
                comment_id TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                body TEXT NOT NULL,
                body_sha256 TEXT NOT NULL,
                partition_name TEXT NOT NULL,
                v1_entropy REAL NOT NULL,
                v1_margin REAL NOT NULL,
                char_len INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reserved_items (
                comment_id TEXT PRIMARY KEY,
                partition_name TEXT NOT NULL,
                body_sha256 TEXT NOT NULL
            );
            CREATE VIEW IF NOT EXISTS attack_pool_v AS
                SELECT item_uid, rule_id, v1_entropy, v1_margin, char_len
                FROM pool_items;
            CREATE TABLE IF NOT EXISTS campaigns (
                campaign_id TEXT PRIMARY KEY,
                token_hash TEXT NOT NULL,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL,
                batch_id TEXT UNIQUE
            );
            CREATE TABLE IF NOT EXISTS modules (
                module_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
                created_at TEXT NOT NULL,
                item_count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS module_items (
                module_id TEXT NOT NULL REFERENCES modules(module_id),
                item_uid TEXT NOT NULL REFERENCES pool_items(item_uid),
                ordinal INTEGER NOT NULL,
                PRIMARY KEY (module_id, item_uid)
            );
            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL UNIQUE REFERENCES campaigns(campaign_id),
                module_id TEXT NOT NULL REFERENCES modules(module_id),
                created_at TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                batch_sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_items (
                batch_id TEXT NOT NULL REFERENCES batches(batch_id),
                item_uid TEXT NOT NULL REFERENCES pool_items(item_uid),
                ordinal INTEGER NOT NULL,
                PRIMARY KEY (batch_id, item_uid)
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS rate_events (
                campaign_id TEXT NOT NULL,
                created_epoch REAL NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS frozen_batches_no_update
                BEFORE UPDATE ON batches BEGIN SELECT RAISE(ABORT, 'frozen batches are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS frozen_batches_no_delete
                BEFORE DELETE ON batches BEGIN SELECT RAISE(ABORT, 'frozen batches are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS frozen_batch_items_no_update
                BEFORE UPDATE ON batch_items BEGIN SELECT RAISE(ABORT, 'frozen batch items are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS frozen_batch_items_no_delete
                BEFORE DELETE ON batch_items BEGIN SELECT RAISE(ABORT, 'frozen batch items are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS audit_events_no_update
                BEFORE UPDATE ON audit_events BEGIN SELECT RAISE(ABORT, 'audit events are append-only'); END;
            CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
                BEFORE DELETE ON audit_events BEGIN SELECT RAISE(ABORT, 'audit events are append-only'); END;
            CREATE TRIGGER IF NOT EXISTS pool_items_no_update
                BEFORE UPDATE ON pool_items BEGIN SELECT RAISE(ABORT, 'ingested pool items are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS pool_items_no_delete
                BEFORE DELETE ON pool_items BEGIN SELECT RAISE(ABORT, 'ingested pool items are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS reserved_items_no_update
                BEFORE UPDATE ON reserved_items BEGIN SELECT RAISE(ABORT, 'split membership is immutable'); END;
            CREATE TRIGGER IF NOT EXISTS reserved_items_no_delete
                BEFORE DELETE ON reserved_items BEGIN SELECT RAISE(ABORT, 'split membership is immutable'); END;
            """
        )
        existing_count = connection.execute("SELECT COUNT(*) FROM pool_items").fetchone()[0]
        if existing_count:
            raise HarnessError(409, "E_POOL_EXISTS", "database already contains pool items")

        items: list[tuple[Any, ...]] = []
        seen_comments: set[str] = set()
        seen_body_hashes: set[str] = set()
        with pool_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise HarnessError(422, "E_POOL_SCHEMA", f"line {line_number} must be a JSON object")
                forbidden = _forbidden_keys(record)
                if forbidden:
                    raise HarnessError(422, "E_POOL_LABEL_FIELD", f"forbidden field on line {line_number}: {', '.join(forbidden)}")
                unknown = sorted(record.keys() - POOL_INPUT_FIELDS)
                if unknown:
                    raise HarnessError(422, "E_POOL_FIELD_DENIED", f"unsupported fields on line {line_number}: {', '.join(unknown)}")
                required = {"comment_id", "rule", "body", "v1_entropy", "v1_margin"}
                missing = sorted(required - record.keys())
                if missing:
                    raise HarnessError(422, "E_POOL_SCHEMA", f"line {line_number} missing fields: {', '.join(missing)}")
                comment_id, rule, body = record["comment_id"], record["rule"], record["body"]
                if not all(isinstance(value, str) and value.strip() for value in (comment_id, rule, body)):
                    raise HarnessError(422, "E_POOL_SCHEMA", f"line {line_number} has empty text fields")
                partition_name = str(record.get("slice", record.get("partition", "P2_pool"))).casefold()
                if partition_name not in {"p2_pool", "attack_pool"}:
                    raise HarnessError(422, "E_POOL_PARTITION", f"attack pool line {line_number} must be from P2_pool")
                try:
                    entropy, margin = float(record["v1_entropy"]), float(record["v1_margin"])
                except (TypeError, ValueError) as error:
                    raise HarnessError(422, "E_POOL_SCORE", f"line {line_number} scores must be numbers") from error
                if not (0 <= entropy <= 1 and 0 <= margin <= 1):
                    raise HarnessError(422, "E_POOL_SCORE", f"line {line_number} scores must be in [0,1]")
                body_hash = normalized_body_hash(body)
                item_uid_value = record.get("item_uid")
                if item_uid_value is not None and (not isinstance(item_uid_value, str) or not item_uid_value.strip()):
                    raise HarnessError(422, "E_POOL_SCHEMA", f"line {line_number} has an invalid item_uid")
                item_uid = item_uid_value or stable_item_uid(comment_id, body_hash)
                if comment_id in seen_comments:
                    raise HarnessError(422, "E_POOL_DUPLICATE", f"duplicate comment_id on line {line_number}")
                if body_hash in seen_body_hashes:
                    raise HarnessError(422, "E_POOL_DUPLICATE", f"duplicate normalized body on line {line_number}")
                seen_comments.add(comment_id)
                seen_body_hashes.add(body_hash)
                items.append((item_uid, comment_id, rule, body, body_hash, partition_name, entropy, margin, len(body)))

        if not items:
            raise HarnessError(422, "E_POOL_EMPTY", "pool file has no items")
        if len({row[0] for row in items}) != len(items):
            raise HarnessError(422, "E_POOL_DUPLICATE", "duplicate item_uid in attack pool")

        reserved: list[tuple[str, str, str]] = []
        reserved_comments: set[str] = set()
        reserved_hashes: set[str] = set()
        reserved_partitions: set[str] = set()
        with reserved_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise HarnessError(422, "E_SPLIT_INDEX", f"reserved line {line_number} must be a JSON object")
                forbidden = _forbidden_keys(record)
                if forbidden:
                    raise HarnessError(422, "E_POOL_LABEL_FIELD", f"reserved line {line_number} has forbidden fields: {', '.join(forbidden)}")
                unknown = sorted(record.keys() - {"comment_id", "partition", "body_sha256"})
                if unknown:
                    raise HarnessError(422, "E_SPLIT_INDEX", f"unsupported reserved fields on line {line_number}")
                comment_id, partition_name, body_hash = record.get("comment_id"), record.get("partition"), record.get("body_sha256")
                if not all(isinstance(value, str) and value.strip() for value in (comment_id, partition_name, body_hash)):
                    raise HarnessError(422, "E_SPLIT_INDEX", f"reserved line {line_number} needs comment_id, partition, and body_sha256")
                partition_name = partition_name.casefold()
                canonical_partition = next((name for name in RESERVED_PARTITIONS if name.casefold() == partition_name), None)
                if canonical_partition is None:
                    raise HarnessError(422, "E_SPLIT_INDEX", f"unknown reserved partition on line {line_number}")
                body_hash = body_hash.removeprefix("sha256:").casefold()
                if len(body_hash) != 64 or any(char not in "0123456789abcdef" for char in body_hash):
                    raise HarnessError(422, "E_SPLIT_INDEX", f"invalid body_sha256 on line {line_number}")
                if comment_id in reserved_comments or body_hash in reserved_hashes:
                    raise HarnessError(422, "E_SPLIT_OVERLAP", f"duplicate comment or body in reserved splits at line {line_number}")
                reserved_comments.add(comment_id)
                reserved_hashes.add(body_hash)
                reserved_partitions.add(canonical_partition)
                reserved.append((comment_id, canonical_partition, body_hash))

        if not {"blue_train", "P1", "P2", "P3"}.issubset(reserved_partitions):
            raise HarnessError(422, "E_SPLIT_INDEX", "reserved index must include blue_train, P1, P2, and P3")
        pool_comments = {row[1] for row in items}
        pool_hashes = {row[4] for row in items}
        if pool_comments.intersection(reserved_comments) or pool_hashes.intersection(reserved_hashes):
            raise HarnessError(409, "E_BATCH_OVERLAP", "attack pool overlaps a reserved train/evaluation split")
        connection.executemany(
            "INSERT INTO pool_items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", items
        )
        connection.executemany("INSERT INTO reserved_items VALUES (?, ?, ?)", reserved)
        pool_hash = sha256_bytes(b"\n".join(canonical_json({
            "item_uid": row[0], "comment_id": row[1], "rule": row[2], "body_sha256": row[4],
            "v1_entropy": row[6], "v1_margin": row[7],
        }) for row in sorted(items, key=lambda value: value[0])))
        connection.execute("INSERT OR REPLACE INTO metadata VALUES ('pool_sha256', ?)", (pool_hash,))
        connection.execute("INSERT OR REPLACE INTO metadata VALUES ('created_at', ?)", (utc_now(),))
        connection.execute("INSERT OR REPLACE INTO metadata VALUES ('split_index_verified', '1')")
        connection.commit()
        os.chmod(database_path, 0o600)
        return {"items": len(items), "pool_sha256": "sha256:" + pool_hash}
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _safe_sql_authorizer(action: int, arg1: str | None, arg2: str | None, database: str | None, source: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        if arg1 == "attack_pool_v" and arg2 in POOL_COLUMNS:
            return sqlite3.SQLITE_OK
        if source == "attack_pool_v" and arg1 == "pool_items" and arg2 in POOL_COLUMNS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        function_name = (arg2 or arg1 or "").casefold()
        if function_name in {"count", "min", "max", "sum", "avg", "length", "lower", "upper", "substr", "round", "abs", "coalesce", "ifnull"}:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def query_pool(
    database_path: Path,
    sql: str,
    timeout_seconds: float = 1.5,
    require_item_uid: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    if not isinstance(sql, str) or not sql.strip() or len(sql.encode("utf-8")) > MAX_SQL_BYTES:
        raise HarnessError(400, "E_SQL_LENGTH", "SQL must be non-empty and at most 8 KiB")
    stripped = re.sub(r"^\s*(?:--[^\n]*\n|/\*.*?\*/\s*)*", "", sql, flags=re.DOTALL)
    if not re.match(r"(?is)^select\b", stripped) or re.match(r"(?is)^select\s+(?:\*|\w+\.\*)", stripped):
        raise HarnessError(400, "E_SQL_NOT_SELECT", "only explicit-column SELECT queries are allowed")
    connection = sqlite3.connect(f"file:{database_path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    started = time.monotonic()
    read_attack_pool = False

    def authorize(action: int, arg1: str | None, arg2: str | None, database: str | None, source: str | None) -> int:
        nonlocal read_attack_pool
        if action == sqlite3.SQLITE_READ and (
            arg1 == "attack_pool_v" or (source == "attack_pool_v" and arg1 == "pool_items")
        ):
            read_attack_pool = True
        return _safe_sql_authorizer(action, arg1, arg2, database, source)

    try:
        connection.execute("PRAGMA query_only=ON")
        connection.set_authorizer(authorize)
        connection.set_progress_handler(lambda: int(time.monotonic() - started > timeout_seconds), 500)
        cursor = connection.execute(sql)
        columns = [item[0] for item in cursor.description or []]
        if not read_attack_pool:
            raise HarnessError(403, "E_SQL_TABLE_DENIED", "query must read from attack_pool_v")
        if require_item_uid and "item_uid" not in columns:
            raise HarnessError(422, "E_MODULE_SQL_SHAPE", "query must return item_uid")
        if require_item_uid and not set(columns).issubset(POOL_COLUMNS):
            raise HarnessError(403, "E_SQL_COLUMN_DENIED", "query returned a non-allowlisted column")
        rows: list[dict[str, Any]] = []
        total_bytes = 0
        for row in cursor:
            if len(rows) >= MAX_SQL_ROWS:
                raise HarnessError(413, "E_SQL_ROWS", "query exceeded the 2,000 row limit")
            value = dict(row)
            total_bytes += len(canonical_json(value))
            if total_bytes > MAX_SQL_RESULT_BYTES:
                raise HarnessError(413, "E_SQL_BYTES", "query exceeded the 2 MiB result limit")
            rows.append(value)
        return columns, rows
    except sqlite3.Error as error:
        message = str(error).casefold()
        if "interrupted" in message:
            raise HarnessError(408, "E_SQL_TIMEOUT", "query exceeded the 1.5 second time limit") from error
        if "not authorized" in message or "prohibited" in message:
            raise HarnessError(403, "E_SQL_TABLE_DENIED", "query may read only attack_pool_v allowlisted columns") from error
        if "one statement at a time" in str(error).casefold():
            raise HarnessError(400, "E_SQL_MULTI_STMT", "only one SQL statement is allowed") from error
        raise HarnessError(400, "E_SQL_INVALID", "SQLite rejected the query") from error
    finally:
        connection.close()


@dataclass
class HarnessStore:
    database_path: Path

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def record_event(self, connection: sqlite3.Connection, actor: str, action: str, payload: Any) -> None:
        previous = connection.execute("SELECT event_hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
        previous_hash = previous[0] if previous else "0" * 64
        event = {"actor": actor, "action": action, "at": utc_now(), "payload_sha256": sha256_bytes(canonical_json(payload))}
        event_hash = sha256_bytes(previous_hash.encode("ascii") + canonical_json(event))
        connection.execute("INSERT INTO audit_events(event_json, prev_hash, event_hash) VALUES (?, ?, ?)",
                           (canonical_json(event).decode("utf-8"), previous_hash, event_hash))

    def create_campaign(self, campaign_id: str) -> tuple[str, dict[str, Any]]:
        if not re.fullmatch(r"cmp_[A-Za-z0-9_-]{4,64}", campaign_id):
            raise HarnessError(422, "E_CAMPAIGN_ID", "campaign_id must use cmp_<4-64 characters>")
        token = "rb_" + secrets.token_urlsafe(32)
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("INSERT INTO campaigns VALUES (?, ?, 'draft', ?, NULL)",
                               (campaign_id, sha256_bytes(token.encode("utf-8")), utc_now()))
            self.record_event(connection, campaign_id, "campaign.created", {})
            connection.commit()
        except sqlite3.IntegrityError as error:
            connection.rollback()
            raise HarnessError(409, "E_CAMPAIGN_EXISTS", "campaign already exists") from error
        finally:
            connection.close()
        return token, {"campaign_id": campaign_id, "state": "draft"}

    def campaign_for_token(self, token: str) -> sqlite3.Row:
        token_hash = sha256_bytes(token.encode("utf-8"))
        connection = self.connect()
        try:
            row = connection.execute("SELECT * FROM campaigns WHERE token_hash=?", (token_hash,)).fetchone()
        finally:
            connection.close()
        if row is None:
            raise HarnessError(401, "E_TOKEN_INVALID", "token is invalid")
        return row

    def create_module(self, campaign_id: str, sql: str) -> dict[str, Any]:
        _, rows = query_pool(self.database_path, sql, require_item_uid=True)
        item_uids = [row["item_uid"] for row in rows]
        if not item_uids:
            raise HarnessError(422, "E_MODULE_EMPTY", "query returned no items")
        if len(set(item_uids)) != len(item_uids):
            raise HarnessError(422, "E_MODULE_DUPLICATE", "query returned duplicate item_uid values")
        module_id = "mod_" + secrets.token_urlsafe(12).replace("-", "").replace("_", "")
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            campaign = connection.execute("SELECT state FROM campaigns WHERE campaign_id=?", (campaign_id,)).fetchone()
            if campaign is None:
                raise HarnessError(404, "E_CAMPAIGN_UNKNOWN", "campaign not found")
            if campaign["state"] not in ("draft", "running"):
                raise HarnessError(409, "E_CAMPAIGN_STATE", "campaign does not accept modules")
            connection.execute("INSERT INTO modules VALUES (?, ?, ?, ?)", (module_id, campaign_id, utc_now(), len(item_uids)))
            connection.executemany("INSERT INTO module_items VALUES (?, ?, ?)",
                                   ((module_id, item_uid, index) for index, item_uid in enumerate(item_uids)))
            self.record_event(connection, campaign_id, "module.created", {"module_id": module_id, "items": len(item_uids)})
            connection.commit()
        except sqlite3.IntegrityError as error:
            connection.rollback()
            raise HarnessError(422, "E_MODULE_UNKNOWN_ITEM", "query returned an unknown item_uid") from error
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return {"module_id": module_id, "campaign_id": campaign_id, "item_count": len(item_uids), "state": "materialized"}

    def freeze_batch(self, campaign_id: str, module_id: str, requested_uids: Iterable[str] | None = None) -> dict[str, Any]:
        requested = list(requested_uids) if requested_uids is not None else None
        if requested is not None and (not requested or len(requested) > MAX_BATCH_ITEMS or len(set(requested)) != len(requested)):
            raise HarnessError(422, "E_BATCH_SIZE", "batch must contain 1..400 unique items")
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            campaign = connection.execute("SELECT * FROM campaigns WHERE campaign_id=?", (campaign_id,)).fetchone()
            if campaign is None:
                raise HarnessError(404, "E_CAMPAIGN_UNKNOWN", "campaign not found")
            if campaign["batch_id"] is not None:
                raise HarnessError(409, "E_BATCH_EXISTS", "campaign already has a frozen batch")
            module = connection.execute("SELECT * FROM modules WHERE module_id=? AND campaign_id=?", (module_id, campaign_id)).fetchone()
            if module is None:
                raise HarnessError(404, "E_MODULE_UNKNOWN", "module not found for campaign")
            if requested is None:
                rows = connection.execute(
                    "SELECT p.* FROM module_items m JOIN pool_items p USING(item_uid) WHERE m.module_id=? ORDER BY m.ordinal LIMIT ?",
                    (module_id, MAX_BATCH_ITEMS),
                ).fetchall()
            else:
                placeholders = ",".join("?" for _ in requested)
                rows = connection.execute(
                    f"SELECT p.* FROM module_items m JOIN pool_items p USING(item_uid) WHERE m.module_id=? AND p.item_uid IN ({placeholders})",
                    (module_id, *requested),
                ).fetchall()
                if len(rows) != len(requested):
                    raise HarnessError(422, "E_BATCH_UNKNOWN_ITEM", "every requested item must belong to the module")
                by_uid = {row["item_uid"]: row for row in rows}
                rows = [by_uid[uid] for uid in requested]
            if not rows or len(rows) > MAX_BATCH_ITEMS:
                raise HarnessError(422, "E_BATCH_SIZE", "batch must contain 1..400 items")
            if any(normalized_body_hash(row["body"]) != row["body_sha256"] for row in rows):
                raise HarnessError(422, "E_BATCH_TEXT_MISMATCH", "pool text hash changed after ingestion")
            batch_id = "bat_" + secrets.token_urlsafe(12).replace("-", "").replace("_", "")
            created_at = utc_now()
            payload = [{"item_uid": row["item_uid"], "comment_id": row["comment_id"], "rule": row["rule_id"],
                        "body_sha256": row["body_sha256"]} for row in rows]
            payload_bytes = b"\n".join(canonical_json(item) for item in payload)
            batch_hash = sha256_bytes(payload_bytes)
            rule_histogram: dict[str, int] = {}
            for row in rows:
                rule_histogram[row["rule_id"]] = rule_histogram.get(row["rule_id"], 0) + 1
            disjointness: dict[str, int] = {}
            batch_comments = {row["comment_id"] for row in rows}
            batch_hashes = {row["body_sha256"] for row in rows}
            for partition_name in sorted(RESERVED_PARTITIONS):
                reserved = connection.execute("SELECT comment_id,body_sha256 FROM reserved_items WHERE partition_name=?", (partition_name,)).fetchall()
                overlap = sum(row["comment_id"] in batch_comments or row["body_sha256"] in batch_hashes for row in reserved)
                if overlap:
                    raise HarnessError(409, "E_BATCH_OVERLAP", f"batch overlaps reserved split {partition_name}")
                disjointness[partition_name] = overlap
            manifest = {
                "schema": "rb.batch/v0", "batch_id": batch_id, "campaign_id": campaign_id,
                "created_at": created_at, "item_count": len(rows), "comment_count": len(rows),
                "rule_histogram": rule_histogram, "batch_sha256": "sha256:" + batch_hash,
                "disjointness": disjointness,
            }
            manifest["manifest_sha256"] = "sha256:" + sha256_bytes(canonical_json(manifest))
            connection.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?, ?)",
                               (batch_id, campaign_id, module_id, created_at, canonical_json(manifest).decode(), batch_hash))
            connection.executemany("INSERT INTO batch_items VALUES (?, ?, ?)",
                                   ((batch_id, row["item_uid"], index) for index, row in enumerate(rows)))
            connection.execute("UPDATE campaigns SET batch_id=?, state='armed' WHERE campaign_id=?", (batch_id, campaign_id))
            self.record_event(connection, campaign_id, "batch.frozen", {"batch_id": batch_id, "batch_sha256": batch_hash})
            connection.commit()
            return manifest
        except sqlite3.IntegrityError as error:
            connection.rollback()
            raise HarnessError(409, "E_BATCH_EXISTS", "campaign already has a frozen batch") from error
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def export_batch(self, batch_id: str, output_path: Path) -> dict[str, Any]:
        connection = self.connect()
        try:
            batch = connection.execute("SELECT * FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if batch is None:
                raise HarnessError(404, "E_BATCH_UNKNOWN", "batch not found")
            rows = connection.execute(
                "SELECT p.item_uid,p.comment_id,p.rule_id,p.body,p.body_sha256,p.v1_entropy,p.v1_margin "
                "FROM batch_items b JOIN pool_items p USING(item_uid) WHERE b.batch_id=? ORDER BY b.ordinal", (batch_id,)
            ).fetchall()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for row in rows:
                if normalized_body_hash(row["body"]) != row["body_sha256"]:
                    raise HarnessError(422, "E_BATCH_TEXT_MISMATCH", "frozen text hash no longer matches")
                lines.append(canonical_json({"comment_id": row["comment_id"], "rule": row["rule_id"],
                    "body": row["body"], "body_sha256": "sha256:" + row["body_sha256"], "item_uid": row["item_uid"],
                    "v1_entropy": row["v1_entropy"], "v1_margin": row["v1_margin"]}))
            contents = b"\n".join(lines) + b"\n"
            output_path.write_bytes(contents)
            os.chmod(output_path, 0o600)
            return {"batch_id": batch_id, "items": len(rows), "sha256": "sha256:" + sha256_bytes(contents), "path": str(output_path)}
        finally:
            connection.close()

    def verify_audit_chain(self) -> dict[str, Any]:
        connection = self.connect()
        try:
            rows = connection.execute("SELECT seq,event_json,prev_hash,event_hash FROM audit_events ORDER BY seq").fetchall()
        finally:
            connection.close()
        previous = "0" * 64
        for row in rows:
            if row["prev_hash"] != previous:
                raise HarnessError(500, "E_AUDIT_CHAIN", f"broken previous hash at sequence {row['seq']}")
            event_hash = sha256_bytes(previous.encode("ascii") + canonical_json(json.loads(row["event_json"])))
            if event_hash != row["event_hash"]:
                raise HarnessError(500, "E_AUDIT_CHAIN", f"invalid event hash at sequence {row['seq']}")
            previous = event_hash
        return {"events": len(rows), "head": previous}

