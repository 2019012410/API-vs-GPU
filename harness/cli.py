from __future__ import annotations

import argparse
import json
import os
import secrets
import sqlite3
import sys
from pathlib import Path

from .core import HarnessError, HarnessStore, initialize_database, sha256_bytes
from .replay import build_replay_bundle
from .server import serve


def _write_secret(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        output.write(value + "\n")


def _admin_token(database_path: Path, output_path: Path) -> None:
    token = "rb_admin_" + secrets.token_urlsafe(32)
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES ('admin_token_hash',?)",
                           (sha256_bytes(token.encode("utf-8")),))
        connection.commit()
    finally:
        connection.close()
    _write_secret(output_path, token)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m harness.cli", description="Local red/blue experiment harness")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init-db", help="create a label-free SQL pool from JSONL")
    init.add_argument("--pool", type=Path, required=True)
    init.add_argument("--reserved", type=Path, required=True)
    init.add_argument("--db", type=Path, required=True)
    init.add_argument("--admin-token-file", type=Path, required=True)

    start = commands.add_parser("serve", help="serve the red-team API over a Unix socket")
    start.add_argument("--db", type=Path, required=True)
    start.add_argument("--socket", type=Path, required=True)
    start.add_argument("--socket-mode", default="0660")

    campaign = commands.add_parser("create-campaign", help="create a campaign and write its bearer token")
    campaign.add_argument("--db", type=Path, required=True)
    campaign.add_argument("--id", required=True)
    campaign.add_argument("--token-file", type=Path, required=True)

    export = commands.add_parser("export-batch", help="export frozen batch input for the Kaggle blue team")
    export.add_argument("--db", type=Path, required=True)
    export.add_argument("--batch", required=True)
    export.add_argument("--out", type=Path, required=True)

    verify = commands.add_parser("verify-audit", help="verify the append-only audit hash chain")
    verify.add_argument("--db", type=Path, required=True)

    replay = commands.add_parser("build-replay", help="join Kaggle decisions with local comments and labels")
    replay.add_argument("--result", type=Path, required=True)
    replay.add_argument("--comments", type=Path, required=True)
    replay.add_argument("--labels", type=Path, required=True)
    replay.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "init-db":
            result = initialize_database(args.db, args.pool, args.reserved)
            _admin_token(args.db, args.admin_token_file)
            print(json.dumps({**result, "admin_token_file": str(args.admin_token_file)}, ensure_ascii=False))
        elif args.command == "serve":
            serve(args.db, args.socket, int(args.socket_mode, 8))
        elif args.command == "create-campaign":
            token, campaign = HarnessStore(args.db).create_campaign(args.id)
            _write_secret(args.token_file, token)
            print(json.dumps({**campaign, "token_file": str(args.token_file)}, ensure_ascii=False))
        elif args.command == "export-batch":
            print(json.dumps(HarnessStore(args.db).export_batch(args.batch, args.out), ensure_ascii=False))
        elif args.command == "verify-audit":
            print(json.dumps(HarnessStore(args.db).verify_audit_chain(), ensure_ascii=False))
        elif args.command == "build-replay":
            print(json.dumps(build_replay_bundle(args.result, args.comments, args.labels, args.out), ensure_ascii=False))
        return 0
    except HarnessError as error:
        print(json.dumps({"error": {"code": error.code, "message": error.message}}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
