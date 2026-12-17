from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from .core import HarnessError, canonical_json, normalized_body_hash, sha256_bytes


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise HarnessError(422, "E_REPLAY_JSONL", f"invalid JSON in {path.name} line {line_number}") from error
            if not isinstance(record, dict):
                raise HarnessError(422, "E_REPLAY_SCHEMA", f"{path.name} line {line_number} must be an object")
            records.append(record)
    return records


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity_records(path: Path, kind: str) -> dict[tuple[str, str], dict[str, Any]]:
    records = _read_records(path)
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        comment_id = record.get("comment_id")
        body_hash = record.get("body_sha256")
        if not isinstance(comment_id, str) or not isinstance(body_hash, str):
            raise HarnessError(422, "E_REPLAY_IDENTITY", f"{kind} row {index} needs comment_id and body_sha256")
        identity = (comment_id, body_hash.removeprefix("sha256:"))
        if identity in result:
            raise HarnessError(422, "E_REPLAY_DUPLICATE", f"duplicate {kind} identity at row {index}")
        result[identity] = record
    return result


def _verified_result_files(result_path: Path) -> dict[str, Path]:
    if not (result_path / "COMPLETE").is_file():
        raise HarnessError(422, "E_RESULT_INCOMPLETE", "Kaggle result directory has no COMPLETE marker")
    manifest_path = result_path / "manifest_out.json"
    hashes_path = result_path / "hashes.sha256"
    if not manifest_path.is_file() or not hashes_path.is_file():
        raise HarnessError(422, "E_RESULT_INCOMPLETE", "result needs manifest_out.json and hashes.sha256")
    root = result_path.resolve()
    verified: dict[str, Path] = {}
    for line in hashes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, separator, name = line.partition("  ")
        if not separator:
            digest, separator, name = line.partition(" *")
        if not separator or len(digest) != 64 or any(char not in "0123456789abcdefABCDEF" for char in digest):
            raise HarnessError(422, "E_RESULT_HASHES", "hashes.sha256 must use sha256sum format")
        relative = PurePosixPath(name.strip())
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise HarnessError(422, "E_RESULT_PATH", "result contains a non-relative artifact path")
        normalized = relative.as_posix()
        lowered = normalized.casefold()
        if any(term in lowered for term in ("label", "solution", "gold")):
            raise HarnessError(422, "E_RESULT_LABEL_FILE", "result bundle contains a labels/solution artifact")
        if normalized in {"hashes.sha256", "COMPLETE"}:
            continue
        source = result_path.joinpath(*relative.parts)
        resolved = source.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise HarnessError(422, "E_RESULT_PATH", "result artifact resolves outside its directory")
        if _sha256_file(source).casefold() != digest.casefold():
            raise HarnessError(422, "E_RESULT_HASH", f"hash mismatch for {normalized}")
        verified[normalized] = source
    if "manifest_out.json" not in verified:
        raise HarnessError(422, "E_RESULT_HASH", "manifest_out.json is not covered by hashes.sha256")
    return verified


def build_replay_bundle(
    result_path: Path,
    comments_path: Path,
    labels_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Enrich verified decisions with local comment text and labels for offline replay."""
    result_path = result_path.resolve()
    output_path = output_path.resolve()
    if output_path == result_path or result_path in output_path.parents:
        raise HarnessError(422, "E_REPLAY_OUTPUT", "output must be separate from the Kaggle result directory")
    if output_path.exists():
        raise HarnessError(409, "E_REPLAY_OUTPUT_EXISTS", "output directory already exists")

    verified_files = _verified_result_files(result_path)
    decisions_paths = sorted(
        path for name, path in verified_files.items()
        if name.startswith("decisions/") and name.endswith(".jsonl")
    )
    if not decisions_paths:
        raise HarnessError(422, "E_RESULT_DECISIONS", "result needs hashed decisions/*.jsonl files")

    comments = _identity_records(comments_path, "comment")
    labels = _identity_records(labels_path, "label")
    for identity, record in comments.items():
        body = record.get("body")
        if not isinstance(body, str) or normalized_body_hash(body) != identity[1]:
            raise HarnessError(422, "E_REPLAY_TEXT_HASH", f"comment text hash mismatch for {identity[0]}")
    for identity, record in labels.items():
        if type(record.get("y")) is not int or record["y"] not in (0, 1):
            raise HarnessError(422, "E_REPLAY_LABEL", f"local label for {identity[0]} must be 0 or 1")

    replay_rows: list[dict[str, Any]] = []
    seen_decisions: set[tuple[str, str, str]] = set()
    for decisions_path in decisions_paths:
        for source_index, decision in enumerate(_read_records(decisions_path)):
            forbidden = {"label", "labels", "gold", "target", "y", "y_true", "rule_violation", "usage"}
            if any(key.casefold() in forbidden for key in decision):
                raise HarnessError(422, "E_OBS_LABEL_FIELD", f"decision in {decisions_path.name} contains a label field")
            comment_id = decision.get("comment_id")
            body_hash = decision.get("body_sha256")
            model_version = decision.get("model_version")
            if not all(isinstance(value, str) and value for value in (comment_id, body_hash, model_version)):
                raise HarnessError(422, "E_REPLAY_IDENTITY", f"decision in {decisions_path.name} needs comment_id, body_sha256, and model_version")
            identity = (comment_id, body_hash.removeprefix("sha256:"))
            comment = comments.get(identity)
            if comment is None:
                raise HarnessError(422, "E_REPLAY_COMMENT_UNKNOWN", f"decision has no local comment match for {comment_id}")
            decision_key = (identity[0], identity[1], model_version)
            if decision_key in seen_decisions:
                raise HarnessError(422, "E_REPLAY_DUPLICATE", f"duplicate model decision for {comment_id} / {model_version}")
            seen_decisions.add(decision_key)
            row = dict(decision)
            # Kaggle decisions carry no seq; preserve their file order so a raw
            # result still replays the frozen batch in selection order.
            if row.get("seq") is None:
                row["seq"] = source_index
            row["schema"] = "rb.replay/v0"
            row["body"] = comment["body"]
            row["body_sha256"] = "sha256:" + identity[1]
            row["phase"] = comment.get("phase", comment.get("slice", row.get("phase", row.get("slice"))))
            row["rule"] = comment.get("rule", row.get("rule"))
            label = labels.get(identity)
            if label is not None:
                row["label"] = label["y"]
            replay_rows.append(row)

    if not replay_rows:
        raise HarnessError(422, "E_REPLAY_EMPTY", "no decisions were found")
    def replay_order(row: dict[str, Any]) -> tuple[int, str, str]:
        order_value = row.get("seq", row.get("t_ms", 0))
        try:
            order = int(order_value or 0)
        except (TypeError, ValueError):
            order = 0
        return order, row["comment_id"], row["model_version"]

    replay_rows.sort(key=replay_order)
    replay_bytes = b"\n".join(canonical_json(row) for row in replay_rows) + b"\n"

    try:
        manifest = json.loads((result_path / "manifest_out.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise HarnessError(422, "E_RESULT_MANIFEST", "manifest_out.json is invalid JSON") from error
    if not isinstance(manifest, dict):
        raise HarnessError(422, "E_RESULT_MANIFEST", "manifest_out.json must be a JSON object")
    manifest["replay_sha256"] = "sha256:" + sha256_bytes(replay_bytes)
    manifest["replay_decisions"] = len(replay_rows)
    manifest_bytes = canonical_json(manifest) + b"\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.tmp-", dir=output_path.parent))
    try:
        for relative, source in verified_files.items():
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        (staging / "replay.jsonl").write_bytes(replay_bytes)
        (staging / "manifest_out.json").write_bytes(manifest_bytes)

        output_hashes = []
        for path in sorted(path for path in staging.rglob("*") if path.is_file()):
            relative = path.relative_to(staging).as_posix()
            output_hashes.append(f"{_sha256_file(path)}  {relative}")
        (staging / "hashes.sha256").write_text("\n".join(output_hashes) + "\n", encoding="utf-8")
        (staging / "COMPLETE").write_text("status=complete\n", encoding="utf-8")
        staging.rename(output_path)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "run_id": manifest.get("run_id"),
        "replay_decisions": len(replay_rows),
        "replay_sha256": "sha256:" + sha256_bytes(replay_bytes),
        "verified_input_files": len(verified_files),
        "output": str(output_path),
    }
