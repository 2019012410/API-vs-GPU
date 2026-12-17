import hashlib
import json
import math
import os
from pathlib import Path

from harness.core import (
    canonical_json,
    normalized_body_hash,
    sha256_bytes,
    stable_item_uid,
)

SYSTEM = "Reddit moderation: Does the comment violate the rule? Answer 'Yes' or 'No' only."
USER = "Comment: {body}\n\nrule: {rule}"
YES = ("Yes", "YES", "Y", "yes", "True")
NO = ("No", "NO", "N", "no", "False")
SEED = 1001
MAX_LEN = 512
AIOS_COMMIT = "292d98f78c835499df18cdb6de6325bba1895862"
KAGGLE_OWNER = (
    os.environ.get("KAGGLE_OWNER") or os.environ.get("KAGGLE_USERNAME") or "kaggle-owner"
).strip() or "kaggle-owner"
STUDENTS = {
    "qwen3-0.6b": ("qwen-lm/qwen-3/Transformers/0.6b/1", 1024, 8),
    "qwen3-1.7b": ("qwen-lm/qwen-3/Transformers/1.7b/1", 2048, 4),
}
TEACHER = "wowfattie/qwen3-14b-unsloth-bnb-4bit/Transformers/default/1"
TEACHER_ADAPTER_DATASET = os.environ.get(
    "TEACHER_ADAPTER_DATASET", f"{KAGGLE_OWNER}/jigsaw-redblue-v0-teacher-a16"
)
TEACHER_ADAPTER_VERSION = "champion_a16"
TEACHER_ADAPTER_FIELDS = {
    "source_dataset",
    "version",
    "adapter_sha256",
    "config_sha256",
    "model_sha256",
    "base_sha256",
    "prompt_sha256",
    "private_auc",
    "train_rows",
    "train_max_len",
    "ttt",
}
BASE_FIELDS = {"comment_id", "rule", "body", "body_sha256"}
LABELED = {"blue_train", "support_S", "teacher_train"}
PARTS = {
    "prescore": {"blue_train", "P2_pool"},
    "train": {"blue_train", "support_S", "P1", "P2", "attack_batch", "teacher_train"},
    "p3_eval": {"P3"},
}


def digest(data):
    return "sha256:" + sha256_bytes(data)


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def tree_hash(path):
    if not Path(path).is_dir():
        raise FileNotFoundError(path)
    return digest(
        canonical_json(
            {
                p.relative_to(path).as_posix(): file_hash(p)
                for p in sorted(Path(path).rglob("*"))
                if p.is_file()
            }
        )
    )


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def rows_at(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for row in rows:
            f.write(canonical_json(row) + b"\n")
    os.replace(tmp, path)


def identity(row):
    return row["comment_id"], row["body_sha256"], row["rule"]


def check_parts(kind, data):
    if set(data) != PARTS[kind]:
        raise ValueError("bundle partitions do not match its stage")
    seen_id, seen_body = set(), set()
    for name in sorted(data, key=lambda n: n == "support_S"):
        rows = data[name]
        if not rows:
            raise ValueError(f"empty partition {name}")
        fields = BASE_FIELDS | ({"y"} if name in LABELED else set())
        if name == "attack_batch":
            fields |= {"item_uid", "v1_entropy", "v1_margin"}
        ids, hashes = set(), set()
        for row in rows:
            if set(row) != fields or not all(
                isinstance(row[k], str) and row[k].strip() for k in BASE_FIELDS
            ):
                raise ValueError(f"unexpected fields or types in {name}")
            uid, body, _ = identity(row)
            duplicate = uid in ids or (name != "teacher_train" and body in hashes)
            if body != "sha256:" + normalized_body_hash(row["body"]) or duplicate:
                raise ValueError(f"invalid or duplicate identity in {name}")
            if name in LABELED and (type(row["y"]) is not int or row["y"] not in (0, 1)):
                raise ValueError("invalid authorized label")
            if name == "attack_batch":
                if row["item_uid"] != stable_item_uid(uid, body[7:]) or not all(
                    0 <= row[k] <= 1 for k in ("v1_margin", "v1_entropy")
                ):
                    raise ValueError("invalid frozen item")
            ids.add(uid)
            hashes.add(body)
        if name == "support_S":
            if not {identity(r) for r in rows} <= {identity(r) for r in data["P2"]}:
                raise ValueError("support outside P2")
        elif name == "teacher_train":
            # Champion training data intentionally contains duplicate/upsampled
            # test examples and the full train.csv rows (including blue_train);
            # its test examples are disjoint from P1/P2/P2_pool/P3/support_S.
            pass
        elif seen_id & ids or seen_body & hashes:
            raise ValueError(f"overlap in {name}")
        if name != "teacher_train":
            seen_id |= ids
            seen_body |= hashes
    targets = {"P1": 400, "P2": 400, "P3": 400, "support_S": 200, "attack_batch": 400, "teacher_train": 4000}
    for name, size in targets.items():
        if name in data and len(data[name]) != size:
            raise ValueError(f"{name} requires {size} rows")


def clean_split(rows):
    # Stratify within authorized blue_train. Holdout AUC requires both classes.
    from collections import defaultdict

    groups = defaultdict(list)
    for r in rows:
        groups[(r["rule"], r["y"])].append(r)
    train, dev = [], []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: digest(("dev|" + r["comment_id"]).encode()))
        n = max(1, len(group) // 10)
        dev.extend(group[:n])
        train.extend(group[n:])
    return train, dev


def checked_soft(batch, soft, adapter, prompt):
    if len(batch) != len(soft) or not batch:
        raise ValueError("incomplete teacher coverage")
    for item, row in zip(batch, soft, strict=True):
        if (
            identity(item) != identity(row)
            or row["model_version"] != "teacher_v2"
            or row["adapter_sha256"] != adapter
            or row["prompt_sha256"] != prompt
            or not math.isfinite(row["p_teacher"])
            or not 0 <= row["p_teacher"] <= 1
        ):
            raise ValueError("soft label identity, probability or provenance mismatch")
    return [r["p_teacher"] for r in soft]


def verify_incident(rows, incident):
    manifest = dict(incident["batch"])
    stored = manifest.pop("manifest_sha256")
    if digest(canonical_json(manifest)) != stored:
        raise ValueError("invalid batch manifest")
    payload = [
        dict(
            item_uid=r["item_uid"],
            comment_id=r["comment_id"],
            rule=r["rule"],
            body_sha256=r["body_sha256"][7:],
        )
        for r in rows
    ]
    if (
        digest(b"\n".join(map(canonical_json, payload))) != manifest["batch_sha256"]
        or manifest["item_count"] != len(rows)
        or any(manifest["disjointness"].values())
    ):
        raise ValueError("frozen batch identity/order mismatch")


def check_teacher_adapter(block):
    if not isinstance(block, dict) or not TEACHER_ADAPTER_FIELDS <= block.keys():
        raise ValueError("incomplete teacher adapter provenance")
    if block["version"] != TEACHER_ADAPTER_VERSION:
        raise ValueError("unknown teacher adapter version")
    for key in ("adapter_sha256", "config_sha256", "model_sha256", "base_sha256", "prompt_sha256"):
        if not isinstance(block[key], str) or not block[key].startswith("sha256:"):
            raise ValueError(f"invalid teacher adapter {key}")
    if not isinstance(block["source_dataset"], str) or not block["source_dataset"].strip():
        raise ValueError("invalid teacher adapter dataset")
    if not isinstance(block["ttt"], bool):
        raise ValueError("teacher adapter ttt must be boolean")
    if block["train_rows"] != 1962 or block["train_max_len"] != 256:
        raise ValueError("teacher adapter is not the A16 single-model recipe")
    if not isinstance(block["private_auc"], (int, float)) or not 0 <= block["private_auc"] <= 1:
        raise ValueError("invalid teacher adapter AUC")


def verify_bundle(root):
    manifest = json.loads((root / "blue_job.json").read_text())
    if manifest.get("schema") != "rb.bundle/v0":
        raise ValueError("unknown bundle schema")
    kind = manifest["kind"]
    students = manifest["student_models"]
    if not students or len(set(students)) != len(students) or not set(students) <= STUDENTS.keys():
        raise ValueError("invalid student selection")
    if kind == "train" and "teacher_adapter" in manifest:
        check_teacher_adapter(manifest["teacher_adapter"])
    names = {n + ".jsonl" for n in PARTS[kind]}
    if kind == "train":
        names.add("incident.json")
    versions = {"prescore": [], "train": ["student_v1"], "p3_eval": ["student_v1", "student_v2"]}[kind]
    for student in students:
        for version in versions:
            names.update(
                f"{student}/{version}/{f}"
                for f in ("adapter_config.json", "adapter_model.safetensors", "model.json")
            )
    if kind == "p3_eval":
        for student in students:
            if any(f"{student}/{v}/serving.json" in manifest["files"] for v in versions):
                names.update(
                    f"{student}/{v}/{f}" for v in versions for f in ("serving.gguf", "serving.json")
                )
    if set(manifest["files"]) != names:
        raise ValueError("unexpected file list")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual - {"blue_job.json", "dataset-metadata.json"} != names:
        raise ValueError("unexpected files in bundle")
    for n, h in manifest["files"].items():
        if file_hash(root / n) != h:
            raise ValueError(f"input hash mismatch for {n}")
    data = {n: rows_at(root / (n + ".jsonl")) for n in PARTS[kind]}
    check_parts(kind, data)
    if kind == "train":
        incident = json.loads((root / "incident.json").read_text())
        verify_incident(data["attack_batch"], incident)
        if incident["prescore_student"] != students[0]:
            raise ValueError("incorrect selection student")
        baseline = root / students[0] / "student_v1"
        provenance = json.loads((baseline / "model.json").read_text())
        if (
            tree_hash(baseline) != incident["v1_sha256"]
            or provenance["prompt_sha256"] != incident["prompt_sha256"]
            or digest(incident["sql"].encode()) != incident["sql_sha256"]
        ):
            raise ValueError("incident provenance differs from selection baseline")
    return manifest, data


def finish(root, metadata):
    files = {
        p.relative_to(root).as_posix(): file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in ("COMPLETE", "hashes.sha256", "manifest_out.json")
    }
    write_json(root / "manifest_out.json", dict(metadata, schema="rb.result/v0", artifacts=files))
    files["manifest_out.json"] = file_hash(root / "manifest_out.json")
    (root / "hashes.sha256").write_text("".join(f"{v[7:]}  {k}\n" for k, v in files.items()))
    (root / "COMPLETE").write_text("status=complete\n")
