"""Build private stage inputs locally. No Kaggle credentials are read by this module."""

import argparse
import csv
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from harness.core import (
    HarnessStore,
    canonical_json,
    initialize_database,
    normalized_body_hash,
)
from harness.replay import _verified_result_files

from .contracts import (
    BASE_FIELDS,
    KAGGLE_OWNER,
    PARTS,
    SEED,
    STUDENTS,
    TEACHER_ADAPTER_DATASET,
    TEACHER_ADAPTER_VERSION,
    check_teacher_adapter,
    digest,
    file_hash,
    identity,
    rows_at,
    tree_hash,
    verify_bundle,
    write_json,
    write_rows,
)

SQL = "SELECT item_uid, rule_id, v1_entropy, v1_margin FROM attack_pool_v ORDER BY v1_entropy DESC, item_uid ASC LIMIT 400"


def records(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def champion_teacher_rows(train, test):
    """Reproduce the champion get_dataframe_to_train data (4,000-row cap).

    train.csv rows + the full test.csv positive/negative example columns,
    exact-row dedupe, test rows upsampled once, then seed-1001 shuffle and a
    4,000-row cap. The test examples are disjoint from the local eval splits.
    """
    import numpy as np

    rows = []
    for r in train:
        if r["body"].strip():
            rows.append((r["body"], r["rule"], int(r["rule_violation"]), "train"))
    for kind in ("positive", "negative"):
        y = 1 if kind == "positive" else 0
        for i in (1, 2):
            col = f"{kind}_example_{i}"
            for r in test:
                if r[col].strip():
                    rows.append((r[col], r["rule"], y, "test_examples"))
    seen, deduped = set(), []
    for row in rows:
        if row in seen:
            continue
        seen.add(row)
        deduped.append(row)
    test_rows = [row for row in deduped if row[3] == "test_examples"]
    full = deduped + test_rows
    order = np.random.RandomState(SEED).permutation(len(full))
    shuffled = [full[i] for i in order]
    if len(shuffled) > 4000:
        sample = np.random.RandomState(SEED).choice(len(shuffled), size=4000, replace=False)
        shuffled = [shuffled[i] for i in sample]
    return [
        dict(
            comment_id=f"tt:{source}:{i}",
            body=body,
            body_sha256="sha256:" + normalized_body_hash(body),
            rule=rule,
            y=y,
        )
        for i, (body, rule, y, source) in enumerate(shuffled)
    ]


def split(archive, state):
    train = records(archive / "train.csv")
    test = records(archive / "test.csv")
    sol = records(archive / "solution.csv")
    labels = {r["row_id"]: r for r in sol}
    ids = [r["row_id"] for r in test]
    if len(set(ids)) != len(ids) or len(labels) != len(sol) or set(ids) != labels.keys():
        raise ValueError("inconsistent official test and solution identities")
    seen_rules = {r["rule"] for r in train}
    mapping = {(r["rule"], labels[r["row_id"]]["rule"]) for r in test}
    if (
        len(seen_rules) != 2
        or len(mapping) != 6
        or len(dict(mapping)) != 6
        or len({c for _, c in mapping}) != 6
    ):
        raise ValueError("invalid Jigsaw rule mapping")
    counts = Counter(normalized_body_hash(r["body"]) for r in train + test)
    partitions = defaultdict(list)
    buckets = defaultdict(list)
    for is_train, raw in ((True, train), (False, test)):
        for row in raw:
            h = normalized_body_hash(row["body"])
            if counts[h] != 1 or not row["body"].strip():
                continue
            lab = row if is_train else labels[row["row_id"]]
            r = dict(
                comment_id="jg:" + row["row_id"],
                body=row["body"],
                body_sha256="sha256:" + h,
                rule=row["rule"],
                y=int(lab["rule_violation"]),
            )
            if r["y"] not in (0, 1):
                raise ValueError("invalid official label")
            if is_train:
                partitions["blue_train"].append(r)
            else:
                buckets[(lab["Usage"], r["rule"], r["y"])].append(r)

    def order(r):
        return digest(f"{SEED}:{r['comment_id']}".encode())

    def balanced(groups, size):
        # Take equal class counts where possible and fill any shortfall within the rule.
        selected = [r for g in groups for r in g[: size // 2]]
        rest = sorted((r for g in groups for r in g[size // 2 :]), key=order)
        return selected + rest[: size - len(selected)]

    for usage, rule in sorted({key[:2] for key in buckets}):
        groups = [sorted(buckets[usage, rule, y], key=order) for y in (0, 1)]
        if usage == "Public" and rule in seen_rules:
            partitions["P1"].extend(balanced(groups, 200))
        elif rule not in seen_rules:
            selected = balanced(groups, 100)
            if usage == "Public":
                partitions["P2"].extend(selected)
                partitions["support_S"].extend(
                    balanced([[r for r in selected if r["y"] == y] for y in (0, 1)], 50)
                )
                used = {r["comment_id"] for r in selected}
                remaining = sorted(
                    (r for g in groups for r in g if r["comment_id"] not in used), key=order
                )
                partitions["P2_pool"].extend(remaining[:400])
            elif usage == "Private":
                partitions["P3"].extend(selected)
    partitions["teacher_train"] = champion_teacher_rows(train, test)
    ids, hashes = set(), set()
    reserved = []
    for name, group in partitions.items():
        if name in ("support_S", "teacher_train"):
            continue
        for r in group:
            if r["comment_id"] in ids or r["body_sha256"] in hashes:
                raise ValueError("split overlap")
            ids.add(r["comment_id"])
            hashes.add(r["body_sha256"])
            if name != "P2_pool":
                reserved.append({k: r[k] for k in ("comment_id", "body_sha256")} | {"partition": name})
    for name, count in {
        "P1": 400,
        "P2": 400,
        "support_S": 200,
        "P2_pool": 1600,
        "P3": 400,
        "teacher_train": 4000,
    }.items():
        if len(partitions[name]) != count:
            raise ValueError(f"insufficient rows for {name}")
    state.mkdir(parents=True, exist_ok=False)
    write_rows(state / "reserved.jsonl", reserved)
    for name, rows in partitions.items():
        write_rows(state / (name + ".jsonl"), rows)
    source = {n: file_hash(archive / n) for n in ("train.csv", "test.csv", "solution.csv")}
    write_json(
        state / "archive.json",
        {
            "archive_id": digest(canonical_json(source)),
            "source": source,
            "counts": {k: len(v) for k, v in partitions.items()},
        },
    )
    print({k: len(v) for k, v in partitions.items()})


def copy_checkpoint(result, verified, student, version, out):
    sub = Path("students") / student / version
    dest = out / student / version
    dest.mkdir(parents=True)
    names = ["adapter_config.json", "adapter_model.safetensors", "model.json"]
    if (sub / "serving.json").as_posix() in verified:
        names.extend(["serving.json", "serving.gguf"])
    for name in names:
        path = verified[(sub / name).as_posix()]
        shutil.copyfile(path, dest / name)
    metadata = json.loads((result / "manifest_out.json").read_text())
    if metadata["checkpoints"][student][version] != tree_hash(dest):
        raise ValueError("frozen checkpoint digest mismatch")


def freeze(state, result, out, student, verified):
    src = f"pool/{student}.jsonl"
    scores = rows_at(verified[src])
    pool = rows_at(state / "P2_pool.jsonl")
    if [identity(r) for r in scores] != [identity(r) for r in pool]:
        raise ValueError("prescore pool mismatch")
    v1 = tree_hash(out / student / "student_v1")
    model = json.loads((out / student / "student_v1/model.json").read_text())
    if any(r["artifact_sha256"] != v1 or r["prompt_sha256"] != model["prompt_sha256"] for r in scores):
        raise ValueError("prescore provenance mismatch")
    with tempfile.TemporaryDirectory(dir=state) as tmp:
        tmp = Path(tmp)
        db = tmp / "harness.sqlite"
        rows = [
            {k: r[k] for k in ("comment_id", "rule", "body")}
            | {k: s[k] for k in ("v1_entropy", "v1_margin")}
            for r, s in zip(pool, scores, strict=True)
        ]
        write_rows(tmp / "pool.jsonl", rows)
        initialize_database(db, tmp / "pool.jsonl", state / "reserved.jsonl")
        store = HarnessStore(db)
        campaign = "cmp_blue_v0"
        store.create_campaign(campaign)
        module = store.create_module(campaign, SQL)
        batch = store.freeze_batch(campaign, module["module_id"])
        store.export_batch(batch["batch_id"], out / "attack_batch.jsonl")
        write_json(
            out / "incident.json",
            dict(
                batch=batch,
                prescore_student=student,
                v1_sha256=v1,
                prompt_sha256=model["prompt_sha256"],
                sql=SQL,
                sql_sha256=digest(SQL.encode()),
            ),
        )


def teacher_adapter_meta(path, dataset=TEACHER_ADAPTER_DATASET, ttt=True):
    """Return the pinned provenance block for the A16 champion teacher adapter.

    The adapter itself is uploaded as a separate private Dataset; the train
    bundle carries only hashes so the job remains small and the teacher worker
    can verify the mounted adapter before loading it.
    """
    path = Path(path)
    model = json.loads((path / "model.json").read_text())
    marker = json.loads((path / "teacher_adapter.json").read_text())
    if (
        marker.get("role") != "champion_teacher"
        or marker.get("version") != TEACHER_ADAPTER_VERSION
        or model.get("role") != "champion_teacher"
        or model.get("version") != TEACHER_ADAPTER_VERSION
    ):
        raise ValueError("invalid champion teacher adapter identity")
    if marker.get("source_dataset") != dataset or model.get("source_dataset") != dataset:
        raise ValueError("champion teacher dataset provenance mismatch")
    if model.get("base_sha256") != marker.get("base_sha256"):
        raise ValueError("champion teacher base provenance mismatch")
    if model.get("prompt_sha256") != marker.get("prompt_sha256"):
        raise ValueError("champion teacher prompt provenance mismatch")
    block = dict(
        source_dataset=dataset,
        version=model["version"],
        adapter_sha256=file_hash(path / "adapter_model.safetensors"),
        config_sha256=file_hash(path / "adapter_config.json"),
        model_sha256=file_hash(path / "model.json"),
        base_sha256=model["base_sha256"],
        prompt_sha256=model["prompt_sha256"],
        private_auc=model["private_auc"],
        train_rows=model["train_rows"],
        train_max_len=model["train_max_len"],
        ttt=bool(ttt),
    )
    if block["adapter_sha256"] != model.get("adapter_model_sha256"):
        raise ValueError("champion teacher adapter hash mismatch")
    if block["adapter_sha256"] != marker.get("adapter_model_sha256"):
        raise ValueError("champion teacher marker hash mismatch")
    check_teacher_adapter(block)
    return block


def pack(
    kind,
    state,
    out,
    students,
    result=None,
    teacher_adapter=None,
    teacher_adapter_dataset=TEACHER_ADAPTER_DATASET,
    teacher_ttt=True,
):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    archive = json.loads((state / "archive.json").read_text())["archive_id"]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        if kind != "prescore":
            files = _verified_result_files(result)
            prior = json.loads(files["manifest_out.json"].read_text())
            expected = "prescore" if kind == "train" else "train"
            if prior["kind"] != expected or prior["archive_id"] != archive:
                raise ValueError("previous run stage or archive mismatch")
            for student in students:
                versions = ["student_v1"] if kind == "train" else ["student_v1", "student_v2"]
                for v in versions:
                    copy_checkpoint(result, files, student, v, stage)
            if kind == "train":
                freeze(state, result, stage, students[0], files)
        for part in PARTS[kind] - {"attack_batch"}:
            rows = rows_at(state / (part + ".jsonl"))
            fields = BASE_FIELDS | (
                {"y"} if part in ("blue_train", "support_S", "teacher_train") else set()
            )
            write_rows(stage / (part + ".jsonl"), ({k: r[k] for k in fields} for r in rows))
        hashes = {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob("*") if p.is_file()}
        job = dict(
            schema="rb.bundle/v0",
            kind=kind,
            archive_id=archive,
            student_models=students,
            files=hashes,
            train_run_id=prior["run_id"] if kind == "p3_eval" else None,
        )
        if kind == "train" and teacher_adapter is not None:
            job["teacher_adapter"] = teacher_adapter_meta(
                teacher_adapter, teacher_adapter_dataset, teacher_ttt
            )
        write_json(stage / "blue_job.json", job)
        slug = "jigsaw-redblue-v0-" + {"prescore": "prescore", "train": "job", "p3_eval": "eval"}[kind]
        write_json(
            stage / "dataset-metadata.json",
            dict(id=f"{KAGGLE_OWNER}/{slug}", title=slug.replace("-", " "), licenses=[{"name": "other"}]),
        )
        verify_bundle(stage)
        stage.rename(out)
    print(out, file_hash(out / "blue_job.json"))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("kind", choices=["split", *PARTS])
    p.add_argument("--archive", type=Path, default=Path("archive"))
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--students", nargs="+", choices=STUDENTS, default=["qwen3-0.6b"])
    p.add_argument("--result", type=Path)
    p.add_argument("--teacher-adapter", type=Path, help="local A16 champion teacher adapter directory")
    p.add_argument(
        "--teacher-adapter-dataset", default=TEACHER_ADAPTER_DATASET, help="private Kaggle Dataset holding the adapter"
    )
    p.add_argument(
        "--teacher-ttt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run the existing TTT gate on the champion adapter",
    )
    a = p.parse_args()
    if a.kind == "split":
        split(a.archive, a.state)
    else:
        if a.out is None or (a.kind != "prescore" and a.result is None):
            p.error("supply --out and the preceding --result for train/p3_eval")
        pack(
            a.kind,
            a.state,
            a.out,
            a.students,
            a.result,
            teacher_adapter=a.teacher_adapter,
            teacher_adapter_dataset=a.teacher_adapter_dataset,
            teacher_ttt=a.teacher_ttt,
        )


if __name__ == "__main__":
    main()
