"""Join two completed stage outputs to local official labels and build one replay per student."""

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from harness.replay import _verified_result_files, build_replay_bundle
from .contracts import finish, identity, rows_at, tree_hash, write_json, write_rows


def judge(train, evaluation, state, student, out):
    train_files = _verified_result_files(train)
    eval_files = _verified_result_files(evaluation)
    training = json.loads(train_files["manifest_out.json"].read_text())
    heldout = json.loads(eval_files["manifest_out.json"].read_text())
    archive = json.loads((state / "archive.json").read_text())["archive_id"]
    if (
        training["kind"] != "train"
        or heldout["kind"] != "p3_eval"
        or heldout["train_run_id"] != training["run_id"]
        or {training["archive_id"], heldout["archive_id"]} != {archive}
    ):
        raise ValueError("training, evaluation and local archive provenance mismatch")
    teacher_adapter = training.get("teacher_adapter")
    if teacher_adapter:
        for version in ("teacher_v1", "teacher_v2"):
            meta = json.loads((train / "teacher" / version / "model.json").read_text())
            if (
                meta.get("init") != "champion_a16"
                or meta.get("source_adapter_sha256") != teacher_adapter["adapter_sha256"]
                or meta.get("source_dataset") != teacher_adapter["source_dataset"]
            ):
                raise ValueError("teacher champion provenance mismatch")
    labels = {}
    for phase in ("P1", "P2", "P2_pool", "P3"):
        for r in rows_at(state / (phase + ".jsonl")):
            labels[identity(r)] = dict(r, phase=phase)
    support = {identity(r) for r in rows_at(state / "support_S.jsonl")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        result = tmp / "result"
        records = []
        metrics = defaultdict(list)
        stage_seq = 0
        for files, stage in ((train_files, "train"), (eval_files, "p3_eval")):
            versions = ["student_v1", "student_v2"]
            if stage == "train":
                versions += ["teacher_v1", "teacher_v2"]
            coverage = {}
            stage_size = 0
            for version in versions:
                teacher = version.startswith("teacher")
                path = "decisions/" + (version if teacher else f"{student}_{version}") + ".jsonl"
                rows = rows_at(files[path])
                expected = (
                    tree_hash(train / "teacher" / version)
                    if teacher
                    else training["checkpoints"][student][version]
                )
                identities = [identity(r) for r in rows]
                if len(set(identities)) != len(rows):
                    raise ValueError("duplicate decision")
                if stage == "p3_eval":
                    allowed = {k for k, r in labels.items() if r["phase"] == "P3"}
                    if set(identities) != allowed:
                        raise ValueError("incomplete held-out evaluation")
                else:
                    for phase in ("P1", "P2"):
                        if {identity(r) for r in rows if r["slice"] == phase} != {
                            k for k, v in labels.items() if v["phase"] == phase
                        }:
                            raise ValueError("diagnostic split mismatch")
                    if sum(r["slice"] == "P2_pool" for r in rows) != 400:
                        raise ValueError("incomplete frozen batch")
                coverage[version] = identities
                stage_size = len(rows)
                for index, r in enumerate(rows):
                    key = identity(r)
                    local = labels[key]
                    if (
                        r["slice"] != local["phase"]
                        or r["artifact_sha256"] != expected
                        or r["model_version"] != version
                        or r["student_id"] != ("teacher" if teacher else student)
                        or r["run_id"] != (heldout if stage == "p3_eval" else training)["run_id"]
                    ):
                        raise ValueError("decision provenance mismatch")
                    group = r["slice"]
                    if group == "P2":
                        group = "P2_support" if key in support else "P2_diagnostic"
                    metrics[(version, group)].append((local["y"], r["p_yes"] >= r["threshold"]))
                    # Keep the frozen file order (P1, P2, then attack_batch) so the
                    # Rust playback follows the selection order instead of comment IDs.
                    records.append(dict(r, seq=stage_seq + index, t_ms=r["decided_at_ms"]))
            if any(keys != coverage["student_v1"] for keys in coverage.values()):
                raise ValueError("paired model identities or order differ")
            stage_seq += stage_size
        summary = {}
        for (version, phase), group in metrics.items():
            pos = sum(y for y, _ in group)
            neg = len(group) - pos
            missed = sum(y == 1 and not pred for y, pred in group)
            fp = sum(y == 0 and pred for y, pred in group)
            summary.setdefault(version, {})[phase] = dict(
                n=len(group),
                positive=pos,
                negative=neg,
                miss_rate=missed / pos if pos else None,
                fpr=fp / neg if neg else None,
            )
        summary["p3_recovery"] = (
            summary["student_v1"]["P3"]["miss_rate"] - summary["student_v2"]["P3"]["miss_rate"]
        )
        origin = min(r["t_ms"] for r in records)
        for r in records:
            r["t_ms"] -= origin
        write_rows(result / "decisions" / "all.jsonl", records)
        write_json(result / "metrics" / "judge.json", summary)
        finish(
            result,
            dict(
                run_id=training["run_id"],
                eval_run_id=heldout["run_id"],
                student_id=student,
                archive_id=archive,
            ),
        )
        write_rows(
            tmp / "comments.jsonl",
            (
                {k: r[k] for k in ("comment_id", "body_sha256", "body", "rule", "phase")}
                for r in labels.values()
            ),
        )
        write_rows(
            tmp / "judge.jsonl",
            ({k: r[k] for k in ("comment_id", "body_sha256", "y")} for r in labels.values()),
        )
        return build_replay_bundle(result, tmp / "comments.jsonl", tmp / "judge.jsonl", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    for name in ("train", "evaluation", "state", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--student", default="qwen3-0.6b")
    print(judge(**vars(p.parse_args())))
