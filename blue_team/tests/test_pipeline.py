import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from blue_team.contracts import finish, rows_at, tree_hash, verify_bundle
from blue_team.model import MODULES, Scorer
from blue_team.notebook import ROOT
from blue_team.prepare import pack, split
from blue_team.student import run
from test_workers import Tokenizer


class PipelineTest(unittest.TestCase):
    def test_three_stages_with_real_lora_and_local_archive(self):
        self.three_stages(False)

    def test_mixed_train_and_p3_frozen_artifacts(self):
        self.three_stages(True)

    def three_stages(self, mixed):
        import os
        from contextlib import ExitStack
        from blue_team.contracts import clean_split

        from blue_team.judge import judge
        from blue_team.opd import update
        from blue_team.contracts import write_rows
        import pyarrow as pa
        import pyarrow.parquet as pq
        from blue_team.contracts import file_hash, write_json

        student = "qwen3-0.6b"

        def tiny(base, checkpoint, training):
            with torch.random.fork_rng():
                torch.manual_seed(42)
                model = Qwen3ForCausalLM(
                    Qwen3Config(
                        vocab_size=96,
                        hidden_size=16,
                        intermediate_size=32,
                        num_hidden_layers=1,
                        num_attention_heads=2,
                        num_key_value_heads=1,
                        head_dim=8,
                        max_position_embeddings=512,
                        attention_dropout=0,
                    )
                )
                if checkpoint:
                    model = PeftModel.from_pretrained(model, checkpoint, is_trainable=training)
                else:
                    model = get_peft_model(
                        model,
                        LoraConfig(r=2, lora_alpha=4, target_modules=MODULES, task_type="CAUSAL_LM"),
                    )
                return model, Tokenizer()

        # Use bounded examples for CPU numeric checks, keeping full partition sizes through the packers.
        def fixture_encode(self, row):
            return [[15, *[20 + (ord(c) % 50) for c in row["body"][:4]], 16]]

        with (
            tempfile.TemporaryDirectory() as tmp,
            ExitStack() as extras,
            patch("blue_team.student.load", side_effect=tiny),
            patch("blue_team.student.base_hash", return_value="tiny-base"),
            patch("blue_team.student.locate", return_value=Path(tmp)),
            patch.object(Scorer, "probe", lambda self: None),
            patch.object(Scorer, "encode", fixture_encode),
            patch("blue_team.student.update", side_effect=lambda *args: update(*args, steps=3, lr=0.02)),
        ):
            root = Path(tmp)
            state = root / "state"
            split(ROOT / "archive", state)
            archive = json.loads((state / "archive.json").read_text())["archive_id"]
            train, dev = clean_split(rows_at(state / "blue_train.jsonl"))
            probes = (dev + train)[:200]

            class FixtureBackend:
                base_sha = "test-gguf-hash"

                def __init__(self, *args):
                    self.results = {}

                def bind(self, slot, r):
                    path = Path(r["adapter"])
                    self.asserted_hash = file_hash(path)
                    assert self.asserted_hash == r["adapter_sha256"]
                    refs = path.parent / "reference.json"
                    self.results[slot] = (
                        dict(zip((r["comment_id"] for r in probes), json.loads(refs.read_text())))
                        if refs.exists()
                        else {}
                    )

                def score(self, slot, row):
                    return self.results[slot].get(
                        row["comment_id"],
                        dict(p_yes=0.5, logit_yes=0.0, logit_no=0.0, n_tokens=4, latency_ms=0.1),
                    )

                def close(self):
                    pass

            if mixed:
                config = root / "continuous.json"
                write_json(
                    config,
                    dict(
                        bridge=str(config),
                        base_manifest=str(config),
                        converter=str(config),
                        state_dir=str(root / "served"),
                        windows=2,
                        steps=5,
                        rate=500,
                        baseline_seconds=0.05,
                        deadline=5,
                        canary_seconds=0.005,
                        driver="offline_fifo",
                    ),
                )
                extras.enter_context(patch.dict(os.environ, BLUE_CONTINUOUS_CONFIG=str(config)))
                extras.enter_context(patch("blue_team.continuous.SharedGGUF", FixtureBackend))
                extras.enter_context(patch("blue_team.gguf_runtime.SharedGGUF", FixtureBackend))
                extras.enter_context(
                    patch(
                        "blue_team.continuous._convert",
                        side_effect=lambda converter, base, hf, dest: dest.write_text(tree_hash(hf)),
                    )
                )
            prior = None
            for kind in ("prescore", "train", "p3_eval"):
                bundle = root / (kind + "-in")
                pack(kind, state, bundle, [student], prior)
                manifest, data = verify_bundle(bundle)
                out = root / (kind + "-out")
                out.mkdir()
                if kind == "train":
                    teacher = out / "teacher" / "teacher_v2"
                    teacher.mkdir(parents=True)
                    (teacher / "fixture").write_text("test teacher")
                    sha = tree_hash(teacher)
                    metadata = json.loads((bundle / student / "student_v1/model.json").read_text())
                    scores = [
                        dict(
                            comment_id=r["comment_id"],
                            rule=r["rule"],
                            body_sha256=r["body_sha256"],
                            p_teacher=0.2 if i % 2 == 0 else 0.8,
                            model_version="teacher_v2",
                            adapter_sha256=sha,
                            prompt_sha256=metadata["prompt_sha256"],
                        )
                        for i, r in enumerate(data["attack_batch"])
                    ]
                    path = out / "teacher/soft_p2.parquet"
                    pq.write_table(pa.Table.from_pylist(scores), path)
                    write_json(
                        out / "teacher/soft_ready.json",
                        dict(adapter_sha256=sha, soft_sha256=file_hash(path)),
                    )
                run(student, kind, data, bundle, out, root, "test-" + kind)
                if kind == "p3_eval":
                    for version in ("student_v1", "student_v2"):
                        decisions = rows_at(out / "decisions" / f"{student}_{version}.jsonl")
                        self.assertEqual(len(decisions), 400)
                        self.assertTrue(all(r["slice"] == "P3" and "y" not in r for r in decisions))
                    finish(
                        out,
                        dict(
                            archive_id=archive,
                            kind=kind,
                            run_id="test-" + kind,
                            train_run_id=manifest["train_run_id"],
                        ),
                    )
                    from blue_team.runner import staged_input

                    upload = root / "upload"
                    shutil.copytree(bundle, upload, ignore=shutil.ignore_patterns(student))
                    shutil.make_archive(str(upload / student), "zip", bundle / student)
                    scratch = root / "unpacked"
                    scratch.mkdir()
                    restored, _ = verify_bundle(staged_input(upload, scratch))
                    self.assertEqual(restored, manifest)
                    replay = judge(prior, out, state, student, root / "replay")
                    self.assertEqual(replay["replay_decisions"], 5600)
                    break
                versions = ["student_v1"] if kind == "prescore" else ["student_v1", "student_v2"]
                checks = {v: tree_hash(out / "students" / student / v) for v in versions}
                if kind == "train":
                    if not mixed:
                        self.assertEqual(
                            checks["student_v1"], tree_hash(bundle / student / "student_v1")
                        )
                    else:
                        self.assertTrue(
                            (out / "students" / student / "student_v2" / "serving.gguf").is_file()
                        )
                        trace = rows_at(out / "metrics/continuous_requests.jsonl")
                        self.assertTrue(trace and all("error" not in row for row in trace))
                        self.assertTrue(any(row["phase"].startswith("opd_") for row in trace))
                        audit = json.loads((out / "metrics/continuous_opd.json").read_text())
                        self.assertEqual(sum("steps" in row for row in audit), 2)
                        self.assertEqual(sum("published" in row for row in audit), 2, audit)
                        replay_out = root / "resumed"
                        shutil.copytree(out / "teacher", replay_out / "teacher")
                        run(student, kind, data, bundle, replay_out, root, "resumed-" + kind)
                        resumed = json.loads((replay_out / "metrics/continuous_opd.json").read_text())
                        self.assertFalse(any("steps" in row for row in resumed))
                        before = json.loads((out / "metrics/continuous_release.json").read_text())
                        after = json.loads((replay_out / "metrics/continuous_release.json").read_text())
                        self.assertEqual(before["id"], after["id"])
                        perf = json.loads((out / "metrics/continuous_performance.json").read_text())
                        self.assertGreater(perf["successful_steps"], 0)
                        self.assertEqual(perf["service"]["all"]["errors"], 0)
                        self.assertFalse(perf["meets_workload_targets"])
                    for index in (1, 2):
                        v = f"teacher_v{index}"
                        checkpoint = out / "teacher" / v
                        checkpoint.mkdir(exist_ok=True)
                        teacher_sha = tree_hash(checkpoint)
                        fixture = rows_at(out / "decisions" / f"{student}_student_v{index}.jsonl")
                        write_rows(
                            out / "decisions" / (v + ".jsonl"),
                            [
                                dict(
                                    r, model_version=v, student_id="teacher", artifact_sha256=teacher_sha
                                )
                                for r in fixture
                            ],
                        )
                    if not mixed:
                        metrics = json.loads((out / "metrics" / (student + "_opd.json")).read_text())
                        self.assertEqual(len(metrics["steps"]), 3)
                        self.assertTrue(all(math.isfinite(r["loss"]) for r in metrics["steps"]))
                finish(
                    out,
                    dict(
                        checkpoints={student: checks},
                        archive_id=archive,
                        kind=kind,
                        run_id="test-" + kind,
                    ),
                )
                prior = out
