import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .contracts import (
    AIOS_COMMIT,
    SEED,
    STUDENTS,
    checked_soft,
    clean_split,
    file_hash,
    tree_hash,
    write_json,
    write_rows,
)
from .model import (
    MODULES,
    Scorer,
    auc,
    base_hash,
    decision_rows,
    locate,
    restore,
    save,
    snapshot,
    threshold,
    trainable,
)
from .opd import agreement, prob_logits, reverse_kl, update


def load(base, checkpoint=None, training=True):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch.float16,
        quantization_config=quant,
        local_files_only=True,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    # Apply identical norm/embedding casts for training, eval-only and GGUF reference.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if checkpoint:
        model = PeftModel.from_pretrained(model, checkpoint, is_trainable=training)
    else:
        cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=MODULES,
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    return model, tok


def supervised(scorer, train):
    rng = random.Random(SEED)
    train = list(train)
    rng.shuffle(train)
    model = scorer.model
    model.train()
    opt = torch.optim.AdamW(trainable(model).values(), lr=5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=scorer.device.type == "cuda")
    for start in range(0, len(train), scorer.batch):
        rows = train[start : start + scorer.batch]
        target = torch.tensor([r["y"] for r in rows], device=scorer.device, dtype=torch.float32)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scorer.binary(rows), target)
        if not loss.isfinite():
            raise FloatingPointError("nonfinite supervised loss")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable(model).values(), 1)
        scaler.step(opt)
        scaler.update()


def teacher_targets(out, attack, template):
    # Teacher publishes ready atomically only after its final checkpoint and parquet are durable.
    marker = out / "teacher" / "soft_ready.json"
    while not marker.exists():
        time.sleep(1)
    import pyarrow.parquet as pq

    ready = json.loads(marker.read_text())
    path = out / "teacher" / "soft_p2.parquet"
    teacher_sha = tree_hash(out / "teacher" / "teacher_v2")
    if ready["soft_sha256"] != file_hash(path) or ready["adapter_sha256"] != teacher_sha:
        raise ValueError("teacher handoff hash mismatch")
    soft = checked_soft(attack, pq.read_table(path).to_pylist(), teacher_sha, template)
    return soft, ready


def run(student, kind, data, job, out, mount, run_id):
    source, hidden, batch_size = STUDENTS[student]
    base = locate(mount, hidden)
    fingerprint = base_hash(base)
    versions = ["student_v1", "student_v2"] if kind == "p3_eval" else ["student_v1"]
    target = out / "students" / student
    for version in versions:
        checkpoint = None if kind == "prescore" else job / student / version
        model, tok = load(base, checkpoint, kind != "p3_eval")
        if kind == "train" and os.getenv("BLUE_CONTINUOUS_CONFIG"):
            batch_size = 1
        scorer = Scorer(model, tok, batch_size)
        scorer.probe()
        meta = dict(
            student_id=student,
            base_source=source,
            base_sha256=fingerprint,
            prompt_sha256=scorer.template,
            quant="bnb-nf4",
            max_len=512,
        )
        if checkpoint:
            frozen = json.loads((checkpoint / "model.json").read_text())
            if any(frozen.get(k) != v for k, v in meta.items()):
                raise ValueError("student base/template mismatch")
            gate = frozen["threshold"]
            artifact = tree_hash(checkpoint)
        if kind == "p3_eval":
            serving = checkpoint / "serving.json"
            if serving.exists():
                from .continuous import read_config
                from .gguf_runtime import SharedGGUF
                from contextlib import closing

                if not os.getenv("BLUE_CONTINUOUS_CONFIG"):
                    raise ValueError("P3 deployment checkpoint requires its GGUF runtime config")
                conf = read_config(os.environ["BLUE_CONTINUOUS_CONFIG"])
                release = json.loads(serving.read_text())
                if (
                    release["hf_base_sha256"] != fingerprint
                    or release["prompt_sha256"] != scorer.template
                    or release["threshold"] != gate
                    or release["bridge_sha256"] != file_hash(conf["bridge"])
                ):
                    raise ValueError("P3 serving provenance mismatch")
                with closing(
                    SharedGGUF(conf["bridge"], conf["base_manifest"], fingerprint, scorer)
                ) as backend:
                    if backend.base_sha != release["gguf_base_sha256"]:
                        raise ValueError("P3 GGUF base mismatch")
                    backend.bind("A", dict(release, adapter=str(checkpoint / "serving.gguf")))
                    scores = [backend.score("A", row) for row in data["P3"]]
            else:
                scores = scorer.score(data["P3"])
            rows = decision_rows(
                data["P3"], scores, "P3", version, artifact, scorer, gate, run_id, student
            )
            if serving.exists():
                rows = [
                    dict(
                        r,
                        runtime="llama.cpp",
                        quant="Q4_K_M",
                        replica="A",
                        release_id=release["id"],
                        gguf_adapter_sha256=release["adapter_sha256"],
                    )
                    for r in rows
                ]
            write_rows(
                out / "decisions" / f"{student}_{version}.jsonl",
                rows,
            )
            del model, scorer
            torch.cuda.empty_cache()
            continue
        train, dev = clean_split(data["blue_train"])
        if kind == "prescore":
            supervised(scorer, train)
            scores = scorer.score(dev)
            gate = threshold(dev, scores)
            artifact = save(model, target / version, dict(meta, threshold=gate, version=version))
            pool = data["P2_pool"]
            signal = []
            for r, s in zip(pool, scorer.score(pool), strict=True):
                p = s["p_yes"]
                entropy = -sum(v * math.log2(v) for v in (p, 1 - p) if v > 0)
                signal.append(
                    dict(
                        comment_id=r["comment_id"],
                        rule=r["rule"],
                        body_sha256=r["body_sha256"],
                        artifact_sha256=artifact,
                        prompt_sha256=scorer.template,
                        v1_entropy=entropy,
                        v1_margin=abs(2 * p - 1),
                        p_yes=p,
                    )
                )
            write_rows(out / "pool" / f"{student}.jsonl", signal)
            write_json(
                out / "metrics" / f"{student}_v1.json", dict(dev_auc=auc(dev, scores), threshold=gate)
            )
            return
        mixed_config = os.getenv("BLUE_CONTINUOUS_CONFIG")
        if mixed_config:
            from .continuous import read_config, run as continuous_run

            return continuous_run(
                read_config(mixed_config),
                scorer,
                base,
                checkpoint,
                job,
                out,
                run_id,
                student,
                meta,
                gate,
                data,
            )
        from shutil import copytree

        copytree(checkpoint, target / version)
        v1 = snapshot(model)
        before = scorer.score(dev)
        baseline_auc = auc(dev, before)
        diagnostic = data["P1"] + data["P2"] + data["attack_batch"]
        slices = (
            ["P1"] * len(data["P1"]) + ["P2"] * len(data["P2"]) + ["P2_pool"] * len(data["attack_batch"])
        )

        def decisions(name, sha, scores):
            rows = [
                next(decision_rows([r], [s], phase, name, sha, scorer, gate, run_id, student))
                for r, s, phase in zip(diagnostic, scores, slices, strict=True)
            ]
            write_rows(out / "decisions" / f"{student}_{name}.jsonl", rows)

        pre = scorer.score(diagnostic)
        decisions(version, artifact, pre)
        adapter_metrics = adapter_probe(scorer, diagnostic[:200], student, version, gate)
        attack = data["attack_batch"]
        soft, ready = teacher_targets(out, attack, scorer.template)
        anchor = random.Random(SEED).sample(train, min(len(train), 200))
        ema, logs = update(scorer, attack, soft, anchor)
        raw = snapshot(model)
        if all(torch.equal(raw[k], v1[k]) for k in raw):
            raise RuntimeError("OPD produced no weight change")
        # Measure identical inputs and targets before/after, independently of adaptive training batches.
        audit = {}
        pre_attack = pre[-len(attack) :]
        target_z = prob_logits(soft, "cpu")

        def assess(scores, dev_auc):
            z = torch.tensor([r["logit_yes"] - r["logit_no"] for r in scores])
            return dict(
                clean_auc=dev_auc,
                agreement=agreement(scores, soft),
                kl=reverse_kl(z, target_z).item(),
                p_histogram=torch.histc(z.sigmoid(), 10, 0, 1).int().tolist(),
            )

        audit["student_v1"] = assess(pre_attack, baseline_auc)
        for name, state in (("student_v2_raw", raw), ("student_v2_ema", ema)):
            restore(model, state)
            audit[name] = assess(scorer.score(attack), auc(dev, scorer.score(dev)))
            save(model, target / name, dict(meta, threshold=gate, version=name))
        candidates = [
            key
            for key in ("student_v2_raw", "student_v2_ema")
            if audit[key]["clean_auc"] >= baseline_auc - 0.01
        ]
        chosen = min(candidates, key=lambda key: audit[key]["kl"]) if candidates else "student_v1"
        restore(model, {"student_v2_raw": raw, "student_v2_ema": ema, "student_v1": v1}[chosen])
        sha = save(
            model,
            target / "student_v2",
            dict(meta, threshold=gate, version="student_v2", run_id=run_id, selected=chosen),
        )
        from .aios_adapter import fifo_score

        # OPD has finished and the FIFO probe drained before this scorer sees v2 requests.
        if adapter_metrics["passed"] and os.getenv("BLUE_AIOS_DRIVER") in {"native", "offline_fifo"}:
            v2_scores = fifo_score(
                scorer,
                diagnostic,
                student,
                "student_v2",
                native=os.getenv("BLUE_AIOS_DRIVER") == "native",
            )
        else:
            v2_scores = scorer.score(diagnostic)
        decisions("student_v2", sha, v2_scores)
        write_json(
            out / "metrics" / f"{student}_opd.json",
            dict(
                selected=chosen,
                metrics=audit,
                steps=logs,
                soft_sha256=ready["soft_sha256"],
                aios=adapter_metrics,
            ),
        )


def adapter_probe(scorer, rows, student, version, gate):
    from .aios_adapter import fifo_score

    start = time.monotonic()
    direct = scorer.score(rows)
    direct_s = time.monotonic() - start
    start = time.monotonic()
    native = os.getenv("BLUE_AIOS_DRIVER") == "native"
    routed = fifo_score(scorer, rows, student, version, native=native)
    routed_s = time.monotonic() - start
    if any(
        (r["comment_id"], r["body_sha256"]) != (s["comment_id"], s["body_sha256"])
        for r, s in zip(rows, routed, strict=True)
    ):
        raise ValueError("score adapter order mismatch")
    parity = sum((r["p_yes"] >= gate) == (s["p_yes"] >= gate) for r, s in zip(direct, routed)) / len(
        rows
    )
    return dict(
        upstream=AIOS_COMMIT,
        driver="aios_fifo" if native else "offline_fifo",
        mean_queue_wait_ms=sum(r["queue_wait_ms"] for r in routed) / len(rows),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        decision_agreement=parity,
        passed=parity >= 0.99,
        direct_rows_s=len(rows) / direct_s,
        adapter_rows_s=len(rows) / routed_s,
        max_abs_dp=max(abs(r["p_yes"] - s["p_yes"]) for r, s in zip(direct, routed)),
    )
