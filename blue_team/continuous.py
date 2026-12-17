"""Kaggle mixed workload: one persistent learner and two versioned GGUF contexts."""

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Lock, Thread

import torch

from .contracts import AIOS_COMMIT, SEED, clean_split, file_hash, tree_hash, write_json, write_rows
from .gguf_runtime import SharedGGUF
from .model import auc, decision_rows, restore, save, snapshot
from .opd import OPDTrainer, agreement, prob_logits, reverse_kl
from .rolling import ReleaseRejected, RollingService


def read_config(path):
    path = Path(path).resolve()
    conf = json.loads(path.read_text())
    for key in ("bridge", "base_manifest", "converter", "state_dir"):
        conf[key] = (path.parent / conf[key]).resolve()
    for key, default in (("windows", 2), ("steps", 150), ("accumulation", 1), ("capacity", 128)):
        conf.setdefault(key, default)
        if type(conf[key]) is not int or conf[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key, default in (
        ("rate", 2.0),
        ("deadline", 3.0),
        ("canary_seconds", 2.0),
        ("reserve_gib", 2.0),
    ):
        conf.setdefault(key, default)
        if not math.isfinite(conf[key]) or conf[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    conf.setdefault("baseline_seconds", 10.0)
    if not math.isfinite(conf["baseline_seconds"]) or conf["baseline_seconds"] < 0:
        raise ValueError("invalid baseline duration")
    conf.setdefault("max_gap_s", 1 / conf["rate"] + conf["deadline"])
    if not math.isfinite(conf["max_gap_s"]) or conf["max_gap_s"] <= 0:
        raise ValueError("invalid maximum response gap")
    conf.setdefault("driver", "native")
    return conf


def parity(rows, reference, scores, gate):
    if len(rows) != 200 or len(reference) != len(rows) or len(scores) != len(rows):
        raise ValueError("parity requires 200 paired rows")
    same = sum((r["p_yes"] >= gate) == (s["p_yes"] >= gate) for r, s in zip(reference, scores)) / len(
        rows
    )
    delta = auc(rows, scores) - auc(rows, reference)
    return dict(
        agreement=same,
        delta_auc=delta,
        max_abs_dp=max(abs(a["p_yes"] - b["p_yes"]) for a, b in zip(reference, scores)),
        passed=same >= 0.99 and abs(delta) <= 0.01,
    )


class Traffic:
    """Open-loop replay: slow scoring never slows the submitted request clock."""

    def __init__(self, service, rows, config, log):
        self.service, self.rows, self.config = service, rows, config
        self.stop = Event()
        self.log = log.open("w")
        self.lock = Lock()
        self.phase = "waiting_for_teacher"
        self.prefix = uuid.uuid4().hex
        self.thread = Thread(target=self._run, name="scoring-arrivals")
        self.thread.start()

    def _record(self, record):
        with self.lock:
            self.log.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.log.flush()

    def _run(self):
        n = 0
        start = time.monotonic()
        while not self.stop.wait(max(0, start + n / self.config["rate"] - time.monotonic())):
            row = self.rows[n % len(self.rows)]
            rid = f"{self.prefix}:{n}"
            n += 1
            stamp = dict(
                request_id=rid,
                phase=self.phase,
                arrival_s=time.monotonic(),
                comment_id=row["comment_id"],
            )
            try:
                f = self.service.submit(rid, row, timeout=self.config["deadline"])
            except (LookupError, BufferError, RuntimeError) as exc:
                self._record(dict(stamp, error=str(exc), end_s=time.monotonic()))
                continue

            def done(f, stamp=stamp):
                try:
                    record = dict(stamp, **{k: v for k, v in f.result().items() if k not in stamp})
                except Exception as exc:
                    record = dict(stamp, error=str(exc))
                self._record(dict(record, end_s=time.monotonic()))

            f.add_done_callback(done)

    def stop_arrivals(self):
        self.stop.set()
        self.thread.join()


class CandidateRejected(ValueError):
    pass


def _convert(converter, base, checkpoint, dest):
    subprocess.run(
        [
            sys.executable,
            str(converter),
            "--base",
            str(base),
            "--outtype",
            "f16",
            "--outfile",
            str(dest),
            str(checkpoint),
        ],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"),
    )


def _release(root, meta, hf, ref, dev_auc, trainer, base, config, parent, window, source):
    # Unique directories also isolate abandoned candidates after a crash or rejection.
    rid = f"w{window}-{uuid.uuid4().hex[:12]}"
    final = root / rid
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        shutil.copytree(hf, stage / "hf")
        _convert(config["converter"], base, stage / "hf", stage / "adapter.gguf")
        torch.save(trainer.state_dict(), stage / "trainer.pt")
        write_json(stage / "reference.json", ref)
        release = dict(
            id=rid,
            parent=parent,
            window=window,
            applied_steps=trainer.applied,
            dev_auc=dev_auc,
            adapter=str(final / "adapter.gguf"),
            adapter_sha256=file_hash(stage / "adapter.gguf"),
            hf_sha256=tree_hash(stage / "hf"),
            trainer_sha256=file_hash(stage / "trainer.pt"),
            reference_sha256=file_hash(stage / "reference.json"),
            source=source,
            **meta,
        )
        write_json(stage / "release.json", release)
        stage.rename(final)
    return release


def _read_release(root, pointer, binding):
    record = json.loads(pointer.read_text())
    folder = root / record["id"]
    if file_hash(folder / "release.json") != record["manifest_sha256"]:
        raise ValueError("published manifest hash mismatch")
    release = json.loads((folder / "release.json").read_text())
    if (
        release["id"] != record["id"]
        or any(release[k] != v for k, v in binding.items())
        or tree_hash(folder / "hf") != release["hf_sha256"]
        or file_hash(folder / "adapter.gguf") != release["adapter_sha256"]
        or file_hash(folder / "trainer.pt") != release["trainer_sha256"]
        or file_hash(folder / "reference.json") != release["reference_sha256"]
    ):
        raise ValueError("published training or serving checkpoint mismatch")
    release["adapter"] = str(folder / "adapter.gguf")
    return release


def run(config, scorer, base, checkpoint, job, out, run_id, student, meta, gate, data):
    import fcntl
    from .student import teacher_targets

    train, dev = clean_split(data["blue_train"])
    probe = (dev + train)[:200]
    if len(probe) != 200 or len({r["y"] for r in probe}) != 2:
        raise ValueError("parity requires 200 distinct authorized examples and both labels")
    attack = data["attack_batch"]
    diagnostic = data["P1"] + data["P2"] + attack
    anchor = random.Random(SEED).sample(train, min(200, len(train)))
    baseline = tree_hash(checkpoint)
    target = out / "students" / student
    metrics_dir = out / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    root = config["state_dir"]
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / "approved.json"
    scorer.batch = 1
    trainer = OPDTrainer(scorer)
    audit = []
    with ExitStack() as stack:
        lock = stack.enter_context((root / "learner.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        backend = SharedGGUF(config["bridge"], config["base_manifest"], meta["base_sha256"], scorer)
        stack.callback(backend.close)
        binding = dict(
            **meta,
            threshold=gate,
            gguf_base_sha256=backend.base_sha,
            v1_sha256=baseline,
            job_sha256=file_hash(job / "blue_job.json"),
            converter_sha256=file_hash(config["converter"]),
            bridge_sha256=file_hash(config["bridge"]),
            aios_commit=AIOS_COMMIT,
        )

        def commit(r):
            write_json(
                pointer, dict(id=r["id"], manifest_sha256=file_hash(root / r["id"] / "release.json"))
            )

        initial_auc = auc(dev, scorer.score(dev))
        if pointer.exists():
            current = _read_release(root, pointer, binding)
            trainer.load_state_dict(
                torch.load(root / current["id"] / "trainer.pt", map_location="cpu", weights_only=True)
            )
        else:
            current = _release(
                root,
                binding,
                checkpoint,
                scorer.score(probe),
                initial_auc,
                trainer,
                base,
                config,
                None,
                0,
                {"kind": "v1"},
            )
        service = RollingService(backend, current, student, config["driver"], config["capacity"])
        stack.callback(service.close)

        def check_memory_floor():
            if scorer.device.type == "cuda":
                free, _ = torch.cuda.mem_get_info(scorer.device)
                if free < config["reserve_gib"] * 1024**3:
                    raise CandidateRejected("insufficient device headroom for release")

        def validate(slot, r):
            check_memory_floor()
            ref = json.loads((root / r["id"] / "reference.json").read_text())
            scores = [service.score_probe(slot, item) for item in probe]
            check_memory_floor()
            result = parity(probe, ref, scores, gate)
            audit.append(dict(id=r["id"], replica=slot, parity=result))
            if not result["passed"]:
                raise CandidateRejected("GGUF decision or AUC parity failed")

        validate("A", current)
        validate("B", current)
        if not pointer.exists():
            commit(current)

        def score_decisions(rows, phase, version, sha, slot):
            result = []
            for item in rows:
                score = backend.score(slot, item)
                r = next(
                    decision_rows([item], [score], phase, version, sha, scorer, gate, run_id, student)
                )
                result.append(dict(r, runtime="llama.cpp", quant="Q4_K_M", replica=slot))
            return result

        # On resume A briefly loads the immutable baseline before accepting any traffic.
        first = current
        while first["parent"] is not None:
            first = json.loads((root / first["parent"] / "release.json").read_text())
        first = dict(first, adapter=str(root / first["id"] / "adapter.gguf"))
        if current["id"] != first["id"]:
            backend.bind("A", first)
        before = []
        for phase, items in (("P1", data["P1"]), ("P2", data["P2"]), ("P2_pool", attack)):
            before.extend(
                dict(row, release_id=first["id"], gguf_adapter_sha256=first["adapter_sha256"])
                for row in score_decisions(items, phase, "student_v1", baseline, "A")
            )
        if current["id"] != first["id"]:
            backend.bind("A", current)
            validate("A", current)
        traffic = Traffic(
            service, data["P1"] + data["P2"], config, metrics_dir / "continuous_requests.jsonl"
        )
        # Stop arrivals first, drain queued completions, then close the trace file.
        stack.callback(traffic.log.close)
        stack.callback(service.close)
        stack.callback(traffic.stop_arrivals)
        traffic.phase = "inference_baseline"
        time.sleep(config["baseline_seconds"])
        traffic.phase = "waiting_for_teacher"
        soft, ready = teacher_targets(out, attack, scorer.template)
        if current["window"] and current["source"]["soft_sha256"] != ready["soft_sha256"]:
            raise ValueError("teacher snapshot differs from resumed window")

        def hf_score(rows):
            scores = []
            for row in rows:
                with service.device.turn():
                    scores.extend(scorer.score([row]))
            return scores

        def evaluate():
            scores = hf_score(attack)
            z = torch.tensor([s["logit_yes"] - s["logit_no"] for s in scores])
            return dict(
                clean_auc=auc(dev, hf_score(dev)),
                kl=reverse_kl(z, prob_logits(soft, "cpu")).item(),
                agreement=agreement(scores, soft),
            )

        def observe(fraction, r):
            traffic.phase = f"canary_{fraction}"
            # A pinned, scored request exercises every canary even at low offered load.
            service.submit(
                uuid.uuid4().hex, diagnostic[0], version=r["id"], timeout=config["deadline"]
            ).result(timeout=config["deadline"] + 1)
            time.sleep(config["canary_seconds"])

        for window in range(current["window"] + 1, config["windows"] + 1):
            traffic.phase = f"opd_{window}"
            logs = []
            start = time.monotonic()
            train_error = None
            try:
                for i in range(config["steps"]):
                    result = trainer.step(
                        attack, soft, anchor, config["accumulation"], service.device.turn
                    )
                    free, total = (
                        torch.cuda.mem_get_info(scorer.device)
                        if scorer.device.type == "cuda"
                        else (0, 0)
                    )
                    logs.append(
                        dict(
                            step=i + 1,
                            **result,
                            time_s=time.monotonic(),
                            free_bytes=free,
                            total_bytes=total,
                        )
                    )
                    if total and free < config["reserve_gib"] * 1024**3:
                        break
            except torch.OutOfMemoryError:
                train_error = "OPD memory allocation failed"
            if train_error:
                trainer.optim.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            audit.append(
                dict(
                    window=window,
                    steps=logs,
                    start_s=start,
                    elapsed_s=time.monotonic() - start,
                    soft_sha256=ready["soft_sha256"],
                    frozen_batch_reuse=window - 1,
                )
            )
            if scorer.device.type == "cuda":
                import resource

                audit[-1].update(
                    torch_peak_allocated=torch.cuda.max_memory_allocated(scorer.device),
                    torch_peak_reserved=torch.cuda.max_memory_reserved(scorer.device),
                    host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                )
            traffic.phase = "candidate_validation"
            try:
                if train_error:
                    raise CandidateRejected(train_error)
                raw = snapshot(scorer.model)
                if (
                    len(logs) != config["steps"]
                    or not any(r["updated"] for r in logs)
                    or (
                        logs[-1]["total_bytes"]
                        and logs[-1]["free_bytes"] < config["reserve_gib"] * 1024**3
                    )
                ):
                    raise CandidateRejected("training progress or device memory floor failed")
                candidates = {}
                for name, params in (("raw", raw), ("ema", trainer.ema)):
                    restore(scorer.model, params)
                    candidates[name] = evaluate()
                passed = [
                    k
                    for k, v in candidates.items()
                    if v["clean_auc"] >= max(initial_auc, current["dev_auc"]) - 0.01
                ]
                audit.append(dict(window=window, candidates=candidates))
                if not passed:
                    raise CandidateRejected("clean AUC gate failed")
                chosen = min(passed, key=lambda k: candidates[k]["kl"])
                restore(scorer.model, raw if chosen == "raw" else trainer.ema)
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    path = Path(tmp) / "hf"
                    save(
                        scorer.model,
                        path,
                        dict(
                            meta,
                            version="student_v2",
                            threshold=gate,
                            run_id=run_id,
                            selected=chosen,
                            window=window,
                        ),
                    )
                    ref = hf_score(probe)
                    restore(scorer.model, raw)
                    release = _release(
                        root,
                        binding,
                        path,
                        ref,
                        candidates[chosen]["clean_auc"],
                        trainer,
                        base,
                        config,
                        current["id"],
                        window,
                        dict(soft_sha256=ready["soft_sha256"], teacher=ready["adapter_sha256"]),
                    )
                service.publish(release, validate, observe, commit)
                current = service.approved
                audit.append(dict(window=window, published=current["id"]))
            except (CandidateRejected, ReleaseRejected, subprocess.CalledProcessError) as exc:
                audit.append(dict(window=window, rejected=str(exc)))
                trainer.load_state_dict(
                    torch.load(
                        root / current["id"] / "trainer.pt", map_location="cpu", weights_only=True
                    )
                )
            write_json(metrics_dir / "continuous_opd.json", audit)
        audit.append(dict(training_end_s=time.monotonic()))
        traffic.phase = "final_scoring"
        shutil.copytree(checkpoint, target / "student_v1")
        shutil.copytree(root / current["id"] / "hf", target / "student_v2")
        # A rejected first window still yields a valid logical v2 (the approved v1 weights).
        v2meta = json.loads((target / "student_v2/model.json").read_text())
        write_json(
            target / "student_v2/model.json",
            dict(v2meta, version="student_v2", run_id=run_id, serving_release=current["id"]),
        )
        # Ship the actual deployment artifacts, including the baseline, to the sealed P3 job.
        for version, release in (("student_v1", first), ("student_v2", current)):
            folder = target / version
            shutil.copyfile(root / release["id"] / "adapter.gguf", folder / "serving.gguf")
            write_json(
                folder / "serving.json",
                dict(
                    id=release["id"],
                    adapter_sha256=release["adapter_sha256"],
                    gguf_base_sha256=release["gguf_base_sha256"],
                    bridge_sha256=release["bridge_sha256"],
                    hf_base_sha256=release["base_sha256"],
                    prompt_sha256=release["prompt_sha256"],
                    threshold=release["threshold"],
                ),
            )
        v1_sha = tree_hash(target / "student_v1")
        for row in before:
            row["artifact_sha256"] = v1_sha
        write_rows(out / "decisions" / f"{student}_student_v1.jsonl", before)
        final_sha = tree_hash(target / "student_v2")
        rows = []
        for stage, items in (("P1", data["P1"]), ("P2", data["P2"]), ("P2_pool", attack)):
            for item in items:
                score = service.submit(
                    uuid.uuid4().hex, item, version=current["id"], timeout=config["deadline"]
                ).result()
                row = next(
                    decision_rows(
                        [item], [score], stage, "student_v2", final_sha, scorer, gate, run_id, student
                    )
                )
                rows.append(
                    dict(
                        row,
                        runtime="llama.cpp",
                        quant="Q4_K_M",
                        release_id=current["id"],
                        gguf_adapter_sha256=current["adapter_sha256"],
                        replica=score["replica"],
                    )
                )
        write_rows(out / "decisions" / f"{student}_student_v2.jsonl", rows)
        write_json(metrics_dir / "continuous_opd.json", audit)
        write_json(
            metrics_dir / "continuous_release.json",
            dict(
                current,
                driver=config["driver"],
                offered_rows_s=config["rate"],
                deadline_s=config["deadline"],
            ),
        )
        traffic.stop_arrivals()
        service.close()
        from .continuous_metrics import summarize

        write_json(
            metrics_dir / "continuous_performance.json",
            summarize(metrics_dir / "continuous_requests.jsonl", audit, config),
        )
