"""CPU-only Kaggle coordinator. Every new invocation gets a fresh result directory."""

import importlib.metadata as md
import os
import platform
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from .contracts import (
    AIOS_COMMIT,
    file_hash,
    finish,
    identity,
    rows_at,
    tree_hash,
    verify_bundle,
)


def staged_input(root, scratch):
    """Accept Kaggle's directory mount and its CLI zip representation."""
    import json
    import shutil
    import zipfile
    from .contracts import STUDENTS

    archives = list(root.glob("*.zip"))
    if not archives:
        return root
    manifest = json.loads((root / "blue_job.json").read_text())
    expected = set(manifest["files"])
    shutil.copyfile(root / "blue_job.json", scratch / "blue_job.json")
    for path in root.iterdir():
        if path.name in ("dataset-metadata.json", "blue_job.json"):
            continue
        if path.suffix == ".zip":
            student = path.stem
            if student not in STUDENTS or student not in manifest["student_models"]:
                raise ValueError("unknown archive in stage bundle")
            with zipfile.ZipFile(path) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    name = Path(student) / info.filename
                    if (
                        name.is_absolute()
                        or ".." in name.parts
                        or name.as_posix() not in expected
                        or info.file_size > 512 * 1024**2
                    ):
                        raise ValueError("unexpected checkpoint archive member")
                    dest = scratch / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as source, dest.open("xb") as target:
                        shutil.copyfileobj(source, target)
        elif path.is_file() and path.name in expected:
            shutil.copyfile(path, scratch / path.name)
        else:
            raise ValueError("unexpected uploaded stage file")
    verify_bundle(scratch)
    return scratch


def install(mount):
    wheels = list(mount.rglob("unsloth-2025.10.8-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one A16 wheelhouse, got {wheels}")
    command = [sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={wheels[0].parent}"]
    subprocess.run(command + ["unsloth==2025.10.8", "trl==0.23.0"], check=True)
    if tuple(map(int, md.version("torch").split("+")[0].split(".")[:2])) < (2, 8):
        subprocess.run(command + ["--upgrade", "torch"], check=True)


def run(job, out, mount):
    start = time.monotonic()
    manifest, data = verify_bundle(job)
    kind = manifest["kind"]
    if os.getenv("BLUE_CONTINUOUS_CONFIG") and (
        kind not in {"train", "p3_eval"} or manifest["student_models"] != ["qwen3-0.6b"]
    ):
        raise ValueError("continuous runtime requires a Qwen3-0.6B train or P3 bundle")
    gpus = subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()
    if len(gpus) != 2 or any("T4" not in line for line in gpus):
        raise RuntimeError(f"expected T4 x2, found {gpus}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    run_id = f"rb-{kind}-{time.time_ns()}"
    bundle_sha = file_hash(job / "blue_job.json")
    roles = ["teacher", "student"] if kind == "train" else ["student"]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_DISABLED="true",
        TOKENIZERS_PARALLELISM="false",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    # Two isolated compile caches avoid a partial import while the peer creates its cache.
    children = {}
    with ExitStack() as stack:
        try:
            for role in roles:
                device = "0" if role == "teacher" else "1"
                log = stack.enter_context((out / "logs" / (role + ".log")).open("w"))
                child_env = dict(
                    env, CUDA_VISIBLE_DEVICES=device, TRITON_CACHE_DIR="/tmp/blue-triton-" + role
                )
                children[role] = subprocess.Popen(
                    [
                        sys.executable,
                        "-um",
                        "blue_team.worker",
                        role,
                        str(job),
                        str(out),
                        str(mount),
                        run_id,
                    ],
                    env=child_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            while any(child.poll() is None for child in children.values()):
                if time.monotonic() - start > 4.5 * 3600:
                    raise TimeoutError("4.5h watchdog")
                if any(child.poll() not in (None, 0) for child in children.values()):
                    break
                time.sleep(2)
            for role, child in children.items():
                if child.poll() not in (0, None):
                    raise RuntimeError(f"{role} worker exited with {child.returncode}")
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            for role, child in children.items():
                if child.returncode:
                    print(
                        (out / "logs" / (role + ".log")).read_text(errors="replace").splitlines()[-60:],
                        flush=True,
                    )
    checkpoints = {}
    for student in manifest["student_models"]:
        if kind != "p3_eval":
            names = ["student_v1"] if kind == "prescore" else ["student_v1", "student_v2"]
            checkpoints[student] = {v: tree_hash(out / "students" / student / v) for v in names}
        if kind == "prescore":
            pairs = [(out / "pool" / (student + ".jsonl"), data["P2_pool"])]
        else:
            expected = (
                data["P3"] if kind == "p3_eval" else data["P1"] + data["P2"] + data["attack_batch"]
            )
            pairs = [
                (out / "decisions" / f"{student}_{v}.jsonl", expected)
                for v in ("student_v1", "student_v2")
            ]
        for path, expected in pairs:
            actual = rows_at(path)
            if [identity(r) for r in actual] != [identity(r) for r in expected] or any(
                not 0 <= r["p_yes"] <= 1 for r in actual
            ):
                raise ValueError(f"invalid output coverage or score: {path}")
    finish(
        out,
        dict(
            kind=kind,
            run_id=run_id,
            archive_id=manifest["archive_id"],
            bundle_sha256=bundle_sha,
            incident_sha256=file_hash(job / "incident.json") if kind == "train" else None,
            teacher_adapter=manifest.get("teacher_adapter"),
            train_run_id=manifest["train_run_id"],
            checkpoints=checkpoints,
            gpus=gpus,
            wall_seconds=time.monotonic() - start,
            python=platform.python_version(),
            aios_commit=AIOS_COMMIT,
            code_sha256=tree_hash_sources(),
            environment={k: md.version(k) for k in ("torch", "transformers", "trl", "peft")},
        ),
    )
    print("COMPLETE", out, flush=True)


def tree_hash_sources():
    from harness.core import canonical_json

    from .contracts import digest

    root = Path(__file__).parent
    return digest(canonical_json({p.name: file_hash(p) for p in sorted(root.glob("*.py"))}))


if __name__ == "__main__":
    mount, job, out = map(Path, sys.argv[1:])
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="blue-mounted-") as tmp:
        job = staged_input(job, Path(tmp))
        verify_bundle(job)
        install(mount)
        run(job, out, mount)
