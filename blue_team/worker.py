import argparse
import json
import os
from pathlib import Path

from .contracts import SEED, rows_at


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["teacher", "student"])
    for name in ("job", "out", "mount"):
        p.add_argument(name, type=Path)
    p.add_argument("run_id")
    args = p.parse_args()
    manifest = json.loads((args.job / "blue_job.json").read_text())
    kind = manifest["kind"]
    if args.role == "teacher":
        from .teacher import run

        parts = ["blue_train", "P1", "P2", "support_S", "attack_batch", "teacher_train"]
    else:
        from .student import run

        parts = {
            "prescore": ["blue_train", "P2_pool"],
            "train": ["blue_train", "P1", "P2", "attack_batch"],
            "p3_eval": ["P3"],
        }[kind]
    import importlib.metadata as md

    import torch

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("expected one visible Tesla T4 per worker")
    print(
        "worker",
        args.role,
        "device",
        os.environ["CUDA_VISIBLE_DEVICES"],
        {k: md.version(k) for k in ("torch", "transformers", "peft", "bitsandbytes", "trl", "unsloth")},
        flush=True,
    )
    torch.manual_seed(SEED)
    data = {n: rows_at(args.job / (n + ".jsonl")) for n in parts}
    if args.role == "teacher":
        run(
            data,
            args.out,
            args.mount,
            args.run_id,
            adapter=os.getenv("BLUE_TEACHER_ADAPTER"),
            expected=manifest.get("teacher_adapter"),
        )
    else:
        for student in manifest["student_models"]:
            run(student, kind, data, args.job, args.out, args.mount, args.run_id)
            import gc

            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
