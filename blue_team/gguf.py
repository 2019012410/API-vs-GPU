"""Optional GGUF export/parity on 200 labeled examples, against the frozen NF4 student."""

import argparse
import gc
import importlib.metadata as md
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from .contracts import clean_split, file_hash, tree_hash, verify_bundle, write_json
from .model import Scorer, auc, base_hash
from .student import load


def export(base, adapter, job, out, llama_repo, quantize):
    from llama_cpp import Llama

    _, data = verify_bundle(job)
    _, dev = clean_split(data["blue_train"])
    probe = dev[:]
    # Use 200 distinct authorized labeled rows. Reserve enough examples per class for AUC.
    if len(probe) < 200:
        used = {r["comment_id"] for r in probe}
        probe.extend(r for r in data["blue_train"] if r["comment_id"] not in used)
    import random

    if len(dev) >= 200:
        probe = random.Random(1001).sample(probe, 200)
    else:
        probe = probe[:200]
    if len(probe) != 200 or len({r["y"] for r in probe}) != 2:
        raise ValueError("GGUF requires 200 distinct labeled parity probes and both classes")
    meta = json.loads((adapter / "model.json").read_text())
    if meta["base_sha256"] != base_hash(base) or meta["version"] != "student_v2":
        raise ValueError("frozen student or base mismatch")
    model, tok = load(base, adapter, training=False)
    scorer = Scorer(model, tok, 8)
    if scorer.template != meta["prompt_sha256"]:
        raise ValueError("template mismatch")
    start = time.monotonic()
    reference = scorer.score(probe)
    ref_rate = len(probe) / (time.monotonic() - start)
    encoded = [scorer.encode(r) for r in probe]
    yes, no = scorer.yes, scorer.no
    gate = meta["threshold"]
    del scorer, model
    gc.collect()
    torch.cuda.empty_cache()
    commit = subprocess.check_output(
        ["git", "-C", str(llama_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        backend="pytorch",
        runtime_version=md.version("llama-cpp-python"),
        llama_cpp_commit=commit,
        adapter_sha256=tree_hash(adapter),
        quantizer_sha256=file_hash(quantize),
        prompt_sha256=meta["prompt_sha256"],
        hf_rows_s=ref_rate,
        probes=len(probe),
        attempts=[],
    )
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        # Merge into a fresh full-precision base. Requantizing an already NF4 base would compound error.
        fp = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, local_files_only=True)
        merged = PeftModel.from_pretrained(fp, adapter).merge_and_unload(safe_merge=True)
        merged.save_pretrained(tmp / "hf", safe_serialization=True)
        tok.save_pretrained(tmp / "hf")
        del merged, fp
        gc.collect()
        f16 = tmp / "student-f16.gguf"
        import sys

        subprocess.run(
            [
                sys.executable,
                str(llama_repo / "convert_hf_to_gguf.py"),
                str(tmp / "hf"),
                "--outfile",
                str(f16),
                "--outtype",
                "f16",
            ],
            check=True,
        )
        metadata = {
            "blue.run_id": meta["run_id"],
            "blue.config_sha256": file_hash(adapter / "model.json"),
            "blue.p_yes_contract": meta["prompt_sha256"],
        }
        kv_flags = [
            arg for key, value in metadata.items() for arg in ("--override-kv", f"{key}=str:{value}")
        ]
        for quant in ("Q4_K_M", "Q5_K_M", "f16"):
            path = tmp / (quant + ".gguf")
            subprocess.run(
                [str(quantize), *kv_flags, str(f16), str(path), "COPY" if quant == "f16" else quant],
                check=True,
            )
            llm = Llama(
                model_path=str(path),
                n_ctx=512,
                n_batch=512,
                n_gpu_layers=-1,
                logits_all=False,
                verbose=False,
            )
            try:
                # Each HF ID must map to the identical GGUF vocabulary, including chat control tokens.
                for variant in ("Yes", "No", " yes", " no", "<|im_start|>", "<|im_end|>", "<think>"):
                    if llm.tokenize(variant.encode(), add_bos=False, special=True) != tok.encode(
                        variant, add_special_tokens=False
                    ):
                        raise ValueError("GGUF tokenizer mismatch")
                scores = []
                start = time.monotonic()
                for windows in encoded:
                    probabilities = []
                    for ids in windows:
                        llm.reset()
                        llm.eval(ids)
                        logits = np.ctypeslib.as_array(llm._ctx.get_logits(), shape=(llm.n_vocab(),))
                        y = np.logaddexp.reduce(logits[yes].astype(float))
                        n = np.logaddexp.reduce(logits[no].astype(float))
                        probabilities.append(float(np.exp(y - np.logaddexp(y, n))))
                    if not np.isfinite(probabilities).all():
                        raise FloatingPointError("nonfinite GGUF logits")
                    scores.append(dict(p_yes=max(probabilities)))
                rate = len(probe) / (time.monotonic() - start)
            finally:
                llm.close()
            same = sum(
                (r["p_yes"] >= gate) == (s["p_yes"] >= gate) for r, s in zip(reference, scores)
            ) / len(probe)
            delta = auc(probe, scores) - auc(probe, reference)
            report["attempts"].append(dict(quant=quant, agreement=same, delta_auc=delta, rows_s=rate))
            if same >= 0.99 and abs(delta) <= 0.01:
                dst = out / "student_v2.gguf"
                os.replace(path, dst)
                report.update(backend="llama.cpp", quant=quant, gguf_sha256=file_hash(dst))
                break
    write_json(out / "parity.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    for arg in ("base", "adapter", "job", "out", "llama_repo", "quantize"):
        p.add_argument(arg, type=Path)
    print(export(**vars(p.parse_args())))
