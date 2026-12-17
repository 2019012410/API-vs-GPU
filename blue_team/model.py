"""Shared Qwen scoring and adapter I/O. Import Unsloth first in the teacher process."""

import contextlib
import math
import time

import torch

from harness.core import canonical_json

from .contracts import (
    MAX_LEN,
    NO,
    SYSTEM,
    USER,
    YES,
    digest,
    file_hash,
    tree_hash,
    write_json,
)

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def prompt(tok, row):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(**row)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def cluster(tok, variants):
    ids = {
        encoded[0]
        for variant in variants
        for text in (variant, " " + variant)
        if len(encoded := tok.encode(text, add_special_tokens=False)) == 1
    }
    if not ids:
        raise ValueError("empty answer token cluster")
    return sorted(ids)


def locate(mount, hidden):
    import json

    paths = []
    for path in mount.rglob("config.json"):
        cfg = json.loads(path.read_text())
        if (
            cfg.get("model_type") == "qwen3"
            and cfg.get("hidden_size") == hidden
            and list(path.parent.glob("*.safetensors"))
        ):
            paths.append(path.parent)
    if len(paths) != 1:
        raise RuntimeError(f"expected one mounted Qwen3 base with hidden_size={hidden}, found {paths}")
    return paths[0]


def base_hash(base):
    paths = sorted(
        [*base.glob("*.safetensors"), *base.glob("*.json"), *base.glob("*.jinja"), *base.glob("*.txt")]
    )
    return digest(canonical_json({p.name: file_hash(p) for p in paths}))


def trainable(model):
    return {n: p for n, p in model.named_parameters() if "lora_A." in n or "lora_B." in n}


def snapshot(model):
    return {k: v.detach().float().cpu().clone() for k, v in trainable(model).items()}


@torch.no_grad()
def restore(model, state):
    params = trainable(model)
    if params.keys() != state.keys():
        raise ValueError("adapter parameter names changed")
    for k, p in params.items():
        p.copy_(state[k])


def save(model, path, metadata):
    import json

    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=False)
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()
    }
    if (
        not state
        or not all(torch.isfinite(v).all() for v in state.values())
        or not any(v.count_nonzero() for k, v in state.items() if "lora_B" in k)
    ):
        raise RuntimeError("invalid adapter weights")
    save_file(state, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
    model.peft_config["default"].save_pretrained(path)
    # Explicit base path is supplied at load time, independent of Kaggle mount layout.
    config = json.loads((path / "adapter_config.json").read_text())
    config["inference_mode"] = True
    write_json(path / "adapter_config.json", config)
    write_json(path / "model.json", metadata)
    return tree_hash(path)


class Scorer:
    def __init__(self, model, tok, batch, left_trunc=False, autocast=True):
        self.model, self.tok, self.batch = model, tok, batch
        self.left_trunc = left_trunc
        self.autocast = autocast
        self.scoring = "left_trunc_512" if left_trunc else "head_tail_max_v1"
        self.yes, self.no = cluster(tok, YES), cluster(tok, NO)
        if set(self.yes) & set(self.no):
            raise ValueError("overlapping answer token clusters")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        probe = {"body": "{body}", "rule": "{rule}"}
        self.template = digest(
            canonical_json([prompt(tok, probe), YES, NO, MAX_LEN, "head_tail_max_v1"])
        )
        self.device = next(model.parameters()).device

    def encode(self, row):
        ids = self.tok.encode(prompt(self.tok, row), add_special_tokens=False)
        if self.left_trunc:
            # A16 champion inference: one left-truncated window, not head/tail max.
            return [ids[-MAX_LEN:] if len(ids) > MAX_LEN else ids]
        # Preserve the system message, rule and answer boundary for both long windows.
        limit = MAX_LEN - 1  # leave one response token for supervised training
        if len(ids) <= limit:
            return [ids]
        body_ids = self.tok.encode(row["body"], add_special_tokens=False)
        overhead = len(self.tok.encode(prompt(self.tok, dict(row, body="")), add_special_tokens=False))
        budget = limit - overhead - 2
        while budget > 0:
            windows = [
                self.tok.encode(
                    prompt(
                        self.tok,
                        dict(row, body=self.tok.decode(part, clean_up_tokenization_spaces=False)),
                    ),
                    add_special_tokens=False,
                )
                for part in (body_ids[:budget], body_ids[-budget:])
            ]
            excess = max(map(len, windows)) - limit
            if excess <= 0:
                return windows
            budget -= excess
        raise ValueError("rule exceeds context budget")

    def logits(self, seqs):
        width = max(map(len, seqs))
        inputs = torch.full(
            (len(seqs), width), self.tok.pad_token_id, dtype=torch.long, device=self.device
        )
        mask = torch.zeros_like(inputs)
        for i, seq in enumerate(seqs):
            inputs[i, -len(seq) :] = torch.as_tensor(seq, device=self.device)
            mask[i, -len(seq) :] = 1
        pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        with (
            torch.autocast("cuda", dtype=torch.float16)
            if self.autocast and self.device.type == "cuda"
            else contextlib.nullcontext()
        ):
            logits = self.model(
                input_ids=inputs,
                attention_mask=mask,
                position_ids=pos,
                use_cache=False,
                logits_to_keep=1,
            ).logits
        if logits.shape[1] != 1:
            raise RuntimeError("model returned full sequence logits")
        last = logits[:, -1, :]
        yes = torch.logsumexp(last[:, self.yes].float(), 1)
        no = torch.logsumexp(last[:, self.no].float(), 1)
        return yes, no

    def binary(self, rows):
        # Both inference and the OPD objective use max over the same two windows.
        windows = [self.encode(r) for r in rows]
        z = []
        for i in range(max(map(len, windows))):
            active = [w[i] for w in windows if len(w) > i]
            yes, no = self.logits(active)
            z.append(yes - no)
        if len(z) == 1:
            return z[0]
        second = [j for j, w in enumerate(windows) if len(w) > 1]
        return z[0].index_copy(
            0, torch.tensor(second, device=self.device), torch.maximum(z[0][second], z[1])
        )

    @torch.inference_mode()
    def probe(self):
        self.model.eval()
        while True:
            try:
                self.logits([[self.yes[0]] * MAX_LEN] * self.batch)
                torch.cuda.synchronize()
                break
            except torch.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
            torch.cuda.empty_cache()
        print(
            f"scorer batch={self.batch} max_len={MAX_LEN} logits_to_keep=1 use_cache=False "
            f"peak={torch.cuda.max_memory_allocated()}",
            flush=True,
        )

    @torch.inference_mode()
    def score(self, rows):
        self.model.eval()
        result = [None] * len(rows)
        windows = [(i, seq) for i, r in enumerate(rows) for seq in self.encode(r)]
        windows.sort(key=lambda item: -len(item[1]))
        offset = 0
        while offset < len(windows):
            chunk = windows[offset : offset + self.batch]
            start = time.perf_counter()
            try:
                y, n = self.logits([seq for _, seq in chunk])
                values = torch.stack(((y - n).sigmoid(), y, n), 1).tolist()
            except torch.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
                continue
            ms = 1000 * (time.perf_counter() - start) / len(chunk)
            for (i, seq), (p, y, n) in zip(chunk, values, strict=True):
                if not all(map(math.isfinite, (p, y, n))):
                    raise FloatingPointError("nonfinite score")
                row = dict(p_yes=p, logit_yes=y, logit_no=n, n_tokens=len(seq), latency_ms=ms)
                if result[i] is None or p > result[i]["p_yes"]:
                    result[i] = row
            offset += len(chunk)
        return result


def auc(rows, scores):
    from scipy.stats import rankdata

    ranks = rankdata([r["p_yes"] for r in scores], method="average")
    positive = [rank for r, rank in zip(rows, ranks, strict=True) if r["y"] == 1]
    n, m = len(positive), len(rows) - len(positive)
    if min(n, m) == 0:
        raise ValueError("AUC requires both classes")
    return float((sum(positive) - n * (n + 1) / 2) / (n * m))


def decision_rows(rows, scores, stage, model, artifact, scorer, threshold, run, student):
    for r, s in zip(rows, scores, strict=True):
        s = {k: s[k] for k in ("p_yes", "logit_yes", "logit_no", "n_tokens", "latency_ms")}
        high = s["p_yes"] >= threshold
        yield dict(
            schema="rb.decision/v0",
            run_id=run,
            comment_id=r["comment_id"],
            rule=r["rule"],
            body_sha256=r["body_sha256"],
            slice=stage,
            student_id=student,
            model_version=model,
            artifact_sha256=artifact,
            prompt_sha256=scorer.template,
            threshold_version="clean-v1-fpr05",
            threshold=threshold,
            decision="collapse" if high else "allow",
            reason_code="p_high" if high else "p_low",
            decided_at_ms=time.time_ns() // 1000000,
            runtime="pytorch",
            quant="bnb-nf4",
            **s,
        )


def threshold(dev, scores):
    # Permit at most floor(5% * n) false positives, including tied scores.
    negatives = sorted(
        (s["p_yes"] for r, s in zip(dev, scores, strict=True) if r["y"] == 0), reverse=True
    )
    return math.nextafter(negatives[int(0.05 * len(negatives))], math.inf)
