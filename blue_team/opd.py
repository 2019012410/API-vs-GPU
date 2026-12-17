"""Decision-level reverse KL, following TRL GKDTrainer beta=1 for binary logits."""

import random

import torch
from torch.nn import functional as F

from .contracts import SEED
from .model import restore, trainable


def reverse_kl(student_z, target_z, temperature=2.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    def log_probs(z):
        z = z.float() / temperature
        return torch.stack((F.logsigmoid(-z), F.logsigmoid(z)), dim=-1)

    student = log_probs(student_z)
    target = log_probs(target_z.detach())
    # kl_div(target, student) gives KL(student || target). Both sides use T.
    return (student.exp() * (student - target)).sum(-1).mean() * temperature**2


def prob_logits(values, device):
    return torch.logit(torch.as_tensor(values, dtype=torch.float32, device=device), eps=1e-6)


def agreement(scores, soft):
    return sum((r["p_yes"] >= 0.5) == (p >= 0.5) for r, p in zip(scores, soft, strict=True)) / len(soft)


class OPDTrainer:
    """One optimizer, EMA and sampling stream for successive frozen windows."""

    def __init__(self, scorer, lr=5e-4, decay=0.995):
        self.scorer = scorer
        self.decay = decay
        self.params = trainable(scorer.model)
        if not self.params or any(
            not p.requires_grad or p.dtype != torch.float32 for p in self.params.values()
        ):
            raise RuntimeError("OPD expects trainable fp32 adapters with a frozen 4-bit base")
        self.ema = {k: p.detach().clone() for k, p in self.params.items()}
        self.optim = torch.optim.AdamW(self.params.values(), lr=lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=scorer.device.type == "cuda")
        self.rng = random.Random(SEED)
        self.applied = 0

    def _loss(self, batch, soft, clean):
        scorer, model, rng = self.scorer, self.scorer.model, self.rng
        params, ema = self.params, self.ema
        # Resample using uncertainty of the CURRENT student. Only then fetch paired targets.
        candidates = rng.sample(range(len(batch)), min(len(batch), 2 * scorer.batch))
        with torch.no_grad():
            model.eval()
            ranking = scorer.binary([batch[i] for i in candidates]).abs().argsort().tolist()
        indices = [candidates[j] for j in ranking[: scorer.batch]]
        items = [batch[i] for i in indices]
        anchor = rng.sample(clean, min(len(clean), len(items)))
        targets = prob_logits([soft[i] for i in indices], scorer.device)
        # Restore live weights before creating the student autograd graph.
        live = {k: p.detach().clone() for k, p in params.items()}
        try:
            restore(model, ema)
            with torch.no_grad():
                ema_z = scorer.binary(items)
        finally:
            restore(model, live)
        model.train()
        z = scorer.binary(items)
        anchor_z = scorer.binary(anchor)
        hard = torch.tensor([r["y"] for r in anchor], device=scorer.device, dtype=torch.float32)
        loss = (
            reverse_kl(z, targets)
            + 0.3 * F.binary_cross_entropy_with_logits(anchor_z, hard)
            + 0.1 * reverse_kl(z, ema_z)
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite OPD loss")
        return loss

    def step(self, batch, soft, clean, accumulation=1, turn=None):
        from contextlib import nullcontext

        turn = turn or nullcontext
        optim, scaler, params, ema, decay = self.optim, self.scaler, self.params, self.ema, self.decay
        optim.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accumulation):
            with turn():
                loss = self._loss(batch, soft, clean) / accumulation
                scaler.scale(loss).backward()
                total += loss.item()
                if self.scorer.device.type == "cuda":
                    torch.cuda.synchronize(self.scorer.device)
        with turn():
            scaler.unscale_(optim)
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            applied = scaler.get_scale() >= previous_scale
            if applied:
                if not torch.isfinite(norm):
                    raise FloatingPointError("nonfinite OPD gradient")
                with torch.no_grad():
                    for k, p in params.items():
                        ema[k].lerp_(p.detach(), 1 - decay)
            if self.scorer.device.type == "cuda":
                torch.cuda.synchronize(self.scorer.device)
        self.applied += int(applied)
        return dict(loss=total, updated=applied)

    def state_dict(self):
        from .model import snapshot

        return dict(
            raw=snapshot(self.scorer.model),
            ema={k: p.detach().cpu().clone() for k, p in self.ema.items()},
            optimizer=self.optim.state_dict(),
            scaler=self.scaler.state_dict(),
            rng=self.rng.getstate(),
            applied=self.applied,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.scorer.device)
            if self.scorer.device.type == "cuda"
            else None,
        )

    def load_state_dict(self, state):
        restore(self.scorer.model, state["raw"])
        for k, p in self.ema.items():
            p.copy_(state["ema"][k])
        self.optim.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.rng.setstate(state["rng"])
        self.applied = state["applied"]
        torch.set_rng_state(state["torch_rng"])
        if self.scorer.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.scorer.device)


def update(scorer, batch, soft, clean, steps=150, lr=5e-4, decay=0.995):
    trainer = OPDTrainer(scorer, lr, decay)
    logs = [dict(step=i + 1, **trainer.step(batch, soft, clean)) for i in range(steps)]
    if not trainer.applied:
        raise RuntimeError("all OPD optimizer steps skipped")
    return trainer.ema, logs
