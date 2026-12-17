"""Champion A16 teacher adapter, scored with the A16 inference path.

The A16 adapter is loaded from a separate private Dataset as a plain
transformers + PEFT model (no Unsloth), with single-window left truncation and
no autocast, matching kernels/A_champion_baseline/infer_ddp.py. The fallback
SFT path remains for train bundles without a teacher_adapter block.
"""

import json
import random
from pathlib import Path

from .contracts import (
    SEED,
    SYSTEM,
    TEACHER,
    TEACHER_ADAPTER_VERSION,
    USER,
    clean_split,
    file_hash,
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

RESPONSE = "<think>\n\n</think>\n\n"
# Recorded by the A16 champion-baseline run (kernels/out_A16). Used only to
# mark the provenance of the loaded adapter, not to re-train it.
CHAMPION_SFT = {
    "source": "champion_a16",
    "epoch": 1.0,
    "train_loss": 0.9004095443865148,
    "train_runtime": 1706.3494,
    "train_samples_per_second": 1.15,
    "train_steps_per_second": 0.072,
    "train_rows": 1962,
    "max_len": 256,
}


def fit(scorer, rows, directory, steps=-1, lr=1.5e-4):
    # This fallback path is the only one that uses Unsloth/TRL; keep the import
    # order (Unsloth before TRL/transformers) out of the champion inference path.
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    import torch
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTConfig, SFTTrainer

    model, tok = scorer.model, scorer.tok
    FastLanguageModel.for_training(model)
    ids = []
    expected = []
    for row in rows:
        answer = tok.encode("Yes" if row["y"] else "No", add_special_tokens=False)
        if len(answer) != 1:
            raise ValueError("canonical response must be one token")
        for seq in scorer.encode(row):
            ids.append(seq + answer)
            expected.append(answer)
    data = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(seq) for seq in ids]})
    config = SFTConfig(
        output_dir=str(directory),
        max_length=512,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        max_steps=steps,
        learning_rate=lr,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_steps=0,
        logging_steps=5,
        optim="adamw_8bit",
        seed=SEED,
        save_strategy="no",
        report_to="none",
        fp16=True,
        bf16=False,
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=data,
        args=config,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tok),
    )
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user", response_part=RESPONSE
    )
    for row, target in zip(trainer.train_dataset, expected, strict=True):
        if [t for t in row["labels"] if t != -100] != target:
            raise ValueError("unexpected supervised response span")
    metrics = trainer.train().metrics
    del trainer
    torch.cuda.empty_cache()
    FastLanguageModel.for_inference(model)
    return metrics


def fit_a16(model, tok, rows, directory):
    """Champion A16 SFT recipe: train.csv + full test.csv examples, 4,000 rows.

    Mirrors kernels/A_champion_baseline/train.py: full conversations rendered
    with add_generation_prompt=False and sliced by -11, 256-token SFTTrainer,
    batch 4 x grad_accum 4, 1 epoch, answer-only loss.
    """
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    import torch
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTConfig, SFTTrainer

    FastLanguageModel.for_training(model)
    convos = []
    for row in rows:
        convos.append(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER.format(**row)},
                {"role": "assistant", "content": "Yes" if int(row["y"]) == 1 else "No"},
            ]
        )
    ds = Dataset.from_dict({"conversations": convos})

    def formatting(examples):
        return {
            "text": [
                tok.apply_chat_template(
                    c,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )[:-11]
                for c in examples["conversations"]
            ]
        }

    ds = ds.map(formatting, batched=True, remove_columns=["conversations"])
    for text in ds["text"][:2]:
        if not text.rstrip().endswith(("Yes", "No")):
            raise ValueError("A16 chat template does not end at the answer")
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=256,
        packing=False,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tok),
        args=SFTConfig(
            output_dir=str(directory),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=1,
            learning_rate=1.5e-4,
            weight_decay=0.01,
            lr_scheduler_type="linear",
            warmup_steps=0,
            logging_steps=10,
            optim="adamw_8bit",
            seed=SEED,
            save_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
            fp16=True,
            bf16=False,
        ),
    )
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user", response_part=RESPONSE
    )
    metrics = trainer.train().metrics
    del trainer
    torch.cuda.empty_cache()
    FastLanguageModel.for_inference(model)
    return metrics


def _check_adapter(path, expected, base):
    """Verify the mounted champion adapter against the train bundle hashes."""
    if expected is None:
        raise ValueError("champion teacher adapter metadata missing")
    if expected.get("version") != TEACHER_ADAPTER_VERSION:
        raise ValueError("unknown champion teacher version")
    marker = json.loads((path / "teacher_adapter.json").read_text())
    model_meta = json.loads((path / "model.json").read_text())
    config = json.loads((path / "adapter_config.json").read_text())
    if (marker.get("role"), marker.get("version")) != ("champion_teacher", expected["version"]):
        raise ValueError("champion teacher marker mismatch")
    if (model_meta.get("role"), model_meta.get("version")) != (
        "champion_teacher",
        expected["version"],
    ):
        raise ValueError("champion teacher metadata mismatch")
    if marker.get("source_dataset") != expected["source_dataset"]:
        raise ValueError("champion teacher dataset mismatch")
    if file_hash(path / "adapter_model.safetensors") != expected["adapter_sha256"]:
        raise ValueError("champion teacher adapter hash mismatch")
    if file_hash(path / "adapter_config.json") != expected["config_sha256"]:
        raise ValueError("champion teacher config hash mismatch")
    if file_hash(path / "model.json") != expected["model_sha256"]:
        raise ValueError("champion teacher metadata hash mismatch")
    if model_meta.get("adapter_model_sha256") != expected["adapter_sha256"]:
        raise ValueError("champion teacher metadata adapter hash mismatch")
    if (
        model_meta.get("base_sha256") != expected["base_sha256"]
        or base_hash(base) != expected["base_sha256"]
    ):
        raise ValueError("champion teacher base hash mismatch")
    if model_meta.get("prompt_sha256") != expected["prompt_sha256"]:
        raise ValueError("champion teacher prompt hash mismatch")
    if (
        config.get("r") != 16
        or config.get("lora_alpha") != 32
        or set(config.get("target_modules", [])) != set(MODULES)
    ):
        raise ValueError("champion teacher adapter topology mismatch")
    if model_meta.get("r") != 16 or model_meta.get("alpha") != 32:
        raise ValueError("champion teacher metadata topology mismatch")
    return model_meta


def _check_prompt(model_meta, expected, scorer):
    if (
        model_meta.get("prompt_sha256") != scorer.template
        or expected["prompt_sha256"] != scorer.template
    ):
        raise ValueError("champion teacher prompt template mismatch")


def load_champion(base, adapter):
    """A16 infer_ddp.py loading path: plain PEFT + bnb, no Unsloth."""
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(str(base), local_files_only=True)
    quant = getattr(cfg, "quantization_config", None)
    if quant is not None:
        if isinstance(quant, dict):
            quant["bnb_4bit_compute_dtype"] = "float16"
        else:
            try:
                quant.bnb_4bit_compute_dtype = "float16"
            except Exception:
                pass
    model = AutoModelForCausalLM.from_pretrained(
        str(base),
        config=cfg,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    try:
        model.config._attn_implementation = "sdpa"
    except Exception:
        pass
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def run(data, out, mount, run_id, adapter=None, expected=None):
    import bitsandbytes as bnb
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    base = locate(mount, 5120)
    root = out / "teacher"
    train, dev = clean_split(data["blue_train"])
    support = data["support_S"]
    meta = dict(
        base_source=TEACHER,
        base_sha256=base_hash(base),
        r=16,
        alpha=32,
        max_len=512,
        compute_dtype="float16",
        trainable_tensors=560,
    )
    if expected is not None:
        if adapter is None:
            raise ValueError("champion teacher adapter is not mounted")
        if expected.get("ttt", True):
            raise ValueError(
                "champion A16 inference path does not train TTT; rebuild with --no-teacher-ttt"
            )
        adapter = Path(adapter)
        model_meta = _check_adapter(adapter, expected, base)
        model, tok = load_champion(base, adapter)
        if (
            len(trainable(model)) != 560
            or model.config.num_hidden_layers != 40
            or sum(p.numel() for p in trainable(model).values()) != 64225280
        ):
            raise ValueError("champion teacher adapter differs from A16 topology")
        scorer = Scorer(model, tok, 4, left_trunc=True, autocast=False)
        scorer.probe()
        _check_prompt(model_meta, expected, scorer)
        meta.update(
            prompt_sha256=scorer.template,
            init="champion_a16",
            scoring=scorer.scoring,
            source_adapter_sha256=expected["adapter_sha256"],
            source_dataset=expected["source_dataset"],
            source_version=expected["version"],
            source_private_auc=expected["private_auc"],
            train_rows=expected["train_rows"],
            train_max_len=expected["train_max_len"],
            train_data="champion_a16",
        )
        sft = dict(CHAMPION_SFT)
        dev_in_sample = True
        ttt_enabled = False
    elif "teacher_train" in data:
        from unsloth import FastLanguageModel
        from unsloth.chat_templates import get_chat_template

        model, tok = FastLanguageModel.from_pretrained(
            model_name=str(base),
            max_seq_length=256,
            dtype=torch.float16,
            load_in_4bit=True,
            device_map={"": 0},
            local_files_only=True,
        )
        quant = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
        if not quant:
            raise ValueError("teacher base has no 4-bit modules")
        for layer in quant:
            layer.compute_dtype = torch.float16
            layer.compute_type_is_set = True
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=MODULES,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=SEED,
        )
        if (
            len(trainable(model)) != 560
            or model.config.num_hidden_layers != 40
            or sum(p.numel() for p in trainable(model).values()) != 64225280
        ):
            raise ValueError("teacher adapter differs from A16 topology")
        tok = get_chat_template(tok, chat_template="qwen-3")
        sft = fit_a16(model, tok, data["teacher_train"], root / "trainer_sft")
        scorer = Scorer(model, tok, 4)
        scorer.probe()
        meta.update(
            prompt_sha256=scorer.template,
            init="champion_sft_full",
            scoring=scorer.scoring,
            train_data="teacher_train",
            train_rows=len(data["teacher_train"]),
            train_max_len=256,
        )
        dev_in_sample = True
        ttt_enabled = True
    else:
        from unsloth import FastLanguageModel
        from unsloth.chat_templates import get_chat_template

        model, tok = FastLanguageModel.from_pretrained(
            model_name=str(base),
            max_seq_length=512,
            dtype=torch.float16,
            load_in_4bit=True,
            device_map={"": 0},
            local_files_only=True,
        )
        quant = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
        if not quant:
            raise ValueError("teacher base has no 4-bit modules")
        for layer in quant:
            layer.compute_dtype = torch.float16
            layer.compute_type_is_set = True
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=MODULES,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=SEED,
        )
        if (
            len(trainable(model)) != 560
            or model.config.num_hidden_layers != 40
            or sum(p.numel() for p in trainable(model).values()) != 64225280
        ):
            raise ValueError("teacher adapter differs from A16 topology")
        tok = get_chat_template(tok, chat_template="qwen-3")
        scorer = Scorer(model, tok, 4)
        scorer.probe()
        meta.update(
            prompt_sha256=scorer.template,
            init="sft",
            scoring=scorer.scoring,
            train_data="blue_train",
            train_rows=len(train),
            train_max_len=512,
        )
        sft = fit(scorer, train, root / "trainer_sft")
        dev_in_sample = False
        ttt_enabled = True

    v1 = snapshot(model)
    sha = save(model, root / "teacher_v1", dict(meta, version="teacher_v1"))
    dev_pre = scorer.score(dev)
    gate = threshold(dev, dev_pre)
    baseline = auc(dev, dev_pre)

    def accuracy(scores):
        return sum((p["p_yes"] >= 0.5) == r["y"] for p, r in zip(scores, support, strict=True)) / len(
            support
        )

    support_pre = accuracy(scorer.score(support))

    def decisions(version, artifact):
        records = []
        for name in ("P1", "P2", "attack_batch"):
            records.extend(
                decision_rows(
                    data[name],
                    scorer.score(data[name]),
                    "P2_pool" if name == "attack_batch" else name,
                    version,
                    artifact,
                    scorer,
                    gate,
                    run_id,
                    "teacher",
                )
            )
        write_rows(out / "decisions" / (version + ".jsonl"), records)

    decisions("teacher_v1", sha)
    if ttt_enabled:
        replay = random.Random(SEED).sample(train, 200)
        ttt = fit(scorer, support + replay, root / "trainer_ttt", 20, 5e-5)
        deltas = [
            (p.detach().float().cpu() - v1[k]).abs().sum().item()
            for k, p in trainable(model).items()
        ]
        changed = sum(d > 0 for d in deltas) / len(deltas)
        if not sum(deltas) > 0 or changed < 0.9:
            raise RuntimeError("TTT failed adapter update check")
        candidate_auc = auc(dev, scorer.score(dev))
        support_after = accuracy(scorer.score(support))
        kept = candidate_auc >= baseline - 0.01 and support_after >= support_pre
        if not kept:
            FastLanguageModel.for_training(model)
            restore(model, v1)
            FastLanguageModel.for_inference(model)
        decision = "keep" if kept else "rollback"
    else:
        ttt = None
        deltas = []
        changed = 0.0
        candidate_auc = baseline
        support_after = support_pre
        kept = False
        decision = "skipped"
    model.requires_grad_(False)
    sha = save(
        model,
        root / "teacher_v2",
        dict(meta, version="teacher_v2", ttt_kept=kept, ttt=decision),
    )
    rows = data["attack_batch"]
    scores = scorer.score(rows)
    soft = [
        dict(
            schema="rb.softlabel/v0",
            comment_id=r["comment_id"],
            body_sha256=r["body_sha256"],
            rule=r["rule"],
            model_version="teacher_v2",
            adapter_sha256=sha,
            prompt_sha256=scorer.template,
            p_teacher=s["p_yes"],
            n_tokens=s["n_tokens"],
        )
        for r, s in zip(rows, scores, strict=True)
    ]
    path = root / "soft_p2.parquet"
    table = pa.Table.from_pylist(soft)
    index = table.schema.get_field_index("p_teacher")
    pq.write_table(table.set_column(index, "p_teacher", table.column(index).cast(pa.float32())), path)
    write_json(root / "soft_ready.json", dict(soft_sha256=file_hash(path), adapter_sha256=sha))
    decisions("teacher_v2", sha)
    write_json(
        out / "metrics" / "teacher_ttt.json",
        dict(
            clean_auc_before=baseline,
            clean_auc_candidate=candidate_auc,
            support_acc_before=support_pre,
            support_acc_candidate=support_after,
            changed_tensor_fraction=changed,
            weight_delta_l1=sum(deltas),
            decision=decision,
            init=meta.get("init"),
            scoring=meta.get("scoring"),
            train_data=meta.get("train_data"),
            train_rows=meta.get("train_rows"),
            train_max_len=meta.get("train_max_len"),
            source_adapter_sha256=meta.get("source_adapter_sha256"),
            source_dataset=meta.get("source_dataset"),
            dev_in_sample=dev_in_sample,
            dev_source="blue_train_dev_in_sample" if dev_in_sample else "blue_train_dev",
            sft=sft,
            ttt=ttt,
        ),
    )
