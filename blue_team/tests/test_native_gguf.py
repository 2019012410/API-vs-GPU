"""Optional real-ABI regression. Set BLUE_LLAMA_REPO and BLUE_LLAMA_LIBDIR to a CPU or CUDA build."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from blue_team.contracts import file_hash, write_json
from blue_team.gguf_runtime import SharedGGUF, build_bridge


@unittest.skipUnless(
    os.getenv("BLUE_LLAMA_REPO") and os.getenv("BLUE_LLAMA_LIBDIR"), "llama.cpp build required"
)
class NativeGGUFTest(unittest.TestCase):
    def test_adapter_switch_invalidates_graph_for_one_context(self):
        repo = Path(os.environ["BLUE_LLAMA_REPO"])
        libdir = Path(os.environ["BLUE_LLAMA_LIBDIR"])
        sys.path.insert(0, str(repo / "gguf-py"))
        try:
            import gguf
        finally:
            sys.path.pop(0)
        rng = np.random.default_rng(42)

        def finish(writer):
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bridge = root / "libblue.so"
            build_bridge(repo, libdir, bridge)
            w = gguf.GGUFWriter(root / "base.gguf", "qwen3")
            w.add_name("test-qwen3")
            w.add_embedding_length(256)
            w.add_head_count(4)
            w.add_head_count_kv(4)
            w.add_context_length(512)
            w.add_feed_forward_length(256)
            w.add_block_count(1)
            w.add_layer_norm_rms_eps(1e-6)
            w.add_rope_freq_base(10000.0)
            w.add_tokenizer_model("llama")
            w.add_token_list(["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(253)])
            w.add_bos_token_id(1)
            w.add_eos_token_id(2)
            for name in (
                "token_embd",
                "output",
                "blk.0.attn_q",
                "blk.0.attn_k",
                "blk.0.attn_v",
                "blk.0.attn_output",
                "blk.0.ffn_gate",
                "blk.0.ffn_up",
                "blk.0.ffn_down",
            ):
                w.add_tensor(
                    name + ".weight", (rng.standard_normal((256, 256)) * 0.04).astype("float32")
                )
            for name in (
                "output_norm",
                "blk.0.attn_norm",
                "blk.0.ffn_norm",
                "blk.0.attn_q_norm",
                "blk.0.attn_k_norm",
            ):
                width = 64 if name.endswith(("q_norm", "k_norm")) else 256
                w.add_tensor(name + ".weight", np.ones(width, dtype="float32"))
            finish(w)
            quant = root / "q4.gguf"
            subprocess.run(
                [str(libdir / "llama-quantize"), str(root / "base.gguf"), str(quant), "Q4_K_M"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            write_json(
                root / "base.json",
                dict(
                    file=quant.name, base_sha256="fixture", quant="Q4_K_M", gguf_sha256=file_hash(quant)
                ),
            )
            scorer = SimpleNamespace(
                yes=[3], no=[4], encode=lambda _: [[15, 42, 51, 16], [51, 42, 15, 16]]
            )
            backend = SharedGGUF(bridge, root / "base.json", "fixture", scorer, gpu=False)
            try:
                versions = []
                for i in range(2):
                    path = root / f"lora-{i}.gguf"
                    w = gguf.GGUFWriter(path, "qwen3")
                    w.add_type(gguf.GGUFType.ADAPTER)
                    w.add_string("adapter.type", "lora")
                    w.add_float32("adapter.lora.alpha", 4.0)
                    for suffix, shape in (("a", (4, 256)), ("b", (256, 4))):
                        w.add_tensor(
                            "blk.0.attn_v.weight.lora_" + suffix,
                            (rng.standard_normal(shape) * 0.25).astype("float32"),
                        )
                    finish(w)
                    versions.append(dict(adapter=str(path), adapter_sha256=file_hash(path)))
                for slot in ("A", "B"):
                    backend.bind(slot, versions[0])
                initial = backend.score("A", {})["p_yes"]
                for _ in range(3):
                    self.assertAlmostEqual(backend.score("B", {})["p_yes"], initial, places=5)
                    backend.bind("B", versions[1])
                    self.assertGreater(abs(backend.score("B", {})["p_yes"] - initial), 1e-4)
                    self.assertAlmostEqual(backend.score("A", {})["p_yes"], initial, places=5)
                    backend.bind("B", versions[0])
                self.assertAlmostEqual(backend.score("B", {})["p_yes"], initial, places=5)
            finally:
                backend.close()
