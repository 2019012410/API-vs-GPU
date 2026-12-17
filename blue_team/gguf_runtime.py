"""Shared llama.cpp model with separate scoring contexts and complete LoRA adapters."""

import argparse
import ctypes as ct
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .contracts import MAX_LEN, file_hash, write_json
from .model import base_hash


def build_bridge(repo, libdir, output):
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("gguf_backend.cpp")),
            "-I" + str(repo / "include"),
            "-I" + str(repo / "ggml/include"),
            "-L" + str(libdir),
            "-Wl,-rpath,$ORIGIN",
            "-Wl,-rpath," + str(libdir.resolve()),
            "-lllama",
            "-o",
            str(output),
        ],
        check=True,
    )


def prepare_base(repo, quantize, base, out):
    """Build an unadapted Q4 base once, with provenance tied to the HF checkpoint."""
    import tempfile

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        subprocess.run(
            [
                sys.executable,
                str(repo / "convert_hf_to_gguf.py"),
                str(base),
                "--outtype",
                "f16",
                "--outfile",
                str(tmp / "base-f16.gguf"),
            ],
            check=True,
        )
        dst = tmp / "base-Q4_K_M.gguf"
        subprocess.run([str(quantize), str(tmp / "base-f16.gguf"), str(dst), "Q4_K_M"], check=True)
        sha = file_hash(dst)
        name = sha[7:] + ".gguf"
        os.replace(dst, out / name)
        write_json(
            out / "gguf_base.json",
            dict(
                file=name,
                gguf_sha256=sha,
                base_sha256=base_hash(base),
                quant="Q4_K_M",
                converter_sha256=file_hash(repo / "convert_hf_to_gguf.py"),
                quantizer_sha256=file_hash(quantize),
            ),
        )


class SharedGGUF:
    def __init__(self, bridge, base_manifest, hf_hash, scorer, gpu=True):
        manifest = json.loads(base_manifest.read_text())
        path = base_manifest.parent / manifest["file"]
        if (
            manifest["quant"] != "Q4_K_M"
            or manifest["base_sha256"] != hf_hash
            or file_hash(path) != manifest["gguf_sha256"]
        ):
            raise ValueError("GGUF base provenance mismatch")
        self.base_sha = manifest["gguf_sha256"]
        self.scorer = scorer
        self.lib = ct.CDLL(str(bridge.resolve()))
        p = ct.c_void_p
        self._handles = ExitStack()
        sigs = {
            "blue_error": (ct.c_char_p, []),
            "blue_model": (p, [ct.c_char_p, ct.c_bool]),
            "blue_context": (p, [p, ct.c_uint32, ct.c_int]),
            "blue_adapter": (p, [p, ct.c_char_p]),
            "blue_bind": (ct.c_int, [p, p]),
            "blue_score": (ct.c_int, [p, p, p, ct.c_int, p, ct.c_int, p]),
            "blue_free_context": (None, [p]),
            "blue_free_adapter": (None, [p]),
            "blue_free_model": (None, [p]),
        }
        for name, (ret, args) in sigs.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = ret, args
        self.adapters = {}
        self.contexts = {}
        self.bound = {}
        self.ids = np.array(scorer.yes + scorer.no, dtype=np.int32)
        self.model = self.pointer(self.lib.blue_model(os.fsencode(path), gpu))
        self._handles.callback(self.lib.blue_free_model, self.model)
        self._handles.callback(self._free_adapters)
        self._handles.callback(self._free_contexts)

    def _free_contexts(self):
        for ctx in self.contexts.values():
            self.lib.blue_free_context(ctx)
        self.contexts.clear()

    def pointer(self, handle):
        if not handle:
            raise RuntimeError(self.lib.blue_error().decode())
        return handle

    def check(self, code):
        if code:
            raise RuntimeError(self.lib.blue_error().decode())

    def bind(self, replica, version):
        key = version["adapter_sha256"]
        if key not in self.adapters:
            path = Path(version["adapter"])
            if file_hash(path) != key:
                raise ValueError("adapter checksum mismatch")
            self.adapters[key] = self.pointer(self.lib.blue_adapter(self.model, os.fsencode(path)))
        if self.bound.get(replica) == key:
            return
        # Some llama.cpp builds reuse a graph containing the previous adapter tensors even
        # after clear_adapter_lora and KV reset. Retire the graph with its drained context.
        if replica in self.contexts:
            self.lib.blue_free_context(self.contexts.pop(replica))
        self.bound.pop(replica, None)
        self.contexts[replica] = self.pointer(self.lib.blue_context(self.model, MAX_LEN, 2))
        self.check(self.lib.blue_bind(self.contexts[replica], self.adapters[key]))
        self.bound[replica] = key
        for unused in self.adapters.keys() - set(self.bound.values()):
            self.lib.blue_free_adapter(self.adapters.pop(unused))

    def score(self, replica, row):
        start = time.monotonic()
        best = None
        for seq in self.scorer.encode(row):
            tokens = np.asarray(seq, dtype=np.int32)
            scores = np.empty(len(self.ids), dtype=np.float32)
            self.check(
                self.lib.blue_score(
                    self.model,
                    self.contexts[replica],
                    tokens.ctypes.data,
                    len(tokens),
                    self.ids.ctypes.data,
                    len(scores),
                    scores.ctypes.data,
                )
            )
            split = len(self.scorer.yes)
            y = float(np.logaddexp.reduce(scores[:split]))
            n = float(np.logaddexp.reduce(scores[split:]))
            p = float(np.exp(y - np.logaddexp(y, n)))
            if best is None or p > best["p_yes"]:
                best = dict(p_yes=p, logit_yes=y, logit_no=n, n_tokens=len(seq))
        return dict(best, latency_ms=1000 * (time.monotonic() - start))

    def _free_adapters(self):
        for adapter in self.adapters.values():
            self.lib.blue_free_adapter(adapter)
        self.adapters.clear()

    def close(self):
        self._handles.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, args in (
        ("bridge", ["repo", "libdir", "output"]),
        ("base", ["repo", "quantize", "base", "out"]),
    ):
        child = sub.add_parser(name)
        for arg in args:
            child.add_argument(arg, type=Path)
    options = vars(parser.parse_args())
    (build_bridge if options.pop("action") == "bridge" else prepare_base)(**options)
