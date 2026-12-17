import math
import types
import unittest
from threading import Event

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from blue_team.aios_adapter import ScoreAdapter, fifo_score
from blue_team.contracts import checked_soft
from blue_team.model import Scorer
from blue_team.opd import prob_logits, reverse_kl


class Tokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        answers = ("Yes", "YES", "Y", "yes", "True", "No", "NO", "N", "no", "False")
        if text.strip() in answers:
            return [3 + answers.index(text.strip())]
        return [15 + ord(c) % 70 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(70 + (i - 15) % 70) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\n" + messages[1]["content"] + "\nANSWER\n"


class BlueWorkers(unittest.TestCase):
    def test_reverse_kl_and_gradient_direction(self):
        z = torch.tensor([-7.0, 0.7, 11.0], requires_grad=True)
        p = torch.tensor([0.8, 0.3, 0.9], requires_grad=True)
        target = prob_logits(p, "cpu")
        actual = reverse_kl(z, target, 2.0)
        s = (z / 2).sigmoid()
        t = (target / 2).sigmoid()
        expected = (s * (s / t).log() + (1 - s) * ((1 - s) / (1 - t)).log()).mean() * 4
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.equal(z.grad.sign(), (s - t).sign()))
        self.assertIsNone(p.grad)
        self.assertTrue(
            torch.isfinite(reverse_kl(torch.tensor([-100.0, 100.0]), prob_logits([0, 1], "cpu")))
        )

    def test_scorer_and_fifo_with_real_tiny_qwen(self):
        torch.manual_seed(1)
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=96,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=512,
                attention_dropout=0,
            )
        )
        scorer = Scorer(model, Tokenizer(), 2)
        rows = [
            dict(body=body, rule="rule", comment_id=str(i), body_sha256=str(i))
            for i, body in enumerate(["a", "long " * 180, "hello"])
        ]
        output = scorer.score(rows)
        self.assertEqual(len(scorer.encode(rows[1])), 2)
        self.assertLessEqual(max(map(len, scorer.encode(rows[1]))), 511)
        for i, row in enumerate(rows):
            self.assertAlmostEqual(scorer.score([row])[0]["p_yes"], output[i]["p_yes"], places=5)
        routed = fifo_score(scorer, rows, "s", "v1")
        self.assertEqual([s["comment_id"] for s in routed], ["0", "1", "2"])
        self.assertTrue(all(abs(r["p_yes"] - s["p_yes"]) < 1e-5 for r, s in zip(routed, output)))
        z = scorer.binary(rows)
        torch.testing.assert_close(z.sigmoid(), torch.tensor([s["p_yes"] for s in output]))
        z.mean().backward()
        self.assertTrue(model.lm_head.weight.grad.abs().sum() > 0)

    def test_soft_contract(self):
        items = [dict(comment_id=str(i), body_sha256=str(i), rule="r") for i in range(3)]
        labels = [
            dict(r, model_version="teacher_v2", adapter_sha256="A", prompt_sha256="P", p_teacher=0.7)
            for r in items
        ]
        self.assertEqual(checked_soft(items, labels, "A", "P"), [0.7] * 3)
        for bad in (labels[::-1], labels[:1], [dict(labels[0], p_teacher=math.nan), *labels[1:]]):
            with self.assertRaises(ValueError):
                checked_soft(items, bad, "A", "P")
        with self.assertRaises(ValueError):
            checked_soft(items, labels, "B", "P")

    def test_failed_syscalls_signal_waiters(self):
        class Call:
            def __init__(self):
                self.event = Event()
                self.query = types.SimpleNamespace(messages=[{"content": "{}"}])

            def set_status(self, value):
                self.status = value

            def set_response(self, value):
                self.response = value

            def set_end_time(self, value):
                self.end = value

        calls = [Call(), Call()]
        ScoreAdapter(None, "s", "v1", types.SimpleNamespace).execute_llm_syscalls(calls)
        self.assertTrue(all(c.event.is_set() and c.response.status_code == 500 for c in calls))
