"""Unit tests for constrained_decoding.py (no checkpoint needed).

Run from the repository root:
    python -m unittest task3/test_constrained_decoding.py -v
The GPT-2 tokenizer is taken from $TASK3_TOKENIZER, task3/runs/baseline/tokenizer, or "gpt2".
"""

import json
import os
from pathlib import Path
import random
import sys
import unittest

import torch
from transformers import GPT2Tokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from constrained_decoding import (SchemaConstraint, canonical, choose_token, decode,  # noqa: E402
                                  token_strings, valid_objects)
from score_predictions import score_one  # noqa: E402


def load_tokenizer():
    for candidate in (os.environ.get("TASK3_TOKENIZER"), ROOT / "runs" / "baseline" / "tokenizer"):
        if candidate and Path(candidate).is_dir():
            return GPT2Tokenizer.from_pretrained(str(candidate))
    return GPT2Tokenizer.from_pretrained("gpt2")


TOK = load_tokenizer()
TEXTS = token_strings(TOK)
EOS = TOK.eos_token_id
V = len(TOK)
C = SchemaConstraint().fit_budget(TEXTS)


def run(logit_fn, max_new_tokens=100, constrained=True):
    """Decode with a mock model: logit_fn(generated_token_list) -> logits."""
    out = decode(lambda ids: logit_fn(ids), [], eos_id=EOS, max_new_tokens=max_new_tokens,
                 constraint=C if constrained else None, texts=TEXTS, extend=lambda ids, t: ids + [t])
    out["text"] = TOK.decode(out["tokens"])
    return out


def teacher(target_text, noise_seed=None):
    """Mock model that strongly prefers the tokens of target_text, then EOS."""
    plan = TOK.encode(target_text) + [EOS]
    gen = torch.Generator().manual_seed(noise_seed or 0)

    def logits(ids):
        x = torch.randn(V, generator=gen) if noise_seed is not None else torch.zeros(V)
        x[plan[len(ids)] if len(ids) < len(plan) else EOS] += 100.0
        return x
    return logits


class ConstraintSet(unittest.TestCase):
    def test_220_legal_objects_match_dataset_and_scorer(self):
        objects = valid_objects()
        self.assertEqual(len(objects), 220)
        self.assertEqual(C.num_objects, 220)
        for obj in objects:
            self.assertTrue(score_one(canonical(obj), obj)["schema_compliant"])
        # Every stored answer in every split is one of the legal strings, serialised identically.
        for path in sorted((ROOT / "data").glob("*.jsonl")) + sorted((ROOT / "review").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.assertIn(canonical(row["target"]), C.complete, path.name)
                self.assertIn(" " + canonical(row["target"]), C.complete)
                if "target_json" in row:
                    self.assertEqual(canonical(row["target"]), row["target_json"])

    def test_line_chart_requires_month(self):
        bad = '{"metric":"profit","dimension":"region","aggregation":"sum","chart_type":"l'
        good = '{"metric":"profit","dimension":"month","aggregation":"sum","chart_type":"l'
        self.assertFalse(C.allows(bad))
        self.assertTrue(C.allows(good))


class Decoding(unittest.TestCase):
    def test_identical_to_greedy_when_model_is_valid(self):
        target = ' {"metric":"revenue","dimension":"region","aggregation":"sum","chart_type":"bar"}'
        free = run(teacher(target, noise_seed=1), constrained=False)
        cons = run(teacher(target, noise_seed=1))
        self.assertEqual(free["tokens"], cons["tokens"])
        self.assertEqual(cons["text"], target)
        self.assertEqual(cons["interventions"], 0)
        self.assertEqual(cons["stopped"], "eos")

    def test_invalid_greedy_output_is_corrected(self):
        cases = [
            ' {"metric":"revenue","dimension":"region","aggregation":"sum","chart_type":"bar"} Thanks!',  # trailing text
            ' {"metric":"revenue","dimension":"region","aggregation":"sum"}',                          # missing field
            ' {"metric":"sales","dimension":"region","aggregation":"sum","chart_type":"bar"}',          # off-enum value
            ' {"metric":"profit","dimension":"region","aggregation":"sum","chart_type":"line"}',        # line not month
            ' {"metric":"cost","dimension":"region","aggregation":"sum","chart_type":"pie"}',           # bad chart
            ' {"metric":"cost","metric":"cost","dimension":"region","aggregation":"sum","chart_type":"bar"}',
        ]
        for target in cases:
            free = run(teacher(target, noise_seed=2), constrained=False)
            self.assertFalse(score_one(free["text"], {})["schema_compliant"], target)
            cons = run(teacher(target, noise_seed=2))
            self.assertTrue(score_one(cons["text"], {})["schema_compliant"], (target, cons["text"]))
            self.assertGreater(cons["interventions"], 0)
            self.assertEqual(cons["stopped"], "eos")

    def test_random_models_always_give_schema_valid_json(self):
        rng = random.Random(0)
        for seed in range(40):
            gen = torch.Generator().manual_seed(seed)
            out = run(lambda ids: torch.randn(V, generator=gen) * rng.choice([1.0, 5.0]), max_new_tokens=100)
            self.assertEqual(out["stopped"], "eos", out["text"])
            self.assertTrue(score_one(out["text"], {})["schema_compliant"], out["text"])

    def test_budget_is_never_exceeded(self):
        # Even with the tightest budget that fits any answer, random models must finish.
        tight = C.steps_to_finish[""]
        self.assertLessEqual(tight, 30)
        for seed in range(20):
            gen = torch.Generator().manual_seed(100 + seed)
            out = run(lambda ids: torch.randn(V, generator=gen), max_new_tokens=tight)
            self.assertEqual(out["stopped"], "eos", out["text"])
            self.assertTrue(score_one(out["text"], {})["schema_compliant"], out["text"])

    def test_eos_blocked_until_complete_then_forced(self):
        logits = torch.zeros(V)
        logits[EOS] = 50.0
        token, intervened = choose_token(logits, ' {"metric":"', C, TEXTS, EOS)
        self.assertNotEqual(token, EOS)
        self.assertTrue(intervened)
        done = ' {"metric":"cost","dimension":"month","aggregation":"average","chart_type":"line"}'
        logits = torch.zeros(V)
        logits[TOK.encode(",")[0]] = 50.0
        self.assertEqual(choose_token(logits, done, C, TEXTS, EOS)[0], EOS)

    def test_choice_is_masked_argmax(self):
        gen = torch.Generator().manual_seed(7)
        for prefix in ["", " {", ' {"metric":"', ' {"metric":"units_sold","dimension":"customer_segment","agg']:
            logits = torch.randn(V, generator=gen)
            mask = torch.tensor([C.allows(prefix + t) if i != EOS else C.is_complete(prefix)
                                 for i, t in enumerate(TEXTS)])
            expected = int(torch.where(mask, logits, torch.tensor(-float("inf"))).argmax())
            self.assertEqual(choose_token(logits, prefix, C, TEXTS, EOS, top_k=4)[0], expected)


if __name__ == "__main__":
    unittest.main()
