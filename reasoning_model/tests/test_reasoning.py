"""Checks that need no model download: a tiny random Qwen3 stands in for the real one."""
import csv
import itertools
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
qwen3 = pytest.importorskip("reasoning_from_scratch.qwen3")

import infrenceTimeScaling as scaling
import reinforcementLearning as rl
import selfRefinment as refine
from answerEvaluator import extract_final_candidate, grade_answer
from loadEvalDataset import tests as GRADER_CASES


class CharTokenizer:
    eos_token_id = None

    def encode(self, text, chat_wrapped=None):
        return [ord(c) % 128 for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    cfg = dict(qwen3.QWEN_CONFIG_06_B, vocab_size=128, context_length=1024, emb_dim=16,
               n_heads=2, n_layers=1, hidden_dim=32, head_dim=8, n_kv_groups=1,
               dtype=torch.float32)
    return qwen3.Qwen3Model(cfg), CharTokenizer()


@pytest.mark.parametrize("name,pred,truth,expected", GRADER_CASES)
def test_grader_cases(name, pred, truth, expected):
    assert grade_answer(pred, truth) is expected


def test_half_open_intervals():
    assert grade_answer("(1, 2]", "(1,2]")
    assert not grade_answer("[1, 2)", "(1,2]")
    assert not grade_answer("(1, 2)", "(1,2]")


def test_empty_answer_is_not_an_error():
    assert extract_final_candidate("") == ""


def test_self_consistency_uses_every_sample(monkeypatch):
    answers = iter([r"\boxed{1}", r"\boxed{2}", r"\boxed{2}"])
    monkeypatch.setattr(scaling, "generate_text_stream_flex", lambda **kw: next(answers))
    out = scaling.self_coinsistency_vote(None, None, "q", "cpu", num_samples=3, show_progress=False)
    assert out["counts"] == {"1": 1, "2": 2}
    assert out["final_answer"] == "2"


def test_token_probabilities_agree_with_logprobs(tiny):
    model, tok = tiny
    _, joint = refine.calculate_next_token_probs(model, tok, "abc", "cpu", show=False)
    _, log_joint = refine.calculate_next_token_logprob(model, tok, "cpu", "abc", show=False)
    assert torch.allclose(joint.log(), log_joint, atol=1e-4)


def test_heuristic_score_prefers_boxed_then_number():
    boxed, number, words = (refine.hueristic_scoring(a) for a in (r"\boxed{4}", "it is 4  ", "no idea  "))
    assert boxed > number > words


def train(tiny, tmp_path, monkeypatch, **kw):
    """Three steps in which exactly one of the two rollouts is rewarded."""
    model, tok = tiny
    rewards = itertools.cycle([1.0, 0.0])
    monkeypatch.setattr(rl, "reward_rlvr", lambda **k: next(rewards))
    seen = []
    original = rl.compute_grpo_kl_coeff

    def record(**k):
        seen.append(original(**k))
        return seen[-1]

    monkeypatch.setattr(rl, "compute_grpo_kl_coeff", record)
    log = tmp_path / "log.csv"
    rl.train_rlvr_loop(model, tok, [{"problem": "1+1", "answer": "2"}], "cpu", steps=3, lr=1e-2,
                       checkpoint_every=None, csv_log_path=log, max_new_tokens=5, **kw)
    return seen, list(csv.DictReader(log.open()))


def test_kl_term_tracks_drift_from_the_starting_model(tiny, tmp_path, monkeypatch):
    seen, _ = train(tiny, tmp_path, monkeypatch)
    assert seen[0]["kl_loss"] == pytest.approx(0, abs=1e-5)
    assert all(abs(s["kl_loss"]) > 1e-4 for s in seen[1:])


def test_training_without_kl(tiny, tmp_path, monkeypatch):
    seen, _ = train(tiny, tmp_path, monkeypatch, kl_coeff=0.0)
    assert [s["kl_loss"] for s in seen] == [0.0] * 3


def test_log_and_token_limit(tiny, tmp_path, monkeypatch):
    _, rows = train(tiny, tmp_path, monkeypatch)
    assert [r["step"] for r in rows] == ["1", "2", "3"]
    assert all(float(r["reward_avg"]) == 0.5 and float(r["avg_response_len"]) == 5 for r in rows)


def test_run_saves_its_settings(tiny, tmp_path, monkeypatch):
    train(tiny, tmp_path, monkeypatch, kl_coeff=0.0)
    saved = json.loads((tmp_path / "log.config.json").read_text())
    assert (saved["steps"], saved["max_new_tokens"], saved["kl_coeff"]) == (3, 5, 0.0)


def test_published_configs_load(tmp_path):
    configs = sorted((Path(rl.__file__).parent / "configs").glob("*.json"))
    assert configs and all(rl.load_config(c)["num_rollouts"] >= 2 for c in configs)
    bad = tmp_path / "bad.json"
    bad.write_text('{"steps": 1}')
    with pytest.raises(ValueError):
        rl.load_config(bad)
