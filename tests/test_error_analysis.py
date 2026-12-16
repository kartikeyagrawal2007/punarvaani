"""Tests for scripts/error_analysis.py (phoneme groups and bootstrap intervals) on small synthetic dumps."""

import json
import os

import pytest

torch = pytest.importorskip("torch")

from config import get_hindi_vocab  # noqa: E402
from scripts import error_analysis as ea  # noqa: E402


def _onehot_dump(seqs, refs, vocab):
    """A dump whose greedy decoding gives exactly `seqs` (one CTC step per phoneme, blanks in between)."""
    logprobs = []
    for seq in seqs:
        steps = []
        for ph in seq:
            steps += [vocab[ph], 0]
        steps = steps or [0]
        lp = torch.full((len(steps), len(vocab)), -20.0)
        lp[torch.arange(len(steps)), torch.tensor(steps)] = 0.0
        logprobs.append(lp)
    return {"logprobs": logprobs, "refs": refs, "texts": ["x"] * len(refs), "vocab": vocab,
            "model": "m", "data_dir": "test"}


def test_every_phoneme_has_a_group():
    vocab = get_hindi_vocab()
    missing = [ph for ph in vocab if ph != "<pad>" and ph not in ea.PHONEME_CLASS]
    assert missing == []
    groups = [c for c, phs in ea.CLASSES.items() for _ in phs]
    assert len(groups) == len(set(ph for phs in ea.CLASSES.values() for ph in phs))  # no phoneme in two groups


def test_class_table_counts_within_group_substitutions_and_deletions():
    refs = [["P", "A", "TD"], ["B", "I"]]
    hyps = [["M", "A"], ["K", "I"]]  # P->M inside lips; TD deleted; B->K lips->throat
    t = ea.class_table(refs, hyps)
    rows = {r["class"]: r for r in t["rows"]}
    assert t["substitutions"] == 2
    assert t["within_class"] == pytest.approx(50.0)
    assert rows["lips (p b m)"]["substituted"] == pytest.approx(100.0)
    assert rows["lips (p b m)"]["subs_within_class"] == pytest.approx(50.0)
    assert rows["teeth/tongue tip (t d n s l r)"]["deleted"] == pytest.approx(100.0)
    assert rows["vowel open (a aa)"]["deleted"] == 0.0
    assert {"ref": "P", "hyp": "M", "count": 1} in t["top_confusions"]


def test_classes_step_reads_best_penalty_and_writes_json(tmp_path, capsys):
    vocab = get_hindi_vocab()
    d = _onehot_dump([["P", "A"]], [["P", "A"]], vocab)
    path = tmp_path / "test.pt"
    torch.save(d, path)
    (tmp_path / "best_penalty.json").write_text(json.dumps({"penalty": 0.5}))
    assert ea.main(["classes", "--dump", str(path), "--penalty", "best"]) == 0
    out = json.loads((tmp_path / "error_classes_p0.5.json").read_text())
    assert out["penalty"] == 0.5 and out["substitutions"] == 0
    assert "Substitutions inside the same group" in capsys.readouterr().out


def test_bootstrap_interval_and_paired_difference(tmp_path, capsys):
    vocab = get_hindi_vocab()
    refs = [["P", "A", "K"]] * 40
    good = _onehot_dump([["P", "A", "K"]] * 30 + [["P", "A"]] * 10, refs, vocab)    # 10 deletions / 120
    bad = _onehot_dump([["P", "A"]] * 30 + [["P", "A", "K"]] * 10, refs, vocab)     # 30 deletions / 120
    torch.save(good, tmp_path / "good.pt")
    torch.save(bad, tmp_path / "bad.pt")
    res = tmp_path / "boot.json"
    rc = ea.main(["bootstrap", "--dump", f"bad={tmp_path / 'bad.pt'}", "--dump", f"good={tmp_path / 'good.pt'}@0",
                  "--compare", "bad,good", "--n", "500", "--out", str(res)])
    assert rc == 0
    r = json.loads(res.read_text())
    assert r["models"]["good"]["per"] == pytest.approx(100 * 10 / 120)
    assert r["models"]["bad"]["per"] == pytest.approx(100 * 30 / 120)
    lo, hi = r["models"]["good"]["ci95"]
    assert lo <= r["models"]["good"]["per"] <= hi
    cmp = r["comparisons"][0]
    assert cmp["difference"] == pytest.approx(100 * 20 / 120)
    assert cmp["ci95"][0] > 0 and cmp["p_one_sided"] < 0.01


def test_bootstrap_refuses_dumps_of_different_clips(tmp_path):
    vocab = get_hindi_vocab()
    torch.save(_onehot_dump([["P"]], [["P"]], vocab), tmp_path / "a.pt")
    torch.save(_onehot_dump([["P"], ["A"]], [["P"], ["A"]], vocab), tmp_path / "b.pt")
    with pytest.raises(SystemExit):
        ea.main(["bootstrap", "--dump", f"a={tmp_path / 'a.pt'}", "--dump", f"b={tmp_path / 'b.pt'}",
                 "--compare", "a,b", "--n", "10"])
