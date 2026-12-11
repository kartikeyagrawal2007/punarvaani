import json

import torch

from scripts import blank_penalty as bp

VOCAB = {"<pad>": 0, "|": 1, "A": 2, "K": 3}
REV = {v: k for k, v in VOCAB.items()}


def _logprobs(rows):
    """(T, V) log-probabilities from per-step probability rows."""
    return torch.log(torch.tensor(rows, dtype=torch.float32))


def test_penalty_recovers_a_near_miss_phoneme():
    # step 2: blank 0.46 just above K 0.40 -> K is lost without a penalty
    lp = _logprobs([[0.05, 0.05, 0.85, 0.05], [0.46, 0.05, 0.05, 0.40]])
    assert bp.decode_penalized(lp, REV, 0.0) == ["A"]
    assert bp.decode_penalized(lp, REV, 0.5) == ["A", "K"]


def test_clear_blanks_stay_blank_and_repeats_collapse():
    lp = _logprobs([[0.1, 0.0001, 0.8, 0.0999], [0.1, 0.0001, 0.8, 0.0999], [0.97, 0.01, 0.01, 0.01],
                    [0.1, 0.0001, 0.8, 0.0999]])
    assert bp.decode_penalized(lp, REV, 0.0) == ["A", "A"]  # blank between the two A's keeps both
    assert bp.decode_penalized(lp, REV, 1.0) == ["A", "A"]  # 0.97 blank survives a penalty of 1


def _dump(clips):
    return {"logprobs": [_logprobs(c) for c, _ in clips], "refs": [r for _, r in clips], "texts": ["x"] * len(clips),
            "vocab": VOCAB}


def test_score_counts_deletions_and_insertions():
    near_miss = [[0.05, 0.05, 0.85, 0.05], [0.46, 0.05, 0.05, 0.44]]  # ref A K, K under the blank
    d = _dump([(near_miss, ["A", "K"])])
    s0, s1 = bp.score(d, 0.0), bp.score(d, 1.0)
    assert abs(s0["per"] - 50.0) < 1e-9 and abs(s0["del"] - 50.0) < 1e-9
    assert s1["per"] == 0.0 and s1["length_ratio"] == 1.0


def test_sweep_picks_the_best_penalty_and_refuses_the_test_split(tmp_path):
    near_miss = [[0.05, 0.05, 0.85, 0.05], [0.46, 0.05, 0.05, 0.44]]
    # a clean blank step that a huge penalty would turn into a wrong extra phoneme
    blank = [[0.05, 0.05, 0.85, 0.05], [0.9, 0.02, 0.02, 0.06]]
    d = _dump([(near_miss, ["A", "K"]), (blank, ["A"])])
    d["data_dir"] = str(tmp_path / "val")
    torch.save(d, tmp_path / "val.pt")
    assert bp.main(["sweep", "--dump", str(tmp_path / "val.pt"), "--penalties", "0", "0.5", "5"]) == 0
    best = json.loads((tmp_path / bp.BEST_FILE).read_text())
    assert best["penalty"] == 0.5 and best["validation"]["per"] == 0.0 and best["no_penalty"]["penalty"] == 0.0

    d["data_dir"] = str(tmp_path / "test")
    torch.save(d, tmp_path / "test.pt")
    assert bp.main(["sweep", "--dump", str(tmp_path / "test.pt")]) == 2


def test_test_step_uses_the_validation_choice(tmp_path):
    near_miss = [[0.05, 0.05, 0.85, 0.05], [0.46, 0.05, 0.05, 0.44]]
    d = _dump([(near_miss, ["A", "K"])])
    torch.save(d, tmp_path / "test.pt")
    assert bp.main(["test", "--dump", str(tmp_path / "test.pt")]) == 2  # no sweep yet
    (tmp_path / bp.BEST_FILE).write_text(json.dumps({"penalty": 1.0}))
    assert bp.main(["test", "--dump", str(tmp_path / "test.pt")]) == 0
    res = json.loads((tmp_path / "test_result.json").read_text())
    assert res["penalty"] == 1.0 and res["no_penalty"]["per"] == 50.0 and res["with_penalty"]["per"] == 0.0


def test_dump_runs_end_to_end(tmp_path):
    from Data.synthetic import create_synthetic_dataset

    data = tmp_path / "val"
    create_synthetic_dataset(str(data), speakers=2, clips=1, seconds=0.6, fps=25, size=(48, 48),
                             texts=("नमस्ते भारत",))
    out = tmp_path / "bp" / "val.pt"
    assert bp.main(["dump", "--model", str(tmp_path / "none.pth"), "--data_dir", str(data), "--out", str(out),
                    "--device", "cpu", "--batch_size", "2", "--max_frames", "16"]) == 0
    d = torch.load(out, weights_only=False)
    assert len(d["logprobs"]) == 2 and d["refs"][0][:3] == ["N", "A", "M"] and d["texts"][0] == "नमस्ते भारत"
    assert d["logprobs"][0].dtype == torch.float16 and d["logprobs"][0].shape[1] == len(d["vocab"])
    assert torch.allclose(d["logprobs"][0].float().exp().sum(-1), torch.ones(d["logprobs"][0].size(0)), atol=1e-2)


def test_test_step_end_to_end_with_stage2(tmp_path, monkeypatch):
    import Models.Sarvam as sarvam

    class EchoTranslator:
        is_mock = False

        def __init__(self, **kw):
            pass

        def translate(self, phonemes):
            return {"A K": "अक", "A": "अ"}.get(phonemes, "")

    monkeypatch.setattr(sarvam, "HindiPhonemeTranslator", EchoTranslator)
    near_miss = [[0.05, 0.05, 0.85, 0.05], [0.46, 0.05, 0.05, 0.44]]
    d = _dump([(near_miss, ["A", "K"])])
    d["texts"] = ["अक"]
    torch.save(d, tmp_path / "test.pt")
    assert bp.main(["test", "--dump", str(tmp_path / "test.pt"), "--penalty", "1", "--sarvam_adapter", "x",
                    "--device", "cpu"]) == 0
    res = json.loads((tmp_path / "test_result.json").read_text())
    assert res["end_to_end"]["cer"] == 0.0 and res["end_to_end"]["wer"] == 0.0
    row = json.loads((tmp_path / "test_predictions_penalty.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["phonemes"] == "A K" and row["pred"] == "अक"
