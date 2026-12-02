import json
import random

import torch

from scripts import sarvam_real_errors as sre


def test_decode_trimmed_ignores_padded_steps():
    vocab = {"<pad>": 0, "|": 1, "A": 2, "K": 3}
    # clip 0 is 2 steps long; its padded steps say "K", which must not be decoded
    logits = torch.full((1, 4, 4), -10.0)
    for t, c in enumerate([2, 0, 3, 3]):
        logits[0, t, c] = 10.0
    assert sre.decode_trimmed(logits, torch.tensor([2]), vocab) == ["A"]
    assert sre.decode_trimmed(logits, None, vocab) == ["A K"]


def test_count_errors():
    s = sre.count_errors([("N A M".split(), "N M".split()), ("K A".split(), "G A X".split())])
    assert s["n"] == {"N": 1, "A": 2, "M": 1, "K": 1}
    assert s["del"] == {"A": 1} and s["sub"] == {"K": {"G": 1}} and s["ins"] == {"X": 1}
    assert s["edits"] == 3 and s["ref_total"] == 5 and abs(s["per"] - 60.0) < 1e-9


def _stats(pairs):
    return sre.count_errors(pairs)


def test_error_model_scale_zero_is_identity_and_rates_match():
    rng = random.Random(0)
    # A is deleted half the time, K always becomes G, no insertions
    pairs = [("A K".split(), "G".split()), ("A K".split(), "A G".split())]
    em = sre.ErrorModel(_stats(pairs))
    ref = "A K A K".split()
    assert em.corrupt(ref, 0.0, rng) == ref
    outs = [em.corrupt(["A"] * 1000, 1.0, rng) for _ in range(5)]
    kept = sum(len(o) for o in outs) / 5000
    assert 0.45 < kept < 0.55
    assert set(em.corrupt(["K"] * 200, 1.0, rng)) == {"G"}


def test_error_model_insertion_rate():
    rng = random.Random(1)
    pairs = [(["A"] * 10, ["A"] * 10 + ["X"] * 2)]  # 0.2 insertions per reference phoneme
    em = sre.ErrorModel(_stats(pairs))
    out = em.corrupt(["A"] * 5000, 1.0, rng)
    assert 0.17 < (len(out) - 5000) / 5000 < 0.23


def _write_tree(root, texts):
    for i, t in enumerate(texts):
        p = root / "spk01" / f"spk01_{i:04d}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t + "\n", encoding="utf-8")


def test_make_data_keeps_test_out_and_validates_on_real_pairs(tmp_path):
    out = tmp_path / "sarvam_real"
    out.mkdir()
    pairs = [("N A M".split(), "N M".split()), ("K A".split(), "G A".split())]
    (out / "errors.json").write_text(json.dumps(sre.count_errors(pairs)))
    real = [{"text": f"वाक्य {i}", "ref": "V AA K", "pred": "V K"} for i in range(40)]
    real.append({"text": "परीक्षा वाक्य", "ref": "P", "pred": "P"})  # also in the test split
    real.append({"text": "खाली", "ref": "KH", "pred": ""})           # empty prediction
    (out / "val_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in real),
                                               encoding="utf-8")
    train_dir, test_dir = tmp_path / "train", tmp_path / "test"
    _write_tree(train_dir, ["कमल घर चला", "हम पढ़ते हैं", "परीक्षा वाक्य"])
    _write_tree(test_dir, ["परीक्षा वाक्य"])

    assert sre.main(["make_data", "--out_dir", str(out), "--text_dirs", str(train_dir), "--exclude_dirs",
                     str(test_dir), "--copies", "2", "--clean_frac", "1.0", "--val_frac", "0.25"]) == 0
    train = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val = [json.loads(line) for line in (out / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    targets = [r["target"] for r in train] + [r["target"] for r in val]
    assert "परीक्षा वाक्य" not in targets and "खाली" not in targets
    assert {r["target"] for r in train} & {r["target"] for r in val} == set()
    assert val and all(r["target"].startswith("वाक्य") for r in val)
    assert len(train) + len(val) == 40 + 2 * (1 + 2)  # 40 real + 2 sentences x (1 clean + 2 noisy)
    for r in train + val:
        assert r["prompt"].startswith("<S2S>\n<PHONEMES>\n") and r["prompt"].endswith("\n</PHONEMES>\n<TEXT>\n")


def test_prompt_matches_translator_contract():
    from Models.Sarvam import HindiPhonemeTranslator

    assert sre.PROMPT.format("N A") == HindiPhonemeTranslator().build_prompt("N A")


def test_measure_runs_end_to_end(tmp_path):
    from Data.synthetic import create_synthetic_dataset

    data = tmp_path / "val"
    create_synthetic_dataset(str(data), speakers=2, clips=1, seconds=0.6, fps=25, size=(48, 48),
                             texts=("नमस्ते भारत",))
    out = tmp_path / "out"
    assert sre.main(["measure", "--model", str(tmp_path / "none.pth"), "--val_dir", str(data), "--out_dir", str(out),
                     "--device", "cpu", "--batch_size", "2", "--max_frames", "16"]) == 0
    rows = [json.loads(line) for line in (out / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["text"] == "नमस्ते भारत" and rows[0]["ref"].startswith("N A M")
    stats = json.loads((out / "errors.json").read_text(encoding="utf-8"))
    assert stats["clips"] == 2 and "per_untrimmed" in stats


def test_train_passes_options(monkeypatch, tmp_path):
    import Models.Sarvam as sarvam

    seen = {}
    monkeypatch.setattr(sarvam, "train_sarvam_lora", lambda **kw: seen.update(kw))
    assert sre.main(["train", "--out_dir", str(tmp_path), "--init_adapter", "old", "--output_dir", "new"]) == 0
    assert seen["init_adapter"] == "old" and seen["output_dir"] == "new" and seen["max_length"] == 256
    assert seen["train_jsonl_path"].endswith("train.jsonl") and seen["val_jsonl_path"].endswith("val.jsonl")
    sre.main(["train", "--out_dir", str(tmp_path), "--init_adapter", ""])
    assert seen["init_adapter"] is None


def test_pad_collate_pads_to_longest_row():
    from Models.Sarvam import pad_collate

    batch = pad_collate([{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
                         {"input_ids": [5], "attention_mask": [1], "labels": [5]}], pad_id=2)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [5, 2, 2]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [5, -100, -100]]


def test_train_memory_flags(monkeypatch, tmp_path):
    import Models.Sarvam as sarvam

    seen = {}
    monkeypatch.setattr(sarvam, "train_sarvam_lora", lambda **kw: seen.update(kw))
    sre.main(["train", "--out_dir", str(tmp_path), "--gradient_checkpointing", "--save_total_limit", "2"])
    assert seen["gradient_checkpointing"] is True and seen["dynamic_padding"] is True and seen["save_total_limit"] == 2


def test_time_limit_callback_stops_with_save():
    from types import SimpleNamespace

    from Models.Sarvam import time_limit_callback

    now = [0.0]
    cb = time_limit_callback(1.0, clock=lambda: now[0])
    state = SimpleNamespace(global_step=10)
    control = SimpleNamespace(should_evaluate=False, should_save=False, should_training_stop=False)
    cb.on_train_begin(None, state, control)
    now[0] = 3599
    cb.on_step_end(None, state, control)
    assert not control.should_training_stop
    now[0] = 3601
    cb.on_step_end(None, state, control)
    assert control.should_training_stop and control.should_save and control.should_evaluate


def test_train_half_base_flag(monkeypatch, tmp_path):
    import Models.Sarvam as sarvam

    seen = {}
    monkeypatch.setattr(sarvam, "train_sarvam_lora", lambda **kw: seen.update(kw))
    sre.main(["train", "--out_dir", str(tmp_path), "--half_base", "--max_hours", "9.5"])
    assert seen["half_base"] is True and seen["max_hours"] == 9.5
