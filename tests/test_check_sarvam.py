import json

import pytest
import torch

from scripts import check_sarvam as cs

TAGS = ["<S2S>", "<PHONEMES>", "</PHONEMES>", "<TEXT>"]


class FakeTokenizer:
    """Enough of a HF tokenizer: a base vocab of 100 tokens; added tokens get the next IDs in order."""

    def __init__(self):
        self.vocab = {f"t{i}": i for i in range(100)}
        self.eos_token = "t2"
        self.pad_token = None

    def get_vocab(self):
        return dict(self.vocab)

    def add_special_tokens(self, d):
        for t in d["additional_special_tokens"]:
            self.vocab.setdefault(t, len(self.vocab))

    def convert_tokens_to_ids(self, t):
        return self.vocab[t]

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return [inv.get(i, "?") for i in ids]

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[text]] if text in self.vocab else [5, 6]

    def __call__(self, text, **kw):
        return {"input_ids": [self.vocab[w] if w in self.vocab else 7 for w in text.split()]}

    def __len__(self):
        return len(self.vocab)


@pytest.fixture
def fake_hf(monkeypatch):
    """AutoTokenizer whose adapter load fails (no tokenizer.model), as on the lab PC."""
    import transformers

    calls = []

    def from_pretrained(source, use_fast=True):
        calls.append(source)
        if source != "sarvamai/sarvam-1":
            raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
        return FakeTokenizer()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(from_pretrained))
    return calls


def make_adapter(tmp_path, ids=None, rows=104, modules=("embed_tokens", "lm_head")):
    from safetensors.torch import save_file

    d = tmp_path / "sarvam_lora"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps(
        {"base_model_name_or_path": "sarvamai/sarvam-1", "r": 16, "lora_alpha": 32,
         "modules_to_save": list(modules) or None}))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"added_tokens_decoder": {str(i): {"content": t} for t, i in (ids or {}).items()}}))
    tensors = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(16, 8)}
    if modules:
        tensors["base_model.model.model.embed_tokens.modules_to_save.default.weight"] = torch.zeros(rows, 4)
        tensors["base_model.model.lm_head.modules_to_save.default.weight"] = torch.zeros(rows, 4)
    save_file(tensors, str(d / "adapter_model.safetensors"))
    return d


def test_load_s2s_tokenizer_falls_back_and_adds_tags_in_order(fake_hf, tmp_path):
    from Models.Sarvam import load_s2s_tokenizer

    d = make_adapter(tmp_path)
    tok = load_s2s_tokenizer(str(d), verbose=False)
    assert fake_hf == [str(d), "sarvamai/sarvam-1"]
    assert [tok.convert_tokens_to_ids(t) for t in TAGS] == [100, 101, 102, 103]
    assert tok.pad_token == tok.eos_token


def test_matching_adapter_has_no_problems(fake_hf, tmp_path):
    d = make_adapter(tmp_path, ids={t: 100 + i for i, t in enumerate(TAGS)})
    info = cs.report_adapter(str(d))
    assert info["rows"] == {"embed_tokens": 104, "lm_head": 104}
    assert info["recorded"]["<TEXT>"] == 103
    cs.compare_runtime_tokenizer(info, str(d), "sarvamai/sarvam-1")
    assert info["problems"] == []


def test_mismatched_ids_and_rows_are_reported(fake_hf, tmp_path):
    d = make_adapter(tmp_path, ids={"<S2S>": 100, "<PHONEMES>": 102, "</PHONEMES>": 101, "<TEXT>": 103}, rows=110)
    info = cs.report_adapter(str(d))
    cs.compare_runtime_tokenizer(info, str(d), "sarvamai/sarvam-1")
    text = " ".join(info["problems"])
    assert "tag IDs differ" in text and "<PHONEMES>" in text
    assert "110 rows" in text


def test_lora_only_adapter_is_reported(tmp_path):
    d = make_adapter(tmp_path, modules=())
    info = cs.report_adapter(str(d))
    assert any("modules_to_save" in p for p in info["problems"])
    assert any("no embed_tokens" in p for p in info["problems"])


def test_recorded_ids_from_added_tokens_json(tmp_path):
    (tmp_path / "added_tokens.json").write_text(json.dumps({"<S2S>": 7, "<TEXT>": 9, "other": 1}))
    assert cs.recorded_tag_ids(str(tmp_path)) == ({"<S2S>": 7, "<TEXT>": 9}, "added_tokens.json")
    assert cs.recorded_tag_ids(str(tmp_path / "none")) == ({}, None)


def test_edit_ops_and_prompt_phonemes():
    assert cs.edit_ops("N A M".split(), "N A M".split()) == []
    assert cs.edit_ops("N A M A".split(), "N M A".split()) == [("del", "A", "")]
    assert cs.edit_ops("K A".split(), "G A X".split()) == [("sub", "K", "G"), ("ins", "", "X")]
    assert cs.prompt_phonemes("<S2S>\n<PHONEMES>\nN A | K\n</PHONEMES>\n<TEXT>\n") == ["N", "A", "|", "K"]


def test_compare_g2p_flags_a_systematic_difference(tmp_path):
    from Data.hindi_g2p import devanagari_to_phonemes

    rows = []
    for text in ["नमस्ते भारत", "कमल घर चला", "हम पढ़ते हैं"]:
        ph = [p for p in devanagari_to_phonemes(text) if p != "A"]  # a G2P without schwas
        rows.append({"prompt": "<S2S>\n<PHONEMES>\n" + " ".join(ph) + "\n</PHONEMES>\n<TEXT>\n", "target": text})
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    res = cs.compare_g2p(str(path))
    assert res["rows"] == 3 and res["top"] == ("del", "A", "") and res["top_share"] == 1.0


def test_collect_transcripts(tmp_path):
    for i in range(5):
        p = tmp_path / "spk01" / f"spk01_{i:04d}.txt"
        p.parent.mkdir(exist_ok=True)
        p.write_text(f"वाक्य {i}\n", encoding="utf-8")
    (tmp_path / "spk01" / "x.part.txt").write_text("skip", encoding="utf-8")
    got = cs.collect_transcripts(str(tmp_path), 3, seed=0)
    assert len(got) == 3 and all(t.startswith("वाक्य") for _, t in got)
    assert got == cs.collect_transcripts(str(tmp_path), 3, seed=0)


def test_verdict_thresholds():
    assert "Stage 1" in cs.verdict(10)
    assert "weak" in cs.verdict(40)
    assert "broken" in cs.verdict(90)


def test_tokenizer_only_run(fake_hf, tmp_path, capsys):
    d = make_adapter(tmp_path, ids={t: 100 + i for i, t in enumerate(TAGS)})
    assert cs.main(["--adapter", str(d), "--tokenizer_only", "--device", "cpu"]) == 0
    assert "tag IDs match" in capsys.readouterr().out


def test_clean_phoneme_part_end_to_end(fake_hf, tmp_path, monkeypatch, capsys):
    import Models.Sarvam as sarvam
    from Data.hindi_g2p import devanagari_to_phonemes

    texts = {" ".join(devanagari_to_phonemes(t)): t for t in ["नमस्ते भारत", "कमल घर चला"]}

    class EchoTranslator:
        is_mock = False

        def __init__(self, **kw):
            pass

        def translate(self, phonemes):
            return texts[phonemes]  # a perfect Stage 2

    monkeypatch.setattr(sarvam, "HindiPhonemeTranslator", EchoTranslator)
    data = tmp_path / "test" / "spk01"
    data.mkdir(parents=True)
    for i, t in enumerate(texts.values()):
        (data / f"c{i}.txt").write_text(t, encoding="utf-8")
    d = make_adapter(tmp_path, ids={t: 100 + i for i, t in enumerate(TAGS)})
    out = tmp_path / "check.tsv"
    assert cs.main(["--adapter", str(d), "--data_dir", str(tmp_path / "test"), "--n", "5", "--device", "cpu",
                    "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "WER on correct phonemes: 0.00%" in text and "comes from Stage 1" in text
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3
