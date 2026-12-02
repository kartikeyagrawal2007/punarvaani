"""
Check Stage 2 (Sarvam-1 + LoRA) on its own: is it the tokenizer, the phoneme format, or Stage 1?

    python scripts/check_sarvam.py --adapter checkpoints\\sarvam_lora --data_dir E:\\punarvaani_data\\full_cropped_v2\\test

End-to-end WER is 97.8% although Stage 2 reached 4.7% WER on clean phonemes when it was trained. This
script finds out where the loss happens, in three parts:

 1. Adapter and tokenizer (seconds, no GPU). Lists the adapter files, reads the size of the embedding
    table saved with the adapter, and compares the token IDs of the four tags (<S2S> <PHONEMES>
    </PHONEMES> <TEXT>) recorded at training time with the IDs the evaluation code uses now. If they
    differ, Stage 2 sees the wrong markers and its output is garbage whatever Stage 1 does.
 2. Phoneme format (optional, seconds). With --train_jsonl, re-converts the training targets with the
    current Data/hindi_g2p.py and compares them with the phonemes in the training prompts. The prompts
    hold simulated errors, so they never agree fully; a systematic difference (the same phoneme always
    dropped or added) means Sarvam learnt another phoneme format than Stage 1 produces.
 3. Clean phonemes (minutes). Takes --n transcripts from --data_dir, converts them to correct phonemes,
    lets Sarvam write them back and measures CER/WER. Low WER: Stage 2 works and the end-to-end errors
    come from Stage 1. High WER: Stage 2 itself is broken (see parts 1 and 2).

--tokenizer_only stops after parts 1-2. Part 3 loads the 2B model: on a GPU that is busy training use
--device cpu (slower, about 10 GB RAM). Examples are written to --out (UTF-8, open in VS Code/Notepad).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TAGS = ["<S2S>", "<PHONEMES>", "</PHONEMES>", "<TEXT>"]


# ----------------------------------------------------------------------------- part 1: adapter files
def safetensors_shapes(path: str) -> dict:
    """{tensor name: shape} from a .safetensors header, without loading the weights."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {k: v["shape"] for k, v in header.items() if k != "__metadata__"}


def embedding_rows(shapes: dict) -> dict:
    """Vocabulary rows of the embedding / output tables saved with the adapter (modules_to_save)."""
    rows = {}
    for name, shape in shapes.items():
        if "lora_" in name or len(shape) != 2:
            continue
        if "embed_tokens" in name:
            rows["embed_tokens"] = shape[0]
        elif "lm_head" in name:
            rows["lm_head"] = shape[0]
    return rows


def recorded_tag_ids(adapter: str) -> tuple[dict, str | None]:
    """The tags' token IDs as saved with the adapter at training time, and the file they came from."""
    def load(name):
        path = os.path.join(adapter, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return None

    found = load("added_tokens.json")
    if isinstance(found, dict):
        ids = {t: int(found[t]) for t in TAGS if t in found}
        if ids:
            return ids, "added_tokens.json"
    found = load("tokenizer.json")
    if isinstance(found, dict):
        ids = {a["content"]: int(a["id"]) for a in found.get("added_tokens", []) if a.get("content") in TAGS}
        if ids:
            return ids, "tokenizer.json"
    found = load("tokenizer_config.json")
    if isinstance(found, dict):
        dec = found.get("added_tokens_decoder", {})
        ids = {v["content"]: int(k) for k, v in dec.items() if isinstance(v, dict) and v.get("content") in TAGS}
        if ids:
            return ids, "tokenizer_config.json"
    return {}, None


def report_adapter(adapter: str) -> dict:
    print("=" * 70)
    print(" Part 1: adapter and tokenizer")
    print("=" * 70)
    info = {"problems": []}
    if not os.path.isdir(adapter):
        print(f"[Error] no folder {adapter}")
        info["problems"].append("adapter folder missing")
        return info
    for name in sorted(os.listdir(adapter)):
        p = os.path.join(adapter, name)
        if os.path.isfile(p):
            print(f"  {name:<32} {os.path.getsize(p) / 2**20:9.1f} MB")
    if not os.path.exists(os.path.join(adapter, "tokenizer.model")):
        print("  (no tokenizer.model: that is why 'Adapter tokenizer failed' appears; the code then uses the base\n"
              "   tokenizer plus the four tags, which is fine only if the IDs below match)")

    cfg_path = os.path.join(adapter, "adapter_config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        print(f"\n  base model:      {cfg.get('base_model_name_or_path')}")
        print(f"  LoRA r / alpha:  {cfg.get('r')} / {cfg.get('lora_alpha')}")
        print(f"  modules_to_save: {cfg.get('modules_to_save')}")
        if not cfg.get("modules_to_save"):
            info["problems"].append("modules_to_save is empty: the tag embeddings were not saved, so the four tags "
                                    "get random vectors at load time")
    weights = os.path.join(adapter, "adapter_model.safetensors")
    if os.path.exists(weights):
        rows = embedding_rows(safetensors_shapes(weights))
        info["rows"] = rows
        print(f"  saved tables:    {rows or 'none (LoRA weights only)'}")
        if not rows:
            info["problems"].append("adapter_model.safetensors has no embed_tokens/lm_head: tag embeddings missing")
    else:
        print("  (adapter_model.safetensors not found; skipping the embedding check)")

    ids, source = recorded_tag_ids(adapter)
    info["recorded"] = ids
    print(f"\n  tag IDs saved at training time ({source or 'no record found'}): {ids or '-'}")
    return info


def compare_runtime_tokenizer(info: dict, adapter: str, base_model: str):
    """Build the tokenizer exactly as evaluation does and compare it with the training-time record."""
    from Models.Sarvam import HindiPhonemeTranslator, load_s2s_tokenizer

    tok = load_s2s_tokenizer(adapter, base_model, verbose=True)
    now = {t: tok.convert_tokens_to_ids(t) for t in TAGS}
    print(f"  tag IDs used by evaluation now:   {now}")
    print(f"  tokenizer size now:               {len(tok)}")
    rec = info.get("recorded") or {}
    bad = {t: (rec[t], now[t]) for t in TAGS if t in rec and rec[t] != now[t]}
    if bad:
        info["problems"].append(f"tag IDs differ between training and evaluation (training, now): {bad}")
    elif rec:
        print("  -> tag IDs match the training record")
    for name, n in (info.get("rows") or {}).items():
        if n != len(tok):
            info["problems"].append(f"{name} has {n} rows but the tokenizer has {len(tok)} tokens")
    split = {t: len(tok.encode(t, add_special_tokens=False)) for t in TAGS}
    if any(v != 1 for v in split.values()):
        info["problems"].append(f"tags are split into several tokens: {split}")
    prompt = HindiPhonemeTranslator().build_prompt("N A M A S TD E | BH AA R A TD")
    pieces = tok.convert_ids_to_tokens(tok(prompt)["input_ids"])
    print(f"  example prompt as tokens:         {pieces}")
    return tok


# ----------------------------------------------------------------------------- part 2: phoneme format
def edit_ops(ref: list[str], hyp: list[str]) -> list[tuple[str, str, str]]:
    """Levenshtein alignment of two phoneme lists: [('sub'|'del'|'ins', ref_phoneme, hyp_phoneme), ...]."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def prompt_phonemes(prompt: str) -> list[str]:
    start, end = prompt.find("<PHONEMES>"), prompt.find("</PHONEMES>")
    if start < 0 or end < 0:
        return []
    return prompt[start + len("<PHONEMES>"):end].split()


def compare_g2p(train_jsonl: str, limit: int = 3000) -> dict:
    """How far the training prompts' phonemes are from what the current G2P makes of the same targets."""
    from Data.hindi_g2p import devanagari_to_phonemes

    print("\n" + "=" * 70)
    print(" Part 2: phoneme format of the Sarvam training data vs. the current G2P")
    print("=" * 70)
    edits = ref_len = rows = exact = 0
    ops = Counter()
    with open(train_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            train_ph = prompt_phonemes(row["prompt"])
            g2p_ph = list(devanagari_to_phonemes(row["target"]))
            o = edit_ops(g2p_ph, train_ph)
            ops.update((k, a, b) for k, a, b in o)
            edits += len(o)
            ref_len += len(g2p_ph)
            exact += not o
            rows += 1
            if rows >= limit:
                break
    per = 100.0 * edits / max(1, ref_len)
    print(f"  rows compared: {rows}; identical: {exact} ({100.0 * exact / max(1, rows):.1f}%); "
          f"difference: {per:.1f}% of phonemes")
    print("  most common differences (current G2P -> training prompt):")
    for (k, a, b), c in ops.most_common(12):
        print(f"    {c:6d}  {k}  {a or '-'} -> {b or '-'}")
    top = ops.most_common(1)
    share = top[0][1] / max(1, edits) if top else 0.0
    print("  Simulated errors are spread over many phonemes. If one difference makes up a large share (as a\n"
          "  rule of thumb over 30%), the training data used another phoneme format than Stage 1.")
    return {"rows": rows, "per": per, "top_share": share, "top": top[0][0] if top else None}


# ----------------------------------------------------------------------------- part 3: clean phonemes
def collect_transcripts(data_dir: str, n: int, seed: int) -> list[tuple[str, str]]:
    """n random (clip id, transcript) pairs from the .txt files under data_dir."""
    paths = sorted(os.path.join(r, f) for r, _, fs in os.walk(data_dir) for f in fs
                   if f.endswith(".txt") and ".part." not in f)
    random.Random(seed).shuffle(paths)
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            text = " ".join(line.strip() for line in f if line.strip())
        if text:
            out.append((os.path.relpath(p, data_dir), text))
        if len(out) >= n:
            break
    return out


def verdict(wer: float) -> str:
    if wer <= 25:
        return ("Stage 2 writes correct phonemes back well, so the 97.8% end-to-end WER comes from Stage 1's\n"
                "errors. Next: retrain Sarvam on real Stage-1 outputs so it learns to correct them.")
    if wer <= 50:
        return ("Stage 2 is weak even on correct phonemes. Look at the examples: real YouTube speech may differ\n"
                "from its training text. Retraining on real transcripts and Stage-1 outputs should help.")
    return ("Stage 2 fails even on correct phonemes, so it is broken, not just Stage 1. Check the problems\n"
            "listed in parts 1-2 (tag IDs, missing embeddings, phoneme format) before anything else.")


def check_clean(args) -> dict:
    from Data.hindi_g2p import devanagari_to_phonemes
    from Data.metrics import corpus_cer_wer
    from Models.Sarvam import HindiPhonemeTranslator

    print("\n" + "=" * 70)
    print(f" Part 3: Sarvam on correct phonemes ({args.n} transcripts from {args.data_dir})")
    print("=" * 70)
    items = collect_transcripts(args.data_dir, args.n, args.seed)
    if not items:
        print(f"[Error] no .txt transcripts under {args.data_dir}")
        return {}
    translator = HindiPhonemeTranslator(adapter_path=args.adapter, base_model_id=args.base_model, device=args.device)
    if translator.is_mock:
        print(f"[Error] Sarvam did not load: {translator.mock_reason}")
        return {}
    refs, hyps = [], []
    with open(args.out, "w", encoding="utf-8") as out:
        out.write("clip\treference\tphonemes\tsarvam\n")
        for k, (clip, text) in enumerate(items, 1):
            phonemes = " ".join(devanagari_to_phonemes(text))
            hyp = translator.translate(phonemes)
            refs.append(text)
            hyps.append(hyp)
            out.write(f"{clip}\t{text}\t{phonemes}\t{hyp}\n")
            out.flush()
            print(f"  {k}/{len(items)} done", end="\r", flush=True)
    m = corpus_cer_wer(hyps, refs)
    exact = sum(h.strip() == r.strip() for h, r in zip(hyps, refs))
    print(f"\n  CER on correct phonemes: {m['cer']:.2f}%")
    print(f"  WER on correct phonemes: {m['wer']:.2f}%")
    print(f"  sentences written back exactly: {exact}/{len(items)}")
    print(f"  examples: {os.path.abspath(args.out)}")
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check the Sarvam Stage-2 adapter on its own")
    ap.add_argument("--adapter", default=os.path.join("checkpoints", "sarvam_lora"))
    ap.add_argument("--base_model", default="sarvamai/sarvam-1")
    ap.add_argument("--data_dir", help="Folder with clip transcripts (.txt), e.g. the test split")
    ap.add_argument("--n", type=int, default=30, help="Transcripts to test in part 3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", help="cuda, or cpu while the GPU is busy training")
    ap.add_argument("--train_jsonl", help="Sarvam training file (train.jsonl) for the phoneme-format check")
    ap.add_argument("--tokenizer_only", action="store_true", help="Only parts 1-2 (no model, seconds)")
    ap.add_argument("--out", default="sarvam_check.tsv", help="Where to write the part-3 examples")
    args = ap.parse_args(argv)
    if args.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            print("CUDA not available, using the CPU")
            args.device = "cpu"

    info = report_adapter(args.adapter)
    if os.path.isdir(args.adapter):
        try:
            compare_runtime_tokenizer(info, args.adapter, args.base_model)
        except Exception as exc:
            info["problems"].append(f"could not build the evaluation tokenizer: {exc}")
    if args.train_jsonl:
        g2p = compare_g2p(args.train_jsonl)
        if g2p["top_share"] > 0.3:
            info["problems"].append(f"phoneme format: one difference {g2p['top']} is {100 * g2p['top_share']:.0f}% "
                                    "of all differences between the training prompts and the current G2P")
    print("\nProblems found in parts 1-2: " + ("none" if not info["problems"] else ""))
    for p in info["problems"]:
        print(f"  - {p}")
    if args.tokenizer_only:
        return 1 if info["problems"] else 0
    if not args.data_dir:
        print("\nPass --data_dir to run part 3 (Sarvam on correct phonemes).")
        return 1 if info["problems"] else 0
    m = check_clean(args)
    if not m:
        return 1
    print("\nVerdict:\n" + verdict(m["wer"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
