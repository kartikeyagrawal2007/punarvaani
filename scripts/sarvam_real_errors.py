"""
Retrain Stage 2 (Sarvam) on the errors Stage 1 really makes, in three steps.

Sarvam was trained on made-up phoneme errors. Given correct phonemes it writes Hindi well (5.2% CER on test
transcripts), but the lip model's real errors look different. This script teaches it those errors:

 1. measure     Run the lip model on the VALIDATION clips (never the test clips), keep each predicted
                phoneme string with its true text, and count how the lip model gets each phoneme wrong:
                which phonemes it swaps it for, how often it drops it, which phonemes it adds.
    python scripts/sarvam_real_errors.py measure --model E:\\punarvaani_data\\checkpoints\\stage1_resnet_teacher.pth --val_dir E:\\punarvaani_data\\full_cropped_v2\\val --out_dir E:\\punarvaani_data\\sarvam_real

 2. make_data   Build Sarvam training rows: the real (predicted phonemes -> text) pairs from step 1, plus
                many more made by putting the measured kind of errors into other transcripts (the training
                split, never the test split). Error strength varies from 0.5x to 1.2x the measured rate so
                Sarvam keeps working as the lip model improves; a few rows stay clean. Sarvam's validation
                rows are held-out REAL pairs, so checkpoint choice follows the real task.
    python scripts/sarvam_real_errors.py make_data --out_dir E:\\punarvaani_data\\sarvam_real --text_dirs E:\\punarvaani_data\\full_cropped_v2\\train --exclude_dirs E:\\punarvaani_data\\full_cropped_v2\\test

 3. train       Continue fine-tuning the current adapter on those rows (GPU, a few hours).
    python scripts/sarvam_real_errors.py train --out_dir E:\\punarvaani_data\\sarvam_real --init_adapter checkpoints\\sarvam_lora --output_dir checkpoints\\sarvam_lora_real

Then score the new adapter end to end with `main.py --mode eval ... --sarvam_adapter_path
checkpoints\\sarvam_lora_real` and compare with the old one (CER 73.15%, WER 97.81%), and run
scripts/check_sarvam.py on it to make sure it still writes correct phonemes back well.

All transcripts are public YouTube speech and stay on this PC; nothing is sent anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.check_sarvam import edit_ops  # noqa: E402

PROMPT = "<S2S>\n<PHONEMES>\n{}\n</PHONEMES>\n<TEXT>\n"  # the HindiPhonemeTranslator.build_prompt contract


# ----------------------------------------------------------------------------- step 1: measure
def decode_trimmed(logits, lengths, vocab: dict) -> list[str]:
    """Greedy CTC decoding of each clip over its own valid steps only.

    In a padded batch the steps after a shorter clip's end are not trained; their output is whatever the
    biases give and can add a spurious phoneme at the end. Cutting each clip at its input length avoids that.
    """
    from Models.ML_VALLR import ML_VALLR

    out = []
    for i in range(logits.size(0)):
        n = int(lengths[i]) if lengths is not None else logits.size(1)
        out.append(ML_VALLR.decode_ctc(logits[i : i + 1, : max(1, n)], vocab)[0])
    return out


def count_errors(pairs) -> dict:
    """Error statistics from (reference phonemes, predicted phonemes) lists.

    n[r]       times reference phoneme r occurs
    dele[r]    times r was dropped
    sub[r][h]  times r came out as another phoneme h
    ins[h]     times h was added where the reference has nothing
    """
    n, dele, ins = Counter(), Counter(), Counter()
    sub = defaultdict(Counter)
    edits = ref_total = 0
    for ref, hyp in pairs:
        n.update(ref)
        ref_total += len(ref)
        ops = edit_ops(ref, hyp)
        edits += len(ops)
        for kind, r, h in ops:
            if kind == "del":
                dele[r] += 1
            elif kind == "sub":
                sub[r][h] += 1
            else:
                ins[h] += 1
    return {"n": dict(n), "del": dict(dele), "sub": {r: dict(c) for r, c in sub.items()}, "ins": dict(ins),
            "ref_total": ref_total, "edits": edits, "per": 100.0 * edits / max(1, ref_total), "clips": len(pairs)}


def measure(args) -> int:
    import torch
    from tqdm import tqdm

    import main as m
    from config import get_hindi_vocab, load_args

    stage1 = load_args(["--data_dir", args.val_dir, "--crop_mode", "none", "--max_frames", str(args.max_frames),
                        "--eval_batch_size", str(args.batch_size), "--device", args.device])  # fmt: skip
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    vocab = get_hindi_vocab()
    rev = {v: k for k, v in vocab.items()}
    dataset = m._make_dataset(stage1, vocab, "eval", args.val_dir, is_dedicated=True)
    loader = m._loader(dataset, args.batch_size, False, stage1, vocab)
    model = m.load_finetuned_model(args.model, device, len(vocab), args=stage1)

    os.makedirs(args.out_dir, exist_ok=True)
    pairs, untrimmed_edits, rows = [], 0, 0
    pred_path = os.path.join(args.out_dir, "val_predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8") as out, torch.no_grad():
        for batch in tqdm(loader, desc="Stage 1 on validation clips"):
            if batch.videos is None or len(batch) == 0:
                continue
            logits, _ = model(m._model_input(model, batch, device), video_lengths=batch.video_lengths.to(device))
            logits = logits.float().cpu()
            trimmed = decode_trimmed(logits, batch.input_lengths, vocab)
            full = m.ML_VALLR.decode_ctc(logits, vocab)
            for label, text, pred, pred_full in zip(batch.labels, batch.texts, trimmed, full):
                ref = [rev[int(i)] for i in label if int(i) in rev]
                pairs.append((ref, pred.split()))
                untrimmed_edits += len(edit_ops(ref, pred_full.split()))
                out.write(json.dumps({"text": text, "ref": " ".join(ref), "pred": pred}, ensure_ascii=False) + "\n")
                rows += 1

    stats = count_errors(pairs)
    stats["per_untrimmed"] = 100.0 * untrimmed_edits / max(1, stats["ref_total"])
    stats["model"] = os.path.abspath(args.model)
    with open(os.path.join(args.out_dir, "errors.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    tot = max(1, stats["ref_total"])
    print(f"\nValidation clips: {rows}")
    print(f"PER, each clip decoded over its own steps: {stats['per']:.2f}%")
    print(f"PER, decoded as main.py does (padded steps included): {stats['per_untrimmed']:.2f}%")
    print(f"  substitutions {sum(sum(c.values()) for c in stats['sub'].values()) / tot * 100:.1f}%, "
          f"deletions {sum(stats['del'].values()) / tot * 100:.1f}%, insertions {sum(stats['ins'].values()) / tot * 100:.1f}% "
          "of reference phonemes")
    worst = sorted(stats["n"], key=lambda r: -(stats["del"].get(r, 0) + sum(stats["sub"].get(r, {}).values())) / stats["n"][r])
    print("  phonemes most often wrong: " + ", ".join(
        f"{r} {100.0 * (stats['del'].get(r, 0) + sum(stats['sub'].get(r, {}).values())) / stats['n'][r]:.0f}%"
        for r in worst[:8] if stats["n"][r] >= 50))
    print(f"Wrote {pred_path} and errors.json")
    return 0


# ----------------------------------------------------------------------------- step 2: make_data
class ErrorModel:
    """Puts phoneme errors into a correct phoneme list at the rates measured in step 1 (times `scale`)."""

    def __init__(self, stats: dict, smoothing: float = 1.0):
        self.n = stats["n"]
        self.p_del, self.p_sub, self.sub_choices = {}, {}, {}
        for r, n in self.n.items():
            subs = stats["sub"].get(r, {})
            self.p_del[r] = stats["del"].get(r, 0) / n
            self.p_sub[r] = sum(subs.values()) / n
            if subs:
                self.sub_choices[r] = (list(subs), list(subs.values()))
        ins = stats["ins"]
        self.p_ins = sum(ins.values()) / max(1, stats["ref_total"])
        symbols = sorted(set(self.n) | set(ins))
        self.ins_choices = (symbols, [ins.get(s, 0) + smoothing for s in symbols])
        self.all_subs = (symbols, [self.n.get(s, 0) + smoothing for s in symbols])

    def corrupt(self, phonemes: list[str], scale: float, rng: random.Random) -> list[str]:
        out = []
        p_ins = min(0.9, self.p_ins * scale)
        for r in phonemes:
            while rng.random() < p_ins / (1 + p_ins):  # insertions spread before each position
                out.append(rng.choices(*self.ins_choices)[0])
            p_del = min(1.0, self.p_del.get(r, 0.0) * scale)
            p_sub = min(1.0 - p_del, self.p_sub.get(r, 0.0) * scale)
            u = rng.random()
            if u < p_del:
                continue
            if u < p_del + p_sub:
                choices = self.sub_choices.get(r, self.all_subs)
                h = rng.choices(*choices)[0]
                out.append(h if h != r else rng.choices(*self.all_subs)[0])
            else:
                out.append(r)
        return out


def read_texts(dirs: list[str]) -> list[str]:
    texts = []
    for d in dirs or []:
        for root, _, files in os.walk(d):
            for f in files:
                if f.endswith(".txt") and ".part." not in f:
                    with open(os.path.join(root, f), encoding="utf-8") as fh:
                        t = " ".join(line.strip() for line in fh if line.strip())
                    if t:
                        texts.append(t)
    return texts


def _held_out(text: str, frac: float) -> bool:
    """Stable 0-1 bucket per sentence, so the same sentence is always on the same side of the split."""
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def make_data(args) -> int:
    from Data.hindi_g2p import devanagari_to_phonemes

    rng = random.Random(args.seed)
    stats = json.load(open(os.path.join(args.out_dir, "errors.json"), encoding="utf-8"))
    em = ErrorModel(stats)
    real = [json.loads(line) for line in open(os.path.join(args.out_dir, "val_predictions.jsonl"), encoding="utf-8")
            if line.strip()]

    excluded = set(read_texts(args.exclude_dirs))
    real_train, real_val = [], []
    for r in real:
        if not r["pred"].strip() or r["text"] in excluded:
            continue
        (real_val if _held_out(r["text"], args.val_frac) else real_train).append(r)
    val_texts = {r["text"] for r in real_val}

    texts = sorted(set(read_texts(args.text_dirs)) - excluded - val_texts)
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line).get("target", "") if line.startswith("{") else line
                if t and t not in excluded and t not in val_texts:
                    texts.append(t)
    texts = sorted(set(texts))

    rows, synth_edits, synth_ref = [], 0, 0
    for r in real_train:
        rows.append({"prompt": PROMPT.format(r["pred"]), "target": r["text"], "kind": "real"})
    for t in texts:
        ref = list(devanagari_to_phonemes(t))
        if not ref:
            continue
        if rng.random() < args.clean_frac:
            rows.append({"prompt": PROMPT.format(" ".join(ref)), "target": t, "kind": "clean"})
        for _ in range(args.copies):
            noisy = em.corrupt(ref, rng.uniform(args.scale_min, args.scale_max), rng)
            if not noisy:
                continue
            synth_edits += len(edit_ops(ref, noisy))
            synth_ref += len(ref)
            rows.append({"prompt": PROMPT.format(" ".join(noisy)), "target": t, "kind": "synthetic"})
    rng.shuffle(rows)

    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "target": r["target"]}, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in real_val:
            f.write(json.dumps({"prompt": PROMPT.format(r["pred"]), "target": r["text"]}, ensure_ascii=False) + "\n")

    kinds = Counter(r["kind"] for r in rows)
    print(f"Excluded {len(excluded)} sentences from --exclude_dirs (test set).")
    print(f"Train rows: {len(rows)} (real {kinds['real']}, synthetic {kinds['synthetic']}, clean {kinds['clean']}) "
          f"from {len(texts)} other sentences")
    print(f"Validation rows (held-out real pairs): {len(real_val)}")
    print(f"Error rate: real lip model {stats['per']:.1f}% PER; synthetic rows "
          f"{100.0 * synth_edits / max(1, synth_ref):.1f}% (aim: about {stats['per'] * (args.scale_min + args.scale_max) / 2:.1f}%)")
    print(f"Wrote {train_path} and {val_path}")
    return 0


# ----------------------------------------------------------------------------- step 3: train
def train(args) -> int:
    from Models.Sarvam import train_sarvam_lora

    train_sarvam_lora(
        train_jsonl_path=os.path.join(args.out_dir, "train.jsonl"),
        val_jsonl_path=os.path.join(args.out_dir, "val.jsonl"),
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        gradient_accumulation_steps=args.grad_accum,
        eval_steps=args.eval_steps,
        resume_from_checkpoint=args.resume_from,
        init_adapter=args.init_adapter or None,
        gradient_checkpointing=args.gradient_checkpointing,
        dynamic_padding=True,
        save_total_limit=args.save_total_limit,
        max_hours=args.max_hours,
        half_base=args.half_base,
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Retrain Sarvam on Stage 1's real errors")
    sub = ap.add_subparsers(dest="step", required=True)

    p = sub.add_parser("measure", help="Step 1: lip model on validation clips -> errors.json")
    p.add_argument("--model", required=True, help="Stage-1 checkpoint (e.g. stage1_resnet_teacher.pth)")
    p.add_argument("--val_dir", required=True, help="Validation split (mouth crops), NOT the test split")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_frames", type=int, default=96)

    p = sub.add_parser("make_data", help="Step 2: errors.json + transcripts -> train.jsonl / val.jsonl")
    p.add_argument("--out_dir", required=True, help="The folder of step 1")
    p.add_argument("--text_dirs", nargs="*", default=[], help="Folders with other transcripts (.txt): the train split")
    p.add_argument("--text_file", help="Optional extra sentences: one per line, or a JSONL with 'target'")
    p.add_argument("--exclude_dirs", nargs="*", default=[], help="Never train on these transcripts: the test split")
    p.add_argument("--copies", type=int, default=3, help="Noisy versions per sentence")
    p.add_argument("--clean_frac", type=float, default=0.1, help="Share of sentences also added without errors")
    p.add_argument("--scale_min", type=float, default=0.5)
    p.add_argument("--scale_max", type=float, default=1.2)
    p.add_argument("--val_frac", type=float, default=0.1, help="Share of real pairs held out for validation")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("train", help="Step 3: continue fine-tuning the adapter on train.jsonl")
    p.add_argument("--out_dir", required=True, help="The folder with train.jsonl and val.jsonl")
    p.add_argument("--init_adapter", default=os.path.join("checkpoints", "sarvam_lora"),
                   help="Adapter to continue from ('' = new LoRA from the base model)")
    p.add_argument("--output_dir", default=os.path.join("checkpoints", "sarvam_lora_real"))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_length", type=int, default=256, help="Tokens per row (prompts are short; 256 is ample)")
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--resume_from", default=None, help="A checkpoint-NNNN folder in --output_dir to resume from")
    p.add_argument("--gradient_checkpointing", action="store_true", help="Less GPU memory, about 30%% slower")
    p.add_argument("--save_total_limit", type=int, default=3, help="Checkpoints kept on disk (about 4 GB each)")
    p.add_argument("--half_base", action="store_true", help="GPU without bf16 (T4/P100): base model in fp16")
    p.add_argument("--max_hours", type=float, default=None, help="Stop cleanly (evaluate + save) after this many hours")

    args = ap.parse_args(argv)
    return {"measure": measure, "make_data": make_data, "train": train}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
