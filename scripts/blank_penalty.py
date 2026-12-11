"""
Fewer dropped phonemes without retraining: decode the lip model with a penalty on the CTC blank.

The lip model deletes about 35% of reference phonemes: at many steps the blank ("no new phoneme") scores just
above a real phoneme, so the phoneme is lost. Lowering the blank's log-probability by a fixed penalty before the
greedy (argmax) decoding lets those near-misses through. Too large a penalty adds wrong phonemes instead, so the
penalty is chosen on the VALIDATION set and then applied to the test set once.

 1. dump    Run the lip model once over a split and save each clip's log-probabilities (its own steps only)
            with the reference phonemes. A few minutes on the GPU; the files are about 100 MB.
    python scripts/blank_penalty.py dump --model E:\\punarvaani_data\\checkpoints\\stage1_resnet_teacher.pth --data_dir E:\\punarvaani_data\\full_cropped_v2\\val --out E:\\punarvaani_data\\blank_penalty\\val.pt
    python scripts/blank_penalty.py dump --model E:\\punarvaani_data\\checkpoints\\stage1_resnet_teacher.pth --data_dir E:\\punarvaani_data\\full_cropped_v2\\test --out E:\\punarvaani_data\\blank_penalty\\test.pt

 2. sweep   Try penalties on the validation dump (seconds, CPU) and keep the one with the lowest PER.
    python scripts/blank_penalty.py sweep --dump E:\\punarvaani_data\\blank_penalty\\val.pt

 3. test    Apply that one penalty to the test dump, once, and report PER next to no penalty.
            Add --sarvam_adapter checkpoints\\sarvam_lora for the end-to-end CER/WER (about 50 minutes).
    python scripts/blank_penalty.py test --dump E:\\punarvaani_data\\blank_penalty\\test.pt

Nothing is sent anywhere; the dumps hold model scores and transcripts and stay on this PC.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.check_sarvam import edit_ops  # noqa: E402

DEFAULT_PENALTIES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
BEST_FILE = "best_penalty.json"


# ----------------------------------------------------------------------------- decoding and scoring
def decode_penalized(logprobs, rev_vocab: dict, penalty: float, blank_id: int = 0) -> list[str]:
    """Greedy CTC decoding of one clip's (T, V) log-probabilities after lowering the blank by ``penalty``."""
    import torch

    lp = logprobs.float()
    if penalty:
        lp = lp.clone()
        lp[:, blank_id] -= penalty
    out, prev = [], None
    for t in torch.argmax(lp, dim=-1).tolist():
        if t != blank_id and t != prev:
            ph = rev_vocab.get(t, "")
            if ph and ph != "<pad>":
                out.append(ph)
        prev = t
    return out


def score(dump: dict, penalty: float) -> dict:
    """PER and its parts (% of reference phonemes) for one penalty over a whole dump."""
    rev = {v: k for k, v in dump["vocab"].items()}
    ref_total = subs = dels = ins = 0
    hyp_len = 0
    for lp, ref in zip(dump["logprobs"], dump["refs"]):
        hyp = decode_penalized(lp, rev, penalty)
        hyp_len += len(hyp)
        ref_total += len(ref)
        for kind, _, _ in edit_ops(ref, hyp):
            if kind == "sub":
                subs += 1
            elif kind == "del":
                dels += 1
            else:
                ins += 1
    tot = max(1, ref_total)
    return {"penalty": penalty, "per": 100.0 * (subs + dels + ins) / tot, "sub": 100.0 * subs / tot,
            "del": 100.0 * dels / tot, "ins": 100.0 * ins / tot, "length_ratio": hyp_len / tot,
            "clips": len(dump["refs"])}


def _row(r: dict) -> str:
    return (f"  {r['penalty']:>7.2f}  {r['per']:6.2f}  {r['sub']:6.2f}  {r['del']:6.2f}  {r['ins']:6.2f}"
            f"  {r['length_ratio']:6.2f}")


HEADER = "  penalty     PER     sub     del     ins  out/ref"


# ----------------------------------------------------------------------------- step 1: dump
def dump(args) -> int:
    import torch
    from tqdm import tqdm

    import main as m
    from config import get_hindi_vocab, load_args

    stage1 = load_args(["--data_dir", args.data_dir, "--crop_mode", "none", "--max_frames", str(args.max_frames),
                        "--eval_batch_size", str(args.batch_size), "--device", args.device])  # fmt: skip
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    vocab = get_hindi_vocab()
    rev = {v: k for k, v in vocab.items()}
    dataset = m._make_dataset(stage1, vocab, "eval", args.data_dir, is_dedicated=True)
    loader = m._loader(dataset, args.batch_size, False, stage1, vocab)
    model = m.load_finetuned_model(args.model, device, len(vocab), args=stage1)

    logprobs, refs, texts = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Lip model on {os.path.basename(os.path.normpath(args.data_dir))}"):
            if batch.videos is None or len(batch) == 0:
                continue
            logits, _ = model(m._model_input(model, batch, device), video_lengths=batch.video_lengths.to(device))
            lp = torch.log_softmax(logits.float(), dim=-1).cpu()
            for i, (label, text) in enumerate(zip(batch.labels, batch.texts)):
                n = int(batch.input_lengths[i]) if batch.input_lengths is not None else lp.size(1)
                logprobs.append(lp[i, : max(1, n)].half().clone())  # this clip's own steps only
                refs.append([rev[int(t)] for t in label if int(t) in rev])
                texts.append(text)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"logprobs": logprobs, "refs": refs, "texts": texts, "vocab": vocab,
                "model": os.path.abspath(args.model), "data_dir": os.path.abspath(args.data_dir)}, args.out)
    base = score({"logprobs": logprobs, "refs": refs, "vocab": vocab}, 0.0)
    print(f"\nSaved {len(refs)} clips to {args.out}")
    print(f"PER with no penalty: {base['per']:.2f}% (sub {base['sub']:.1f}, del {base['del']:.1f}, ins {base['ins']:.1f})")
    return 0


def _load(path: str) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


# ----------------------------------------------------------------------------- step 2: sweep
def sweep(args) -> int:
    d = _load(args.dump)
    if "test" in os.path.basename(os.path.normpath(d.get("data_dir", ""))).lower() and not args.allow_test:
        print("[Error] This dump looks like the TEST split. Tune on validation only; the test set is scored once "
              "with the `test` step. (Use --allow_test only if you know this is not the test split.)")
        return 2
    rows = [score(d, p) for p in args.penalties]
    best = min(rows, key=lambda r: (r["per"], r["penalty"]))
    print(f"\nValidation ({rows[0]['clips']} clips), % of reference phonemes:")
    print(HEADER)
    for r in rows:
        print(_row(r) + ("   <- best" if r is best else ""))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.dump)), BEST_FILE)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"penalty": best["penalty"], "validation": best, "no_penalty": rows[0] if rows[0]["penalty"] == 0
                   else score(d, 0.0), "sweep": rows, "dump": os.path.abspath(args.dump)}, f, indent=1)
    gain = rows[0]["per"] - best["per"] if rows[0]["penalty"] == 0 else None
    print(f"\nBest penalty {best['penalty']}: PER {best['per']:.2f}%"
          + (f", {gain:.2f} points better than no penalty" if gain is not None else ""))
    if best["penalty"] == max(args.penalties):
        print("Note: the best penalty is the largest one tried; add larger values with --penalties.")
    print(f"Wrote {out}. Next: the `test` step, once.")
    return 0


# ----------------------------------------------------------------------------- step 3: test
def test(args) -> int:
    penalty = args.penalty
    if penalty is None:
        best_file = args.best or os.path.join(os.path.dirname(os.path.abspath(args.dump)), BEST_FILE)
        if not os.path.exists(best_file):
            print(f"[Error] No penalty given and {best_file} not found: run the `sweep` step on validation first.")
            return 2
        with open(best_file, encoding="utf-8") as f:
            penalty = float(json.load(f)["penalty"])
    d = _load(args.dump)
    base, tuned = score(d, 0.0), score(d, penalty)
    print(f"\nTest ({base['clips']} clips), % of reference phonemes:")
    print(HEADER)
    print(_row(base) + "   no penalty")
    print(_row(tuned) + "   penalty chosen on validation")
    result = {"penalty": penalty, "no_penalty": base, "with_penalty": tuned, "dump": os.path.abspath(args.dump)}

    if args.sarvam_adapter:
        from Data.metrics import corpus_cer_wer
        from Models.Sarvam import HindiPhonemeTranslator
        from tqdm import tqdm

        tr = HindiPhonemeTranslator(adapter_path=args.sarvam_adapter, device=args.device)
        if tr.is_mock:
            print(f"[Error] Sarvam adapter not active: {tr.mock_reason}")
            return 2
        rev = {v: k for k, v in d["vocab"].items()}
        preds, rows = [], []
        for lp, text in tqdm(list(zip(d["logprobs"], d["texts"])), desc="Stage 2 (Sarvam) on test"):
            ph = " ".join(decode_penalized(lp, rev, penalty))
            out = tr.translate(ph)
            preds.append(out)
            rows.append({"text": text, "phonemes": ph, "pred": out})
        metrics = corpus_cer_wer(preds, d["texts"])
        result["end_to_end"] = {"adapter": args.sarvam_adapter, **metrics}
        pred_path = os.path.join(os.path.dirname(os.path.abspath(args.dump)), "test_predictions_penalty.jsonl")
        with open(pred_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nEnd to end with penalty {penalty}: CER {metrics['cer']:.2f}%, WER {metrics['wer']:.2f}%"
              f" (examples: {pred_path})")

    out = os.path.join(os.path.dirname(os.path.abspath(args.dump)), "test_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"Wrote {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Blank-penalty CTC decoding for the lip model")
    sub = ap.add_subparsers(dest="step", required=True)

    p = sub.add_parser("dump", help="Step 1: lip model on a split -> saved log-probabilities")
    p.add_argument("--model", required=True, help="Stage-1 checkpoint (e.g. stage1_resnet_teacher.pth)")
    p.add_argument("--data_dir", required=True, help="A split of mouth crops (val, then test)")
    p.add_argument("--out", required=True, help="Where to save the dump (.pt)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_frames", type=int, default=96)

    p = sub.add_parser("sweep", help="Step 2: choose the penalty on the validation dump")
    p.add_argument("--dump", required=True)
    p.add_argument("--penalties", type=float, nargs="+", default=DEFAULT_PENALTIES)
    p.add_argument("--out", help=f"Where to write the choice (default: {BEST_FILE} next to the dump)")
    p.add_argument("--allow_test", action="store_true", help=argparse.SUPPRESS)

    p = sub.add_parser("test", help="Step 3: apply the chosen penalty to the test dump, once")
    p.add_argument("--dump", required=True)
    p.add_argument("--penalty", type=float, help=f"Override the value in {BEST_FILE}")
    p.add_argument("--best", help=f"Path of {BEST_FILE} (default: next to the dump)")
    p.add_argument("--sarvam_adapter", help="Also run Stage 2 for end-to-end CER/WER (e.g. checkpoints\\sarvam_lora)")
    p.add_argument("--device", default="cuda")

    args = ap.parse_args(argv)
    return {"dump": dump, "sweep": sweep, "test": test}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
