"""
Where the lip model's phoneme errors fall, and how certain the test numbers are.

Works on the dumps written by scripts/blank_penalty.py (`dump` step): each holds one model's log-probabilities
and reference phonemes for one split. Nothing is re-run on the GPU and nothing is sent anywhere.

 1. classes    Group phonemes by place of articulation (lips, teeth, tongue tip, palate, throat, vowel shape) and
               report, per group, how often a phoneme is deleted or substituted, and whether substitutions stay
               inside the group (look-alike sounds) more often than chance.
    python scripts/error_analysis.py classes --dump E:\\punarvaani_data\\blank_penalty_english\\test.pt --penalty best

 2. bootstrap  95% confidence intervals of test PER by resampling clips, and paired differences between models
               decoded on the same test clips.
    python scripts/error_analysis.py bootstrap --dump run8=E:\\punarvaani_data\\blank_penalty\\test.pt ^
        --dump eng1=E:\\punarvaani_data\\blank_penalty_english\\test.pt --compare run8,eng1
    A dump can carry its own penalty: NAME=PATH@best or NAME=PATH@0.5 (otherwise --penalty is used).

--penalty: a number, or "best" to read best_penalty.json next to the dump (chosen on validation), default 0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.blank_penalty import BEST_FILE, decode_penalized  # noqa: E402
from scripts.check_sarvam import edit_ops  # noqa: E402

# Place-of-articulation groups (approximate visemes). Sounds in one group look alike on the lips or are not
# visible at all (throat); vowels are grouped by lip shape.
CLASSES = {
    "lips (p b m)": ["P", "PH", "B", "BH", "M"],
    "lip-teeth (v f)": ["V", "F"],
    "teeth/tongue tip (t d n s l r)": ["TD", "THD", "DD", "DHD", "N", "S", "Z", "L", "R"],
    "retroflex": ["TR", "THR", "DR", "DHR", "NR", "RD", "RHD", "SHR"],
    "palate (ch j sh y)": ["CH", "CHH", "J", "JH", "NY", "SH", "Y"],
    "throat (k g h)": ["K", "KH", "G", "GH", "NG", "Q", "KH_LOAN", "GH_LOAN", "H"],
    "vowel open (a aa)": ["A", "AA"],
    "vowel spread (i e)": ["I", "II", "E", "AI"],
    "vowel rounded (u o)": ["U", "UU", "O", "AU"],
    "vowel other (ri, nasal, visarga)": ["RI", "AN", "AH"],
    "word boundary": ["|"],
}
PHONEME_CLASS = {ph: c for c, phs in CLASSES.items() for ph in phs}


def _load(path: str) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def resolve_penalty(value: str, dump_path: str) -> float:
    if value != "best":
        return float(value)
    best = os.path.join(os.path.dirname(os.path.abspath(dump_path)), BEST_FILE)
    if not os.path.exists(best):
        raise SystemExit(f"[Error] --penalty best: {best} not found (run blank_penalty.py sweep on validation first)")
    with open(best, encoding="utf-8") as f:
        return float(json.load(f)["penalty"])


def decode_all(d: dict, penalty: float) -> list[list[str]]:
    rev = {v: k for k, v in d["vocab"].items()}
    return [decode_penalized(lp, rev, penalty) for lp in d["logprobs"]]


# ----------------------------------------------------------------------------- 1: error classes
def class_table(refs: list[list[str]], hyps: list[list[str]]) -> dict:
    total, dels, subs, within = Counter(), Counter(), Counter(), Counter()
    sub_ref, sub_hyp, pairs = Counter(), Counter(), Counter()
    for ref, hyp in zip(refs, hyps):
        for ph in ref:
            total[PHONEME_CLASS.get(ph, "other")] += 1
        for kind, r, h in edit_ops(ref, hyp):
            if kind == "del":
                dels[PHONEME_CLASS.get(r, "other")] += 1
            elif kind == "sub":
                cr, ch = PHONEME_CLASS.get(r, "other"), PHONEME_CLASS.get(h, "other")
                subs[cr] += 1
                sub_ref[cr] += 1
                sub_hyp[ch] += 1
                within[cr] += cr == ch
                pairs[(r, h)] += 1
    n_sub = sum(subs.values())
    # chance: if the substituted phoneme's group were independent of the reference's group
    chance = sum(sub_ref[c] * sub_hyp[c] for c in sub_ref) / max(1, n_sub) ** 2
    rows = []
    for c in list(CLASSES) + (["other"] if total["other"] else []):
        if not total[c]:
            continue
        rows.append({"class": c, "ref": total[c], "share": 100.0 * total[c] / max(1, sum(total.values())),
                     "deleted": 100.0 * dels[c] / total[c], "substituted": 100.0 * subs[c] / total[c],
                     "subs_within_class": 100.0 * within[c] / subs[c] if subs[c] else None})
    return {"rows": rows, "substitutions": n_sub, "within_class": 100.0 * sum(within.values()) / max(1, n_sub),
            "within_class_chance": 100.0 * chance,
            "top_confusions": [{"ref": r, "hyp": h, "count": n} for (r, h), n in pairs.most_common(15)]}


def classes(args) -> int:
    d = _load(args.dump)
    penalty = resolve_penalty(args.penalty, args.dump)
    t = class_table(d["refs"], decode_all(d, penalty))
    print(f"\n{len(d['refs'])} clips, penalty {penalty}. % of reference phonemes in each group:")
    print(f"  {'group':34s} {'share':>6s} {'del':>6s} {'sub':>6s} {'sub in group':>12s}")
    for r in t["rows"]:
        w = "-" if r["subs_within_class"] is None else f"{r['subs_within_class']:.1f}"
        print(f"  {r['class']:34s} {r['share']:6.1f} {r['deleted']:6.1f} {r['substituted']:6.1f} {w:>12s}")
    print(f"\nSubstitutions inside the same group: {t['within_class']:.1f}% "
          f"(chance {t['within_class_chance']:.1f}%), of {t['substitutions']} substitutions")
    print("Most frequent confusions (reference -> output): "
          + ", ".join(f"{c['ref']}->{c['hyp']} {c['count']}" for c in t["top_confusions"][:10]))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.dump)), f"error_classes_p{penalty:g}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"dump": os.path.abspath(args.dump), "penalty": penalty, **t}, f, indent=1, ensure_ascii=False)
    print(f"Wrote {out}")
    return 0


# ----------------------------------------------------------------------------- 2: bootstrap
def clip_errors(refs: list[list[str]], hyps: list[list[str]]):
    import numpy as np

    errs = np.array([len(edit_ops(r, h)) for r, h in zip(refs, hyps)], dtype=float)
    lens = np.array([len(r) for r in refs], dtype=float)
    return errs, lens


def bootstrap_ci(errs, lens, idx) -> tuple[float, float, float]:
    import numpy as np

    per = 100.0 * errs.sum() / lens.sum()
    samples = 100.0 * errs[idx].sum(axis=1) / lens[idx].sum(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return per, float(lo), float(hi)


def bootstrap(args) -> int:
    import numpy as np

    models = {}
    for spec in args.dump:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"[Error] --dump needs NAME=PATH, got {spec}")
        pen = args.penalty
        if "@" in path:
            path, pen = path.rsplit("@", 1)
        d = _load(path)
        penalty = resolve_penalty(pen, path)
        models[name] = {"refs": d["refs"], "penalty": penalty, "path": os.path.abspath(path),
                        "errs_lens": clip_errors(d["refs"], decode_all(d, penalty))}
    n_clips = {len(m["refs"]) for m in models.values()}
    if len(n_clips) != 1:
        raise SystemExit(f"[Error] the dumps have different numbers of clips: {n_clips}")
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n_clips.pop(), size=(args.n, len(next(iter(models.values()))["refs"])))

    result = {"n_resamples": args.n, "models": {}, "comparisons": []}
    print(f"\nTest PER with 95% bootstrap intervals ({args.n} resamples of clips):")
    for name, m in models.items():
        per, lo, hi = bootstrap_ci(*m["errs_lens"], idx)
        result["models"][name] = {"per": per, "ci95": [lo, hi], "penalty": m["penalty"], "dump": m["path"]}
        print(f"  {name:12s} {per:6.2f}%  [{lo:.2f}, {hi:.2f}]  (penalty {m['penalty']:g})")
    for pair in args.compare or []:
        a, _, b = pair.partition(",")
        if models[a]["refs"] != models[b]["refs"]:
            raise SystemExit(f"[Error] {a} and {b} were not decoded on the same clips in the same order")
        (ea, la), (eb, lb) = models[a]["errs_lens"], models[b]["errs_lens"]
        diff = 100.0 * ea.sum() / la.sum() - 100.0 * eb.sum() / lb.sum()
        samples = 100.0 * ea[idx].sum(1) / la[idx].sum(1) - 100.0 * eb[idx].sum(1) / lb[idx].sum(1)
        lo, hi = np.percentile(samples, [2.5, 97.5])
        p = float(np.mean(samples <= 0)) if diff > 0 else float(np.mean(samples >= 0))
        result["comparisons"].append({"a": a, "b": b, "difference": diff, "ci95": [float(lo), float(hi)],
                                      "p_one_sided": p})
        print(f"  {a} - {b}: {diff:+.2f} points  [{lo:+.2f}, {hi:+.2f}]  (one-sided p = {p:.4f})")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print(f"Wrote {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Error groups and bootstrap intervals for lip-model dumps")
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("classes", help="Errors by place of articulation")
    p.add_argument("--dump", required=True)
    p.add_argument("--penalty", default="0", help='A number, or "best" (best_penalty.json next to the dump)')
    p.add_argument("--out")
    p = sub.add_parser("bootstrap", help="Bootstrap intervals and paired differences")
    p.add_argument("--dump", action="append", required=True, help="NAME=PATH or NAME=PATH@PENALTY, repeatable")
    p.add_argument("--penalty", default="0", help='A number, or "best" (each dump\'s own best_penalty.json)')
    p.add_argument("--compare", action="append", help="NAME_A,NAME_B (same test clips), repeatable")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    args = ap.parse_args(argv)
    return {"classes": classes, "bootstrap": bootstrap}[args.step](args)


if __name__ == "__main__":
    raise SystemExit(main())
