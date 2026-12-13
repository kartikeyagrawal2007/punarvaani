"""
Train and evaluate the runs the paper still needs, one after another, and collect the results in one table.

    python scripts/paper_runs.py --data E:\\punarvaani_data\\full_cropped_v2 --ckpt E:\\punarvaani_data\\checkpoints

<data> must hold train/, val/ and test/ (mouth crops with their .audio.npy files); <ckpt> must hold
stage1_audio.pth (the audio teacher). Each run is the paper's best setting (run 8: ResNet, stable crops,
audio teacher, started from the audio model, 30 epochs) with one thing changed:

  ablate_init_only     started from the audio model, but CTC only (no teacher)  -> what the teacher adds
  ablate_teacher_only  teacher, but the lip model starts from scratch           -> what the warm start adds
  teacher_seed1/2      the same setting again with other seeds                  -> spread between runs
  teacher_data25/50    the same setting on 25% / 50% of the training clips     -> how error falls with data
  english_teacher      the front end starts from English-pretrained Auto-AVSR weights, else run 8
  english_ctc          English-pretrained front end, CTC only                   -> comparison with a published model
  english_teacher_seed2/3  english_teacher again with other seeds             -> spread of the best model
                       (both need the starting points made by scripts/import_english_frontend.py)

Afterwards every model, plus the existing ones, is scored once on the test set (unseen persons). Stage-2
CER/WER (Sarvam) is computed only for the seed runs, as it is slow.

The script can be stopped (Ctrl+C) and started again at any time: training resumes from the last finished
epoch, and runs that are already evaluated are skipped. Results go to <ckpt>/paper_runs/results.csv, with a
full log per run next to it. --list shows the plan and what is done; --only runs some of them.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COMMON_TRAIN = [
    "--mode", "train", "--language", "hindi", "--val_split", "0", "--crop_mode", "none", "--max_frames", "96",
    "--frontend", "resnet", "--curriculum_epochs", "3", "--batch_size", "16", "--eval_batch_size", "16",
    "--epochs", "30", "--lr", "3e-4", "--min_lr", "1e-4", "--lr_patience", "5", "--warmup_steps", "1000",
    "--strict_ctc", "--resume",
]  # fmt: skip


def plan(ckpt: str) -> list[dict]:
    """The runs, in the order they are trained. `train` is None for models that already exist."""
    audio = os.path.join(ckpt, "stage1_audio.pth")
    teacher = ["--teacher_path", audio]
    init = ["--init_from", audio]
    eng = os.path.join(ckpt, "english_init.pth")
    eng_teacher = os.path.join(ckpt, "english_init_teacher.pth")
    runs = [
        dict(name="ablate_init_only", what="audio warm start, CTC only (no teacher)", train=init + ["--seed", "1"]),
        dict(name="ablate_teacher_only", what="audio teacher, lip model from scratch", train=teacher + ["--seed", "1"]),
        dict(name="teacher_seed1", what="best setting (run 8), seed 1", train=teacher + init + ["--seed", "1"],
             stage2=True),
        dict(name="teacher_seed2", what="best setting (run 8), seed 2", train=teacher + init + ["--seed", "2"],
             stage2=True),
        dict(name="teacher_data25", what="best setting, 25% of training clips",
             train=teacher + init + ["--seed", "1", "--sample_size", "0.25"]),
        dict(name="teacher_data50", what="best setting, 50% of training clips",
             train=teacher + init + ["--seed", "1", "--sample_size", "0.5"]),
        # Already trained: scored on the test set with the same command, so the table is complete.
        dict(name="teacher_run8", what="best setting (run 8), as in the paper", model="stage1_resnet_teacher.pth",
             train=None),
        dict(name="ctc_only_run4", what="ResNet, stable crops, CTC only (run 4)", model="stage1_resnet_v2.pth",
             train=None),
        dict(name="audio_only", what="audio-only model (reference)", model="stage1_audio.pth", train=None,
             frontend="audio"),
        # Comparison with a published model: the English-pretrained Auto-AVSR front end (same layout as ours).
        dict(name="english_teacher", what="English-pretrained front end + best setting (teacher)",
             train=teacher + ["--init_from", eng_teacher, "--frontend_act", "swish", "--seed", "1"],
             needs=[eng_teacher], stage2=True),
        dict(name="english_teacher_seed2", what="English front end + teacher, seed 2",
             train=teacher + ["--init_from", eng_teacher, "--frontend_act", "swish", "--seed", "2"],
             needs=[eng_teacher]),
        dict(name="english_teacher_seed3", what="English front end + teacher, seed 3",
             train=teacher + ["--init_from", eng_teacher, "--frontend_act", "swish", "--seed", "3"],
             needs=[eng_teacher]),
        dict(name="english_ctc", what="English-pretrained front end, CTC only",
             train=["--init_from", eng, "--frontend_act", "swish", "--seed", "1"], needs=[eng]),
    ]  # fmt: skip
    for r in runs:
        r.setdefault("stage2", False)
        r.setdefault("needs", [])
        r.setdefault("model", f"stage1_{r['name']}.pth")
        r["model_path"] = os.path.join(ckpt, r["model"])
    return runs


def train_cmd(run: dict, data: str, device: str) -> list[str]:
    return [sys.executable, "main.py", *COMMON_TRAIN, "--data_dir", os.path.join(data, "train"),
            "--val_dir", os.path.join(data, "val"), "--save_model_path", run["model_path"], "--device", device,
            *run["train"]]  # fmt: skip


def eval_cmd(run: dict, data: str, device: str, sarvam: str | None) -> list[str]:
    cmd = [sys.executable, "main.py", "--mode", "eval", "--language", "hindi", "--data_dir",
           os.path.join(data, "test"), "--save_model_path", run["model_path"], "--crop_mode", "none",
           "--max_frames", "96", "--eval_batch_size", "16", "--device", device]  # fmt: skip
    if run.get("frontend"):
        cmd += ["--frontend", run["frontend"]]
    if run["stage2"] and sarvam:
        cmd += ["--sarvam_adapter_path", sarvam]
    return cmd


_PATTERNS = {
    "test_per": r"Phoneme Error Rate \(PER\):\s*([\d.]+)%",
    "test_cer": r"Character Error Rate \(CER\):\s*([\d.]+)%",
    "test_wer": r"Word Error Rate \(WER\):\s*([\d.]+)%",
}


def parse_eval(text: str) -> dict:
    """The last PER / CER / WER printed by `main.py --mode eval`."""
    out = {}
    for key, pat in _PATTERNS.items():
        found = re.findall(pat, text)
        if found:
            out[key] = float(found[-1])
    return out


def best_val_per(model_path: str) -> float | None:
    """Best validation PER of a run, from its resumable checkpoint (None if it has none)."""
    last = os.path.splitext(model_path)[0] + "_last.pt"
    if not os.path.exists(last):
        return None
    try:
        import torch

        return float(torch.load(last, map_location="cpu", weights_only=False)["best_val_per"])
    except Exception:
        return None


def run_logged(cmd: list[str], log_path: str) -> int:
    """Run cmd in the repo, showing its output and appending it to log_path. Returns the exit code."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(log_path, "ab") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {' '.join(cmd)}\n".encode())
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        try:
            for chunk in iter(lambda: proc.stdout.read(256), b""):
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
                log.write(chunk)
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            raise
        return proc.wait()


def _read(path: str) -> str:
    return open(path, encoding="utf-8", errors="ignore").read() if os.path.exists(path) else ""


def write_results(runs: list[dict], out_dir: str) -> str:
    path = os.path.join(out_dir, "results.csv")
    fields = ["name", "what", "best_val_per", "test_per", "test_cer", "test_wer", "model"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            row = {"name": r["name"], "what": r["what"], "model": r["model"]}
            val = best_val_per(r["model_path"])
            row["best_val_per"] = "" if val is None else f"{val:.2f}"
            row.update({k: f"{v:.2f}" for k, v in parse_eval(_read(os.path.join(out_dir, f"{r['name']}.eval.log"))).items()})
            w.writerow(row)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train and evaluate the paper's remaining runs")
    ap.add_argument("--data", required=True, help="Folder with train/, val/, test/ (e.g. E:\\punarvaani_data\\full_cropped_v2)")
    ap.add_argument("--ckpt", required=True, help="Checkpoint folder holding stage1_audio.pth")
    ap.add_argument("--sarvam", default=os.path.join("checkpoints", "sarvam_lora"),
                    help="Sarvam LoRA adapter for Stage-2 CER/WER of the seed runs ('' to skip)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", nargs="*", help="Run only these names")
    ap.add_argument("--list", action="store_true", help="Show the plan and what is done, then stop")
    ap.add_argument("--dry_run", action="store_true", help="Print the commands instead of running them")
    args = ap.parse_args(argv)

    runs = plan(args.ckpt)
    names = {r["name"] for r in runs}
    if args.only:
        unknown = set(args.only) - names
        if unknown:
            print(f"[Error] unknown run(s): {', '.join(sorted(unknown))}. Known: {', '.join(r['name'] for r in runs)}")
            return 2
    out_dir = os.path.join(args.ckpt, "paper_runs")
    os.makedirs(out_dir, exist_ok=True)

    def evaluated(r):
        return "test_per" in parse_eval(_read(os.path.join(out_dir, f"{r['name']}.eval.log")))

    if args.list:
        for r in runs:
            state = "done" if evaluated(r) else ("trained" if os.path.exists(r["model_path"]) else "to do")
            if state == "to do" and any(not os.path.exists(n) for n in r["needs"]):
                state = "needs import"
            print(f"  {r['name']:<20} {state:<8} {r['what']}")
        print(f"\nResults: {write_results(runs, out_dir)}")
        return 0

    todo = [r for r in runs if (not args.only or r["name"] in args.only)]
    failed = []
    for i, r in enumerate(todo, 1):
        if evaluated(r):
            print(f"[{i}/{len(todo)}] {r['name']}: already evaluated, skipping")
            continue
        print(f"\n[{i}/{len(todo)}] {r['name']}: {r['what']}")
        absent = [n for n in r["needs"] if not os.path.exists(n)]
        if absent and r["train"] is not None and not os.path.exists(r["model_path"]):
            print(f"[{r['name']}] missing {', '.join(absent)}: make it with scripts/import_english_frontend.py "
                  "(see its docstring); skipping")
            failed.append(r["name"])
            continue
        if r["train"] is not None:
            cmd = train_cmd(r, args.data, args.device)
            if args.dry_run:
                print("  " + " ".join(cmd))
            elif run_logged(cmd, os.path.join(out_dir, f"{r['name']}.train.log")) != 0:
                print(f"[{r['name']}] training failed: see {r['name']}.train.log; going on with the next run")
                failed.append(r["name"])
                continue
        if not args.dry_run and not os.path.exists(r["model_path"]):
            print(f"[{r['name']}] no model at {r['model_path']}, skipping")
            failed.append(r["name"])
            continue
        cmd = eval_cmd(r, args.data, args.device, args.sarvam or None)
        if args.dry_run:
            print("  " + " ".join(cmd))
            continue
        if run_logged(cmd, os.path.join(out_dir, f"{r['name']}.eval.log")) != 0:
            print(f"[{r['name']}] evaluation failed: see {r['name']}.eval.log")
            failed.append(r["name"])
        write_results(runs, out_dir)

    if args.dry_run:
        return 0
    path = write_results(runs, out_dir)
    print(f"\nResults: {path}")
    print(open(path, encoding="utf-8").read())
    if failed:
        print(f"Failed: {', '.join(failed)} (run the same command again to retry them)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
