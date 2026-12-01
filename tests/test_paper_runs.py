import os
import sys

from scripts import paper_runs


def test_plan_changes_one_thing_per_run(tmp_path):
    runs = {r["name"]: r for r in paper_runs.plan(str(tmp_path))}
    audio = str(tmp_path / "stage1_audio.pth")
    assert "--teacher_path" not in runs["ablate_init_only"]["train"]
    assert runs["ablate_init_only"]["train"][:2] == ["--init_from", audio]
    assert "--init_from" not in runs["ablate_teacher_only"]["train"]
    assert runs["teacher_seed2"]["train"][-2:] == ["--seed", "2"]
    assert runs["teacher_data25"]["train"][-2:] == ["--sample_size", "0.25"]
    assert runs["teacher_run8"]["train"] is None
    assert len({r["model_path"] for r in runs.values()}) == len(runs)


def test_commands(tmp_path):
    runs = {r["name"]: r for r in paper_runs.plan(str(tmp_path))}
    cmd = paper_runs.train_cmd(runs["teacher_seed1"], "D", "cuda")
    assert cmd[0] == sys.executable and "--resume" in cmd
    assert cmd[cmd.index("--data_dir") + 1] == os.path.join("D", "train")
    assert cmd[cmd.index("--val_dir") + 1] == os.path.join("D", "val")
    ev = paper_runs.eval_cmd(runs["teacher_seed1"], "D", "cuda", "lora")
    assert ev[ev.index("--data_dir") + 1] == os.path.join("D", "test")
    assert ev[ev.index("--sarvam_adapter_path") + 1] == "lora"
    assert "--sarvam_adapter_path" not in paper_runs.eval_cmd(runs["ablate_init_only"], "D", "cuda", "lora")
    assert paper_runs.eval_cmd(runs["audio_only"], "D", "cuda", None)[-2:] == ["--frontend", "audio"]


def test_parse_eval_takes_last_values():
    text = ("  Phoneme Error Rate (PER): 70.00%\n...\n  Phoneme Error Rate (PER): 67.93%\n"
            "  Character Error Rate (CER): 73.15%\n  Word Error Rate (WER): 97.81%\n")
    assert paper_runs.parse_eval(text) == {"test_per": 67.93, "test_cer": 73.15, "test_wer": 97.81}
    assert paper_runs.parse_eval("Traceback ...") == {}


def test_dry_run_and_list(tmp_path, capsys):
    assert paper_runs.main(["--data", "D", "--ckpt", str(tmp_path), "--dry_run", "--only", "teacher_seed1"]) == 0
    out = capsys.readouterr().out
    assert "--seed 1" in out and "--mode eval" in out
    (tmp_path / "paper_runs" / "teacher_seed1.eval.log").write_text("Phoneme Error Rate (PER): 65.00%\n")
    assert paper_runs.main(["--data", "D", "--ckpt", str(tmp_path), "--list"]) == 0
    assert "done" in capsys.readouterr().out
    assert "65.00" in (tmp_path / "paper_runs" / "results.csv").read_text()
    assert paper_runs.main(["--data", "D", "--ckpt", str(tmp_path), "--only", "nope"]) == 2
