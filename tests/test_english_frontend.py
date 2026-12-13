import pytest
import torch

from Models.ML_VALLR import ML_VALLR, stage1_kwargs_from_state_dict
from scripts import import_english_frontend as ief


def _auto_avsr_like(seed: int = 0) -> dict:
    """A state dict laid out like an Auto-AVSR VSR checkpoint (front end only), with random values.

    Built by renaming our own swish front end's tensors the way Auto-AVSR names them; the exact equivalence with
    Auto-AVSR's real module was checked against its code (max output difference 0.0)."""
    torch.manual_seed(seed)
    fe = ML_VALLR(frontend="resnet", frontend_act="swish").frontend
    src = {}
    for k, v in fe.state_dict().items():
        if k == "swish_flag":
            continue
        if k.endswith("running_var"):
            v = torch.rand_like(v) + 0.5  # variances must be positive
        elif v.is_floating_point():
            v = 0.05 * torch.randn_like(v)  # small, like trained weights, so 8 blocks do not overflow
        else:
            v = v.clone()
        if k.startswith("stem."):
            name = "frontend3D.0." + k[len("stem."):]
        elif k.startswith("stem_bn."):
            name = "frontend3D.1." + k[len("stem_bn."):]
        else:
            _, idx, *tail = k.split(".")
            idx = int(idx)
            tail = ["downsample" if t == "down" else t for t in tail]
            name = f"trunk.layer{idx // 2 + 1}.{idx % 2}." + ".".join(tail)
        src["frontend." + name] = v
    src["encoder.encoders.0.weight"] = torch.zeros(3)  # the Conformer and decoder are ignored
    src["decoder.embed.0.weight"] = torch.zeros(3)
    return src


def test_every_front_end_tensor_is_copied():
    src = _auto_avsr_like()
    state, rep = ief.build_init(src)
    assert rep == {"frontend_tensors": 120, "backend_tensors": 0}
    assert torch.equal(state["frontend.stem.weight"], src["frontend.frontend3D.0.weight"])
    assert torch.equal(state["frontend.stem_bn.running_var"], src["frontend.frontend3D.1.running_var"])
    assert torch.equal(state["frontend.trunk.7.bn2.weight"], src["frontend.trunk.layer4.1.bn2.weight"])
    assert torch.equal(state["frontend.trunk.2.down.0.weight"], src["frontend.trunk.layer2.0.downsample.0.weight"])
    assert "frontend.swish_flag" in state


def test_backend_comes_from_the_audio_model(tmp_path):
    audio = ML_VALLR(frontend="audio").state_dict()
    torch.save(audio, tmp_path / "audio.pth")
    state, rep = ief.build_init(_auto_avsr_like(), backend_from=str(tmp_path / "audio.pth"))
    assert rep["backend_tensors"] > 0
    assert torch.equal(state["backend_norm.weight"], audio["backend_norm.weight"])
    assert torch.equal(state["frontend_proj.weight"], audio["frontend_proj.weight"])


def test_wrong_checkpoints_are_refused():
    with pytest.raises(ValueError, match="Auto-AVSR VSR model"):
        ief.map_frontend({"encoder.weight": torch.zeros(1)})
    src = _auto_avsr_like()
    src["frontend.frontend3D.2.weight"] = torch.zeros(64)  # a PReLU model has extra front-end parameters
    with pytest.raises(ValueError, match="PReLU"):
        ief.map_frontend(src)


def test_swish_checkpoints_rebuild_as_swish(tmp_path):
    state, _ = ief.build_init(_auto_avsr_like())
    assert stage1_kwargs_from_state_dict(state)["frontend_act"] == "swish"
    assert stage1_kwargs_from_state_dict(ML_VALLR(frontend="resnet").state_dict())["frontend_act"] == "relu"
    torch.save(state, tmp_path / "eng.pth")

    import main as m

    model = m.load_finetuned_model(str(tmp_path / "eng.pth"), torch.device("cpu"), 55)
    assert model.frontend.act_name == "swish"
    out, _ = model(torch.rand(1, 3, 6, 96, 96), video_lengths=torch.tensor([6]))
    assert out.shape[0] == 1 and torch.isfinite(out).all()


def test_main_cli_writes_a_loadable_start(tmp_path):
    torch.save({"state_dict": _auto_avsr_like()}, tmp_path / "vsr.pth")
    assert ief.main(["--auto_avsr", str(tmp_path / "vsr.pth"), "--out", str(tmp_path / "out" / "eng.pth")]) == 0
    state = torch.load(tmp_path / "out" / "eng.pth", weights_only=False)
    ML_VALLR(frontend="resnet", frontend_act="swish").load_state_dict(state)


def test_paper_runs_lists_the_english_runs(tmp_path, capsys):
    from scripts import paper_runs

    runs = {r["name"]: r for r in paper_runs.plan(str(tmp_path))}
    assert runs["english_teacher"]["train"][-4:] == ["--frontend_act", "swish", "--seed", "1"]
    assert runs["english_teacher"]["stage2"] and "--teacher_path" in runs["english_teacher"]["train"]
    assert "--teacher_path" not in runs["english_ctc"]["train"]
    assert paper_runs.main(["--data", str(tmp_path), "--ckpt", str(tmp_path), "--list"]) == 0
    out = capsys.readouterr().out
    assert "english_teacher" in out and "needs import" in out


def test_english_seed_repeats_are_queued(tmp_path):
    from scripts import paper_runs

    runs = {r["name"]: r for r in paper_runs.plan(str(tmp_path))}
    for seed in ("2", "3"):
        r = runs[f"english_teacher_seed{seed}"]
        assert r["train"][-2:] == ["--seed", seed] and "--teacher_path" in r["train"]
        assert "--frontend_act" in r["train"] and not r["stage2"]
        assert r["model_path"].endswith(f"stage1_english_teacher_seed{seed}.pth")
