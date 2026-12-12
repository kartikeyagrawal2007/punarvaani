"""
Start the Hindi lip model from an English-pretrained front end (the comparison with a published method).

Auto-AVSR (Ma et al., ICASSP 2023; code Apache-2.0, https://github.com/mpc001/auto_avsr) trains its lip readers
with the same front end as ours: a 3D convolution over 5 frames, a ResNet-18 per frame, 88x88 grey crops
normalised with mean 0.421 / std 0.165. Only the activation differs (swish), so its front-end weights map
one to one onto our LipResNetFrontend(act="swish"). This script copies them into a full Stage-1 checkpoint
that `main.py --init_from` loads:

 1. Download vsr_trlrs3vox2_base.pth from the Auto-AVSR model zoo (README, "VSR" table; LRS3 + VoxCeleb2,
    1,759 hours of English video).
 2. Make the two starting points:
    python scripts/import_english_frontend.py --auto_avsr <downloads>\\vsr_trlrs3vox2_base.pth --out E:\\punarvaani_data\\checkpoints\\english_init.pth
    python scripts/import_english_frontend.py --auto_avsr <downloads>\\vsr_trlrs3vox2_base.pth --out E:\\punarvaani_data\\checkpoints\\english_init_teacher.pth --backend_from E:\\punarvaani_data\\checkpoints\\stage1_audio.pth
    The first has an English front end and a fresh temporal model; the second also takes the temporal model
    and phoneme head from the audio model, like run 8.
 3. Train them with scripts/paper_runs.py --only english_teacher english_ctc.

Only the front end is taken from Auto-AVSR; its Conformer encoder and English decoder are not used.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ANCHOR = "frontend3D.0.weight"


def _block_index(layer: int, block: int) -> int:
    return 2 * (layer - 1) + block  # layer1.0 -> trunk.0, layer1.1 -> trunk.1, ..., layer4.1 -> trunk.7


def map_frontend(src: dict) -> dict:
    """Auto-AVSR front-end tensors -> our `frontend.*` keys. Raises if the layout does not match."""
    anchors = [k for k in src if k.endswith(ANCHOR)]
    if len(anchors) != 1:
        raise ValueError(f"expected one '*{ANCHOR}' key in the checkpoint, found {len(anchors)}: is this an "
                         "Auto-AVSR VSR model (vsr_*.pth)?")
    prefix = anchors[0][: -len(ANCHOR)]  # e.g. "frontend."
    out = {}
    for key, value in src.items():
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        parts = rest.split(".")
        if parts[0] == "frontend3D":
            if parts[1] == "0":
                out["frontend.stem.weight"] = value
            elif parts[1] == "1":
                out["frontend.stem_bn." + ".".join(parts[2:])] = value
            else:
                raise ValueError(f"unexpected front-end parameter {key} (a PReLU model? use a swish one)")
        elif parts[0] == "trunk" and parts[1].startswith("layer"):
            idx = _block_index(int(parts[1][5:]), int(parts[2]))
            tail = parts[3:]
            if tail[0] == "downsample":
                tail = ["down"] + tail[1:]
            elif tail[0] not in ("conv1", "bn1", "conv2", "bn2"):
                raise ValueError(f"unexpected front-end parameter {key} (a PReLU model? use a swish one)")
            out[f"frontend.trunk.{idx}." + ".".join(tail)] = value
    return out


def build_init(src_state: dict, backend_from: str | None = None, backend_dim: int = 256,
               backend_layers: int = 6, temporal_upsample_factor: int = 4) -> tuple[dict, dict]:
    """A full Stage-1 state dict (resnet, swish) with the English front end; returns (state, report)."""
    import torch

    from config import get_hindi_vocab
    from Models.ML_VALLR import ML_VALLR, stage1_kwargs_from_state_dict

    backend = None
    if backend_from:
        backend = torch.load(backend_from, map_location="cpu", weights_only=False)
        backend = backend.get("model", backend) if isinstance(backend, dict) and "model" in backend else backend
        kw = stage1_kwargs_from_state_dict(backend)
        backend_dim, backend_layers = kw["backend_dim"], kw["backend_layers"]
    model = ML_VALLR(adapter_dim=256, num_classes=len(get_hindi_vocab()), frontend="resnet", frontend_act="swish",
                     backend_dim=backend_dim, backend_layers=backend_layers,
                     temporal_upsample_factor=temporal_upsample_factor)  # fmt: skip
    state = model.state_dict()

    front = map_frontend(src_state)
    ours = {k for k in state if k.startswith("frontend.") and k != "frontend.swish_flag"}
    missing, extra = ours - set(front), set(front) - ours
    if missing or extra:
        raise ValueError(f"front-end layouts differ: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")
    for k, v in front.items():
        if tuple(v.shape) != tuple(state[k].shape):
            raise ValueError(f"{k}: shape {tuple(v.shape)} in the checkpoint, {tuple(state[k].shape)} in our model")
        state[k] = v.to(state[k].dtype)

    copied_backend = 0
    if backend is not None:
        for k, v in backend.items():
            if not k.startswith(("frontend.", "audio_head.")) and k in state and tuple(v.shape) == tuple(state[k].shape):
                state[k] = v
                copied_backend += 1
    model.load_state_dict(state)  # strict: the result is a loadable checkpoint
    return state, {"frontend_tensors": len(front), "backend_tensors": copied_backend}


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser(description="English-pretrained (Auto-AVSR) front end -> Stage-1 starting point")
    ap.add_argument("--auto_avsr", required=True, help="Auto-AVSR VSR checkpoint, e.g. vsr_trlrs3vox2_base.pth")
    ap.add_argument("--out", required=True, help="Where to write the Stage-1 starting point (.pth)")
    ap.add_argument("--backend_from", help="Also copy the temporal model and phoneme head from this model "
                                           "(the audio model, as in run 8)")
    args = ap.parse_args(argv)

    src = torch.load(args.auto_avsr, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model"):
        if isinstance(src, dict) and key in src and isinstance(src[key], dict):
            src = src[key]
    state, rep = build_init(src, args.backend_from)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(state, args.out)
    print(f"Copied {rep['frontend_tensors']} front-end tensors from {os.path.basename(args.auto_avsr)}"
          + (f" and {rep['backend_tensors']} temporal-model/head tensors from {os.path.basename(args.backend_from)}"
             if args.backend_from else " (temporal model starts fresh)"))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
