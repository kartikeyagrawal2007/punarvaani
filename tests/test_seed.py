import sys

import torch

from config import load_args
from main import set_seed


def test_set_seed_repeats_random_numbers():
    set_seed(3)
    a = torch.rand(5)
    set_seed(3)
    b = torch.rand(5)
    set_seed(4)
    c = torch.rand(5)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_seed_flag(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--seed", "7"])
    assert load_args().seed == 7
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert load_args().seed is None


def test_sample_size_only_subsamples_training(monkeypatch):
    import main

    seen = {}

    class FakeDataset:
        def __init__(self, **kw):
            seen[kw["split"]] = kw["sample_size"]

    monkeypatch.setattr(main, "HindiVideoDataset", FakeDataset)
    monkeypatch.setattr(sys, "argv", ["main.py", "--sample_size", "0.25", "--crop_mode", "none"])
    args = load_args()
    for split in ("train", "val", "eval"):
        main._make_dataset(args, {}, split, "d", is_dedicated=split != "train")
    assert seen == {"train": 0.25, "val": 1.0, "eval": 1.0}
