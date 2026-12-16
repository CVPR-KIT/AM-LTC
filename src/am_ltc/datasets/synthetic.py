"""Seeded synthetic classification for a dataset-free smoke run."""

from pathlib import Path

import numpy as np

from ..trainer import DatasetSpec
from .npz import _make_loader


def register_args(parser):
    parser.set_defaults(seq_len=8, batch_size=8, lr=0.001)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    return DatasetSpec("synthetic", Path("."), input_size=3, output_size=2, task_type="sample_classification")


def build_loaders(args, spec):
    rng = np.random.default_rng(args.seed)
    loaders = {}
    for split, count in (("train", 64), ("valid", 16), ("test", 16)):
        x = rng.standard_normal((count, args.seq_len, spec.input_size), dtype=np.float32)
        y = (x[:, :, 0].sum(axis=1) > 0).astype(np.int64)
        loaders[split] = _make_loader(x, y, split, args, spec)
    return loaders
