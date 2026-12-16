from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec

LABEL_MAP = {"D": 0, "P": 1, "S": 2, "H": 3, "R": 4}
FILES = [
    "a3_va3.csv",
    "b1_va3.csv",
    "b3_va3.csv",
    "c1_va3.csv",
    "c3_va3.csv",
    "a2_va3.csv",
    "a1_va3.csv",
]


def register_args(parser):
    parser.set_defaults(seq_len=32, batch_size=16, lr=0.01)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--test-frac", type=float, default=0.15)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_dir = Path(args.data_dir) if args.data_dir else DATA_ROOT / "gesture"
    return DatasetSpec(
        dataset_name="gesture",
        data_dir=data_dir,
        input_size=32,
        output_size=5,
        task_type="token_classification",
        primary_metric="acc",
        maximize_primary=True,
    )


def load_trace(path: Path):
    df = pd.read_csv(path, header=0)
    x = df.values[:, :-1].astype(np.float32)
    y = np.vectorize(LABEL_MAP.get)(df["Phase"].values)
    return x, y.astype(np.int64)


def cut_sequences(pair, length: int, interleaved: bool = True):
    x, y = pair
    out = []
    n = x.shape[0] // length
    for s in range(n):
        a, b = s * length, (s + 1) * length
        out.append((x[a:b], y[a:b]))
        if interleaved and s < n - 1:
            aa = a + length // 2
            out.append((x[aa:aa + length], y[aa:aa + length]))
    return out


class GestureDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        assert split in {"train", "valid", "test"}
        if not spec.data_dir.exists():
            raise FileNotFoundError(f"Gesture data directory not found: {spec.data_dir}")

        seqs = list(
            itertools.chain.from_iterable(
                cut_sequences(load_trace(spec.data_dir / name), args.seq_len) for name in FILES
            )
        )
        x_list, y_list = map(list, zip(*seqs))
        x = np.stack(x_list, axis=1)
        y = np.stack(y_list, axis=1)

        mu = x.reshape(-1, x.shape[-1]).mean(0)
        sd = x.reshape(-1, x.shape[-1]).std(0)
        x = (x - mu) / (sd + 1e-8)

        n = x.shape[1]
        idx = np.random.RandomState(args.seed).permutation(n)
        v_n = int(args.val_frac * n)
        t_n = int(args.test_frac * n)
        split_idx = {
            "valid": idx[:v_n],
            "test": idx[v_n:v_n + t_n],
            "train": idx[v_n + t_n:],
        }
        sel = split_idx[split]
        self.x = torch.from_numpy(x[:, sel]).clone()
        self.y = torch.from_numpy(y[:, sel]).clone().long()

    def __len__(self):
        return self.x.shape[1]

    def __getitem__(self, index):
        return self.x[:, index], self.y[:, index]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, dim=1), torch.stack(ys, dim=1)


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: GestureDataset(split, spec, args) for split in ("train", "valid", "test")}
    return {
        split: DataLoader(
            datasets[split],
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            collate_fn=collate,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for split in datasets
    }
