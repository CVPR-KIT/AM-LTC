from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec


def register_args(parser):
    parser.set_defaults(seq_len=32, batch_size=32, lr=0.01)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--test-frac", type=float, default=0.15)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_path = Path(args.data_dir) if args.data_dir else DATA_ROOT / "ozone" / "eighthr.data"
    return DatasetSpec(
        dataset_name="ozone",
        data_dir=data_path,
        input_size=72,
        output_size=2,
        task_type="token_classification",
        primary_metric="f1",
        maximize_primary=True,
        class_weights=(0.1, 1.6),
    )


def _to_float(value: str) -> float:
    return 0.0 if value == "?" else float(value)


def load_full_table(path: Path):
    feats, labels = [], []
    with path.open() as handle:
        reader = csv.reader(handle)
        for parts in reader:
            if len(parts) != 74:
                continue
            labels.append(int(float(parts[-1])))
            feats.append([_to_float(x) for x in parts[1:-1]])
    feats = np.asarray(feats, np.float32)
    labels = np.asarray(labels, np.int64)
    mu = feats.mean(0)
    sd = feats.std(0)
    sd[sd == 0.0] = 1.0
    feats = (feats - mu) / sd
    return feats, labels


def cut_sequences(x: np.ndarray, y: np.ndarray, seq_len: int, inc: int):
    xs, ys = [], []
    for start in range(0, x.shape[0] - seq_len, inc):
        xs.append(x[start:start + seq_len])
        ys.append(y[start:start + seq_len])
    return np.stack(xs, 1), np.stack(ys, 1)


class OzoneDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        x_full, y_full = load_full_table(spec.data_dir)
        x_seq, y_seq = cut_sequences(x_full, y_full, args.seq_len, args.stride)

        total = x_seq.shape[1]
        perm = np.random.RandomState(args.seed).permutation(total)
        valid_n = int(args.val_frac * total)
        test_n = int(args.test_frac * total)

        if split == "valid":
            sel = perm[:valid_n]
        elif split == "test":
            sel = perm[valid_n:valid_n + test_n]
        else:
            sel = perm[valid_n + test_n:]

        self.x = torch.from_numpy(x_seq[:, sel]).clone()
        self.y = torch.from_numpy(y_seq[:, sel]).clone().long()

    def __len__(self):
        return self.x.shape[1]

    def __getitem__(self, i):
        return self.x[:, i], self.y[:, i]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: OzoneDataset(split, spec, args) for split in ("train", "valid", "test")}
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
