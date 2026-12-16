from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec

FILES = ["datatraining.txt", "datatest.txt", "datatest2.txt"]
FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]


def register_args(parser):
    parser.set_defaults(seq_len=16, batch_size=64, lr=0.01)
    parser.add_argument("--valid-frac", type=float, default=0.10)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_dir = Path(args.data_dir) if args.data_dir else DATA_ROOT / "occupancy"
    return DatasetSpec(
        dataset_name="occupancy",
        data_dir=data_dir,
        input_size=5,
        output_size=2,
        task_type="token_classification",
        primary_metric="acc",
        maximize_primary=True,
    )


def read_file(data_dir: Path, fname: str):
    df = pd.read_csv(data_dir / fname)
    x = df[FEATURES].values.astype(np.float32)
    y = df["Occupancy"].values.astype(np.int64)
    return x, y


def cut_sequences(x: np.ndarray, y: np.ndarray, length: int, inc: int = 1):
    xs, ys = [], []
    for start in range(0, x.shape[0] - length, inc):
        xs.append(x[start:start + length])
        ys.append(y[start:start + length])
    return np.stack(xs, 1), np.stack(ys, 1)


class OccupancyDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        train_x, train_y = read_file(spec.data_dir, FILES[0])
        test0_x, test0_y = read_file(spec.data_dir, FILES[1])
        test1_x, test1_y = read_file(spec.data_dir, FILES[2])

        mu, sd = train_x.mean(0), train_x.std(0)
        sd[sd == 0.0] = 1.0
        train_x = (train_x - mu) / sd
        test0_x = (test0_x - mu) / sd
        test1_x = (test1_x - mu) / sd

        train_x, train_y = cut_sequences(train_x, train_y, args.seq_len)
        test0_x, test0_y = cut_sequences(test0_x, test0_y, args.seq_len, inc=8)
        test1_x, test1_y = cut_sequences(test1_x, test1_y, args.seq_len, inc=8)

        if split in {"train", "valid"}:
            perm = np.random.RandomState(args.seed).permutation(train_x.shape[1])
            valid_n = int(args.valid_frac * train_x.shape[1])
            sel = perm[:valid_n] if split == "valid" else perm[valid_n:]
            x_use, y_use = train_x[:, sel], train_y[:, sel]
        else:
            x_use = np.concatenate([test0_x, test1_x], 1)
            y_use = np.concatenate([test0_y, test1_y], 1)

        self.x = torch.from_numpy(x_use).clone()
        self.y = torch.from_numpy(y_use).clone().long()

    def __len__(self):
        return self.x.shape[1]

    def __getitem__(self, i):
        return self.x[:, i], self.y[:, i]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: OccupancyDataset(split, spec, args) for split in ("train", "valid", "test")}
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
