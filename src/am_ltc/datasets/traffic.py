from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd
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
    data_path = Path(args.data_dir) if args.data_dir else DATA_ROOT / "traffic" / "Metro_Interstate_Traffic_Volume.csv"
    return DatasetSpec(
        dataset_name="traffic",
        data_dir=data_path,
        input_size=7,
        output_size=1,
        task_type="token_regression",
        primary_metric="loss",
        maximize_primary=False,
    )


def load_trace(path: Path):
    df = pd.read_csv(path)
    holiday = df["holiday"].notna().astype(np.float32).to_numpy()
    temp = df["temp"].to_numpy(dtype=np.float32)
    temp = temp - temp.mean()
    rain = df["rain_1h"].to_numpy(dtype=np.float32)
    snow = df["snow_1h"].to_numpy(dtype=np.float32)
    cloud = df["clouds_all"].to_numpy(dtype=np.float32)

    datetimes = [dt.datetime.strptime(text, "%Y-%m-%d %H:%M:%S") for text in df["date_time"].values]
    weekday = np.asarray([stamp.weekday() for stamp in datetimes], np.float32)
    hour_sin = np.sin(np.asarray([stamp.hour for stamp in datetimes], np.float32) * math.pi / 24.0)

    feats = np.stack([holiday, temp, rain, snow, cloud, weekday, hour_sin], axis=-1)
    target = df["traffic_volume"].to_numpy(dtype=np.float32)
    target = (target - target.mean()) / max(target.std(), 1e-8)
    return feats, target[:, None]


def cut_sequences(x: np.ndarray, y: np.ndarray, seq_len: int, inc: int):
    xs, ys = [], []
    for start in range(0, x.shape[0] - seq_len, inc):
        xs.append(x[start:start + seq_len])
        ys.append(y[start:start + seq_len])
    return np.stack(xs, 1), np.stack(ys, 1)


class TrafficDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        x, y = load_trace(spec.data_dir)
        x_all, y_all = cut_sequences(x, y, args.seq_len, args.stride)
        total = x_all.shape[1]
        idx = np.random.RandomState(args.seed).permutation(total)
        valid_n = int(args.val_frac * total)
        test_n = int(args.test_frac * total)

        if split == "valid":
            sel = idx[:valid_n]
        elif split == "test":
            sel = idx[valid_n:valid_n + test_n]
        else:
            sel = idx[valid_n + test_n:]

        self.x = torch.from_numpy(x_all[:, sel]).clone()
        self.y = torch.from_numpy(y_all[:, sel]).clone()

    def __len__(self):
        return self.x.shape[1]

    def __getitem__(self, i):
        return self.x[:, i], self.y[:, i]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: TrafficDataset(split, spec, args) for split in ("train", "valid", "test")}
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
