from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec

SIGNALS = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def register_args(parser):
    parser.set_defaults(seq_len=128, batch_size=64, lr=0.01, pool="last")
    parser.add_argument("--valid-frac", type=float, default=0.10)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_dir = Path(args.data_dir) if args.data_dir else DATA_ROOT / "har" / "UCI HAR Dataset"
    return DatasetSpec(
        dataset_name="har",
        data_dir=data_dir,
        input_size=9,
        output_size=6,
        task_type="sample_classification",
        pool=args.pool or "last",
        primary_metric="acc",
        maximize_primary=True,
    )


def load_signal_matrix(path: Path) -> np.ndarray:
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array from {path}, got shape {arr.shape}")
    return arr


def load_split(data_root: Path, split: str):
    inertial_dir = data_root / split / "Inertial Signals"
    mats = [load_signal_matrix(inertial_dir / f"{signal}_{split}.txt") for signal in SIGNALS]
    x = np.stack(mats, axis=-1).astype(np.float32)
    y = (np.loadtxt(data_root / split / f"y_{split}.txt", dtype=np.int64) - 1).astype(np.int64)
    return x, y


class InertialDataset(Dataset):
    def __init__(self, x_ntf: np.ndarray, y_n: np.ndarray):
        self.x = x_ntf.astype(np.float32)
        self.y = y_n.astype(np.int64)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], int(self.y[idx])


def collate_time_major(batch):
    xs, ys = zip(*batch)
    x = torch.from_numpy(np.stack(xs, axis=0)).permute(1, 0, 2).contiguous()
    y = torch.from_numpy(np.asarray(ys, dtype=np.int64))
    return x, y


def build_loaders(args, spec: DatasetSpec):
    x_train, y_train = load_split(spec.data_dir, "train")
    x_test, y_test = load_split(spec.data_dir, "test")

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(x_train.shape[0])
    valid_n = int(round(args.valid_frac * x_train.shape[0]))
    valid_idx = perm[:valid_n]
    train_idx = perm[valid_n:]

    datasets = {
        "train": InertialDataset(x_train[train_idx], y_train[train_idx]),
        "valid": InertialDataset(x_train[valid_idx], y_train[valid_idx]),
        "test": InertialDataset(x_test, y_test),
    }
    return {
        split: DataLoader(
            datasets[split],
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            collate_fn=collate_time_major,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for split in datasets
    }
