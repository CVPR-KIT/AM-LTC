from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec


def register_args(parser):
    parser.set_defaults(seq_len=32, batch_size=16, lr=0.01)
    parser.add_argument("--stride", type=int, default=10)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_dir = Path(args.data_dir) if args.data_dir else DATA_ROOT / "cheetah"
    return DatasetSpec(
        dataset_name="cheetah",
        data_dir=data_dir,
        input_size=17,
        output_size=17,
        task_type="token_regression",
        primary_metric="loss",
        maximize_primary=False,
    )


def cut_in_sequences(x, seq_len, inc=1):
    xs, ys = [], []
    for start in range(0, x.shape[0] - seq_len - 1, inc):
        xs.append(x[start:start + seq_len])
        ys.append(x[start + 1:start + seq_len + 1])
    return xs, ys


def load_files(files, seq_len: int, stride: int):
    all_x, all_y = [], []
    for file_path in files:
        arr = np.load(file_path).astype(np.float32)
        xs, ys = cut_in_sequences(arr, seq_len, stride)
        all_x.extend(xs)
        all_y.extend(ys)
    return np.stack(all_x, axis=1), np.stack(all_y, axis=1)


class CheetahDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        all_files = sorted(spec.data_dir.glob("*.npy"))
        valid_files = all_files[:5]
        test_files = all_files[5:15]
        train_files = all_files[15:]
        file_map = {"train": train_files, "valid": valid_files, "test": test_files}
        x_all, y_all = load_files(file_map[split], args.seq_len, args.stride)
        self.x = torch.from_numpy(x_all).clone()
        self.y = torch.from_numpy(y_all).clone()

    def __len__(self):
        return self.x.shape[1]

    def __getitem__(self, i):
        return self.x[:, i], self.y[:, i]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: CheetahDataset(split, spec, args) for split in ("train", "valid", "test")}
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
