from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec

TARGET_ID = 0


def register_args(parser):
    parser.set_defaults(seq_len=32, batch_size=64, lr=0.01)
    parser.add_argument("--protocol", choices=["ltc", "legacy"], default="ltc")
    parser.add_argument("--ahead", type=int, default=None)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_path = Path(args.data_dir) if args.data_dir else DATA_ROOT / "power" / "household_power_consumption.txt"
    return DatasetSpec(
        dataset_name="power",
        data_dir=data_path,
        input_size=6,
        output_size=1,
        task_type="token_regression",
        primary_metric="loss",
        maximize_primary=False,
    )


def _convert_segment(raw_seg, memory):
    values = []
    for idx, value in enumerate(raw_seg):
        if value in {"?", "\n", ""}:
            values.append(memory[idx])
        else:
            numeric = float(value)
            memory[idx] = numeric
            values.append(numeric)
    return values


def load_minute_and_normalize_legacy(path: Path):
    feats = []
    with path.open() as handle:
        memory = [0.0] * 7
        next(handle)
        for line in handle:
            parts = line.split(";")
            if len(parts) < 9:
                continue
            feats.append(np.asarray(_convert_segment(parts[2:], memory), np.float32))

    feats = np.stack(feats, 0)
    feats -= feats.mean(0)
    std = feats.std(0)
    std[std == 0.0] = 1.0
    feats /= std

    y = feats[:, TARGET_ID:TARGET_ID + 1]
    x = np.delete(feats, TARGET_ID, axis=1)
    return x, y


def load_hourly_and_normalize_ltc(path: Path, train_ratio: float = 0.75):
    hourly_sums = []
    hourly_counts = []
    hourly_keys = []

    current_key = None
    current_sum = np.zeros(7, dtype=np.float64)
    current_count = 0
    memory = [0.0] * 7

    def flush():
        if current_count > 0:
            hourly_sums.append(current_sum.copy())
            hourly_counts.append(current_count)
            hourly_keys.append(current_key)

    with path.open() as handle:
        next(handle)
        for line in handle:
            parts = line.strip().split(";")
            if len(parts) < 9:
                continue
            date = parts[0]
            time_text = parts[1]
            try:
                day, month, year = date.split("/")
                key = (int(year), int(month), int(day), int(time_text[:2]))
            except Exception:
                continue

            values = np.asarray(_convert_segment(parts[2:], memory), np.float64)
            if current_key is None:
                current_key = key
            if key != current_key:
                flush()
                current_key = key
                current_sum[:] = 0.0
                current_count = 0
            current_sum += values
            current_count += 1
    flush()

    key_arr = np.asarray(hourly_keys, dtype=np.int64)
    year, month, day, hour = key_arr.T
    order = np.lexsort((hour, day, month, year))
    sums = np.asarray(hourly_sums, dtype=np.float64)[order]
    counts = np.asarray(hourly_counts, dtype=np.int64)[order]
    feats = (sums / counts[:, None]).astype(np.float32)

    train_end = max(1, int(train_ratio * feats.shape[0]))
    mean = feats[:train_end].mean(0)
    std = feats[:train_end].std(0)
    std[std == 0.0] = 1.0
    feats = (feats - mean) / std

    y = feats[:, TARGET_ID:TARGET_ID + 1]
    x = np.delete(feats, TARGET_ID, axis=1)
    return x, y


def cut_sequences(x: np.ndarray, y: np.ndarray, seq_len: int, inc: int, ahead: int):
    xs, ys = [], []
    max_start = x.shape[0] - (seq_len + ahead)
    for start in range(0, max_start + 1, inc):
        xs.append(x[start:start + seq_len])
        ys.append(y[start + ahead:start + ahead + seq_len])
    return np.stack(xs, 1), np.stack(ys, 1)


class PowerDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        ahead = args.ahead if args.ahead is not None else (1 if args.protocol == "ltc" else 0)
        if args.protocol == "ltc":
            x, y = load_hourly_and_normalize_ltc(spec.data_dir)
            x_all, y_all = cut_sequences(x, y, args.seq_len, inc=args.seq_len, ahead=ahead)
            total = x_all.shape[1]
            valid_n = int(0.10 * total)
            test_n = int(0.15 * total)
            train_n = max(1, total - (valid_n + test_n))
            if split == "train":
                sel = slice(0, train_n)
            elif split == "valid":
                sel = slice(train_n, train_n + valid_n)
            else:
                sel = slice(train_n + valid_n, train_n + valid_n + test_n)
        else:
            x, y = load_minute_and_normalize_legacy(spec.data_dir)
            x_all, y_all = cut_sequences(x, y, args.seq_len, inc=args.seq_len, ahead=ahead)
            total = x_all.shape[1]
            perm = np.random.RandomState(args.seed).permutation(total)
            valid_n = int(0.10 * total)
            test_n = int(0.15 * total)
            if split == "valid":
                sel = perm[:valid_n]
            elif split == "test":
                sel = perm[valid_n:valid_n + test_n]
            else:
                sel = perm[valid_n + test_n:]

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
    datasets = {split: PowerDataset(split, spec, args) for split in ("train", "valid", "test")}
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
