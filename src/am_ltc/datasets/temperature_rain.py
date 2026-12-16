from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec

OBS_KEYS = ("T_MEAN", "PRCP_SUM", "T_MAX", "T_MIN")


def register_args(parser):
    parser.set_defaults(seq_len=64, batch_size=32, lr=0.01)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--ahead", type=int, default=1)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--valid-frac", type=float, default=0.15)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_path = (
        Path(args.data_dir)
        if args.data_dir
        else DATA_ROOT / "temperature_rain_dataset_with_missing_values" / "temperature_rain_dataset_with_missing_values.tsf"
    )
    return DatasetSpec(
        dataset_name="temperature_rain",
        data_dir=data_path,
        input_size=4,
        output_size=4,
        task_type="token_regression",
        primary_metric="loss",
        maximize_primary=False,
    )


def _impute_series(values: np.ndarray) -> np.ndarray:
    out = values.copy()
    finite = np.isfinite(out)
    if not finite.any():
        return np.zeros_like(out)
    fill = out[finite].mean()
    last = fill
    for idx in range(out.shape[0]):
        if np.isfinite(out[idx]):
            last = out[idx]
        else:
            out[idx] = last
    last = fill
    for idx in range(out.shape[0] - 1, -1, -1):
        if np.isfinite(out[idx]):
            last = out[idx]
        else:
            out[idx] = last
    return out


def parse_station_series(path: Path):
    station_map = {}
    in_data = False
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower() == "@data":
                    in_data = True
                continue
            parts = line.split(":", 4)
            if len(parts) != 5:
                continue
            _, station_id, obs_or_fcst, _, values = parts
            if obs_or_fcst not in OBS_KEYS:
                continue
            series = np.asarray(
                [np.nan if token == "?" else float(token) for token in values.split(",")],
                dtype=np.float32,
            )
            station_map.setdefault(station_id, {})[obs_or_fcst] = _impute_series(series)

    bundles = []
    for station_id in sorted(station_map):
        series_map = station_map[station_id]
        if all(key in series_map for key in OBS_KEYS):
            bundles.append(np.stack([series_map[key] for key in OBS_KEYS], axis=-1))
    return bundles


def make_windows(series: np.ndarray, seq_len: int, stride: int, ahead: int):
    xs, ys = [], []
    max_start = series.shape[0] - (seq_len + ahead)
    for start in range(0, max_start + 1, stride):
        xs.append(series[start:start + seq_len])
        ys.append(series[start + ahead:start + ahead + seq_len])
    return xs, ys


class TemperatureRainDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        station_series = parse_station_series(spec.data_dir)
        xs, ys = [], []
        for series in station_series:
            total = series.shape[0]
            train_end = max(1, int(args.train_frac * total))
            valid_end = max(train_end + 1, int((args.train_frac + args.valid_frac) * total))
            valid_end = min(valid_end, total)

            mean = series[:train_end].mean(0)
            std = series[:train_end].std(0)
            std[std == 0.0] = 1.0
            norm = (series - mean) / std

            if split == "train":
                chunk = norm[:train_end]
            elif split == "valid":
                chunk = norm[train_end:valid_end]
            else:
                chunk = norm[valid_end:]

            seq_x, seq_y = make_windows(chunk, args.seq_len, args.stride, args.ahead)
            xs.extend(seq_x)
            ys.extend(seq_y)

        self.x = torch.from_numpy(np.stack(xs, 1)).clone()
        self.y = torch.from_numpy(np.stack(ys, 1)).clone()

    def __len__(self):
        return self.x.shape[1]

    def __getitem__(self, i):
        return self.x[:, i], self.y[:, i]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: TemperatureRainDataset(split, spec, args) for split in ("train", "valid", "test")}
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
