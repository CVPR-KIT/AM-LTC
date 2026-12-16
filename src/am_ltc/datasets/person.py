from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec

LABEL_MAP = {
    "lying down": 0,
    "lying": 0,
    "sitting down": 1,
    "sitting": 1,
    "standing up from lying": 2,
    "standing up from sitting": 2,
    "standing up from sitting on the ground": 2,
    "walking": 3,
    "falling": 4,
    "on all fours": 5,
    "sitting on the ground": 6,
}
SENSOR_IDS = {
    "010-000-024-033": 0,
    "010-000-030-096": 1,
    "020-000-033-111": 2,
    "020-000-032-221": 3,
}


def register_args(parser):
    parser.set_defaults(seq_len=32, batch_size=64, lr=0.01)
    parser.add_argument("--window-inc", type=int, default=None)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--test-frac", type=float, default=0.15)
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_dir = Path(args.data_dir) if args.data_dir else DATA_ROOT / "person"
    return DatasetSpec(
        dataset_name="person",
        data_dir=data_dir,
        input_size=7,
        output_size=7,
        task_type="token_classification",
        primary_metric="acc",
        maximize_primary=True,
    )


def _one_hot(index: int, n: int = 4):
    vector = np.zeros(n, np.float32)
    vector[index] = 1.0
    return vector


def load_sequences(path: Path):
    seq_x, seq_y = [], []
    current_person = None
    cur_x, cur_y = [], []

    with path.open() as handle:
        for line in handle:
            parts = line.rstrip().split(",")
            if len(parts) < 8:
                continue
            person_id = parts[0]
            if current_person is None:
                current_person = person_id
            if person_id != current_person:
                seq_x.append(np.stack(cur_x, 0))
                seq_y.append(np.asarray(cur_y, np.int64))
                cur_x, cur_y = [], []
                current_person = person_id

            sensor_oh = _one_hot(SENSOR_IDS[parts[1]])
            accel = np.asarray(parts[4:7], np.float32)
            cur_x.append(np.concatenate([sensor_oh, accel]))
            cur_y.append(LABEL_MAP[parts[7]])

    if cur_x:
        seq_x.append(np.stack(cur_x, 0))
        seq_y.append(np.asarray(cur_y, np.int64))
    return seq_x, seq_y


def cut_sequences(all_x, all_y, seq_len: int, inc: int):
    xs, ys = [], []
    for x, y in zip(all_x, all_y):
        for start in range(0, x.shape[0] - seq_len, inc):
            xs.append(x[start:start + seq_len])
            ys.append(y[start:start + seq_len])
    return np.stack(xs, 1), np.stack(ys, 1)


class PersonDataset(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        inc = args.window_inc or max(1, args.seq_len // 2)
        raw_x, raw_y = load_sequences(spec.data_dir / "ConfLongDemo_JSI.txt")
        x_all, y_all = cut_sequences(raw_x, raw_y, args.seq_len, inc)

        total = x_all.shape[1]
        perm = np.random.RandomState(args.seed).permutation(total)
        valid_n = int(args.val_frac * total)
        test_n = int(args.test_frac * total)

        if split == "valid":
            sel = perm[:valid_n]
        elif split == "test":
            sel = perm[valid_n:valid_n + test_n]
        else:
            sel = perm[valid_n + test_n:]

        self.x = torch.from_numpy(x_all[:, sel]).clone()
        self.y = torch.from_numpy(y_all[:, sel]).clone().long()

    def __len__(self):
        return self.x.shape[1]

    def __getitem__(self, i):
        return self.x[:, i], self.y[:, i]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: PersonDataset(split, spec, args) for split in ("train", "valid", "test")}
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
