from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..trainer import DATA_ROOT, DatasetSpec


def register_args(parser):
    parser.set_defaults(seq_len=28, batch_size=128, lr=0.01, pool="last")
    parser.add_argument("--valid-frac", type=float, default=0.10)
    parser.add_argument("--download", action="store_true")
    return parser


def build_dataset_spec(args) -> DatasetSpec:
    data_dir = Path(args.data_dir) if args.data_dir else DATA_ROOT / "mnist"
    return DatasetSpec(
        dataset_name="smnist",
        data_dir=data_dir,
        input_size=28,
        output_size=10,
        task_type="sample_classification",
        pool=args.pool or "last",
        primary_metric="acc",
        maximize_primary=True,
    )


class SequentialMNIST(Dataset):
    def __init__(self, split: str, spec: DatasetSpec, args):
        try:
            from torchvision.datasets import MNIST
        except ImportError as exc:
            raise ImportError("Install am-ltc[mnist] to load Sequential MNIST.") from exc

        assert split in {"train", "valid", "test"}
        root = spec.data_dir

        if split == "test":
            ds = MNIST(root, train=False, download=args.download)
            images, labels = ds.data.float() / 255.0, ds.targets
        else:
            ds = MNIST(root, train=True, download=args.download)
            images, labels = ds.data.float() / 255.0, ds.targets
            total = len(images)
            idx = np.random.RandomState(args.seed).permutation(total)
            valid_n = int(args.valid_frac * total)
            use_idx = idx[:valid_n] if split == "valid" else idx[valid_n:]
            images, labels = images[use_idx], labels[use_idx]

        self.x = images.view(-1, 28, 28)
        self.y = labels.long()

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return self.x[i].t(), self.y[i]


def collate(batch):
    xs, ys = zip(*batch)
    x = torch.stack(xs).permute(1, 0, 2).contiguous()
    y = torch.tensor(ys, dtype=torch.long)
    return x, y


def build_loaders(args, spec: DatasetSpec):
    datasets = {split: SequentialMNIST(split, spec, args) for split in ("train", "valid", "test")}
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
