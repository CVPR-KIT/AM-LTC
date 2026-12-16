"""Load explicit train, validation, and test splits from NumPy arrays."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, default_collate

from ..trainer import DatasetSpec

TASKS = ("sample_classification", "token_classification", "sample_regression", "token_regression")
SPLITS = ("train", "valid", "test")


def register_args(parser):
    parser.set_defaults(batch_size=32, lr=0.001)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output-size", type=int, help="Optional class count or regression width.")
    return parser


def _read_split(path: Path, task: str, seq_len: int | None) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if not {"x", "y"}.issubset(data.files):
            raise ValueError(f"{path} must contain x and y arrays.")
        x, y = data["x"], data["y"]
    if x.ndim != 3 or any(size < 1 for size in x.shape):
        raise ValueError(f"{path} x must have nonempty shape (samples, time, features).")
    token_task = task.startswith("token_")
    classification = task.endswith("classification")
    lead_shape = x.shape[:2] if token_task else x.shape[:1]
    expected_rank = len(lead_shape) + (not classification)
    if y.ndim != expected_rank or y.shape[: len(lead_shape)] != lead_shape or not y.size:
        raise ValueError(f"{path} y shape {y.shape} is incompatible with {task} and x shape {x.shape}.")
    if seq_len is not None:
        if x.shape[1] < seq_len:
            raise ValueError(f"{path} has {x.shape[1]} timesteps, fewer than --seq-len {seq_len}.")
        x = x[:, :seq_len]
        if token_task:
            y = y[:, :seq_len]
    if x.dtype.kind not in "fiu" or (not classification and y.dtype.kind not in "fiu"):
        raise ValueError(f"{path} must contain real numeric inputs and regression targets.")
    x = np.asarray(x, dtype=np.float32)
    if classification:
        if not np.issubdtype(y.dtype, np.integer) or int(y.min()) < 0:
            raise ValueError(f"{path} classification targets must be nonnegative integers.")
    else:
        y = np.asarray(y, dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{path} contains nonfinite inputs or targets.")
    return x, y


def build_dataset_spec(args) -> DatasetSpec:
    if args.data_dir is None:
        raise ValueError("Pass --data-dir with train.npz, valid.npz, and test.npz.")
    root = Path(args.data_dir)
    x, y = _read_split(root / "train.npz", args.task, args.seq_len)
    classification = args.task.endswith("classification")
    inferred_size = int(y.max()) + 1 if classification else y.shape[-1]
    output_size = inferred_size if args.output_size is None else args.output_size
    if classification and output_size < max(inferred_size, 2):
        raise ValueError("Specify an output size of at least two that covers every training class index.")
    if not classification and output_size != inferred_size:
        raise ValueError("Regression output size must match the last dimension of y.")
    return DatasetSpec(
        dataset_name="npz",
        data_dir=root,
        input_size=x.shape[-1],
        output_size=output_size,
        task_type=args.task,
        primary_metric="acc" if classification else "loss",
        maximize_primary=classification,
    )


def _collate(batch, *, token_targets: bool):
    x, y = default_collate(batch)
    return x.transpose(0, 1).contiguous(), y.transpose(0, 1).contiguous() if token_targets else y


def _make_loader(x, y, split, args, spec):
    classification = spec.task_type.endswith("classification")
    if x.shape[-1] != spec.input_size:
        raise ValueError(f"{split} split has {x.shape[-1]} features, expected {spec.input_size}.")
    mismatch = int(y.max()) >= spec.output_size if classification else y.shape[-1] != spec.output_size
    if mismatch:
        raise ValueError(f"{split} targets exceed or disagree with output size {spec.output_size}.")
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64) if classification else y))
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(split == "train"),
        num_workers=args.num_workers,
        collate_fn=partial(_collate, token_targets=spec.task_type.startswith("token_")),
    )


def build_loaders(args, spec: DatasetSpec):
    loaders = {}
    for split in SPLITS:
        x, y = _read_split(spec.data_dir / f"{split}.npz", spec.task_type, args.seq_len)
        loaders[split] = _make_loader(x, y, split, args, spec)
    return loaders
