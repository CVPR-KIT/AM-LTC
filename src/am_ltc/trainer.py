from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

DATA_ROOT = Path("data")
RUNS_ROOT = Path("outputs/runs")


@dataclass(frozen=True)
class DatasetSpec:
    dataset_name: str
    data_dir: Path
    input_size: int
    output_size: int
    task_type: str
    pool: str = "last"
    primary_metric: str = "acc"
    maximize_primary: bool = True
    class_weights: tuple[float, ...] | None = None

    def metric_names(self) -> list[str]:
        names = ["loss"]
        if self.task_type.endswith("classification"):
            names.append("acc")
            if self.output_size == 2:
                names.append("f1")
        else:
            names.append("mae")
        return names

    def make_loss(self, device: torch.device) -> nn.Module:
        if self.task_type.endswith("classification"):
            weights = None
            if self.class_weights is not None:
                weights = torch.tensor(self.class_weights, device=device, dtype=torch.float32)
            return nn.CrossEntropyLoss(weight=weights)
        return nn.MSELoss()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def _env_str(name: str, default: str | None) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_tags(name: str) -> list[str] | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    tags = [item.strip() for item in value.split(",") if item.strip()]
    return tags or None


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--hidden", "--size", dest="hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=23489)
    parser.add_argument("--solver", choices=["semi", "explicit", "rk4"], default="semi")
    parser.add_argument("--device", default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--pool", choices=["last", "mean"], default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--viz-every", type=int, default=0)
    parser.add_argument("--viz-split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--viz-max-batches", type=int, default=1)
    parser.add_argument("--viz-max-points", type=int, default=8000)
    parser.add_argument("--viz-movement-samples", type=int, default=512)
    parser.set_defaults(wandb=False)
    parser.add_argument("--wandb", dest="wandb", action="store_true")
    parser.add_argument("--no-wandb", dest="wandb", action="store_false")
    parser.add_argument("--wandb-project", default=_env_str("WANDB_PROJECT", "am-ltc"))
    parser.add_argument("--wandb-entity", default=_env_str("WANDB_ENTITY", None))
    parser.add_argument("--wandb-group", default=_env_str("WANDB_GROUP", None))
    parser.add_argument("--wandb-name", default=_env_str("WANDB_NAME", None))
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=_env_str("WANDB_MODE", "offline"))
    parser.add_argument("--wandb-tags", nargs="*", default=_env_tags("WANDB_TAGS"))
    return parser


def prepare_run_dir(dataset_name: str, experiment_name: str, args) -> Path:
    if args.run_dir is not None:
        run_dir = Path(args.run_dir)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        tag = f"_{args.tag}" if args.tag else ""
        run_dir = RUNS_ROOT / dataset_name / f"{stamp}_{experiment_name}{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory already contains files: {run_dir}")
    return run_dir


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def flatten_outputs(outputs: torch.Tensor, targets: torch.Tensor, task_type: str) -> tuple[torch.Tensor, torch.Tensor]:
    if task_type == "sample_classification":
        return outputs, targets
    if task_type == "token_classification":
        return outputs.reshape(-1, outputs.shape[-1]), targets.reshape(-1)
    if task_type == "sample_regression":
        return outputs, targets
    if task_type == "token_regression":
        return outputs.reshape(-1, outputs.shape[-1]), targets.reshape(-1, targets.shape[-1])
    raise ValueError(f"Unknown task type: {task_type}")


def _binary_f1(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.to(torch.int64)
    target = target.to(torch.int64)
    tp = ((pred == 1) & (target == 1)).sum().item()
    fp = ((pred == 1) & (target == 0)).sum().item()
    fn = ((pred == 0) & (target == 1)).sum().item()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _model_extra_metric_names(model: nn.Module) -> list[str]:
    if hasattr(model, "logged_metric_names"):
        return list(model.logged_metric_names())
    return []


def _maybe_init_wandb(args, config: dict, run_dir: Path, spec: DatasetSpec, experiment_name: str):
    if not getattr(args, "wandb", False):
        return None
    try:
        import wandb
    except Exception as exc:
        raise RuntimeError("wandb logging was requested, but wandb is not available.") from exc

    tags = list(args.wandb_tags) if args.wandb_tags else []
    if spec.dataset_name not in tags:
        tags.append(spec.dataset_name)
    if experiment_name not in tags:
        tags.append(experiment_name)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=args.wandb_name or f"{spec.dataset_name}-{experiment_name}",
        dir=str(run_dir),
        mode=args.wandb_mode,
        tags=tags,
        config=json.loads(json.dumps(config, default=str)),
    )
    return run


@torch.no_grad()
def _collect_visualization_trace(model, loader, device, max_batches: int | None = None):
    if not hasattr(model, "collect_visualization_trace"):
        return None
    traces = []
    for batch_idx, (x, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x = x.to(device)
        traces.append(model.collect_visualization_trace(x))
    if not traces:
        return None
    if hasattr(model, "merge_visualization_traces"):
        return model.merge_visualization_traces(traces)
    return traces[0]


def _maybe_render_visualizations(
    *,
    model,
    loaders,
    args,
    run_dir: Path,
    epoch: int,
    last_epoch: bool,
    device: torch.device,
):
    if getattr(args, "viz_every", 0) <= 0:
        return None
    if not hasattr(model, "collect_visualization_trace") or not hasattr(model, "render_visualizations"):
        return None
    should_render = (epoch % args.viz_every == 0) or last_epoch
    if not should_render:
        return None

    max_batches = None if args.viz_max_batches is not None and args.viz_max_batches <= 0 else args.viz_max_batches
    trace = _collect_visualization_trace(model, loaders[args.viz_split], device, max_batches=max_batches)
    if trace is None:
        return None
    output_dir = run_dir / "visualizations" / args.viz_split / f"epoch_{epoch:03d}"
    return model.render_visualizations(
        trace,
        output_dir,
        max_points=args.viz_max_points,
        movement_samples=args.viz_movement_samples,
    )


@torch.no_grad()
def evaluate(
    model,
    loader,
    loss_fn,
    device,
    spec: DatasetSpec,
    max_batches: int | None = None,
    *,
    drop_prob: float = 0.0,
    drop_seed: int = 0,
) -> dict[str, float]:
    if not 0 <= drop_prob <= 1:
        raise ValueError("Input drop probability must be in [0, 1].")
    generator = torch.Generator(device="cpu").manual_seed(drop_seed) if drop_prob else None
    model.eval()
    total_items = 0
    total_loss = 0.0
    total_acc = 0.0
    total_mae = 0.0
    extra_metric_names = _model_extra_metric_names(model)
    extra_totals = {name: 0.0 for name in extra_metric_names}
    pred_chunks = []
    target_chunks = []

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        if generator is not None:
            mask = torch.rand((*x.shape[:2], 1), generator=generator, device="cpu") < drop_prob
            x = x.masked_fill(mask.to(device), 0.0)
        outputs = model(x)
        flat_out, flat_target = flatten_outputs(outputs, y, spec.task_type)
        task_loss = loss_fn(flat_out, flat_target)
        diag_metrics = model.diagnostic_metrics() if hasattr(model, "diagnostic_metrics") else {}

        if spec.task_type.endswith("classification"):
            pred = flat_out.argmax(dim=-1)
            total_acc += (pred == flat_target).float().mean().item() * x.shape[1]
            if spec.output_size == 2:
                pred_chunks.append(pred.cpu())
                target_chunks.append(flat_target.cpu())
        else:
            total_mae += (flat_out - flat_target).abs().mean().item() * x.shape[1]

        total_loss += task_loss.item() * x.shape[1]
        for name in extra_metric_names:
            extra_totals[name] += diag_metrics.get(name, 0.0) * x.shape[1]
        total_items += x.shape[1]

    if not total_items:
        raise ValueError(f"No examples to evaluate for {spec.dataset_name}.")
    metrics = {"loss": total_loss / total_items}
    if spec.task_type.endswith("classification"):
        metrics["acc"] = total_acc / max(total_items, 1)
        if spec.output_size == 2:
            pred_cat = torch.cat(pred_chunks) if pred_chunks else torch.zeros(0, dtype=torch.long)
            target_cat = torch.cat(target_chunks) if target_chunks else torch.zeros(0, dtype=torch.long)
            metrics["f1"] = _binary_f1(pred_cat, target_cat)
    else:
        metrics["mae"] = total_mae / max(total_items, 1)
    for name in extra_metric_names:
        metrics[name] = extra_totals[name] / max(total_items, 1)
    return metrics


def _is_better(current: float, best: float, maximize: bool) -> bool:
    return current > best if maximize else current < best


def _initial_best(maximize: bool) -> float:
    return -math.inf if maximize else math.inf


def train_model(
    *,
    model: nn.Module,
    loaders,
    args,
    spec: DatasetSpec,
    run_dir: Path,
    experiment_name: str,
    device: torch.device,
    wandb_run=None,
) -> dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = spec.make_loss(device)
    metric_names = spec.metric_names()
    extra_metric_names = _model_extra_metric_names(model)
    metrics_path = run_dir / "metrics.csv"
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    history = []
    best_row = None
    best_value = _initial_best(spec.maximize_primary)

    fields = ["epoch", "epoch_sec"]
    for split in ("train", "valid"):
        for name in metric_names:
            fields.append(f"{split}_{name}")
        for name in extra_metric_names:
            fields.append(f"{split}_{name}")

    start_time = time.time()
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for epoch in range(args.epochs):
            if hasattr(model, "set_epoch"):
                model.set_epoch(epoch)
            model.train()
            epoch_start = time.time()
            train_extra_totals = {name: 0.0 for name in extra_metric_names}
            train_total_items = 0

            for batch_idx, (x, y) in enumerate(loaders["train"]):
                if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                    break
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(x)
                flat_out, flat_target = flatten_outputs(outputs, y, spec.task_type)
                task_loss = loss_fn(flat_out, flat_target)
                diag_metrics = model.diagnostic_metrics() if hasattr(model, "diagnostic_metrics") else {}
                if not torch.isfinite(task_loss):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, batch {batch_idx}.")
                for name in extra_metric_names:
                    train_extra_totals[name] += diag_metrics.get(name, 0.0) * x.shape[1]
                train_total_items += x.shape[1]
                task_loss.backward()
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                if hasattr(model, "clamp_"):
                    model.clamp_()

            if not train_total_items:
                raise ValueError("No training examples were yielded. Check the dataset and batch size.")

            should_eval = (epoch % args.log_every == 0) or (epoch == args.epochs - 1)
            if not should_eval:
                continue

            row = {"epoch": epoch, "epoch_sec": time.time() - epoch_start}
            for split in ("train", "valid"):
                split_metrics = evaluate(
                    model,
                    loaders[split],
                    loss_fn,
                    device,
                    spec,
                    max_batches=args.max_eval_batches,
                )
                if split == "train" and train_total_items > 0:
                    for name in extra_metric_names:
                        split_metrics[name] = train_extra_totals[name] / max(train_total_items, 1)
                for name, value in split_metrics.items():
                    row[f"{split}_{name}"] = value
            history.append(row)
            writer.writerow(row)
            handle.flush()

            pieces = [f"[{spec.dataset_name}/{experiment_name}][{epoch:03d}]"]
            for split in ("train", "valid"):
                if spec.task_type.endswith("classification"):
                    metric_text = f"{row[f'{split}_loss']:.3f}/{row[f'{split}_acc'] * 100:.2f}%"
                    if "f1" in metric_names:
                        metric_text += f"/F1 {row[f'{split}_f1'] * 100:.2f}%"
                else:
                    metric_text = f"{row[f'{split}_loss']:.4f}/MAE {row[f'{split}_mae']:.4f}"
                pieces.append(f"{split[:2]} {metric_text}")
            extra_labels = [
                ("train_diag_pull_gate_mean", "gate"),
                ("train_diag_hidden_shift_mean", "shift"),
            ]
            extra_bits = [f"{label} {row[key]:.3f}" for key, label in extra_labels if key in row]
            if extra_bits:
                pieces.append(" ".join(extra_bits))
            print(" | ".join(pieces))

            viz_result = _maybe_render_visualizations(
                model=model,
                loaders=loaders,
                args=args,
                run_dir=run_dir,
                epoch=epoch,
                last_epoch=(epoch == args.epochs - 1),
                device=device,
            )
            if viz_result is not None:
                print(f"visualizations: {viz_result['output_dir']}")
            if wandb_run is not None:
                import wandb

                wandb_payload = dict(row)
                if viz_result is not None:
                    wandb_payload.update(viz_result.get("scalars", {}))
                    for name, path in viz_result.get("images", {}).items():
                        wandb_payload[name] = wandb.Image(path)
                wandb_run.log(wandb_payload, step=epoch)

            current = row[f"valid_{spec.primary_metric}"]
            if not math.isfinite(current):
                raise FloatingPointError(f"Nonfinite validation {spec.primary_metric} at epoch {epoch}.")
            if _is_better(current, best_value, spec.maximize_primary):
                best_value = current
                best_row = dict(row)
                torch.save(model.state_dict(), best_path)

    torch.save(model.state_dict(), last_path)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_metrics = evaluate(model, loaders["test"], loss_fn, device, spec, max_batches=args.max_eval_batches)
    duration = time.time() - start_time
    summary = {
        "dataset_name": spec.dataset_name,
        "experiment_name": experiment_name,
        "task_type": spec.task_type,
        "primary_metric": spec.primary_metric,
        "maximize_primary": spec.maximize_primary,
        "device": str(device),
        "epochs": args.epochs,
        "lr": args.lr,
        "hidden": args.hidden,
        "solver": args.solver,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "params": count_parameters(model),
        "duration_sec": duration,
        "num_train_sequences": len(loaders["train"].dataset),
        "num_valid_sequences": len(loaders["valid"].dataset),
        "num_test_sequences": len(loaders["test"].dataset),
        "history_rows": len(history),
        "best_valid_epoch": best_row["epoch"] if best_row else -1,
        "best_valid_primary": best_row[f"valid_{spec.primary_metric}"] if best_row else 0.0,
        "test_primary_at_best_valid": test_metrics[spec.primary_metric],
        "train_primary_at_best_valid": best_row[f"train_{spec.primary_metric}"] if best_row else 0.0,
    }
    if history:
        last_row = history[-1]
        for name in [*metric_names, *extra_metric_names]:
            summary[f"final_train_{name}"] = last_row.get(f"train_{name}", 0.0)
            summary[f"final_valid_{name}"] = last_row.get(f"valid_{name}", 0.0)
    if best_row:
        for name in [*metric_names, *extra_metric_names]:
            summary[f"best_valid_{name}"] = best_row.get(f"valid_{name}", 0.0)
            summary[f"test_{name}_at_best_valid"] = test_metrics[name]
            summary[f"train_{name}_at_best_valid"] = best_row.get(f"train_{name}", 0.0)
    save_json(run_dir / "summary.json", summary)
    return summary


def run_experiment(
    args,
    *,
    experiment_name: str,
    dataset_module,
    build_model: Callable,
) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    spec = dataset_module.build_dataset_spec(args)
    loaders = dataset_module.build_loaders(args, spec)
    model = build_model(args, spec).to(device)
    run_dir = prepare_run_dir(spec.dataset_name, experiment_name, args)

    config = vars(args).copy()
    config.update(
        {
            "dataset_spec": asdict(spec),
            "data_dir": str(spec.data_dir.resolve()),
            "experiment_name": experiment_name,
            "device_resolved": str(device),
            "params": count_parameters(model),
        }
    )
    save_json(run_dir / "config.json", config)
    wandb_run = _maybe_init_wandb(args, config, run_dir, spec, experiment_name)

    print(f"run dir: {run_dir}")
    print(f"dataset: {spec.dataset_name}")
    print(f"device:  {device}")
    print(f"params:  {count_parameters(model):,}")
    print(f"train sequences: {len(loaders['train'].dataset)}")
    if wandb_run is not None:
        print(f"wandb:   {wandb_run.name}")

    try:
        summary = train_model(
            model=model,
            loaders=loaders,
            args=args,
            spec=spec,
            run_dir=run_dir,
            experiment_name=experiment_name,
            device=device,
            wandb_run=wandb_run,
        )
        if wandb_run is not None:
            wandb_run.summary.update(summary)
        return summary
    finally:
        if wandb_run is not None:
            wandb_run.finish()
