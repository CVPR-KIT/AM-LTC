"""Train and evaluate AM-LTC with the registered dataset loaders."""

import argparse
import json
from pathlib import Path

import torch

from . import model
from .datasets import DATASETS
from .trainer import add_common_args, evaluate, resolve_device, run_experiment, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train AM-LTC and save best and last checkpoints.")
    datasets = train.add_subparsers(dest="dataset", required=True)
    for name, dataset in DATASETS.items():
        options = datasets.add_parser(name)
        add_common_args(options)
        dataset.register_args(options)
        model.register_args(options)

    evaluation = commands.add_parser("evaluate", help="Evaluate a saved AM-LTC run.")
    evaluation.add_argument("run_dir", type=Path)
    evaluation.add_argument("--checkpoint", choices=("best", "last"), default="best")
    evaluation.add_argument("--split", choices=("train", "valid", "test"), default="test")
    evaluation.add_argument("--device")
    evaluation.add_argument("--data-dir", type=Path)
    evaluation.add_argument("--max-batches", type=int)
    evaluation.add_argument("--drop-prob", type=float, default=0.0, help="Probability of zeroing an input timestep.")
    evaluation.add_argument("--drop-seed", type=int, default=0)
    return parser


def _evaluate_run(args) -> dict:
    config = json.loads((args.run_dir / "config.json").read_text())
    if "gate_protocol" not in config:
        if config.get("experiment_name") != "attractor_manifold_ltc":
            raise ValueError("Expected an ICANN AM-LTC run configuration or an attractor_manifold_ltc benchmark run.")
        config["gate_protocol"] = "table3"
    training_args = argparse.Namespace(**config)
    if args.data_dir is not None:
        training_args.data_dir = args.data_dir
    dataset = DATASETS[training_args.dataset]
    set_seed(training_args.seed)
    device = resolve_device(args.device)
    spec = dataset.build_dataset_spec(training_args)
    loader = dataset.build_loaders(training_args, spec)[args.split]
    network = model.build_model(training_args, spec).to(device)
    state = torch.load(args.run_dir / f"{args.checkpoint}.pt", map_location=device, weights_only=True)
    network.load_state_dict(state)
    metrics = evaluate(
        network, loader, spec.make_loss(device), device, spec, max_batches=args.max_batches,
        drop_prob=args.drop_prob, drop_seed=args.drop_seed,
    )
    return {
        "dataset": spec.dataset_name, "checkpoint": args.checkpoint, "split": args.split,
        "gate_protocol": training_args.gate_protocol, "drop_prob": args.drop_prob, **metrics,
    }


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if args.max_batches is not None and args.max_batches < 1:
            parser.error("--max-batches must be positive.")
        if not 0 <= args.drop_prob <= 1:
            parser.error("--drop-prob must be in [0, 1].")
        print(json.dumps(_evaluate_run(args), indent=2, sort_keys=True))
        return

    if args.weight_decay != 0:
        parser.error("AM-LTC training requires --weight-decay 0.0.")
    for name in ("epochs", "log_every", "batch_size", "seq_len", "max_train_batches", "max_eval_batches", "viz_max_points", "viz_movement_samples"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    run_experiment(
        args,
        experiment_name=model.experiment_name(args),
        dataset_module=DATASETS[args.dataset],
        build_model=model.build_model,
    )


if __name__ == "__main__":
    main()
