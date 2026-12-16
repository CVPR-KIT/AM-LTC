import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from am_ltc import AMLTC
from am_ltc.cli import build_parser, main
from am_ltc.datasets import DATASETS


class MemoryModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_paper_equations_and_trainable_retrieval(self):
        model = AMLTC(input_size=3, hidden=8, output_size=2, task_type="sample_classification", pool="mean").eval()
        self.assertEqual(model.pull_head[0].in_features, 16)
        x = torch.randn(5, 2, 3)
        queries = []
        hook = model.memory.register_forward_pre_hook(lambda module, inputs: queries.append(inputs[0].detach()))
        try:
            output = model(x)
        finally:
            hook.remove()
        self.assertEqual(len(queries), x.shape[0])
        self.assertEqual(output.shape, (2, 2))
        with torch.no_grad():
            states = []
            hidden = x.new_zeros(2, 8)
            for x_t, actual_query in zip(x, queries, strict=True):
                provisional = model.cell(x_t, hidden)
                q = model.query(provisional)
                torch.testing.assert_close(actual_query, q)
                retrieved = model.memory(q)
                maximum = model.pull_max_logit.sigmoid()
                gate = maximum * model.pull_head(torch.cat((provisional, retrieved), dim=-1)).sigmoid()
                hidden = (1 - gate) * provisional + gate * retrieved
                states.append(hidden)
            expected = model.task_head.proj(torch.stack(states).mean(0))
        torch.testing.assert_close(output, expected)
        output.square().mean().backward()
        self.assertGreater(model.memory.layer.lookup_weights.grad.norm().item(), 0)
        self.assertGreater(model.pull_max_logit.grad.abs().item(), 0)

    def test_table3_har_configuration_has_the_reported_parameter_count(self):
        model = AMLTC(input_size=9, output_size=6, task_type="sample_classification", gate_protocol="table3")
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 27033)
        self.assertEqual(model.pull_head[0].in_features, 73)
        self.assertEqual(model.pull_max, 0.35)

    def test_later_inputs_leave_prefix_predictions_unchanged(self):
        model = AMLTC(input_size=3, hidden=8, output_size=2, task_type="token_classification").eval()
        x = torch.randn(5, 2, 3)
        with torch.inference_mode():
            torch.testing.assert_close(model(x)[:3], model(x[:3]))

    def test_mean_pooling_ignores_padding(self):
        model = AMLTC(
            input_size=3, hidden=8, output_size=1, task_type="sample_regression", pool="mean"
        ).eval()
        x = torch.randn(4, 2, 3)
        padded = torch.cat((x, torch.randn(3, 2, 3)))
        mask = torch.tensor([True] * 4 + [False] * 3).unsqueeze(1).expand(-1, 2)
        with torch.inference_mode():
            expected = model(x)
            actual = model(padded, valid_mask_tb=mask)
        self.assertEqual(actual.shape, (2, 1))
        torch.testing.assert_close(actual, expected)


class TrainingTests(unittest.TestCase):
    def test_train_and_evaluate_a_saved_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                main([
                    "train", "synthetic", "--device", "cpu", "--epochs", "2", "--hidden", "8",
                    "--max-train-batches", "1", "--max-eval-batches", "1", "--run-dir", str(root),
                ])
            self.assertTrue((root / "best.pt").is_file())
            self.assertTrue((root / "last.pt").is_file())
            header = (root / "metrics.csv").read_text().splitlines()[0].split(",")
            self.assertIn("valid_acc", header)
            self.assertNotIn("test_acc", header)

            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                main(["evaluate", str(root), "--device", "cpu", "--max-batches", "1"])
            metrics = json.loads(console.getvalue())
            self.assertEqual(metrics["split"], "test")
            self.assertEqual(metrics["checkpoint"], "best")
            summary = json.loads((root / "summary.json").read_text())
            self.assertAlmostEqual(metrics["acc"], summary["test_primary_at_best_valid"])

            def evaluate_with_drops():
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    main(["evaluate", str(root), "--device", "cpu", "--drop-prob", "0.2", "--drop-seed", "7"])
                return json.loads(output.getvalue())

            corrupted = evaluate_with_drops()
            self.assertEqual(corrupted["drop_prob"], 0.2)
            self.assertEqual(corrupted, evaluate_with_drops())

    def test_npz_loader_supports_all_task_shapes(self):
        loader = DATASETS["npz"]
        x = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
        targets = {
            "sample_classification": np.array([0, 1]),
            "token_classification": np.tile([0, 1, 0, 1], (2, 1)),
            "sample_regression": np.ones((2, 2)),
            "token_regression": np.ones((2, 4, 2)),
        }
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            for task, target in targets.items():
                with self.subTest(task=task):
                    for split in ("train", "valid", "test"):
                        np.savez(Path(directory) / f"{split}.npz", x=x, y=target)
                    args = parser.parse_args(["train", "npz", "--data-dir", directory, "--task", task, "--seq-len", "3"])
                    spec = loader.build_dataset_spec(args)
                    features, labels = next(iter(loader.build_loaders(args, spec)["valid"]))
                    torch.testing.assert_close(features, torch.from_numpy(x[:, :3]).transpose(0, 1))
                    expected = target[:, :3].swapaxes(0, 1) if task.startswith("token_") else target
                    torch.testing.assert_close(labels, torch.as_tensor(expected, dtype=labels.dtype))


if __name__ == "__main__":
    unittest.main()
