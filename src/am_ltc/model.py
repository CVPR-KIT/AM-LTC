"""Memory-Induced Attractor Dynamics in Liquid Time-Constant Networks."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from hflayers import HopfieldLayer
from torch import Tensor, nn

from .ltc import LTCCell


class HopfieldMemoryBank(nn.Module):
    """Trainable per-timestep retrieval using the settings in Section 4."""

    def __init__(self, hidden: int, slots: int, heads: int, steps: int, scaling: float, dropout: float):
        super().__init__()
        self.layer = HopfieldLayer(
            input_size=hidden,
            hidden_size=hidden,
            output_size=hidden,
            pattern_size=hidden,
            num_heads=heads,
            update_steps_max=steps,
            scaling=scaling,
            dropout=dropout,
            batch_first=True,
            quantity=slots,
            trainable=True,
        )

    def forward(self, query: Tensor) -> Tensor:
        return self.layer(query.unsqueeze(1)).squeeze(1)


class SequenceTaskHead(nn.Module):
    def __init__(self, hidden: int, output_size: int, task_type: str, pool: str):
        super().__init__()
        self.proj = nn.Linear(hidden, output_size)
        self.task_type = task_type
        self.pool = pool

    def forward(self, states: Tensor, valid_mask_tb: Tensor | None = None) -> Tensor:
        if self.task_type.startswith("token_"):
            return self.proj(states)
        if self.pool == "last":
            pooled = states[-1]
        elif valid_mask_tb is None:
            pooled = states.mean(dim=0)
        else:
            mask = valid_mask_tb.unsqueeze(-1)
            pooled = states.masked_fill(~mask, 0).sum(dim=0) / mask.sum(dim=0).clamp_min(1)
        return self.proj(pooled)


class AMLTC(nn.Module):
    """ICANN AM-LTC with one trainable Hopfield memory inside the recurrence."""

    def __init__(
        self,
        *,
        input_size: int,
        output_size: int,
        task_type: str,
        hidden: int = 32,
        pool: str = "last",
        solver: str = "semi",
        memory_slots: int = 32,
        memory_heads: int = 4,
        memory_steps: int = 3,
        memory_scaling: float = 0.25,
        memory_dropout: float = 0.10,
        pull_max: float = 0.35,
        gate_protocol: str = "paper",
    ):
        super().__init__()
        if min(input_size, output_size, hidden, memory_slots, memory_heads) < 1 or memory_steps < 0:
            raise ValueError("Model dimensions must be positive and retrieval steps must be nonnegative.")
        if not math.isfinite(memory_scaling) or memory_scaling <= 0 or not 0 <= memory_dropout < 1:
            raise ValueError("Memory scaling must be positive and dropout must be in [0, 1).")
        if not 0 < pull_max < 1:
            raise ValueError("Initial maximum pull must be in (0, 1).")
        if gate_protocol not in {"paper", "table3"}:
            raise ValueError(f"Unknown gate protocol: {gate_protocol}")
        if task_type not in {"sample_classification", "sample_regression", "token_classification", "token_regression"}:
            raise ValueError(f"Unknown task type: {task_type}")
        if pool not in {"last", "mean"}:
            raise ValueError(f"Unknown pooling mode: {pool}")

        self.hidden = hidden
        self.input_size = input_size
        self.gate_protocol = gate_protocol
        self.task_head = SequenceTaskHead(hidden, output_size, task_type, pool)
        self.cell = LTCCell(input_size, hidden, solver=solver)
        self.query = nn.Linear(hidden, hidden)
        self.memory = HopfieldMemoryBank(hidden, memory_slots, memory_heads, memory_steps, memory_scaling, memory_dropout)
        gate_input_size = 2 * hidden + (input_size if gate_protocol == "table3" else 0)
        self.pull_head = nn.Sequential(nn.Linear(gate_input_size, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        if gate_protocol == "paper":
            self.pull_max_logit = nn.Parameter(torch.tensor(math.log(pull_max / (1 - pull_max))))
        else:
            self.pull_max = pull_max
        self._latest_diagnostics: dict[str, float] = {}

    def _transition(self, x_t: Tensor, h_prev: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Eqs. (4) and (6)–(10): query from the current provisional state.
        h_bar = self.cell(x_t, h_prev)
        retrieved = self.memory(self.query(h_bar))
        if self.gate_protocol == "paper":
            gate_input = torch.cat((h_bar, retrieved), dim=-1)
            maximum_pull = self.pull_max_logit.sigmoid()
        else:
            gate_input = torch.cat((h_bar, retrieved, x_t), dim=-1)
            maximum_pull = self.pull_max
        pull = maximum_pull * self.pull_head(gate_input).sigmoid()
        return h_bar + pull * (retrieved - h_bar), h_bar, retrieved, pull

    def step(self, x_t: Tensor, h_prev: Tensor) -> Tensor:
        """Advance one timestep while retaining only the corrected recurrent state."""
        return self._transition(x_t, h_prev)[0]

    def _encode(self, x_tbf: Tensor, valid_mask_tb: Tensor | None, trace: bool = False) -> tuple[Tensor, dict[str, Tensor]]:
        if x_tbf.ndim != 3 or x_tbf.shape[-1] != self.input_size or not all(x_tbf.shape[:2]):
            raise ValueError(f"Expected nonempty input with shape (T, B, {self.input_size}).")
        if valid_mask_tb is not None and valid_mask_tb.shape != x_tbf.shape[:2]:
            raise ValueError("valid_mask_tb must have shape (T, B).")
        hidden = x_tbf.new_zeros(x_tbf.shape[1], self.hidden)
        states, provisional, retrievals, gates, shifts = [], [], [], [], []
        for t, x_t in enumerate(x_tbf.unbind(0)):
            corrected, h_bar, retrieved, pull = self._transition(x_t, hidden)
            if valid_mask_tb is None:
                hidden = corrected
            else:
                valid = valid_mask_tb[t].unsqueeze(-1)
                hidden = torch.where(valid, corrected, hidden)
                h_bar = torch.where(valid, h_bar, hidden)
                pull = torch.where(valid, pull, 0.0)
            states.append(hidden)
            gates.append(pull.detach().squeeze(-1))
            shifts.append((hidden.detach() - h_bar.detach()).norm(dim=-1))
            if trace:
                provisional.append(h_bar.detach())
                retrievals.append(retrieved.detach())

        hidden_tbh = torch.stack(states)
        gate_tb = torch.stack(gates)
        shift_tb = torch.stack(shifts)
        count = gate_tb.numel() if valid_mask_tb is None else valid_mask_tb.sum().clamp_min(1)
        self._latest_diagnostics = {
            "diag_pull_gate_mean": (gate_tb.sum() / count).item(),
            "diag_hidden_shift_mean": (shift_tb.sum() / count).item(),
        }
        if trace:
            return hidden_tbh, {
                "hidden_tbh": hidden_tbh.detach(),
                "h_bar_tbh": torch.stack(provisional),
                "read_tbh": torch.stack(retrievals),
                "pull_gate_tb": gate_tb,
            }
        return hidden_tbh, {}

    def forward_hidden(self, x_tbf: Tensor, *, valid_mask_tb: Tensor | None = None) -> Tensor:
        if valid_mask_tb is not None:
            valid_mask_tb = valid_mask_tb.to(device=x_tbf.device, dtype=torch.bool)
        return self._encode(x_tbf, valid_mask_tb)[0]

    def forward(self, x_tbf: Tensor, *, valid_mask_tb: Tensor | None = None) -> Tensor:
        """Predict from the corrected token states or their temporal pool, as in Eq. (12)."""
        if valid_mask_tb is not None:
            valid_mask_tb = valid_mask_tb.to(device=x_tbf.device, dtype=torch.bool)
        states, _ = self._encode(x_tbf, valid_mask_tb)
        return self.task_head(states, valid_mask_tb)

    def logged_metric_names(self) -> list[str]:
        return ["diag_pull_gate_mean", "diag_hidden_shift_mean"]

    def diagnostic_metrics(self) -> dict[str, float]:
        return dict(self._latest_diagnostics)

    @torch.no_grad()
    def collect_visualization_trace(self, x_tbf: Tensor) -> dict[str, Tensor]:
        previous_mode = self.training
        self.eval()
        try:
            return {name: value.cpu() for name, value in self._encode(x_tbf, None, trace=True)[1].items()}
        finally:
            self.train(previous_mode)

    @staticmethod
    def merge_visualization_traces(traces: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        return {name: torch.cat([trace[name] for trace in traces], dim=1) for name in traces[0]}

    @staticmethod
    def render_visualizations(trace: dict[str, Tensor], output_dir: Path, *, max_points: int, movement_samples: int):
        from .visualize import render_trace

        return render_trace(trace, output_dir, max_points=max_points, movement_samples=movement_samples)

    @torch.no_grad()
    def clamp_(self) -> None:
        self.cell.clamp_parameters_()


def experiment_name(args) -> str:
    return f"am_ltc_{args.gate_protocol}"


def build_model(args, spec) -> AMLTC:
    return AMLTC(
        input_size=spec.input_size,
        output_size=spec.output_size,
        task_type=spec.task_type,
        hidden=args.hidden,
        pool=args.pool or spec.pool,
        solver=args.solver,
        memory_slots=args.memory_slots,
        memory_heads=args.memory_heads,
        memory_steps=args.memory_steps,
        memory_scaling=args.memory_scaling,
        memory_dropout=args.memory_dropout,
        pull_max=args.pull_max,
        gate_protocol=args.gate_protocol,
    )


def register_args(parser):
    parser.add_argument("--gate-protocol", choices=("paper", "table3"), default="paper")
    parser.add_argument("--memory-slots", type=int, default=32)
    parser.add_argument("--memory-heads", type=int, default=4)
    parser.add_argument("--memory-steps", type=int, default=3)
    parser.add_argument("--memory-scaling", type=float, default=0.25)
    parser.add_argument("--memory-dropout", type=float, default=0.10)
    parser.add_argument("--pull-max", type=float, default=0.35, help="Initial pull bound (fixed for table3).")
    return parser
