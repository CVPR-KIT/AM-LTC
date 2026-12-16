# ltc_model_torch.py
"""
Liquid-Time-Constant recurrent cell in pure PyTorch.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from enum import Enum


class MappingType(Enum):
    Identity = 0
    Linear = 1
    Affine = 2


class ODESolver(Enum):
    SemiImplicit = "semi"
    Explicit = "explicit"
    RungeKutta = "rk4"


class LTCCell(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        solver: str = "semi",
        unfolds: int = 6,
        mapping: str = "affine",
    ):
        super().__init__()
        self.in_features = input_size
        self.hidden_size = hidden_size
        self.unfolds = unfolds
        self.solver = ODESolver(solver)
        self.map_type = MappingType[mapping.capitalize()]

        if self.map_type in (MappingType.Linear, MappingType.Affine):
            self.input_w = nn.Parameter(torch.ones(input_size))
        if self.map_type is MappingType.Affine:
            self.input_b = nn.Parameter(torch.zeros(input_size))

        def rand_uniform(lo, hi, *shape):
            return torch.empty(*shape).uniform_(lo, hi)

        self.sens_mu = nn.Parameter(rand_uniform(0.3, 0.8, input_size, hidden_size))
        self.sens_sigma = nn.Parameter(rand_uniform(3.0, 8.0, input_size, hidden_size))
        self.sens_W = nn.Parameter(rand_uniform(0.01, 1.0, input_size, hidden_size))
        self.sens_erev = nn.Parameter((torch.randint(0, 2, (input_size, hidden_size)) * 2 - 1).float())

        self.mu = nn.Parameter(rand_uniform(0.3, 0.8, hidden_size, hidden_size))
        self.sigma = nn.Parameter(rand_uniform(3.0, 8.0, hidden_size, hidden_size))
        self.W = nn.Parameter(rand_uniform(0.01, 1.0, hidden_size, hidden_size))
        self.erev = nn.Parameter((torch.randint(0, 2, (hidden_size, hidden_size)) * 2 - 1).float())

        self.v_leak = nn.Parameter(torch.empty(hidden_size).uniform_(-0.2, 0.2))
        self.g_leak = nn.Parameter(torch.full((hidden_size,), 1.0))
        self.cm_t = nn.Parameter(torch.full((hidden_size,), 0.5))

        self.register_buffer("_w_min", torch.tensor(1e-5))
        self.register_buffer("_w_max", torch.tensor(1e3))
        self.register_buffer("_gleak_min", torch.tensor(1e-5))
        self.register_buffer("_gleak_max", torch.tensor(1e3))
        self.register_buffer("_cm_min", torch.tensor(1e-6))
        self.register_buffer("_cm_max", torch.tensor(1e3))

    @staticmethod
    def _sigmoid(v: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
        return torch.sigmoid(sigma * (v.unsqueeze(2) - mu))

    def forward(self, x: Tensor, state: Tensor) -> Tensor:
        if self.map_type in (MappingType.Linear, MappingType.Affine):
            x = x * self.input_w
        if self.map_type is MappingType.Affine:
            x = x + self.input_b

        if self.solver is ODESolver.SemiImplicit:
            return self._ode_step_semi(x, state)
        if self.solver is ODESolver.Explicit:
            return self._ode_step_explicit(x, state)
        return self._ode_step_rk4(x, state)

    def _ode_step_semi(self, x: Tensor, v: Tensor) -> Tensor:
        sens_w_act = self.sens_W * self._sigmoid(x, self.sens_mu, self.sens_sigma)
        sens_numer = (sens_w_act * self.sens_erev).sum(1)
        sens_denom = sens_w_act.sum(1)

        for _ in range(self.unfolds):
            syn_w_act = self.W * self._sigmoid(v, self.mu, self.sigma)
            syn_numer = (syn_w_act * self.erev).sum(1)
            syn_denom = syn_w_act.sum(1)

            numer = self.cm_t * v + self.g_leak * self.v_leak + sens_numer + syn_numer
            denom = self.cm_t + self.g_leak + sens_denom + syn_denom
            v = numer / denom
        return v

    def _ode_step_explicit(self, x: Tensor, v: Tensor) -> Tensor:
        sens_w_act = self.sens_W * self._sigmoid(x, self.sens_mu, self.sens_sigma)
        sens_denom = sens_w_act.sum(1)
        sens_sum_in = (self.sens_erev * sens_w_act).sum(1)

        for _ in range(self.unfolds):
            syn_w_act = self.W * self._sigmoid(v, self.mu, self.sigma)
            syn_denom = syn_w_act.sum(1)
            syn_sum_in = (self.erev * syn_w_act).sum(1)
            sum_in = sens_sum_in + syn_sum_in - v * syn_denom - v * sens_denom
            fprime = (self.g_leak * (self.v_leak - v) + sum_in) / self.cm_t
            v = v + 0.1 * fprime
        return v

    def _fprime(self, x: Tensor, v: Tensor) -> Tensor:
        sens_w_act = self.sens_W * self._sigmoid(x, self.sens_mu, self.sens_sigma)
        sens_denom = sens_w_act.sum(1)
        sens_sum_in = (self.sens_erev * sens_w_act).sum(1)

        syn_w_act = self.W * self._sigmoid(v, self.mu, self.sigma)
        syn_denom = syn_w_act.sum(1)
        syn_sum_in = (self.erev * syn_w_act).sum(1)

        sum_in = sens_sum_in + syn_sum_in - v * syn_denom - v * sens_denom
        return (self.g_leak * (self.v_leak - v) + sum_in) / self.cm_t

    def _ode_step_rk4(self, x: Tensor, v: Tensor) -> Tensor:
        h = 0.1
        for _ in range(self.unfolds):
            k1 = h * self._fprime(x, v)
            k2 = h * self._fprime(x, v + 0.5 * k1)
            k3 = h * self._fprime(x, v + 0.5 * k2)
            k4 = h * self._fprime(x, v + k3)
            v = v + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return v

    @torch.no_grad()
    def clamp_parameters_(self):
        self.W.clamp_(self._w_min, self._w_max)
        self.sens_W.clamp_(self._w_min, self._w_max)
        self.g_leak.clamp_(self._gleak_min, self._gleak_max)
        self.cm_t.clamp_(self._cm_min, self._cm_max)
