"""Jumping: a stochastic training perturbation that spreads load onto rarely used units.

Plain description (it is NOT quantum computing; "pseudo quantum entanglement" is a metaphor):

Every hooked layer keeps a running estimate of how much each output channel is used
(EMA of mean |activation|). On a random "jump", the most-used channels ("hot") are
paired with the least-used ("cold") ones and information is teleported hot -> cold:

* forward jump   cold <- (1-alpha) * cold + alpha * hot       (activation copy; autograd sees it,
                                                                so the backward pass of the copy
                                                                also sends gradient to the source)
* gradient jump  grad[cold] += beta * grad[hot]; grad[hot] *= 1 - beta   (learning signal rerouted)
* weight jump    w[cold] <- (1-gamma) * w[cold] + gamma * w[hot] + noise   (after the optimiser
                                                                step; revives dead units)

It is a cousin of dropout, weight swapping and dead-neuron revival. Everything is off unless
`JumpConfig.enabled` is true, and the jumper uses its own random generator, so the training
run's global RNG stream is untouched whether or not jumping is attached.

An optional tiny policy network (weights found by the genetic tuner) scales each layer's jump
rates from three layer statistics: depth, dead fraction and usage inequality (Gini).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch
from torch import nn

POLICY_IN, POLICY_HID, POLICY_OUT = 3, 4, 3  # (depth, dead frac, gini) -> (act, grad, weight) scale


def policy_size() -> int:
    return POLICY_IN * POLICY_HID + POLICY_HID + POLICY_HID * POLICY_OUT + POLICY_OUT


@dataclass
class JumpConfig:
    enabled: bool = False
    p_act: float = 0.10      # chance per layer per step of a forward (activation) jump
    alpha: float = 0.30      # how much of the hot channel is copied into the cold one
    p_grad: float = 0.10     # chance per layer per step of a gradient jump
    beta: float = 0.50       # share of hot gradient rerouted to the cold channel
    p_weight: float = 0.02   # chance per layer per step of a weight jump
    gamma: float = 0.50      # how far a cold filter moves toward its hot partner
    k_frac: float = 0.10     # fraction of channels treated as hot (and as cold)
    ema: float = 0.99        # usage tracker decay
    noise: float = 0.01      # weight-jump noise, relative to the filter std
    mix_active: float = 0.5  # combo mode: chance that a jump is active-to-active rather than hot-to-cold
    mode: str = "cold"       # "cold": hot -> cold; "active": between two active channels; "combo": both
    seed: int = 0
    policy: list[float] = field(default_factory=list)  # evolved policy weights; [] = no policy

    @classmethod
    def load(cls, path: str | Path) -> "JumpConfig":
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def _policy_forward(w: list[float], x: list[float]) -> list[float]:
    """Pure-python 3 -> 4 -> 3 network; outputs are multipliers in (0, 2)."""
    i = 0
    h = []
    for j in range(POLICY_HID):
        s = w[POLICY_IN * POLICY_HID + j]
        for k in range(POLICY_IN):
            s += w[j * POLICY_IN + k] * x[k]
        h.append(math.tanh(s))
    off = POLICY_IN * POLICY_HID + POLICY_HID
    out = []
    for o in range(POLICY_OUT):
        s = w[off + POLICY_HID * POLICY_OUT + o]
        for j in range(POLICY_HID):
            s += w[off + o * POLICY_HID + j] * h[j]
        out.append(2.0 / (1.0 + math.exp(-s)))
    return out


class Jumper:
    def __init__(self, cfg: JumpConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.layers: list[nn.Module] = []
        self.usage: dict[nn.Module, torch.Tensor] = {}
        self.handles = []
        self.stats = {"act": 0, "grad": 0, "weight": 0}

    # -- wiring ---------------------------------------------------------------
    def attach(self, model: nn.Module) -> "Jumper":
        if not self.cfg.enabled:
            return self
        for m in model.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)) and m.out_channels >= 8:
                self.layers.append(m)
                self.handles.append(m.register_forward_hook(self._hook))
        return self

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles, self.layers = [], []

    # -- helpers --------------------------------------------------------------
    def _scales(self, m: nn.Module) -> tuple[float, float, float]:
        if not self.cfg.policy:
            return 1.0, 1.0, 1.0
        u = self.usage.get(m)
        depth = self.layers.index(m) / max(1, len(self.layers) - 1)
        if u is None:
            return 1.0, 1.0, 1.0
        dead = float((u < 0.1 * u.mean()).float().mean())
        s = torch.sort(u).values
        n = len(s)
        gini = float(((2 * torch.arange(1, n + 1) - n - 1) * s).sum() / (n * s.sum().clamp_min(1e-12)))
        a, g, w = _policy_forward(self.cfg.policy, [depth, dead, gini])
        return a, g, w

    def _pairs(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(destination, source) channel indices for one jump."""
        mode = self.cfg.mode
        if mode == "combo":
            mode = "active" if self.rng.random() < self.cfg.mix_active else "cold"
        if mode == "active":
            return self._active_pairs(u)
        k = max(1, min(len(u) // 2, int(self.cfg.k_frac * len(u))))
        order = torch.argsort(u)
        cold, hot = order[:k], order[-k:]
        perm = torch.tensor(self.rng.sample(range(k), k), dtype=torch.long)
        return cold, hot[perm]

    def _active_pairs(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pair channels in the busier half with each other (a jump between active neurons).

        Destinations and sources are disjoint random picks from the top half by usage, so a
        busy channel borrows from another busy one instead of reviving a dead one."""
        n = len(u)
        top = torch.argsort(u)[n - max(2, n // 2):].tolist()
        k = max(1, min(len(top) // 2, int(self.cfg.k_frac * n)))
        pick = self.rng.sample(top, 2 * k)
        return torch.tensor(pick[:k], dtype=torch.long), torch.tensor(pick[k:], dtype=torch.long)

    # -- forward / backward jump ---------------------------------------------
    def _hook(self, m: nn.Module, _inp, out: torch.Tensor):
        if not (m.training and torch.is_grad_enabled()):
            return None
        with torch.no_grad():
            cur = out.detach().abs().mean(dim=tuple(d for d in range(out.dim()) if d != 1)).float().cpu()
            prev = self.usage.get(m)
            self.usage[m] = cur if prev is None else self.cfg.ema * prev + (1 - self.cfg.ema) * cur
        if self.usage[m].numel() < 2:
            return None
        sa, sg, _ = self._scales(m)
        do_act = self.rng.random() < min(1.0, self.cfg.p_act * sa)
        do_grad = self.rng.random() < min(1.0, self.cfg.p_grad * sg)
        if not (do_act or do_grad):
            return None
        cold, hot = self._pairs(self.usage[m])
        cold, hot = cold.to(out.device), hot.to(out.device)
        if do_act:
            a = self.cfg.alpha
            out = out.index_copy(1, cold, (1 - a) * out.index_select(1, cold) + a * out.index_select(1, hot))
            self.stats["act"] += 1
        if do_grad and out.requires_grad:
            beta = self.cfg.beta

            def reroute(g: torch.Tensor) -> torch.Tensor:
                moved = beta * g.index_select(1, hot)
                g = g.index_add(1, cold, moved)
                return g.index_add(1, hot, -moved)

            out.register_hook(reroute)
            self.stats["grad"] += 1
        return out

    # -- weight jump ---------------------------------------------------------
    @torch.no_grad()
    def after_step(self) -> None:
        """Call after optimizer.step()."""
        if not self.cfg.enabled:
            return
        for m in self.layers:
            u = self.usage.get(m)
            if u is None or u.numel() < 2:
                continue
            _, _, sw = self._scales(m)
            if self.rng.random() >= min(1.0, self.cfg.p_weight * sw):
                continue
            cold, hot = self._pairs(u)
            cold, hot = cold.to(m.weight.device), hot.to(m.weight.device)
            dim = 1 if isinstance(m, nn.ConvTranspose1d) else 0
            w = m.weight
            g = self.cfg.gamma
            src = w.index_select(dim, hot)
            dst = w.index_select(dim, cold)
            new = (1 - g) * dst + g * src + self.cfg.noise * src.std().clamp_min(1e-8) * torch.randn_like(src)
            w.index_copy_(dim, cold, new)
            if m.bias is not None:
                m.bias.index_copy_(0, cold, (1 - g) * m.bias.index_select(0, cold) + g * m.bias.index_select(0, hot))
            self.stats["weight"] += 1
