"""Genetic tuner for factories: evolve a genome (named numeric genes, optionally a small
neural network's weights) against ANY fitness function, with the standard library only.

Rupuu invariant (kept here): no third-party dependencies, no language-specific logic. The fitness is a
callable (library use) or an external command (CLI use) that reads the genome as JSON on
stdin and prints one number, higher is better; so the thing being tuned can be generated
Rust, Lua, Python or a PyTorch training run.

Algorithm: elitism + tournament selection + uniform crossover + Gaussian mutation whose step
shrinks over generations. State is written after every generation, so a cut-off run resumes.

    python3 -m factory_boost.genetic --genes genes.json --cmd "python3 score.py" \
        --population 12 --generations 8 --state run.json --workers 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class Gene:
    """`size` > 1 makes a vector gene (e.g. network weights). `log` searches geometrically."""
    name: str
    lo: float
    hi: float
    size: int = 1
    log: bool = False

    def clip(self, x: float) -> float:
        return min(self.hi, max(self.lo, x))

    def sample(self, rng: random.Random) -> float:
        if self.log:
            return math.exp(rng.uniform(math.log(self.lo), math.log(self.hi)))
        return rng.uniform(self.lo, self.hi)

    def mutate(self, x: float, sigma: float, rng: random.Random) -> float:
        if self.log:
            span = math.log(self.hi) - math.log(self.lo)
            return self.clip(math.exp(math.log(x) + rng.gauss(0, sigma * span)))
        return self.clip(x + rng.gauss(0, sigma * (self.hi - self.lo)))


class Genome:
    """Flat list of floats plus the genes describing it."""

    def __init__(self, genes: Sequence[Gene], values: list[float]):
        self.genes, self.values = list(genes), values

    @staticmethod
    def slots(genes: Sequence[Gene]):
        for g in genes:
            for _ in range(g.size):
                yield g

    @classmethod
    def random(cls, genes: Sequence[Gene], rng: random.Random) -> "Genome":
        return cls(genes, [g.sample(rng) for g in cls.slots(genes)])

    def to_dict(self) -> dict:
        out, i = {}, 0
        for g in self.genes:
            out[g.name] = self.values[i] if g.size == 1 else self.values[i:i + g.size]
            i += g.size
        return out


def mlp_size(n_in: int, n_hid: int, n_out: int) -> int:
    return n_in * n_hid + n_hid + n_hid * n_out + n_out


def mlp_forward(w: Sequence[float], x: Sequence[float], n_hid: int, n_out: int) -> list[float]:
    """Tiny tanh network, weights laid out [W1 (hid x in), b1, W2 (out x hid), b2]; output tanh."""
    n_in = len(x)
    h = [math.tanh(w[n_in * n_hid + j] + sum(w[j * n_in + k] * x[k] for k in range(n_in)))
         for j in range(n_hid)]
    off = n_in * n_hid + n_hid
    return [math.tanh(w[off + n_hid * n_out + o] + sum(w[off + o * n_hid + j] * h[j] for j in range(n_hid)))
            for o in range(n_out)]


@dataclass
class Evolution:
    population: int = 12
    generations: int = 8
    elite: int = 2
    tournament: int = 3
    crossover: float = 0.7
    mutation_rate: float = 0.25
    sigma0: float = 0.25
    sigma_end: float = 0.05
    seed: int = 0
    workers: int = 1


def evolve(genes: Sequence[Gene], fitness: Callable[[dict], float], cfg: Evolution | None = None,
           state_path: str | None = None, seed_genomes: Sequence[dict] = (),
           on_generation: Callable[[int, list], None] | None = None) -> dict:
    """Return {"best": genome dict, "best_fitness": x, "history": [...], "evaluations": n}.

    `seed_genomes` are dicts injected into generation 0 (e.g. the hand-tuned defaults, so the
    result can never be worse than them). Resumes from `state_path` when it exists.
    """
    cfg = cfg or Evolution()
    genes = list(genes)
    rng = random.Random(cfg.seed)
    state = {"gen": 0, "pop": None, "history": [], "evaluations": 0, "cache": {}}
    if state_path and os.path.exists(state_path):
        with open(state_path) as fh:
            state = json.load(fh)
        rng.setstate(_unpack(state["rng"]))
    n = sum(g.size for g in genes)

    def from_dict(d: dict) -> list[float]:
        v: list[float] = []
        for g in genes:
            x = d[g.name]
            v += [g.clip(x)] if g.size == 1 else [g.clip(t) for t in x]
        return v

    if state["pop"] is None:
        pop = [from_dict(d) for d in seed_genomes][: cfg.population]
        pop += [Genome.random(genes, rng).values for _ in range(cfg.population - len(pop))]
        state["pop"] = pop

    def score_all(pop: list[list[float]]) -> list[float]:
        todo = [v for v in pop if json.dumps(v) not in state["cache"]]
        uniq = list({json.dumps(v): v for v in todo}.values())

        def one(v):
            return float(fitness(Genome(genes, v).to_dict()))

        if cfg.workers > 1 and len(uniq) > 1:
            with ThreadPoolExecutor(cfg.workers) as ex:
                res = list(ex.map(one, uniq))
        else:
            res = [one(v) for v in uniq]
        for v, r in zip(uniq, res):
            state["cache"][json.dumps(v)] = r
            state["evaluations"] += 1
        return [state["cache"][json.dumps(v)] for v in pop]

    while state["gen"] < cfg.generations:
        pop = state["pop"]
        fit = score_all(pop)
        ranked = sorted(zip(fit, pop), key=lambda t: -t[0])
        best_f, best_v = ranked[0]
        state["history"].append({"gen": state["gen"], "best": best_f, "mean": sum(fit) / len(fit),
                                 "genome": Genome(genes, best_v).to_dict()})
        if on_generation:
            on_generation(state["gen"], state["history"])
        frac = state["gen"] / max(1, cfg.generations - 1)
        sigma = cfg.sigma0 + (cfg.sigma_end - cfg.sigma0) * frac
        nxt = [v for _, v in ranked[: cfg.elite]]

        def pick():
            return max(rng.sample(ranked, min(cfg.tournament, len(ranked))), key=lambda t: t[0])[1]

        slots = list(Genome.slots(genes))
        while len(nxt) < cfg.population:
            a, b = pick(), pick()
            child = [x if (rng.random() < 0.5 or rng.random() > cfg.crossover) else y for x, y in zip(a, b)]
            child = [slots[i].mutate(x, sigma, rng) if rng.random() < cfg.mutation_rate else x
                     for i, x in enumerate(child)]
            nxt.append(child)
        state["pop"], state["gen"] = nxt, state["gen"] + 1
        if state_path:
            state["rng"] = _pack(rng.getstate())
            _atomic_write(state_path, state)
    fit = score_all(state["pop"])
    best_f, best_v = max(zip(fit, state["pop"]), key=lambda t: t[0])
    if state_path:
        state["rng"] = _pack(rng.getstate())
        _atomic_write(state_path, state)
    return {"best": Genome(genes, best_v).to_dict(), "best_fitness": best_f,
            "history": state["history"], "evaluations": state["evaluations"]}


def _pack(s):
    return [s[0], list(s[1]), s[2]]


def _unpack(s):
    return (s[0], tuple(s[1]), s[2])


def _atomic_write(path: str, obj) -> None:
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d)
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def command_fitness(cmd: str) -> Callable[[dict], float]:
    """Fitness from an external command: genome JSON on stdin, last stdout line is the number."""
    def run(genome: dict) -> float:
        p = subprocess.run(cmd, shell=True, input=json.dumps(genome), capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"fitness command failed ({p.returncode}): {p.stderr[-500:]}")
        return float(p.stdout.strip().splitlines()[-1])
    return run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", required=True, help='JSON list of {"name","lo","hi","size"?,"log"?}')
    ap.add_argument("--cmd", required=True, help="fitness command (genome JSON on stdin, number on stdout)")
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--elite", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--state", help="resume file, rewritten every generation")
    ap.add_argument("--seed-genome", help="JSON file with a genome dict to include in generation 0")
    ap.add_argument("--out", help="write the result JSON here")
    a = ap.parse_args(argv)
    with open(a.genes) as fh:
        genes = [Gene(**g) for g in json.load(fh)]
    seeds = []
    if a.seed_genome:
        with open(a.seed_genome) as fh:
            seeds.append(json.load(fh))
    cfg = Evolution(a.population, a.generations, a.elite, seed=a.seed, workers=a.workers)
    res = evolve(genes, command_fitness(a.cmd), cfg, a.state, seeds,
                 on_generation=lambda g, h: print(f"gen {g}: best {h[-1]['best']:.4f} mean {h[-1]['mean']:.4f}",
                                                  file=sys.stderr, flush=True))
    text = json.dumps(res, indent=2)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
