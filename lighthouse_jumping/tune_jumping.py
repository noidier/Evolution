"""Tune the jumping perturbation with the genetic tuner from noidier/rupuu (factory_boost).

    python -m lighthouse.tune_jumping --rupuu ../rupuu --out runs/tune \\
        --train-args "--synthetic --steps 200 --width 8 --artists-per-batch 8 --clip-seconds 1 --eval-every 200" \\
        --population 8 --generations 5

Each candidate is a JumpConfig (rates plus an evolved 3-4-3 policy network). Its fitness is the
success-test score after a short training run (`score`). The hand-set defaults seed generation 0,
and the run's best config is written to OUT/best.json, ready for `train --jump-config`.

Tune on different seeds from the ones you compare on, or the winner has seen the exam.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from dataclasses import asdict
from pathlib import Path

from .jumping import JumpConfig, policy_size


def score(success: dict) -> float:
    """Higher is better: class separation, plus the graded order, minus a failed reversal test."""
    spread = success["same_artist_same_genre"] - success["other_artist_other_genre"]
    order = 1.0 if (success["same_artist_same_genre"] > success["same_artist_other_genre"]
                    > success["other_artist_same_genre"] > success["other_artist_other_genre"]) else 0.0
    rev_pen = max(0.0, success["reversed_self"] - success["other_artist_same_genre"])
    return spread + 0.25 * order - rev_pen


def load_rupuu(path: str):
    sys.path.insert(0, str(Path(path).resolve()))
    from tools.factory_boost import Evolution, Gene, evolve  # type: ignore
    return Evolution, Gene, evolve


def genes(Gene):
    return [Gene("p_act", 0.005, 0.5, log=True), Gene("alpha", 0.05, 0.9),
            Gene("p_grad", 0.005, 0.5, log=True), Gene("beta", 0.05, 0.9),
            Gene("p_weight", 0.001, 0.2, log=True), Gene("gamma", 0.05, 0.9),
            Gene("k_frac", 0.02, 0.3), Gene("mix_active", 0.0, 1.0), Gene("policy", -2.0, 2.0, size=policy_size())]


def to_config(g: dict, seed: int) -> JumpConfig:
    d = dict(g)
    d["policy"] = list(d["policy"])
    return JumpConfig(enabled=True, seed=seed, mode="combo", **d)


def run_once(cfg: JumpConfig, train_args: list[str], out: Path, seed: int) -> dict:
    from . import train
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "jump.json"
    cfg.save(cfg_path)
    rec = train.main(train_args + ["--out", str(out / "run"), "--seed", str(seed), "--jump-config", str(cfg_path)])
    return rec["success"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rupuu", required=True, help="path to a noidier/rupuu checkout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-args", required=True, help="quoted train.py arguments (not --out/--seed/--jump*)")
    ap.add_argument("--population", type=int, default=8)
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--tune-seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    Evolution, Gene, evolve = load_rupuu(a.rupuu)
    out = Path(a.out)
    targs = shlex.split(a.train_args)

    def fitness(g: dict) -> float:
        tag = hashlib.sha1(json.dumps(g, sort_keys=True).encode()).hexdigest()[:10]
        s = run_once(to_config(g, a.tune_seed), targs, out / "candidates" / tag, a.tune_seed)
        return score(s)

    default = asdict(JumpConfig())
    seed_genome = {k: default[k] for k in ("p_act", "alpha", "p_grad", "beta", "p_weight", "gamma", "k_frac", "mix_active")}
    seed_genome["policy"] = [0.0] * policy_size()  # all-zero policy = every multiplier 1.0
    res = evolve(genes(Gene), fitness, Evolution(a.population, a.generations, seed=a.tune_seed, workers=a.workers),
                 state_path=str(out / "state.json") if out.mkdir(parents=True, exist_ok=True) is None else None,
                 seed_genomes=[seed_genome],
                 on_generation=lambda i, h: print(f"gen {i}: best {h[-1]['best']:+.4f} mean {h[-1]['mean']:+.4f}", flush=True))
    best = to_config(res["best"], 0)
    best.save(out / "best.json")
    (out / "result.json").write_text(json.dumps({k: res[k] for k in ("best_fitness", "evaluations", "history")}, indent=1))
    print(f"best fitness {res['best_fitness']:+.4f} after {res['evaluations']} runs -> {out / 'best.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
