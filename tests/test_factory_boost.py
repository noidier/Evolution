"""Tests for tools/factory_boost (stdlib only; run: python3 tests/test_factory_boost.py -v)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from factory_boost import Evolution, Gene, evolve, mlp_forward, mlp_size  # noqa: E402


def sphere(g):  # optimum 0 at x=0.3, y=-0.2
    return -((g["x"] - 0.3) ** 2 + (g["y"] + 0.2) ** 2)


GENES = [Gene("x", -1, 1), Gene("y", -1, 1)]


class Boost(unittest.TestCase):
    def test_finds_optimum(self):
        r = evolve(GENES, sphere, Evolution(population=16, generations=20, seed=1))
        self.assertGreater(r["best_fitness"], -0.01)

    def test_deterministic(self):
        a = evolve(GENES, sphere, Evolution(population=8, generations=4, seed=5))
        b = evolve(GENES, sphere, Evolution(population=8, generations=4, seed=5))
        self.assertEqual(a["best"], b["best"])

    def test_seed_genome_is_never_beaten_by_worse(self):
        r = evolve(GENES, sphere, Evolution(population=6, generations=3, seed=2),
                   seed_genomes=[{"x": 0.3, "y": -0.2}])
        self.assertAlmostEqual(r["best_fitness"], 0.0, places=9)

    def test_bounds_and_log_and_vector_genes(self):
        genes = [Gene("lr", 1e-4, 1e-1, log=True), Gene("w", -1, 1, size=3)]
        seen = []
        evolve(genes, lambda g: seen.append(g) or 0.0, Evolution(population=6, generations=3))
        for g in seen:
            self.assertTrue(1e-4 <= g["lr"] <= 1e-1)
            self.assertEqual(len(g["w"]), 3)
            self.assertTrue(all(-1 <= t <= 1 for t in g["w"]))

    def test_resume_matches_straight_run(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.json")
            evolve(GENES, sphere, Evolution(population=8, generations=2, seed=3), p)
            # raise the generation target on the same state file: it continues from gen 2
            resumed = evolve(GENES, sphere, Evolution(population=8, generations=5, seed=3), p)
        straight = evolve(GENES, sphere, Evolution(population=8, generations=5, seed=3))
        self.assertEqual(resumed["best"], straight["best"])

    def test_mlp_shapes_and_range(self):
        n = mlp_size(3, 4, 2)
        out = mlp_forward([0.1] * n, [1.0, 0.0, -1.0], 4, 2)
        self.assertEqual(len(out), 2)
        self.assertTrue(all(-1 <= o <= 1 for o in out))

    def test_evolves_network_weights(self):  # neuroevolution: learn XOR-ish sign function
        n = mlp_size(2, 3, 1)
        data = [([a, b], 1.0 if a * b > 0 else -1.0) for a in (-1, 1) for b in (-1, 1)]
        fit = lambda g: -sum((mlp_forward(g["w"], x, 3, 1)[0] - y) ** 2 for x, y in data)
        r = evolve([Gene("w", -3, 3, size=n)], fit, Evolution(population=30, generations=40, seed=0, sigma0=0.3))
        self.assertGreater(r["best_fitness"], -1.0)

    def test_cli_command_fitness(self):
        from factory_boost.genetic import command_fitness
        f = command_fitness("python3 -c \"import json,sys;g=json.load(sys.stdin);print(-abs(g['x']))\"")
        self.assertEqual(f({"x": 2.0}), -2.0)


if __name__ == "__main__":
    unittest.main()
