# factory_boost: factory authoring boost-tool

A genetic tuner that sits next to Rupuu's code factories. A factory (a Rupuu spec plus a
plugin that turns templates into code) has knobs: limits, template parameters, or, for a
generated training script, learning rates and perturbation rates. `factory_boost` searches
those knobs with a genetic algorithm, scoring each candidate with whatever fitness you supply.

* **Standard library only**, like the rest of Rupuu. No language-specific logic.
* A **genome** is a set of named genes (`Gene(name, lo, hi, size=1, log=False)`). A gene with
  `size > 1` is a vector, so a small neural network's weights can be evolved too
  (`mlp_size` / `mlp_forward`): that is neuroevolution, a "genetic neural network".
* The fitness is a Python callable, or an external command that reads the genome as JSON on
  stdin and prints a number (higher is better), so generated Rust, Lua, Python or a PyTorch
  run can be scored the same way.
* Elitism, tournament selection, uniform crossover, Gaussian mutation with a shrinking step,
  seed genomes (so the hand-tuned defaults can never be beaten by chance), a result cache,
  thread-parallel scoring, and a state file rewritten each generation so a cut-off run resumes.

```
python3 -m factory_boost.genetic --genes genes.json --cmd "python3 score.py" \
    --population 12 --generations 8 --state run.json --workers 4 --out best.json
```

First consumer: `noidier/Lighthouse` tunes its "jumping" training perturbation with it
(`python -m lighthouse.tune_jumping --rupuu <rupuu checkout>`). Rupuu carries the same tool under `tools/factory_boost`.

Tests: `python3 tests/test_factory_boost.py -v`.
