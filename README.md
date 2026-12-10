# Evolution

Genetic tuning tools.

* `factory_boost/`: dependency-free genetic tuner (also evolves small neural-network weights).
  Tests: `python3 tests/test_factory_boost.py -v`. The same tool is in `noidier/rupuu` as `tools/factory_boost`.
* `lighthouse_jumping/`: the "jumping" training perturbation (three modes) and its tuner driver,
  for `noidier/Lighthouse`.
* `results/RESULTS.md`: what the experiment found.

No model weights or checkpoints are stored here.
