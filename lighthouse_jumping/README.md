# Jumping variants for noidier/Lighthouse (snapshot)

Reference copies of the files that live in Lighthouse's `lighthouse/` folder on its branches
`claude/project-thread-izhz73` (hot to cold), `claude/jump-active-active` and `claude/jump-combo`.
This folder holds the combo version, which also contains the other two as `mode` values.

* `jumping.py`: the perturbation. Modes `cold` (teleport most-used channels into least-used),
  `active` (between two busy channels), `combo` (mix, chance `mix_active`). Forward, gradient and
  weight jumps. Not quantum computing; "pseudo quantum entanglement" is a metaphor.
* `tune_jumping.py`: runs `factory_boost` (the genetic tuner in this repo) over a JumpConfig
  plus an evolved 3-4-3 policy network.
* `configs/`: the three untuned configs. `tests/`: unit tests (need PyTorch and Lighthouse).

No trained model weights or checkpoints are in this repository, by design.
