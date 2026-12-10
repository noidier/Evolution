# Does jumping help? Control-data results (2026-12-10)

Setup: Lighthouse synthetic control set (240 tracks, 10 s, 4 genres, 40 artists), width-8 model on
CPU, 1 s clips, 8 artists per batch. Baseline pre-trained 4,000 steps; then each arm continued
for 1,000 steps from the same checkpoint (seeds 0 and 1). Lower matching loss is better.

| arm | match loss, mean steps 4000-5000 (seed 0 / seed 1) | recon (s0 / s1) |
|---|---|---|
| baseline | 2.501 / 2.496 | 0.199 / 0.180 |
| jump hot to cold | 2.523 / 2.507 | 0.209 / 0.192 |
| jump active to active | 2.561 / 2.565 | 0.223 / 0.202 |
| jump combo (mix 0.5) | 2.546 / 2.536 | 0.216 / 0.208 |

**Verdict: no benefit at this scale.** Every jumping arm is slightly worse than baseline on both
seeds. None of the arms passes the graded-order success test; the model is tiny and short-trained.
The differences are small and from two seeds, so they show "no help seen", not "harmful". The
genetic tuning run was not done: at this scale it would fit noise. A GPU-scale run is needed.
