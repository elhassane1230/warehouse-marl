# Notes & known limitations

## Ray / RLlib version
The training code was written against **Ray RLlib 2.9.3** (pinned in
`requirements.txt` and `pyproject.toml`). Some helpers in `evaluation.py` and the
RLlib wrapper in `wrappers.py` contain compatibility branches written for the
newer RLlib API stack (Ray 2.5x: `get_module()` / `forward_inference()`,
dict-shaped `observation_space`/`action_space`). If you upgrade Ray, re-test the
IPPO path end-to-end and keep a single API style. The QMIX implementation is pure
PyTorch and does not depend on the RLlib API stack.

## Reproducibility
A global seed (42) is set in `warehouse_marl/config.py`. RLlib training also has
its own sources of nondeterminism (parallel workers); set `seed` in the PPO
config and reduce `num_rollout_workers` for fully reproducible runs.

## Greedy baseline
The greedy heuristic is intentionally simple (move toward nearest item, drop in
picking zone, recharge when low). It is a sanity baseline, not a strong policy.
