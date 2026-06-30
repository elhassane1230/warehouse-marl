# Warehouse MARL — Multi-Agent RL for Warehouse Robot Coordination

A multi-agent reinforcement learning system where **8 robots** learn to cooperate
in a 20×20 warehouse: picking items from storage, consolidating orders, delivering
to dispatch, and managing their batteries — all while avoiding collisions and
deadlocks. Two algorithms are trained and compared: **IPPO** (Independent PPO, via
Ray RLlib) and **QMIX** (implemented from scratch in PyTorch).

![Python](https://img.shields.io/badge/python-3.9+-blue)
![RL](https://img.shields.io/badge/RL-PettingZoo%20%7C%20RLlib%20%7C%20PyTorch-orange)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Highlights

- A custom **PettingZoo AEC environment** (`WarehouseEnv`) with a full observation
  design: local 5×5 view, battery, carried items, direction to nearest target,
  relative positions of other robots, and pending-order pressure (46-dim vector).
- **Two algorithms**: IPPO through Ray RLlib, and a **from-scratch QMIX** (per-agent
  Q-networks + a monotonic mixing network + replay buffer).
- **Baselines** (random, greedy) for honest comparison.
- **Ablation study**, **MLflow tracking**, **unit tests**, and visualizations
  (static map, episode snapshots, training curves, trajectory heatmaps).
- Centralized configuration via a single dataclass; global seed for reproducibility.

## The environment

| Element | Description |
|---|---|
| Grid | 20×20 with storage, picking, dispatch, and charging zones |
| Agents | 8 robots acting turn-by-turn (AEC), each with battery and carry capacity |
| Actions | up / down / left / right / stay / pick / drop |
| Rewards | + pick, deliver, complete order, cooperative bonus; − collision, deadlock, step cost, low battery |
| Episode | up to 500 steps; orders spawn stochastically over time |

Metrics reported: throughput, task-completion rate, total distance, deliveries,
collisions, average battery, and a zone-balance score.

## Project structure

```
warehouse-marl/
├── warehouse_marl/
│   ├── config.py          # WarehouseConfig dataclass + global seed
│   ├── entities.py        # Cell, Action, Order, RobotState
│   ├── mapgen.py          # static warehouse map
│   ├── env.py             # WarehouseEnv (PettingZoo AEC)
│   ├── wrappers.py        # Ray RLlib multi-agent wrappers
│   ├── baselines.py       # random / greedy policies + comparison
│   ├── evaluation.py      # policy evaluation (RLlib)
│   ├── tracking.py        # MLflow experiment tracker
│   ├── hyperparams.py     # training constants + output paths
│   ├── ablation.py        # ablation study + final report
│   ├── viz.py             # plots: map, snapshots, curves, heatmaps
│   └── training/
│       ├── ppo.py         # IPPO (Ray RLlib)
│       └── qmix.py        # QMIX (PyTorch from scratch)
├── scripts/train.py       # CLI entry point
├── notebooks/
│   └── walkthrough_complet.ipynb   # full end-to-end notebook
├── tests/test_env.py
├── requirements.txt
├── pyproject.toml
├── docs/known-issues.md
└── LICENSE
```

## Installation

```bash
git clone <your-repo-url>
cd warehouse-marl
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
```

Ray RLlib is pinned to **2.9.3**. See [`docs/known-issues.md`](docs/known-issues.md)
for notes on Ray versions.

## Quick start

```python
from warehouse_marl import WarehouseEnv, CFG

env = WarehouseEnv(CFG)
obs, info = env.reset(seed=42)
while env.agents:
    agent = env.agent_selection
    env.step(env.action_space(agent).sample())
print(env.get_metrics())
```

Run the baselines:

```python
from warehouse_marl.env import WarehouseEnv
from warehouse_marl.baselines import run_episode
m, _ = run_episode(WarehouseEnv(CFG, render_mode="rgb_array"), policy="greedy")
```

## Training

```bash
python -m scripts.train --algo ppo                 # IPPO only
python -m scripts.train --algo qmix                # QMIX only
python -m scripts.train --algo both --num-gpus 1   # both, with a GPU
```

Training metrics are logged to MLflow (`outputs/mlruns`). Launch the UI with:

```bash
mlflow ui --backend-store-uri outputs/mlruns
```

## Tests

```bash
pytest -q
```

The environment tests (agent count, observation shape/bounds, no robot overlap,
rollout stability, metrics) all pass.

## Results

### The environment

The static 20×20 warehouse layout — storage shelves, picking and dispatch zones,
and charging stations:

![Warehouse map](docs/images/warehouse_map.png)

A snapshot of an episode in progress, with robots (red) moving through the grid:

![Episode snapshot](docs/images/episode_snapshot.png)

### Baselines

Random vs. greedy heuristic across eight metrics (throughput, task-completion rate,
collisions, distance, battery, zone balance, orders completed, cumulative reward):

![Random vs greedy](docs/images/comparison_random_vs_greedy.png)

### Learned policies — IPPO vs. QMIX

Training curves over time (reward, throughput, task-completion rate) for both
algorithms, plus the ablation comparison:

![Training & ablation curves](docs/images/ablation_curves.png)

Where the robots spend their time — trajectory heatmaps reveal how each algorithm
distributes work across the warehouse:

![Trajectory heatmaps](docs/images/trajectory_heatmaps.png)



## License

Released under the [MIT License](LICENSE).
