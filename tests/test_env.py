"""Unit tests for WarehouseEnv (refactored from the notebook's test cell)."""
import numpy as np
import pytest
from warehouse_marl import WarehouseEnv, CFG
from warehouse_marl.entities import Action


@pytest.fixture
def env():
    e = WarehouseEnv(CFG)
    e.reset(seed=42)
    return e


def test_agent_count(env):
    assert len(env.agents) == CFG.n_agents == 8


def test_obs_shape_and_bounds(env):
    a = env.possible_agents[0]
    obs = env.observe(a)
    expected = 25 + 2 + 1 + 1 + 2 + (CFG.n_agents - 1) * 2 + 1
    assert obs.shape[0] == expected
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)


def test_robots_inside_grid_no_overlap(env):
    positions = [tuple(r.pos) for r in env._robots.values()]
    assert all(0 <= p[0] < CFG.grid_size and 0 <= p[1] < CFG.grid_size for p in positions)
    assert len(positions) == len(set(positions))


def test_initial_orders_present(env):
    assert len(env._orders) > 0


def test_random_rollout_no_crash():
    env = WarehouseEnv(CFG)
    env.reset(seed=0)
    for _ in range(10 * CFG.n_agents):
        if not env.agents:
            break
        ag = env.agent_selection
        env.step(env.action_space(ag).sample())


def test_metrics_available(env):
    m = env.get_metrics()
    for k in ("throughput", "task_completion_rate", "zone_balance_score"):
        assert k in m
