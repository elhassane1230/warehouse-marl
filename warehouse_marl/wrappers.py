"""Ray RLlib multi-agent wrappers around the AEC environment."""
import numpy as np
from collections import defaultdict
from gymnasium import spaces
import ray
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from .config import CFG, WarehouseConfig
from .entities import N_ACTIONS
from .env import WarehouseEnv

import ray
from ray.rllib.env.multi_agent_env import MultiAgentEnv

class WarehouseParallelEnv:
    """Convertit WarehouseEnv AEC en interface parallele."""
    def __init__(self, cfg=None):
        self.cfg = cfg if isinstance(cfg, WarehouseConfig) else CFG
        self._make_env()

    def _make_env(self):
        self._env = WarehouseEnv(self.cfg)
        self.possible_agents = self._env.possible_agents[:]
        n = self.cfg.n_agents
        obs_size = 25 + 2 + 1 + 1 + 2 + (n-1)*2 + 1
        self._obs_space = spaces.Box(low=-1., high=1., shape=(obs_size,), dtype=np.float32)
        self._act_space = spaces.Discrete(N_ACTIONS)

    def reset(self, seed=None, options=None):
        self._make_env()
        obs, infos = self._env.reset(seed=seed)
        self.agents = self._env.agents[:]
        return obs, infos

    def step(self, action_dict):
        obs_out, rew_out, term_out, trunc_out, info_out = {}, {}, {}, {}, {}
        cum_rew = defaultdict(float)
        agents_snap = self._env.agents[:]
        for _ in range(len(agents_snap)):
            if not self._env.agents:
                break
            agent = self._env.agent_selection
            if self._env.terminations.get(agent) or self._env.truncations.get(agent):
                self._env.step(None)
                continue
            action = action_dict.get(agent, self._env.action_space(agent).sample())
            self._env.step(action)
            cum_rew[agent] += self._env.rewards.get(agent, 0.0)
        self.agents = self._env.agents[:]
        all_done = len(self.agents) == 0
        for agent in agents_snap:
            obs_out[agent]   = self._env.observe(agent)
            rew_out[agent]   = cum_rew.get(agent, 0.0)
            term_out[agent]  = self._env.terminations.get(agent, True)
            trunc_out[agent] = self._env.truncations.get(agent, True)
            info_out[agent]  = self._env._get_info(agent)
        term_out["__all__"]  = all_done
        trunc_out["__all__"] = all_done
        return obs_out, rew_out, term_out, trunc_out, info_out

    def get_metrics(self):
        return self._env.get_metrics()


class WarehouseRLlibEnv(MultiAgentEnv):
    """
    Wrapper Ray RLlib compatible 2.x et 2.55+.
    Ray 2.55 attend observation_space / action_space
    sous forme de dict {agent_id: space}.
    """
    def __init__(self, env_config=None):
        if env_config is None:
            cfg = CFG
        elif isinstance(env_config, WarehouseConfig):
            cfg = env_config
        elif hasattr(env_config, "get"):
            cfg = env_config.get("cfg", CFG)
        else:
            cfg = CFG

        self._penv = WarehouseParallelEnv(cfg)
        agents = self._penv.possible_agents

        # Ray 2.55 : ces attributs doivent etre des DICTS {agent_id: space}
        self.observation_space = {a: self._penv._obs_space for a in agents}
        self.action_space      = {a: self._penv._act_space for a in agents}

        # _agent_ids requis par MultiAgentEnv
        self._agent_ids = set(agents)

        super().__init__()

    # Ray 2.55 appelle ces méthodes sur l'env pour vérifier les espaces
    def get_observation_space(self, agent_id):
        return self._penv._obs_space

    def get_action_space(self, agent_id):
        return self._penv._act_space

    def reset(self, *, seed=None, options=None):
        return self._penv.reset(seed=seed)

    def step(self, action_dict):
        return self._penv.step(action_dict)

    def get_metrics(self):
        return self._penv.get_metrics()
