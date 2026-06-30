"""Policy evaluation utilities (PPO / RLlib)."""
import numpy as np
from collections import defaultdict
import torch as _torch
from .config import CFG, SEED
from .env import WarehouseEnv

import torch as _torch

def evaluate_policy(trainer, algo="ppo", n_episodes=5, cfg=CFG):
    """
    Evaluate a trained policy — compatible Ray 2.55.
    Utilise get_module() + forward_inference().
    """
    try:
        rl_module  = trainer.get_module("shared_policy")
        use_module = True
    except Exception as _e:
        print(f"  get_module indisponible ({_e}), fallback aleatoire")
        rl_module  = None
        use_module = False

    all_metrics = defaultdict(list)

    for ep in range(n_episodes):
        env = WarehouseEnv(cfg)
        obs, _ = env.reset(seed=SEED + ep)

        while env.agents:
            agent = env.agent_selection
            if env.terminations.get(agent) or env.truncations.get(agent):
                env.step(None)
                continue

            if use_module and rl_module is not None:
                obs_t = _torch.FloatTensor(obs[agent]).unsqueeze(0)
                with _torch.no_grad():
                    out = rl_module.forward_inference({"obs": obs_t})
                # Ray 2.55 renvoie action_dist_inputs (logits)
                if "actions" in out:
                    action = int(out["actions"].squeeze().item())
                else:
                    logits = (out.get("action_dist_inputs")
                           or out.get("action_logits")
                           or out.get("logits"))
                    if logits is not None:
                        action = int(logits.squeeze().argmax().item())
                    else:
                        action = env.action_space(agent).sample()
            else:
                action = env.action_space(agent).sample()

            env.step(action)
            obs[agent] = env.observe(agent)

        for k, v in env.get_metrics().items():
            all_metrics[k].append(v)

    return {k: float(np.mean(v)) for k, v in all_metrics.items()}
