"""QMIX implemented from scratch in PyTorch (agent nets + monotonic mixer)."""
from ..config import CFG, SEED
from ..entities import N_ACTIONS
from ..env import WarehouseEnv
from ..hyperparams import TOTAL_TIMESTEPS, EVAL_INTERVAL, QMIX_CONFIG

# ══════════════════════════════════════════════════════════════
#  QMIX — IMPLÉMENTATION PYTORCH NATIVE
#  (ray.rllib.algorithms.qmix supprimé en RLlib 2.x)
#
#  Architecture fidèle au papier Rashid et al. 2018 :
#    · Agent networks  : DQN par robot (obs_i → Q_i(a))
#    · Mixing network  : Q_tot = f(Q_1,...,Q_n, état global)
#      avec contrainte monotonique (poids positifs via abs())
#    · Replay buffer   : 50k transitions (s,a,r,s',done)
#    · ε-greedy décroissant 1.0→0.05 sur 200k steps
# ══════════════════════════════════════════════════════════════

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import random as pyrandom

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device QMIX : {device}")

# ─────────────────────────────────────────
#  1. Agent Network (DQN par robot)
# ─────────────────────────────────────────
class AgentNetwork(nn.Module):
    def __init__(self, obs_size, n_actions, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
    def forward(self, obs):
        return self.net(obs)

# ─────────────────────────────────────────
#  2. Mixing Network (monotonic)
# ─────────────────────────────────────────
class MixingNetwork(nn.Module):
    def __init__(self, n_agents, state_size, embed_dim=32):
        super().__init__()
        self.n_agents  = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1  = nn.Sequential(nn.Linear(state_size, embed_dim), nn.ReLU(),
                                        nn.Linear(embed_dim, n_agents * embed_dim))
        self.hyper_w2  = nn.Sequential(nn.Linear(state_size, embed_dim), nn.ReLU(),
                                        nn.Linear(embed_dim, embed_dim))
        self.hyper_b1  = nn.Linear(state_size, embed_dim)
        self.hyper_b2  = nn.Sequential(nn.Linear(state_size, embed_dim), nn.ReLU(),
                                        nn.Linear(embed_dim, 1))

    def forward(self, q_values, states):
        B = q_values.size(0)
        q = q_values.unsqueeze(2)
        w1 = torch.abs(self.hyper_w1(states)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(states).unsqueeze(1)
        h  = F.elu(torch.bmm(q.transpose(1, 2), w1) + b1)
        w2 = torch.abs(self.hyper_w2(states)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(states).unsqueeze(1)
        return (torch.bmm(h, w2) + b2).squeeze(-1)  # (B, 1)

# ─────────────────────────────────────────
#  3. Replay Buffer
# ─────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buf = deque(maxlen=capacity)

    def push(self, obs, actions, rewards, next_obs, dones, state, next_state):
        self.buf.append((obs, actions, rewards, next_obs, dones, state, next_state))

    def sample(self, batch_size):
        batch = pyrandom.sample(self.buf, batch_size)
        obs, actions, rewards, next_obs, dones, states, next_states = zip(*batch)
        to = lambda x: torch.FloatTensor(np.array(x)).to(device)
        return (to(obs), torch.LongTensor(np.array(actions)).to(device),
                to(rewards), to(next_obs), to(dones), to(states), to(next_states))

    def __len__(self):
        return len(self.buf)

# ─────────────────────────────────────────
#  4. État global (pour le Mixing Network)
# ─────────────────────────────────────────
def get_global_state(env):
    parts = []
    G = env.cfg.grid_size
    for robot in env._robots.values():
        parts.extend([robot.pos[0]/(G-1), robot.pos[1]/(G-1),
                      robot.battery/env.cfg.battery_max,
                      len(robot.carrying)/env.cfg.max_carry])
    parts.append(len(env._orders)/env.cfg.max_orders)
    return np.array(parts, dtype=np.float32)

STATE_SIZE = CFG.n_agents * 4 + 1

# ─────────────────────────────────────────
#  5. QMIXTrainer
# ─────────────────────────────────────────
class QMIXTrainer:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        n        = cfg.n_agents
        obs_size = 25 + 2 + 1 + 1 + 2 + (n-1)*2 + 1

        self.agents     = nn.ModuleList([AgentNetwork(obs_size, N_ACTIONS) for _ in range(n)]).to(device)
        self.agents_tgt = nn.ModuleList([AgentNetwork(obs_size, N_ACTIONS) for _ in range(n)]).to(device)
        self.mixer      = MixingNetwork(n, STATE_SIZE, QMIX_CONFIG["mixing_embed_dim"]).to(device)
        self.mixer_tgt  = MixingNetwork(n, STATE_SIZE, QMIX_CONFIG["mixing_embed_dim"]).to(device)
        self._sync_targets()

        params = list(self.agents.parameters()) + list(self.mixer.parameters())
        self.optimizer   = optim.Adam(params, lr=QMIX_CONFIG["lr"])
        self.buffer      = ReplayBuffer(QMIX_CONFIG["replay_buffer_config"]["capacity"])
        self.gamma       = QMIX_CONFIG["gamma"]
        self.batch_size  = QMIX_CONFIG["train_batch_size"]
        self.target_freq = QMIX_CONFIG["target_network_update_freq"]
        ec               = QMIX_CONFIG["exploration_config"]
        self.eps_start   = ec["initial_epsilon"]
        self.eps_end     = ec["final_epsilon"]
        self.eps_steps   = ec["epsilon_timesteps"]
        self.total_steps = 0
        self.train_steps = 0

    def _sync_targets(self):
        for src, tgt in zip(self.agents, self.agents_tgt):
            tgt.load_state_dict(src.state_dict())
        self.mixer_tgt.load_state_dict(self.mixer.state_dict())

    @property
    def epsilon(self):
        frac = min(self.total_steps / self.eps_steps, 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_actions(self, obs_dict, explore=True):
        actions = {}
        eps = self.epsilon if explore else 0.0
        with torch.no_grad():
            for i, (aid, obs) in enumerate(obs_dict.items()):
                if explore and np.random.random() < eps:
                    actions[aid] = np.random.randint(N_ACTIONS)
                else:
                    t = torch.FloatTensor(obs).unsqueeze(0).to(device)
                    actions[aid] = self.agents[i](t).argmax(dim=1).item()
        return actions

    def push(self, obs, actions, rewards, next_obs, dones, state, next_state):
        agents = [f"robot_{i}" for i in range(self.cfg.n_agents)]
        obs_arr  = np.stack([obs.get(a, np.zeros(self.agents[0].net[0].in_features)) for a in agents])
        act_arr  = np.array([actions.get(a, 0)   for a in agents])
        rew_arr  = np.array([rewards.get(a, 0.0) for a in agents])
        nxt_arr  = np.stack([next_obs.get(a, np.zeros(self.agents[0].net[0].in_features)) for a in agents])
        done_arr = np.array([float(dones.get(a, False)) for a in agents])
        self.buffer.push(obs_arr, act_arr, rew_arr, nxt_arr, done_arr, state, next_state)
        self.total_steps += 1

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return 0.0
        obs, actions, rewards, next_obs, dones, states, next_states = self.buffer.sample(self.batch_size)
        B, n, _ = obs.shape

        q_list = []
        for i in range(n):
            q_all = self.agents[i](obs[:, i, :])
            q_list.append(q_all.gather(1, actions[:, i].unsqueeze(1)))
        q_current = torch.cat(q_list, dim=1)  # (B, n)

        with torch.no_grad():
            q_next_list = []
            for i in range(n):
                q_next_list.append(self.agents_tgt[i](next_obs[:, i, :]).max(dim=1)[0].unsqueeze(1))
            q_next = torch.cat(q_next_list, dim=1)

        q_tot      = self.mixer(q_current, states)
        q_tot_next = self.mixer_tgt(q_next, next_states)
        r_global   = rewards.sum(dim=1, keepdim=True)
        done_global= dones.max(dim=1)[0].unsqueeze(1)
        target     = r_global + self.gamma * q_tot_next * (1 - done_global)

        loss = F.mse_loss(q_tot, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.agents.parameters()) + list(self.mixer.parameters()), 10.0)
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_freq == 0:
            self._sync_targets()
        return loss.item()

    def save(self, path):
        import os; os.makedirs(path, exist_ok=True)
        torch.save({"agents": self.agents.state_dict(),
                    "mixer": self.mixer.state_dict(),
                    "total_steps": self.total_steps},
                   os.path.join(path, "qmix_checkpoint.pt"))
        print(f"  ✅ QMIX checkpoint : {path}")

    def compute_single_action(self, obs, policy_id=None, explore=False):
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            return self.agents[0](t).argmax(dim=1).item()

# ─────────────────────────────────────────
#  6. Boucle d'entraînement QMIX
# ─────────────────────────────────────────
def evaluate_policy_qmix(trainer, n_episodes=5, cfg=CFG):
    all_metrics = defaultdict(list)
    for ep in range(n_episodes):
        env = WarehouseEnv(cfg)
        obs, _ = env.reset(seed=SEED + ep)
        while env.agents:
            agent = env.agent_selection
            if env.terminations.get(agent) or env.truncations.get(agent):
                env.step(None); continue
            i = int(agent.split("_")[1])
            with torch.no_grad():
                t = torch.FloatTensor(obs[agent]).unsqueeze(0).to(device)
                action = trainer.agents[i](t).argmax(dim=1).item()
            env.step(action)
            obs[agent] = env.observe(agent)
        for k, v in env.get_metrics().items():
            all_metrics[k].append(v)
    return {k: float(np.mean(v)) for k, v in all_metrics.items()}


def train_qmix(total_timesteps=TOTAL_TIMESTEPS, eval_interval=EVAL_INTERVAL, train_every=4):
    print("╔══════════════════════════════════════════════╗")
    print("║  ENTRAÎNEMENT QMIX (PyTorch natif)           ║")
    print(f"║  Budget : {total_timesteps:,} steps                   ║")
    print(f"║  Device : {device}                            ║")
    print("╚══════════════════════════════════════════════╝")

    trainer         = QMIXTrainer(CFG)
    tracker         = MLflowTracker("QMIX", QMIX_CONFIG)
    results_history = []
    last_eval_step  = 0
    episode_rewards = []
    losses          = []
    global_step     = 0
    episode         = 0

    while global_step < total_timesteps:
        env   = WarehouseEnv(CFG)
        obs, _= env.reset(seed=episode)
        state = get_global_state(env)
        ep_reward = 0.0
        episode  += 1

        while env.agents and global_step < total_timesteps:
            active_obs = {a: obs[a] for a in env.agents
                          if not env.terminations.get(a) and not env.truncations.get(a)}
            if not active_obs:
                break

            actions_all = trainer.select_actions(active_obs, explore=True)
            next_obs_d, rewards_d, terms_d, truncs_d = {}, {}, {}, {}

            # AEC : un agent à la fois
            current_agent = env.agent_selection
            if env.terminations.get(current_agent) or env.truncations.get(current_agent):
                env.step(None)
            else:
                action = actions_all.get(current_agent, env.action_space(current_agent).sample())
                env.step(action)
                next_obs_d[current_agent] = env.observe(current_agent)
                rewards_d[current_agent]  = env.rewards.get(current_agent, 0.0)
                terms_d[current_agent]    = env.terminations.get(current_agent, False)
                truncs_d[current_agent]   = env.truncations.get(current_agent, False)
                ep_reward    += rewards_d[current_agent]
                global_step  += 1

                if global_step % train_every == 0:
                    loss = trainer.train_step()
                    if loss > 0: losses.append(loss)

            if next_obs_d:
                next_state = get_global_state(env)
                trainer.push(obs, actions_all, rewards_d, next_obs_d, terms_d, state, next_state)
                state = next_state
            obs = {a: env.observe(a) for a in env.agents} if env.agents else {}

            if global_step - last_eval_step >= eval_interval:
                eval_m = evaluate_policy_qmix(trainer, n_episodes=N_EVAL_EPISODES)
                tracker.log({f"qmix/eval_{k}": v for k, v in eval_m.items()}, step=global_step)
                tracker.log({
                    "qmix/epsilon":     trainer.epsilon,
                    "qmix/buffer_size": len(trainer.buffer),
                    "qmix/mean_loss":   float(np.mean(losses[-100:])) if losses else 0.0,
                }, step=global_step)
                results_history.append({"step": global_step, **eval_m})
                last_eval_step = global_step
                print(f"  ↳ [{global_step:>7,}/{total_timesteps:,}] "
                      f"ε={trainer.epsilon:.3f} | "
                      f"throughput={eval_m['throughput']:.3f} | "
                      f"TCR={eval_m['task_completion_rate']:.3f} | "
                      f"loss={np.mean(losses[-50:]) if losses else 0.:.4f}")

        episode_rewards.append(ep_reward)
        if episode % 20 == 0:
            tracker.log({
                "qmix/episode_reward": float(np.mean(episode_rewards[-20:])),
                "qmix/epsilon":        trainer.epsilon,
            }, step=global_step)

    trainer.save(os.path.join(CHECKPOINT_DIR, "qmix_final"))
    final_eval = evaluate_policy_qmix(trainer, n_episodes=10)
    tracker.end(final_eval)
    print("\n  QMIX — Résultats finaux :")
    for k, v in final_eval.items():
        print(f"    {k:30s} : {v:.4f}")
    return trainer, results_history, tracker
