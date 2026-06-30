"""Training hyperparameters and output paths (portable, no Colab paths)."""
from pathlib import Path

# All run artifacts live under <repo>/outputs (git-ignored)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR = str(OUTPUT_DIR / "checkpoints")
MLFLOW_URI     = str(OUTPUT_DIR / "mlruns")

TOTAL_TIMESTEPS = 500_000      # training steps per algorithm
EVAL_INTERVAL   = 25_000       # evaluate every N steps
N_EVAL_EPISODES = 5

# IPPO (Independent PPO, one shared policy)
PPO_CONFIG = {
    "lr": 3e-4,
    "gamma": 0.99,
    "lambda": 0.95,
    "clip_param": 0.2,
    "entropy_coeff": 0.01,
    "vf_loss_coeff": 0.5,
    "num_sgd_iter": 10,
    "sgd_minibatch_size": 256,
    "train_batch_size": 4096,
    "num_rollout_workers": 2,
    "rollout_fragment_length": 200,
    "model": {"fcnet_hiddens": [256, 256], "fcnet_activation": "relu"},
}

# QMIX (shared value, monotonic mixing network)
QMIX_CONFIG = {
    "lr": 5e-4,
    "gamma": 0.99,
    "train_batch_size": 32,
    "target_network_update_freq": 500,
    "exploration_config": {
        "type": "EpsilonGreedy",
        "initial_epsilon": 1.0,
        "final_epsilon": 0.05,
        "epsilon_timesteps": 200_000,
    },
    "mixer": "qmix",
    "mixing_embed_dim": 32,
    "replay_buffer_config": {"type": "ReplayBuffer", "capacity": 50_000},
    "num_rollout_workers": 1,
    "rollout_fragment_length": 200,
    "model": {"fcnet_hiddens": [256, 256], "fcnet_activation": "relu"},
}
