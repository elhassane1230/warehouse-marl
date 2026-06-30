"""IPPO (Independent PPO) training via Ray RLlib."""
from ..config import CFG, SEED
from ..env import WarehouseEnv
from ..wrappers import WarehouseRLlibEnv
from ..hyperparams import TOTAL_TIMESTEPS, EVAL_INTERVAL, PPO_CONFIG, CHECKPOINT_DIR
from ..tracking import MLflowTracker
from ..evaluation import evaluate_policy

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import PolicySpec
import os, ray, inspect

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
print(f"Ray {ray.__version__}")

def _sig(method):
    return set(inspect.signature(method).parameters.keys())

def make_ppo_trainer(cfg=CFG):
    _env_tmp  = WarehouseRLlibEnv({"cfg": cfg})
    # Extraire UN espace (ils sont tous identiques — shared policy)
    _agent0   = list(_env_tmp._agent_ids)[0]
    obs_space = _env_tmp.observation_space[_agent0]
    act_space = _env_tmp.action_space[_agent0]
    n_gpus    = 1 if ray.cluster_resources().get("GPU", 0) > 0 else 0

    config = PPOConfig()
    config = config.environment(env=WarehouseRLlibEnv, env_config={"cfg": cfg})
    config = config.framework("torch")
    # Desactiver la nouvelle API stack pour compatibilite env custom
    config = config.api_stack(
        enable_rl_module_and_learner=False,
        enable_env_runner_and_connector_v2=False,
    )
    config = config.resources(num_gpus=n_gpus)

    # Runners
    frag    = PPO_CONFIG["rollout_fragment_length"]
    workers = PPO_CONFIG["num_rollout_workers"]
    if hasattr(config, "env_runners"):
        rs = _sig(config.env_runners)
        kw = {"rollout_fragment_length": frag}
        if "num_env_runners" in rs:   kw["num_env_runners"]   = workers
        elif "num_rollout_workers" in rs: kw["num_rollout_workers"] = workers
        config = config.env_runners(**{k: v for k, v in kw.items() if k in rs})
    else:
        config = config.rollouts(num_rollout_workers=workers, rollout_fragment_length=frag)

    # Training — filtrage dynamique
    train_sig = _sig(config.training)
    candidates = {
        "lr":               PPO_CONFIG["lr"],
        "gamma":            PPO_CONFIG["gamma"],
        "entropy_coeff":    PPO_CONFIG["entropy_coeff"],
        "vf_loss_coeff":    PPO_CONFIG["vf_loss_coeff"],
        "num_sgd_iter":     PPO_CONFIG["num_sgd_iter"],
        "train_batch_size": PPO_CONFIG["train_batch_size"],
        "model":            PPO_CONFIG["model"],
        "lambda_":          PPO_CONFIG["lambda"],
        "clip_param":       PPO_CONFIG["clip_param"],
        "clip_epsilon":     PPO_CONFIG["clip_param"],
        "sgd_minibatch_size":          PPO_CONFIG["sgd_minibatch_size"],
        "mini_batch_size_per_learner": PPO_CONFIG["sgd_minibatch_size"],
        "minibatch_size":              PPO_CONFIG["sgd_minibatch_size"],
    }
    train_kwargs = {k: v for k, v in candidates.items() if k in train_sig}
    # Dedupliquer clip et minibatch
    for keep, drop in [("clip_param","clip_epsilon"),
                       ("sgd_minibatch_size","mini_batch_size_per_learner"),
                       ("sgd_minibatch_size","minibatch_size"),
                       ("mini_batch_size_per_learner","minibatch_size")]:
        if keep in train_kwargs and drop in train_kwargs:
            del train_kwargs[drop]
    print(f"training() params : {sorted(train_kwargs.keys())}")
    config = config.training(**train_kwargs)

    config = config.multi_agent(
        policies={"shared_policy": PolicySpec(
            observation_space=obs_space,
            action_space=act_space,
        )},
        policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
    )
    return config.build()


def train_ppo(total_timesteps=TOTAL_TIMESTEPS, eval_interval=EVAL_INTERVAL):
    print("╔══════════════════════════════════════════════╗")
    print("║         ENTRAINEMENT PPO (IPPO)              ║")
    print(f"║  Budget : {total_timesteps:,} steps                   ║")
    print("╚══════════════════════════════════════════════╝")

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, num_cpus=4)

    tracker  = MLflowTracker("PPO", PPO_CONFIG)
    trainer  = make_ppo_trainer()
    results_history = []
    timesteps_total = 0
    iteration       = 0
    last_eval_step  = 0

    while timesteps_total < total_timesteps:
        result = trainer.train()
        timesteps_total = (result.get("timesteps_total")
                        or result.get("num_env_steps_sampled_lifetime")
                        or result.get("num_env_steps_trained_lifetime", 0))
        mean_reward = float(result.get("episode_reward_mean")
                         or result.get("env_runner_results", {}).get("episode_reward_mean", 0) or 0)
        episode_len = float(result.get("episode_len_mean")
                         or result.get("env_runner_results", {}).get("episode_len_mean", 0) or 0)
        learner_info = (result.get("info", {}).get("learner", {})
                               .get("shared_policy", {}).get("learner_stats", {}))
        policy_loss = float(learner_info.get("policy_loss", 0))
        entropy     = float(learner_info.get("entropy",     0))

        tracker.log({
            "ppo/mean_reward": mean_reward, "ppo/policy_loss": policy_loss,
            "ppo/entropy": entropy,         "ppo/episode_len": episode_len,
        }, step=timesteps_total)

        if timesteps_total - last_eval_step >= eval_interval:
            eval_metrics = evaluate_policy(trainer, algo="ppo", n_episodes=N_EVAL_EPISODES)
            tracker.log({f"ppo/eval_{k}": v for k, v in eval_metrics.items()}, step=timesteps_total)
            results_history.append({"step": timesteps_total, **eval_metrics})
            last_eval_step = timesteps_total
            print(f"  eval @{timesteps_total:>7,} | "
                  f"throughput={eval_metrics['throughput']:.3f} | "
                  f"TCR={eval_metrics['task_completion_rate']:.3f} | "
                  f"collisions={eval_metrics['total_collisions']:.1f}")
        if iteration % 5 == 0:
            print(f"  [{timesteps_total:>7,}/{total_timesteps:,}] iter={iteration} "
                  f"reward={mean_reward:+.2f} loss={policy_loss:.4f}")
        iteration += 1

    ckpt = trainer.save(os.path.join(CHECKPOINT_DIR, "ppo_final"))
    print(f"  Checkpoint : {ckpt}")
    final_eval = evaluate_policy(trainer, algo="ppo", n_episodes=10)
    tracker.end(final_eval)
    print("  PPO resultats finaux :")
    for k, v in final_eval.items():
        print(f"    {k:30s} : {v:.4f}")
    return trainer, results_history, tracker
