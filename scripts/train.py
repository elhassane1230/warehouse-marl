"""Command-line training entry point.

Examples:
    python -m scripts.train --algo ppo
    python -m scripts.train --algo qmix
    python -m scripts.train --algo both --timesteps 500000
"""
import argparse


def main():
    p = argparse.ArgumentParser(description="Train MARL policies on WarehouseEnv.")
    p.add_argument("--algo", choices=["ppo", "qmix", "both"], default="both")
    p.add_argument("--timesteps", type=int, default=None,
                   help="Override TOTAL_TIMESTEPS.")
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--num-cpus", type=int, default=4)
    p.add_argument("--num-gpus", type=int, default=0)
    args = p.parse_args()

    from warehouse_marl.hyperparams import TOTAL_TIMESTEPS, EVAL_INTERVAL
    total = args.timesteps or TOTAL_TIMESTEPS
    interval = args.eval_interval or EVAL_INTERVAL

    import ray
    if ray.is_initialized():
        ray.shutdown()
    ray.init(ignore_reinit_error=True, num_cpus=args.num_cpus, num_gpus=args.num_gpus)
    print(f"Ray initialized — resources: {ray.cluster_resources()}")

    if args.algo in ("ppo", "both"):
        from warehouse_marl.training.ppo import train_ppo
        print("\n=== Training IPPO ===")
        train_ppo(total_timesteps=total, eval_interval=interval)

    if args.algo in ("qmix", "both"):
        from warehouse_marl.training.qmix import train_qmix
        print("\n=== Training QMIX ===")
        train_qmix(total_timesteps=total, eval_interval=interval)

    ray.shutdown()


if __name__ == "__main__":
    main()
