"""MLflow experiment tracking wrapper."""
import time
import json
from collections import defaultdict
from typing import Dict
import mlflow
from .config import CFG
from .hyperparams import TOTAL_TIMESTEPS, MLFLOW_URI

EXPERIMENT_NAME = "warehouse_marl_drl"

class MLflowTracker:
    """Wrapper MLflow pour logger hyperparamètres, métriques et artefacts."""

    def __init__(self, algo_name: str, hyperparams: dict):
        self.algo_name = algo_name
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        self.run = mlflow.start_run(run_name=f"{algo_name}_{int(time.time())}")
        mlflow.log_params({
            "algo": algo_name,
            "total_timesteps": TOTAL_TIMESTEPS,
            "n_agents": CFG.n_agents,
            "grid_size": CFG.grid_size,
            **{f"{algo_name}_{k}": v for k, v in hyperparams.items()
               if not isinstance(v, dict)},
        })
        self.history: Dict[str, list] = defaultdict(list)
        print(f"  MLflow run '{self.algo_name}' démarré : {self.run.info.run_id[:8]}")

    def log(self, metrics: dict, step: int):
        mlflow.log_metrics(metrics, step=step)
        for k, v in metrics.items():
            self.history[k].append((step, v))

    def end(self, final_metrics: dict = None):
        if final_metrics:
            mlflow.log_metrics({f"final_{k}": v for k, v in final_metrics.items()})
        # Sauvegarder l'historique complet en JSON
        history_path = f"/tmp/{self.algo_name}_history.json"
        with open(history_path, 'w') as f:
            json.dump(dict(self.history), f)
        mlflow.log_artifact(history_path)
        mlflow.end_run()
