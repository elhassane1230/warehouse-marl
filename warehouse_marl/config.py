"""Central project configuration."""
import random
import numpy as np
from dataclasses import dataclass
from typing import Tuple

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ══════════════════════════════════════════
#  CONFIGURATION CENTRALE DU PROJET
# ══════════════════════════════════════════
@dataclass
class WarehouseConfig:
    # Grille
    grid_size: int = 20
    n_agents: int = 8

    # Zones fonctionnelles (lignes de la grille)
    storage_rows: Tuple = (2, 12)    # zone de stockage
    picking_rows: Tuple = (13, 16)   # zone de picking
    dispatch_row: int = 18           # zone d'expédition
    charging_row: int = 0            # zone de recharge

    # Commandes
    max_orders: int = 20             # file d'attente max
    order_spawn_prob: float = 0.15   # proba de nouvelle commande/step
    order_items_range: Tuple = (1, 4) # nb d'articles par commande

    # Robots
    max_carry: int = 2               # nb d'articles portés max
    battery_max: float = 100.0
    battery_drain: float = 0.5      # par step de déplacement
    battery_drain_carry: float = 1.0 # surcoût si chargé
    battery_charge_rate: float = 10.0
    low_battery_threshold: float = 20.0

    # Observations
    obs_radius: int = 2              # vision 5×5 (rayon=2)

    # Épisode
    max_steps: int = 500

    # Rewards
    r_pick_item: float = 2.0
    r_deliver: float = 5.0
    r_complete_order: float = 10.0
    r_collision: float = -2.0
    r_deadlock: float = -1.0
    r_step: float = -0.05           # coût par step (encourage l'efficacité)
    r_low_battery: float = -0.5
    r_charged: float = 1.0
    r_cooperative_bonus: float = 0.5 # bonus si un autre robot complète pendant qu'on travaille

CFG = WarehouseConfig()
