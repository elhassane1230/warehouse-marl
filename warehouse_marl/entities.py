"""Grid cells, actions, and dataclasses (Order, RobotState)."""
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Tuple, Optional
from .config import CFG

# ── Enum des cellules de la grille
class Cell(IntEnum):
    EMPTY    = 0
    WALL     = 1
    STORAGE  = 2   # étagère avec stock
    PICKING  = 3   # zone de consolidation
    DISPATCH = 4   # zone d'expédition
    CHARGING = 5   # borne de recharge
    ROBOT    = 6   # occupé par un robot (dynamique)

# ── Enum des actions
class Action(IntEnum):
    UP    = 0
    DOWN  = 1
    LEFT  = 2
    RIGHT = 3
    STAY  = 4
    PICK  = 5   # ramasser un article
    DROP  = 6   # déposer en picking ou dispatch

N_ACTIONS = len(Action)

# ── Déplacement par action
DELTA = {
    Action.UP:    (-1,  0),
    Action.DOWN:  ( 1,  0),
    Action.LEFT:  ( 0, -1),
    Action.RIGHT: ( 0,  1),
    Action.STAY:  ( 0,  0),
    Action.PICK:  ( 0,  0),
    Action.DROP:  ( 0,  0),
}

# ── Structure d'une commande
@dataclass
class Order:
    id: int
    items: List[Tuple[int,int]]   # list de positions (ligne, col) à collecter
    picked: List[bool] = field(default_factory=list)
    delivered: bool = False
    age: int = 0                  # steps depuis création
    assigned_robot: Optional[int] = None

    def __post_init__(self):
        self.picked = [False] * len(self.items)

    @property
    def is_fully_picked(self):
        return all(self.picked)

    @property
    def completion_ratio(self):
        return sum(self.picked) / len(self.items) if self.items else 1.0

# ── Structure d'un robot
@dataclass
class RobotState:
    id: int
    pos: List[int]                    # [row, col]
    battery: float = 100.0
    carrying: List[Tuple] = field(default_factory=list)  # articles portés
    assigned_order: Optional[int] = None
    done: bool = False                # terminé (batterie vide ou épisode fini)
    steps_stuck: int = 0             # compteur deadlock
    total_distance: float = 0.0
    deliveries: int = 0
    collisions: int = 0
    last_pos: Optional[List[int]] = None

    @property
    def is_full(self):
        return len(self.carrying) >= CFG.max_carry

    @property
    def is_low_battery(self):
        return self.battery < CFG.low_battery_threshold
