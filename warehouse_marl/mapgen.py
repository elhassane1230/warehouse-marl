"""Static warehouse map generation."""
import numpy as np
from .config import WarehouseConfig
from .entities import Cell

def build_warehouse_map(cfg: WarehouseConfig) -> np.ndarray:
    """
    Génère la grille statique de l'entrepôt.
    Layout :
      - Ligne 0          : bornes de recharge
      - Lignes 1         : couloir horizontal
      - Lignes 2-12      : zone de stockage (étagères alternées)
      - Lignes 13-16     : zone de picking (consolidation)
      - Ligne 17         : couloir
      - Ligne 18         : zone d'expédition
      - Ligne 19         : mur
    """
    G = cfg.grid_size
    grid = np.zeros((G, G), dtype=np.int32)

    # Murs extérieurs
    grid[0, :] = Cell.WALL
    grid[-1, :] = Cell.WALL
    grid[:, 0] = Cell.WALL
    grid[:, -1] = Cell.WALL

    # Bornes de recharge (ligne 1, espacées)
    grid[cfg.charging_row + 1, 2::4] = Cell.CHARGING

    # Zone de stockage : étagères par colonnes (2 cols d'étagères, 1 couloir)
    r_start, r_end = cfg.storage_rows
    storage_positions = []
    for col in range(1, G-1):
        if col % 3 != 0:  # couloir tous les 3 cols
            for row in range(r_start, r_end + 1):
                if row % 2 == 0:  # étagères sur lignes paires
                    grid[row, col] = Cell.STORAGE
                    storage_positions.append((row, col))

    # Zone de picking (lignes 13-16, toutes les cells intérieures)
    p_start, p_end = cfg.picking_rows
    for row in range(p_start, p_end + 1):
        for col in range(1, G-1):
            if grid[row, col] == Cell.EMPTY:
                grid[row, col] = Cell.PICKING

    # Zone d'expédition (ligne 18)
    for col in range(1, G-1):
        grid[cfg.dispatch_row, col] = Cell.DISPATCH

    return grid, storage_positions
