"""WarehouseEnv: PettingZoo AEC multi-agent environment."""
import random
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector
from .config import WarehouseConfig, CFG
from .entities import Cell, Action, Order, RobotState, DELTA, N_ACTIONS
from .mapgen import build_warehouse_map

class WarehouseEnv(AECEnv):
    """
    Environnement multi-agents AEC (Agent Environment Cycle) PettingZoo.

    Chaque step, un seul agent agit à la fois (tour par tour).
    Compatible Ray RLlib pour la Phase 2.

    Espace d'observation (par robot) :
      - Fenêtre locale 5×5 (rayon=2) de la grille    : 25 valeurs
      - Position propre normalisée (row, col)         : 2 valeurs
      - Batterie normalisée                           : 1 valeur
      - Nb d'articles portés normalisé                : 1 valeur
      - Direction vers cible (delta_row, delta_col)   : 2 valeurs
      - Positions des 7 autres robots (dist+angle)    : 14 valeurs
      - Nb de commandes en attente normalisé          : 1 valeur
      → Total : 46 valeurs (vecteur float32)
    """

    metadata = {"name": "warehouse_marl_v1", "render_modes": ["human", "rgb_array"]}

    def __init__(self, cfg: WarehouseConfig = None, render_mode: str = None):
        super().__init__()
        self.cfg = cfg or CFG
        self.render_mode = render_mode

        # Agents
        self.possible_agents = [f"robot_{i}" for i in range(self.cfg.n_agents)]

        # Espaces
        obs_size = 25 + 2 + 1 + 1 + 2 + (self.cfg.n_agents - 1) * 2 + 1
        self._obs_size = obs_size

        self.observation_spaces = {
            a: spaces.Box(low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32)
            for a in self.possible_agents
        }
        self.action_spaces = {
            a: spaces.Discrete(N_ACTIONS)
            for a in self.possible_agents
        }

        # Carte statique + positions de stockage
        self._base_grid, self._storage_positions = build_warehouse_map(self.cfg)

        # État interne (initialisé dans reset)
        self._robots: Dict[str, RobotState] = {}
        self._orders: Dict[int, Order] = {}
        self._order_counter = 0
        self._step_count = 0

        # Métriques
        self._metrics = defaultdict(float)

    # ─────────────────────────────────────────
    #  RESET
    # ─────────────────────────────────────────
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.agents = self.possible_agents[:]
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()

        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

        # Réinitialiser la grille
        self._grid = self._base_grid.copy()

        # Spawner les robots sur des positions valides
        spawn_positions = self._get_valid_spawn_positions()
        self._robots = {}
        for i, agent in enumerate(self.agents):
            pos = spawn_positions[i]
            self._robots[agent] = RobotState(
                id=i,
                pos=list(pos),
                battery=self.cfg.battery_max
            )
            self._grid[pos[0], pos[1]] = Cell.ROBOT

        # Réinitialiser les commandes
        self._orders = {}
        self._order_counter = 0
        self._step_count = 0
        self._metrics = defaultdict(float)

        # Générer quelques commandes initiales
        for _ in range(4):
            self._spawn_order()

        observations = {a: self._get_obs(a) for a in self.agents}
        infos = {a: self._get_info(a) for a in self.agents}
        return observations, infos

    # ─────────────────────────────────────────
    #  STEP
    # ─────────────────────────────────────────
    def step(self, action: int):
        agent = self.agent_selection
        robot = self._robots[agent]

        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        # Réinitialiser reward de ce step
        self.rewards[agent] = 0.0

        # Coût par step
        self.rewards[agent] += self.cfg.r_step

        # Exécuter l'action
        action = Action(action)
        self._execute_action(agent, robot, action)

        # Générer nouvelles commandes aléatoirement
        if np.random.random() < self.cfg.order_spawn_prob:
            if len(self._orders) < self.cfg.max_orders:
                self._spawn_order()

        # Vieillissement des commandes
        for order in self._orders.values():
            order.age += 1

        # Batterie faible
        if robot.is_low_battery:
            self.rewards[agent] += self.cfg.r_low_battery

        # Deadlock
        if robot.last_pos == robot.pos and action not in (Action.PICK, Action.DROP, Action.STAY):
            robot.steps_stuck += 1
            if robot.steps_stuck > 3:
                self.rewards[agent] += self.cfg.r_deadlock
        else:
            robot.steps_stuck = 0
        robot.last_pos = robot.pos[:]

        # Termination : batterie vide
        if robot.battery <= 0:
            robot.done = True
            self.terminations[agent] = True

        # Truncation globale : max steps
        self._step_count += 1
        if self._step_count >= self.cfg.max_steps:
            for a in self.agents:
                self.truncations[a] = True

        # Mettre à jour cumulative rewards
        self._cumulative_rewards[agent] += self.rewards[agent]

        # Incrémenter métriques
        self._metrics['total_steps'] += 1
        self._metrics['total_reward'] += self.rewards[agent]

        # Passer à l'agent suivant
        self.agent_selection = self._agent_selector.next()

    # ─────────────────────────────────────────
    #  EXÉCUTION D'ACTION
    # ─────────────────────────────────────────
    def _execute_action(self, agent: str, robot: RobotState, action: Action):
        G = self.cfg.grid_size

        if action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
            dr, dc = DELTA[action]
            nr, nc = robot.pos[0] + dr, robot.pos[1] + dc

            # Vérifier les bornes
            if not (0 <= nr < G and 0 <= nc < G):
                robot.steps_stuck += 1
                return

            target_cell = self._grid[nr, nc]

            # Collision avec mur ou étagère occupée
            if target_cell in (Cell.WALL, Cell.STORAGE):
                robot.steps_stuck += 1
                return

            # Collision avec un autre robot
            if target_cell == Cell.ROBOT:
                robot.collisions += 1
                self.rewards[agent] += self.cfg.r_collision
                self._metrics['total_collisions'] += 1
                return

            # Déplacement valide
            self._grid[robot.pos[0], robot.pos[1]] = self._base_grid[robot.pos[0], robot.pos[1]]
            robot.pos = [nr, nc]
            self._grid[nr, nc] = Cell.ROBOT

            # Consommation batterie
            drain = self.cfg.battery_drain_carry if robot.carrying else self.cfg.battery_drain
            robot.battery = max(0.0, robot.battery - drain)
            robot.total_distance += 1

            # Recharge si sur borne
            if self._base_grid[nr, nc] == Cell.CHARGING:
                old_bat = robot.battery
                robot.battery = min(self.cfg.battery_max,
                                    robot.battery + self.cfg.battery_charge_rate)
                if robot.battery > old_bat:
                    self.rewards[agent] += self.cfg.r_charged * (robot.battery - old_bat) / 100

        elif action == Action.PICK:
            self._try_pick(agent, robot)

        elif action == Action.DROP:
            self._try_drop(agent, robot)

        # STAY : ne rien faire (utile pour attendre un couloir)

    def _try_pick(self, agent: str, robot: RobotState):
        """Ramasser un article si on est adjacent à une étagère avec un item requis."""
        if robot.is_full:
            return

        row, col = robot.pos
        # Chercher une étagère adjacente
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = row + dr, col + dc
            if not (0 <= nr < self.cfg.grid_size and 0 <= nc < self.cfg.grid_size):
                continue
            if self._base_grid[nr, nc] == Cell.STORAGE:
                # Chercher une commande qui a besoin de cet item
                for order in self._orders.values():
                    if order.delivered:
                        continue
                    for idx, (ir, ic) in enumerate(order.items):
                        if not order.picked[idx] and ir == nr and ic == nc:
                            # Pick !
                            order.picked[idx] = True
                            robot.carrying.append((nr, nc, order.id, idx))
                            self.rewards[agent] += self.cfg.r_pick_item
                            self._metrics['total_picks'] += 1
                            return

    def _try_drop(self, agent: str, robot: RobotState):
        """Déposer les articles en zone picking ou expédition."""
        if not robot.carrying:
            return

        row, col = robot.pos
        cell_type = self._base_grid[row, col]

        if cell_type == Cell.PICKING:
            # Déposer tous les articles ici
            for item in robot.carrying:
                self.rewards[agent] += self.cfg.r_deliver
            robot.carrying = []
            self._metrics['total_drops'] += 1

            # Vérifier si une commande est complète
            self._check_order_completion(agent)

        elif cell_type == Cell.DISPATCH:
            # Livraison finale
            n_delivered = len(robot.carrying)
            robot.carrying = []
            robot.deliveries += n_delivered
            self.rewards[agent] += self.cfg.r_deliver * n_delivered
            self._metrics['total_deliveries'] += n_delivered

    def _check_order_completion(self, agent: str):
        """Vérifier si des commandes sont complètes (tous items pickés)."""
        completed = []
        for oid, order in self._orders.items():
            if not order.delivered and order.is_fully_picked:
                order.delivered = True
                completed.append(oid)
                self.rewards[agent] += self.cfg.r_complete_order
                self._metrics['orders_completed'] += 1

        # Bonus coopératif : tous les agents actifs bénéficient
        if completed:
            for a in self.agents:
                if a != agent and not self.terminations[a]:
                    self.rewards[a] = self.rewards.get(a, 0) + self.cfg.r_cooperative_bonus

        # Nettoyer les commandes livrées
        for oid in completed:
            del self._orders[oid]

    # ─────────────────────────────────────────
    #  OBSERVATIONS
    # ─────────────────────────────────────────
    def _get_obs(self, agent: str) -> np.ndarray:
        robot = self._robots[agent]
        G = self.cfg.grid_size
        r = self.cfg.obs_radius
        row, col = robot.pos

        # 1. Fenêtre locale 5×5 (normalisée entre -1 et 1)
        local_view = np.full((2*r+1, 2*r+1), -1.0, dtype=np.float32)  # -1 = hors grille
        for dr in range(-r, r+1):
            for dc in range(-r, r+1):
                nr, nc = row + dr, col + dc
                if 0 <= nr < G and 0 <= nc < G:
                    local_view[dr+r, dc+r] = self._grid[nr, nc] / 6.0  # normalise [0,1]
        local_flat = local_view.flatten()  # 25 valeurs

        # 2. Position propre normalisée
        pos_norm = np.array([
            row / (G - 1),
            col / (G - 1)
        ], dtype=np.float32)  # 2 valeurs

        # 3. Batterie
        battery_norm = np.array([robot.battery / self.cfg.battery_max], dtype=np.float32)

        # 4. Articles portés
        carry_norm = np.array([len(robot.carrying) / self.cfg.max_carry], dtype=np.float32)

        # 5. Direction vers cible (commande la plus proche)
        target_dir = self._get_target_direction(robot)  # 2 valeurs

        # 6. Positions relatives des autres robots
        other_positions = []
        for other_agent, other_robot in self._robots.items():
            if other_agent == agent:
                continue
            dr = (other_robot.pos[0] - row) / (G - 1)
            dc = (other_robot.pos[1] - col) / (G - 1)
            other_positions.extend([dr, dc])
        other_positions = np.array(other_positions, dtype=np.float32)  # 14 valeurs

        # 7. Commandes en attente
        orders_norm = np.array(
            [len(self._orders) / self.cfg.max_orders], dtype=np.float32
        )

        obs = np.concatenate([
            local_flat, pos_norm, battery_norm, carry_norm,
            target_dir, other_positions, orders_norm
        ])
        return obs.astype(np.float32)

    def _get_target_direction(self, robot: RobotState) -> np.ndarray:
        """Direction normalisée vers la cible (item le plus proche à collecter)."""
        G = self.cfg.grid_size
        best_dist = float('inf')
        best_dir = np.zeros(2, dtype=np.float32)

        for order in self._orders.values():
            if order.delivered:
                continue
            for idx, (ir, ic) in enumerate(order.items):
                if not order.picked[idx]:
                    dist = abs(ir - robot.pos[0]) + abs(ic - robot.pos[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_dir = np.array([
                            (ir - robot.pos[0]) / (G - 1),
                            (ic - robot.pos[1]) / (G - 1)
                        ], dtype=np.float32)

        return np.clip(best_dir, -1.0, 1.0)

    def _get_info(self, agent: str) -> Dict:
        robot = self._robots[agent]
        return {
            'battery': robot.battery,
            'carrying': len(robot.carrying),
            'deliveries': robot.deliveries,
            'collisions': robot.collisions,
            'distance': robot.total_distance,
            'orders_pending': len(self._orders),
            'orders_completed': self._metrics['orders_completed'],
            'step': self._step_count,
        }

    # ─────────────────────────────────────────
    #  UTILITAIRES
    # ─────────────────────────────────────────
    def _get_valid_spawn_positions(self) -> List[Tuple]:
        """Trouver N positions vides (couloirs uniquement) pour spawner les robots."""
        valid = []
        G = self.cfg.grid_size
        # Spawner dans la zone de picking (toujours libre)
        for row in range(self.cfg.picking_rows[0], self.cfg.picking_rows[1]+1):
            for col in range(1, G-1):
                if self._base_grid[row, col] == Cell.PICKING:
                    valid.append((row, col))
        np.random.shuffle(valid)
        return valid[:self.cfg.n_agents]

    def _spawn_order(self):
        """Générer une nouvelle commande avec N items aléatoires dans le stock."""
        if not self._storage_positions:
            return
        n_items = np.random.randint(*self.cfg.order_items_range)
        items = random.sample(self._storage_positions,
                              min(n_items, len(self._storage_positions)))
        order = Order(id=self._order_counter, items=items)
        self._orders[self._order_counter] = order
        self._order_counter += 1

    # ─────────────────────────────────────────
    #  INTERFACES PETTINGZOO OBLIGATOIRES
    # ─────────────────────────────────────────
    def observe(self, agent: str) -> np.ndarray:
        return self._get_obs(agent)

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    def render(self):
        if self.render_mode == 'rgb_array':
            return self._render_frame()

    def _render_frame(self) -> np.ndarray:
        """Retourne une image RGB de la grille pour l'animation."""
        G = self.cfg.grid_size
        color_map = {
            Cell.EMPTY:    [248, 249, 250],
            Cell.WALL:     [ 52,  58,  64],
            Cell.STORAGE:  [108, 117, 125],
            Cell.PICKING:  [ 23, 162, 184],
            Cell.DISPATCH: [ 40, 167, 69],
            Cell.CHARGING: [255, 193,  7],
            Cell.ROBOT:    [220,  53, 69],
        }
        img = np.zeros((G, G, 3), dtype=np.uint8)
        for r in range(G):
            for c in range(G):
                img[r, c] = color_map.get(self._grid[r, c], [0, 0, 0])
        return img

    def close(self):
        pass

    # ─────────────────────────────────────────
    #  MÉTRIQUES GLOBALES
    # ─────────────────────────────────────────
    def get_metrics(self) -> Dict:
        total_dist = sum(r.total_distance for r in self._robots.values())
        total_deliveries = sum(r.deliveries for r in self._robots.values())
        total_collisions = sum(r.collisions for r in self._robots.values())
        avg_battery = np.mean([r.battery for r in self._robots.values()])

        throughput = (self._metrics['orders_completed'] /
                      max(self._step_count, 1)) * 100  # commandes / 100 steps

        # Task Completion Rate
        total_items = sum(
            len(o.items) for o in self._orders.values()
        ) + self._metrics['orders_completed'] * 2  # estimation
        tcr = (
            self._metrics['orders_completed'] /
            max(self._order_counter, 1)
        )

        # Zone balance score (écart-type des positions des robots)
        positions = [r.pos for r in self._robots.values()]
        row_std = np.std([p[0] for p in positions])
        zone_balance = row_std / self.cfg.grid_size  # normalisé

        return {
            'throughput': throughput,
            'task_completion_rate': tcr,
            'total_distance': total_dist,
            'total_deliveries': total_deliveries,
            'total_collisions': total_collisions,
            'avg_battery': avg_battery,
            'orders_completed': self._metrics['orders_completed'],
            'orders_pending': len(self._orders),
            'zone_balance_score': zone_balance,
            'step': self._step_count,
            'cumulative_reward': sum(self._cumulative_rewards.values()),
        }
