"""Baseline policies (random, greedy) and policy comparison."""
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from typing import Dict
from .config import CFG, SEED
from .entities import Action
from .env import WarehouseEnv

def run_episode(env: WarehouseEnv, policy: str = 'random',
                verbose: bool = False) -> Dict:
    """
    Exécuter un épisode complet.
    policy : 'random' | 'greedy'
    """
    obs, infos = env.reset(seed=SEED)
    frames = [env._render_frame()]
    step = 0

    while env.agents:
        agent = env.agent_selection
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue

        if policy == 'random':
            action = env.action_space(agent).sample()
        elif policy == 'greedy':
            action = greedy_policy(env, agent)

        env.step(action)
        step += 1

        if step % (CFG.n_agents * 10) == 0:
            frames.append(env._render_frame())

    metrics = env.get_metrics()
    if verbose:
        print(f"  Steps : {metrics['step']}")
        print(f"  Throughput            : {metrics['throughput']:.3f} cmd/100steps")
        print(f"  Task Completion Rate  : {metrics['task_completion_rate']:.3f}")
        print(f"  Commandes complétées  : {metrics['orders_completed']}")
        print(f"  Collisions totales    : {metrics['total_collisions']}")
        print(f"  Distance totale       : {metrics['total_distance']}")
        print(f"  Batterie moy.         : {metrics['avg_battery']:.1f}%")
        print(f"  Zone balance score    : {metrics['zone_balance_score']:.3f}")
        print(f"  Reward cumulatif      : {metrics['cumulative_reward']:.2f}")

    return metrics, frames


def greedy_policy(env: WarehouseEnv, agent: str) -> int:
    """Politique greedy simple : se diriger vers l'item le plus proche."""
    robot = env._robots[agent]
    row, col = robot.pos

    # Si batterie faible → aller se recharger
    if robot.is_low_battery:
        # Monter vers la zone de recharge (ligne 1)
        if row > 1:
            return Action.UP
        return Action.STAY

    # Si on porte des articles → aller déposer
    if robot.carrying:
        target_row = CFG.picking_rows[0]
        if row < target_row:
            return Action.DOWN
        elif row > target_row:
            return Action.UP
        else:
            return Action.DROP

    # Sinon → aller vers l'item le plus proche
    for order in env._orders.values():
        if order.delivered:
            continue
        for idx, (ir, ic) in enumerate(order.items):
            if not order.picked[idx]:
                # Se rapprocher de l'item
                dr = ir - row
                dc = ic - col
                # Essayer de pick si adjacent
                if abs(dr) + abs(dc) <= 1:
                    return Action.PICK
                # Sinon se déplacer
                if abs(dr) >= abs(dc):
                    return Action.DOWN if dr > 0 else Action.UP
                else:
                    return Action.RIGHT if dc > 0 else Action.LEFT

    return Action.STAY


def compare_policies(n_episodes: int = 5):
    """Comparer les politiques sur plusieurs épisodes et afficher les résultats."""
    print(f"Comparaison sur {n_episodes} épisodes...")

    keys = ['throughput', 'task_completion_rate', 'total_collisions',
            'total_distance', 'avg_battery', 'zone_balance_score',
            'orders_completed', 'cumulative_reward']
    results = {'random': defaultdict(list), 'greedy': defaultdict(list)}

    for ep in range(n_episodes):
        for policy in ('random', 'greedy'):
            env = WarehouseEnv(CFG)
            m, _ = run_episode(env, policy=policy)
            for k in keys:
                results[policy][k].append(m[k])
        print(f"  Épisode {ep+1}/{n_episodes} ✓")

    # Affichage comparatif
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()

    titles = {
        'throughput':            'Throughput\n(cmd/100 steps)',
        'task_completion_rate':  'Task Completion\nRate',
        'total_collisions':      'Collisions\ntotales',
        'total_distance':        'Distance\ntotale',
        'avg_battery':           'Batterie\nmoyenne (%)',
        'zone_balance_score':    'Zone Balance\nScore',
        'orders_completed':      'Commandes\ncompletées',
        'cumulative_reward':     'Reward\ncumulatif',
    }

    colors = {'random': '#6C757D', 'greedy': '#007BFF'}

    for ax, key in zip(axes, keys):
        means = {p: np.mean(results[p][key]) for p in ('random', 'greedy')}
        stds  = {p: np.std(results[p][key])  for p in ('random', 'greedy')}

        bars = ax.bar(['Random', 'Greedy'],
                      [means['random'], means['greedy']],
                      yerr=[stds['random'], stds['greedy']],
                      color=[colors['random'], colors['greedy']],
                      capsize=5, edgecolor='white', linewidth=0.5)

        ax.set_title(titles[key], fontsize=10, fontweight='bold')
        ax.set_xlabel('')
        ax.tick_params(labelsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Annoter les valeurs
        for bar, policy in zip(bars, ('random', 'greedy')):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + stds[policy] + 0.01 * max(means.values()),
                    f"{means[policy]:.2f}",
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.suptitle(
        f'Comparaison Random vs Greedy — {n_episodes} épisodes ({CFG.n_agents} robots, {CFG.grid_size}×{CFG.grid_size})',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig('comparison_random_vs_greedy.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Figure sauvegardée : comparison_random_vs_greedy.png")

    return results
