"""Plotting utilities: static map, episode snapshots, ablation curves, heatmaps."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from typing import Dict, List, Optional
from .config import CFG
from .entities import Cell
from .env import WarehouseEnv

# ── Visualisation de la carte statique
def plot_static_map(grid: np.ndarray, title: str = "Carte de l'entrepôt (statique)"):
    colors = [
        '#F8F9FA',   # 0 EMPTY    gris très clair
        '#343A40',   # 1 WALL     gris foncé
        '#6C757D',   # 2 STORAGE  gris moyen
        '#17A2B8',   # 3 PICKING  cyan
        '#28A745',   # 4 DISPATCH vert
        '#FFC107',   # 5 CHARGING jaune
        '#DC3545',   # 6 ROBOT    rouge
    ]
    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=6, origin='upper')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Colonne"); ax.set_ylabel("Ligne")
    ax.set_xticks(range(0, CFG.grid_size, 2))
    ax.set_yticks(range(0, CFG.grid_size, 2))

    # Grille fine
    ax.set_xticks(np.arange(-0.5, CFG.grid_size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, CFG.grid_size, 1), minor=True)
    ax.grid(which='minor', color='#DEE2E6', linewidth=0.4)

    # Légende
    legend_items = [
        mpatches.Patch(color=colors[Cell.EMPTY],    label='Couloir'),
        mpatches.Patch(color=colors[Cell.WALL],     label='Mur'),
        mpatches.Patch(color=colors[Cell.STORAGE],  label='Stockage'),
        mpatches.Patch(color=colors[Cell.PICKING],  label='Picking'),
        mpatches.Patch(color=colors[Cell.DISPATCH], label='Expédition'),
        mpatches.Patch(color=colors[Cell.CHARGING], label='Recharge'),
    ]
    ax.legend(handles=legend_items, loc='upper right',
              bbox_to_anchor=(1.22, 1), fontsize=9)

    # Labels des zones
    ax.text(10, 7, 'ZONE\nSTOCKAGE', ha='center', va='center',
            fontsize=8, color='white', alpha=0.8, fontweight='bold')
    ax.text(10, 14.5, 'ZONE PICKING', ha='center', va='center',
            fontsize=8, color='white', alpha=0.9, fontweight='bold')
    ax.text(10, 18, 'EXPÉDITION', ha='center', va='center',
            fontsize=8, color='white', alpha=0.9, fontweight='bold')

    plt.tight_layout()
    plt.show()


def plot_episode_snapshot(env: WarehouseEnv, title: str = "État de l'entrepôt"):
    """Afficher l'état actuel de l'entrepôt avec positions des robots et commandes."""
    G = CFG.grid_size
    grid = env._grid.copy().astype(float)

    colors = ['#F8F9FA','#343A40','#ADB5BD','#17A2B8','#28A745','#FFC107','#DC3545']
    cmap = ListedColormap(colors)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # ── Grille principale
    ax = axes[0]
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=6, origin='upper')
    ax.set_title(f"{title}\nStep {env._step_count}", fontsize=12, fontweight='bold')
    ax.set_xticks(range(0, G, 2)); ax.set_yticks(range(0, G, 2))
    ax.set_xticks(np.arange(-0.5, G, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, G, 1), minor=True)
    ax.grid(which='minor', color='#DEE2E6', linewidth=0.3)

    # Annoter les robots
    for agent, robot in env._robots.items():
        r, c = robot.pos
        rid = robot.id
        ax.text(c, r, str(rid), ha='center', va='center',
                fontsize=7, color='white', fontweight='bold')
        # Cercle batterie
        bat_color = '#28A745' if robot.battery > 50 else ('#FFC107' if robot.battery > 20 else '#DC3545')
        circle = plt.Circle((c, r), 0.45, color=bat_color, fill=False, linewidth=1.5)
        ax.add_patch(circle)

    # Annoter les items de commandes actives
    for order in env._orders.values():
        for idx, (ir, ic) in enumerate(order.items):
            if not order.picked[idx]:
                ax.scatter(ic, ir, marker='*', s=80, color='#FFD700',
                           zorder=5, linewidths=0.5, edgecolors='#333')

    legend_items = [
        mpatches.Patch(color='#F8F9FA', label='Couloir', ec='gray'),
        mpatches.Patch(color='#343A40', label='Mur'),
        mpatches.Patch(color='#ADB5BD', label='Stockage'),
        mpatches.Patch(color='#17A2B8', label='Picking'),
        mpatches.Patch(color='#28A745', label='Expédition'),
        mpatches.Patch(color='#FFC107', label='Recharge'),
        mpatches.Patch(color='#DC3545', label='Robot'),
        plt.Line2D([0],[0], marker='*', color='w', markerfacecolor='#FFD700',
                   markersize=10, label='Item à collecter'),
    ]
    ax.legend(handles=legend_items, loc='upper right',
              bbox_to_anchor=(1.02, 1), fontsize=7)

    # ── Panel métriques
    ax2 = axes[1]
    ax2.axis('off')
    metrics = env.get_metrics()

    # Tableau des robots
    robot_data = [
        [f"R{r.id}",
         f"{r.battery:.0f}%",
         str(len(r.carrying)),
         str(r.deliveries),
         str(r.collisions),
         f"{r.total_distance:.0f}"]
        for r in env._robots.values()
    ]
    cols = ['Robot', 'Batt.', 'Porte', 'Livr.', 'Coll.', 'Dist.']
    table = ax2.table(
        cellText=robot_data,
        colLabels=cols,
        loc='upper center',
        cellLoc='center',
        bbox=[0.05, 0.55, 0.9, 0.4]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    # Métriques globales
    metric_text = (
        f"📊 MÉTRIQUES GLOBALES\n"
        f"{'─'*30}\n"
        f"Throughput         : {metrics['throughput']:.3f} cmd/100st\n"
        f"Task Comp. Rate    : {metrics['task_completion_rate']:.3f}\n"
        f"Commandes OK       : {metrics['orders_completed']:.0f}\n"
        f"Commandes en cours : {metrics['orders_pending']}\n"
        f"Collisions totales : {metrics['total_collisions']:.0f}\n"
        f"Distance totale    : {metrics['total_distance']:.0f}\n"
        f"Batterie moyenne   : {metrics['avg_battery']:.1f}%\n"
        f"Zone balance       : {metrics['zone_balance_score']:.3f}\n"
        f"Reward cumulatif   : {metrics['cumulative_reward']:.1f}\n"
        f"Steps effectués    : {metrics['step']}"
    )
    ax2.text(0.05, 0.48, metric_text, transform=ax2.transAxes,
             fontsize=10, verticalalignment='top',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#F8F9FA', alpha=0.8))

    plt.suptitle("Dashboard — Warehouse MARL", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_ablation_results(ablation_results: Dict,
                          ppo_history: List,
                          qmix_history: List):
    """
    Figure complète :
      - Ligne 1 : 4 métriques clés (barres comparatives)
      - Ligne 2 : courbes d'entraînement PPO vs QMIX
    """
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

    algos  = list(ablation_results.keys())          # ['PPO','QMIX','Random','Greedy']
    colors = ['#007BFF','#E83E8C','#6C757D','#28A745']

    # ── Ligne 1 : 4 métriques clés
    metrics_to_plot = [
        ('throughput',            'Throughput\n(cmd / 100 steps)', False),
        ('task_completion_rate',  'Task Completion Rate',          False),
        ('total_collisions',      'Collisions (↓ mieux)',          True),   # lower is better
        ('zone_balance_score',    'Zone Balance Score',            False),
    ]

    for col_i, (metric, title, lower_is_better) in enumerate(metrics_to_plot):
        ax = fig.add_subplot(gs[0, col_i])
        values = [ablation_results[a].get(metric, 0) for a in algos]

        bars = ax.bar(algos, values, color=colors,
                      edgecolor='white', linewidth=0.5)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
        ax.tick_params(labelsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Annoter valeurs
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(values),
                    f"{val:.3f}", ha='center', va='bottom', fontsize=8, fontweight='bold')

        # Surligner le meilleur
        best_idx = values.index(min(values) if lower_is_better else max(values))
        bars[best_idx].set_edgecolor('#FFD700')
        bars[best_idx].set_linewidth(2.5)

    # ── Ligne 2 : courbes d'entraînement
    if ppo_history and qmix_history:
        curve_metrics = [
            ('throughput',           'Throughput'),
            ('task_completion_rate', 'TCR'),
            ('total_collisions',     'Collisions'),
            ('cumulative_reward',    'Reward cumulatif'),
        ]
        for col_i, (metric, title) in enumerate(curve_metrics):
            ax = fig.add_subplot(gs[1, col_i])

            ppo_steps  = [r['step'] for r in ppo_history]
            ppo_vals   = [r.get(metric, 0) for r in ppo_history]
            qmix_steps = [r['step'] for r in qmix_history]
            qmix_vals  = [r.get(metric, 0) for r in qmix_history]

            ax.plot(ppo_steps, ppo_vals, color='#007BFF', linewidth=2,
                    marker='o', markersize=4, label='PPO')
            ax.plot(qmix_steps, qmix_vals, color='#E83E8C', linewidth=2,
                    marker='s', markersize=4, label='QMIX', linestyle='--')

            ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
            ax.set_xlabel('Steps', fontsize=9)
            ax.legend(fontsize=8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(labelsize=8)
            # Formater l'axe X en milliers
            ax.xaxis.set_major_formatter(
                plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k")
            )
    else:
        # Mode demo : afficher des courbes synthétiques
        ax = fig.add_subplot(gs[1, :])
        ax.text(0.5, 0.5, "Courbes disponibles après entraînement complet",
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='gray')
        ax.axis('off')

    fig.suptitle(
        f'Ablation PPO vs QMIX vs Baselines — {CFG.n_agents} robots, {CFG.grid_size}×{CFG.grid_size}',
        fontsize=14, fontweight='bold', y=1.01
    )

    # Légende globale
    legend_items = [
        mpatches.Patch(color=colors[0], label='PPO (IPPO, shared network)'),
        mpatches.Patch(color=colors[1], label='QMIX (cooperative, mixing network)'),
        mpatches.Patch(color=colors[2], label='Random (baseline)'),
        mpatches.Patch(color=colors[3], label='Greedy (heuristique)'),
    ]
    fig.legend(handles=legend_items, loc='lower center',
               ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.savefig('ablation_ppo_vs_qmix.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Figure sauvegardée : ablation_ppo_vs_qmix.png")


# ── Afficher les résultats
# Après entraînement réel :
# plot_ablation_results(ablation_results, ppo_history, qmix_history)

# ── Mode démo (sans entraînement) : données synthétiques


def plot_trajectory_heatmaps(ppo_trainer, qmix_trainer,
                              n_episodes: int = 5):
    """
    Heatmaps des fréquences de visite par cellule pour PPO vs QMIX.
    Révèle les patterns de navigation appris.
    """
    G = CFG.grid_size

    def collect_visit_map(trainer, n_ep):
        visit_map = np.zeros((G, G), dtype=np.float32)
        for ep in range(n_ep):
            env = WarehouseRLlibEnv(CFG)
            obs, _ = env.reset(seed=ep)
            done = False
            while not done:
                actions = {
                    a: trainer.compute_single_action(
                        ob, policy_id="shared_policy", explore=False)
                    for a, ob in obs.items()
                }
                # Enregistrer positions
                for robot in env._env._robots.values():
                    visit_map[robot.pos[0], robot.pos[1]] += 1
                obs, _, terms, truncs, _ = env.step(actions)
                done = terms.get("__all__", False) or truncs.get("__all__", False)
        return visit_map / (visit_map.max() + 1e-8)

    print("Collecte PPO trajectoires...")
    ppo_map  = collect_visit_map(ppo_trainer, n_episodes)
    print("Collecte QMIX trajectoires...")
    qmix_map = collect_visit_map(qmix_trainer, n_episodes)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Masquer les murs pour la heatmap
    wall_mask = BASE_GRID == Cell.WALL

    for ax, hmap, title in [
        (axes[0], ppo_map,  'PPO — Heatmap de visite'),
        (axes[1], qmix_map, 'QMIX — Heatmap de visite'),
        (axes[2], qmix_map - ppo_map, 'QMIX − PPO (diff)'),
    ]:
        if 'diff' in title:
            vmin, vmax = -0.5, 0.5
            cmap = 'RdBu_r'
        else:
            vmin, vmax = 0, 1
            cmap = 'YlOrRd'

        masked = np.ma.masked_where(wall_mask, hmap)
        im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, origin='upper')
        ax.imshow(wall_mask, cmap=ListedColormap(['none','#343A40']),
                  vmin=0, vmax=1, origin='upper', alpha=0.8)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Annoter les zones
        ax.axhline(CFG.storage_rows[0]-0.5, color='cyan', lw=0.8, linestyle='--', alpha=0.5)
        ax.axhline(CFG.picking_rows[0]-0.5, color='green', lw=0.8, linestyle='--', alpha=0.5)
        ax.axhline(CFG.dispatch_row-0.5, color='lime', lw=0.8, linestyle='--', alpha=0.5)

    plt.suptitle('Heatmaps de trajectoires — PPO vs QMIX', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('trajectory_heatmaps.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Heatmaps sauvegardées : trajectory_heatmaps.png")
