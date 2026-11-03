"""Annealed touch reward vs trial-17: fixed benchmark and the dead-ball trace."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [('trial17', 'Trial 17 (no touch reward)', '#2a78d6'),
        ('touch', 'Touch reward, annealed to 0 at 80%', '#eb6834')]
TEXT, MUTED, GRID = '#0b0b0b', '#52514e', '#e8e7e3'
SCENES = [('adr_start', 'Start'), ('adr_difficulty_0.25', '0.25'),
          ('adr_difficulty_0.5', '0.5'), ('adr_difficulty_1.0', '1.0')]


def style(axis, title, ylabel, percent=True):
  axis.set_title(title, loc='left', fontsize=11, color=TEXT, pad=10)
  axis.set_ylabel(ylabel, fontsize=9, color=MUTED)
  axis.spines[['top', 'right']].set_visible(False)
  axis.spines[['left', 'bottom']].set_color(GRID)
  axis.tick_params(colors=MUTED, labelsize=8.5, length=0)
  axis.grid(axis='y', color=GRID, linewidth=0.8)
  axis.set_axisbelow(True)
  if percent:
    axis.yaxis.set_major_formatter(lambda v, _: '{:.0f}%'.format(100 * v))


def benchmark(arm, defence, scene):
  values = []
  for seed in (0, 1, 2):
    path = '{}/data/benchmark/{}-s{}-{}-{}.json'.format(
        HERE, arm, seed, defence, scene)
    if os.path.exists(path):
      with open(path) as f:
        values.append(json.load(f)['summary']['scored'])
  return values


def trace(arm, seed, defence):
  with open('{}/data/touch/{}-s{}-{}-none.json'.format(
      HERE, arm, seed, defence)) as f:
    return json.load(f)


def moved_share(result):
  matrix = result['counterfactual']['0.15']
  return sum(matrix[i][i] for i in range(8)) / max(
      1e-9, sum(sum(row) for row in matrix))


def goals_panel(axis, defence, title):
  for position, (scene, _) in enumerate(SCENES):
    for offset, (arm, _, color) in zip((-0.14, 0.14), ARMS):
      values = benchmark(arm, defence, scene)
      if not values:
        continue
      x = position + offset
      axis.plot([x] * len(values), values, 'o', color=color, alpha=0.45,
                markersize=6, markeredgewidth=0)
      axis.plot([x - 0.1, x + 0.1], [sum(values) / len(values)] * 2,
                color=color, linewidth=3, solid_capstyle='round')
  axis.set_xticks(range(len(SCENES)))
  axis.set_xticklabels([label for _, label in SCENES])
  axis.set_xlabel('Evaluation difficulty', fontsize=9, color=MUTED)
  style(axis, title, 'Goals per episode')
  axis.set_ylim(0, 1)


def seed_panel(axis, value, title, ylabel, percent=True):
  """Per training seed and defender: one dot per arm, joined by a line."""
  labels = []
  for position, (seed, defence) in enumerate(
      [(s, d) for s in (0, 1, 2) for d in ('bot', 'fixed')]):
    points = [value(trace(arm, seed, defence)) for arm, _, _ in ARMS]
    axis.plot([position, position], points, color=GRID, linewidth=2,
              zorder=1)
    for point, (_, _, color) in zip(points, ARMS):
      axis.plot([position], [point], 'o', color=color, markersize=9,
                markeredgecolor='white', markeredgewidth=1.2, zorder=2)
    labels.append('seed {}\n{}'.format(
        seed, 'bot' if defence == 'bot' else 'fixed'))
  axis.set_xticks(range(len(labels)))
  axis.set_xticklabels(labels, fontsize=8)
  style(axis, title, ylabel, percent)


def main():
  figure, axes = plt.subplots(2, 3, figsize=(15, 8.6))
  figure.suptitle('Annealed touch reward vs trial 17: final policies, same '
                  'scenes and seeds', x=0.02, ha='left', fontsize=14,
                  color=TEXT)
  goals_panel(axes[0, 0], 'fixed', 'Goals against the fixed defender')
  goals_panel(axes[0, 1], 'bot', 'Goals against the easy bot')
  seed_panel(axes[0, 2], lambda r: r['phase_share'].get('loose_still', 0),
             'Time the ball lies dead (difficulty 0.5)',
             'Steps with the ball loose and still')
  axes[0, 2].set_ylim(0.6, 1.0)
  seed_panel(axes[1, 0], lambda r: r['recoveries_per_episode'],
             'How often the attack wins the ball',
             'Ball gained, per episode', percent=False)
  axes[1, 0].set_ylim(0, 1.3)
  seed_panel(axes[1, 1], moved_share,
             'Moved-ball test: directions follow the ball',
             'Direction choice pointing at the moved ball')
  axes[1, 1].axhline(0.125, color=MUTED, linewidth=1, linestyle='--')
  axes[1, 1].text(-0.3, 0.118, 'chance (12.5%)', fontsize=8, color=MUTED,
                  ha='left', va='top')
  axes[1, 1].set_ylim(0, 0.4)
  seed_panel(axes[1, 2], lambda r: r['scored'],
             'Goals in the traced episodes (128 each)', 'Goals per episode')
  axes[1, 2].set_ylim(0, 0.6)
  handles = [Line2D([], [], color=color, marker='o', linewidth=3,
                    label=label) for _, label, color in ARMS]
  figure.legend(handles=handles, loc='lower center', ncol=2, frameon=False,
                fontsize=10, labelcolor=MUTED)
  figure.text(0.02, 0.035, 'Goal panels: one dot per training seed '
              '(256 episodes each), bar = mean of 3 seeds.', fontsize=9,
              color=MUTED)
  figure.tight_layout(rect=(0, 0.06, 1, 0.95))
  figure.savefig(HERE + '/touch_reward.png', dpi=150, facecolor='white')


if __name__ == '__main__':
  main()
