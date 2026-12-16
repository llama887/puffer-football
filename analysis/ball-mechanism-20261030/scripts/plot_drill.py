"""Fetch drill learning curves, moved-ball test and the network check."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [('none', 'No reward', '#2a78d6'),
        ('team_potential', 'Team\npotential\n(strict)', '#eb6834'),
        ('agent_potential', 'Per-agent\npotential\n(strict)', '#1baf7a'),
        ('touch_team', '+1 for a\ntouch,\nshared', '#eda100'),
        ('touch_agent', '+1 for a\ntouch, to\nthe toucher', '#e87ba4')]
TEXT, MUTED, GRID = '#0b0b0b', '#52514e', '#e8e7e3'


def style(axis, title=None, ylabel=None, percent=True):
  if title:
    axis.set_title(title, loc='left', fontsize=10, color=TEXT, pad=8)
  if ylabel:
    axis.set_ylabel(ylabel, fontsize=9, color=MUTED)
  axis.spines[['top', 'right']].set_visible(False)
  axis.spines[['left', 'bottom']].set_color(GRID)
  axis.tick_params(colors=MUTED, labelsize=8, length=0)
  axis.grid(axis='y', color=GRID, linewidth=0.8)
  axis.set_axisbelow(True)
  if percent:
    axis.yaxis.set_major_formatter(lambda v, _: '{:.0f}%'.format(100 * v))


def smooth(values, width=5):
  """Trailing mean, so single noisy log lines do not hide the trend."""
  return [float(np.mean(values[max(0, i - width + 1):i + 1]))
          for i in range(len(values))]


def moved_share(reward, seed, distance):
  with open('{}/data/moved/{}-s{}.json'.format(HERE, reward, seed)) as f:
    matrix = json.load(f)['counterfactual'][distance]
  return sum(matrix[i][i] for i in range(8)) / max(
      1e-9, sum(sum(row) for row in matrix))


def strip(axis, value):
  """One dot per seed, arm by arm."""
  for position, (reward, _, color) in enumerate(ARMS):
    values = [value(reward, seed) for seed in (0, 1, 2)]
    axis.plot([position] * 3, values, 'o', color=color, markersize=10,
              markeredgecolor='white', markeredgewidth=1.5, zorder=3)
  axis.set_xticks(range(len(ARMS)))
  axis.set_xticklabels([label for _, label, _ in ARMS], fontsize=8)
  axis.set_xlim(-0.5, len(ARMS) - 0.5)


def drill():
  with open(HERE + '/data/drill_curves.jsonl') as f:
    rows = [json.loads(line) for line in f]

  def series(reward, seed):
    return [row for row in rows
            if row['reward'] == reward and row['seed'] == seed]

  def final(key):
    return lambda reward, seed: float(np.mean(
        [row[key] for row in series(reward, seed)[-18:]]))

  figure = plt.figure(figsize=(15, 8))
  grid = figure.add_gridspec(2, 5, height_ratios=(1, 1), hspace=0.42,
                             wspace=0.3)
  figure.suptitle('Can a policy learn to go to a still ball? Fresh weights, '
                  '300M steps, 3 seeds per reward',
                  x=0.05, ha='left', fontsize=14, color=TEXT)
  for column, (reward, label, color) in enumerate(ARMS):
    axis = figure.add_subplot(grid[0, column])
    for seed in (0, 1, 2):
      curve = series(reward, seed)
      axis.plot([row['step'] / 1e6 for row in curve],
                smooth([row['touch_rate'] for row in curve]), color=color,
                linewidth=2)
    style(axis, label.replace('\n', ' '),
          'Episodes reaching the ball' if column == 0 else None)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel('Million steps', fontsize=8.5, color=MUTED)
    if column:
      axis.tick_params(labelleft=False)

  axis = figure.add_subplot(grid[1, 0:2])
  strip(axis, final('touch_rate'))
  style(axis, 'Reaching the ball, end of training',
        'Episodes reaching the ball')
  axis.set_ylim(0, 1.05)

  axis = figure.add_subplot(grid[1, 2:])
  strip(axis, lambda reward, seed: moved_share(reward, seed, '0.15'))
  axis.axhline(0.125, color=MUTED, linewidth=1, linestyle='--')
  axis.text(4.45, 0.118, 'chance (12.5%)', fontsize=8, color=MUTED,
            va='top', ha='right')
  style(axis, 'Moved-ball test: do their directions follow the ball?',
        'Direction choice pointing at the moved ball')
  axis.set_ylim(0, 0.5)
  figure.savefig(HERE + '/drill_results.png', dpi=150, facecolor='white',
                 bbox_inches='tight')


def network():
  figure, axis = plt.subplots(figsize=(9, 5))
  groups = [('fresh-a', 'Same network, new weights, trained on labels',
             '#2a78d6'),
            ('fresh-b', None, '#2a78d6'), ('fresh-c', None, '#2a78d6'),
            ('adr1004', 'Linear probe: Oct 4 ADR', '#eb6834'),
            ('trial17', 'Linear probe: Trial 17', '#1baf7a'),
            ('frbot', 'Linear probe: Fixed ref / bot', '#eda100'),
            ('frpool', 'Linear probe: Fixed ref / pool', '#e87ba4')]
  for name, label, color in groups:
    with open('{}/data/probe/{}.json'.format(HERE, name)) as f:
      curve = json.load(f)['curve']
    axis.plot([row['iteration'] for row in curve],
              [row['held_out'] for row in curve], color=color, linewidth=2,
              label=label)
  axis.axhline(0.125, color=MUTED, linewidth=1, linestyle='--')
  axis.text(3000, 0.14, 'chance (12.5%)', fontsize=8, color=MUTED, ha='right')
  style(axis, 'The network can read the ball, and trained policies still '
        'carry it', 'Direction to the ball correct, held-out episodes')
  axis.set_ylim(0, 1.02)
  axis.set_xlabel('Training iterations', fontsize=9, color=MUTED)
  axis.legend(frameon=False, fontsize=8.5, labelcolor=MUTED,
              loc='lower right', bbox_to_anchor=(1.0, 0.16))
  figure.savefig(HERE + '/network_check.png', dpi=150, facecolor='white',
                 bbox_inches='tight')


if __name__ == '__main__':
  drill()
  network()
