"""Behaviour tests of the final policies (trace_confirm.py results)."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [('adr1004', 'Oct 4 ADR', '#2a78d6'),
        ('trial17', 'Trial 17', '#eb6834'),
        ('frbot', 'Fixed ref / bot', '#1baf7a'),
        ('frpool', 'Fixed ref / pool', '#eda100')]
DEFENCES = [('bot', 'o', 'Easy bot'), ('fixed', 's', 'Fixed defender')]
TEXT, MUTED, GRID = '#0b0b0b', '#52514e', '#e8e7e3'


def load(arm, defence, intervention):
  with open('{}/data/confirm/{}-{}-{}.json'.format(
      HERE, arm, defence, intervention)) as f:
    return json.load(f)


def still(result, metric):
  return result['metrics']['loose_still/all'][metric]


def style(axis, title, ylabel, percent=False):
  axis.set_title(title, loc='left', fontsize=11, color=TEXT, pad=10)
  axis.set_ylabel(ylabel, fontsize=9, color=MUTED)
  axis.spines[['top', 'right']].set_visible(False)
  axis.spines[['left', 'bottom']].set_color(GRID)
  axis.tick_params(colors=MUTED, labelsize=8, length=0)
  axis.grid(axis='y', color=GRID, linewidth=0.8)
  axis.set_axisbelow(True)
  if percent:
    axis.yaxis.set_major_formatter(lambda v, _: '{:.0f}%'.format(100 * v))


def before_after(axis, intervention, value):
  """Each arm and defender: an arrow from normal play to the intervention."""
  for position, (arm, _, color) in enumerate(ARMS):
    for offset, (defence, marker, _) in zip((-0.15, 0.15), DEFENCES):
      x = position + offset
      start = value(load(arm, defence, 'none'))
      end = value(load(arm, defence, intervention))
      axis.annotate('', xy=(x, end), xytext=(x, start),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=2,
                                    shrinkA=0, shrinkB=0))
      axis.plot([x], [start], marker, color='white', markeredgecolor=color,
                markeredgewidth=1.6, markersize=8, zorder=3)
  axis.set_xticks(range(len(ARMS)))
  axis.set_xticklabels([label.replace(' / ', '\n') for _, label, _ in ARMS])
  axis.set_xlim(-0.5, len(ARMS) - 0.5)


def main():
  figure, axes = plt.subplots(2, 3, figsize=(14, 8.2))
  figure.suptitle('What the final policies do with a still ball '
                  '(difficulty 0.5, 128 episodes, one seed per arm)',
                  x=0.02, ha='left', fontsize=14, color=TEXT)

  axis = axes[0, 0]
  before_after(axis, 'no_hold', lambda r: still(r, 'ran_20_steps'))
  style(axis, 'Letting go of the key only stops October',
        'Players that ran in a 20-step window', percent=True)
  axis.set_ylim(0, 1)

  axis = axes[0, 1]
  before_after(axis, 'no_hold', lambda r: still(r, 'straightness'))
  style(axis, 'Runs stay straight without the held key',
        'Net distance / path, 20-step window', percent=True)
  axis.set_ylim(0.8, 1)
  axis.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0])

  axis = axes[0, 2]
  distances = ['0.05', '0.15', '0.4']
  for arm, label, color in ARMS:
    for defence, marker, _ in DEFENCES:
      shares = []
      for distance in distances:
        matrix = load(arm, defence, 'none')['counterfactual'][distance]
        shares.append(sum(matrix[i][i] for i in range(8)) /
                      sum(sum(row) for row in matrix))
      axis.plot(distances, shares, marker + '-', color=color, linewidth=2,
                markersize=7, markeredgecolor='white', markeredgewidth=1)
  axis.axhline(0.125, color=MUTED, linewidth=1, linestyle='--')
  axis.text(0.0, 0.118, 'chance (12.5%)', fontsize=8, color=MUTED, va='top',
            ha='left')
  style(axis, 'Moving only the ball barely moves their direction',
        'Direction choice pointing at the moved ball', percent=True)
  axis.set_xlabel('How far the ball was moved from the nearest attacker',
                  fontsize=9, color=MUTED)
  axis.set_ylim(0, 0.4)

  axis = axes[1, 0]
  before_after(axis, 'fetch', lambda r: r['phase_share'].get('loose_still', 0))
  style(axis, 'A scripted fetcher cuts dead-ball time',
        'Steps with the ball loose and still', percent=True)
  axis.set_ylim(0, 1)

  axis = axes[1, 1]
  before_after(axis, 'fetch', lambda r: r['recoveries_per_episode'])
  style(axis, 'It also gets the ball back more often',
        'Times the attack gained the ball, per episode')
  axis.set_ylim(0, 2.2)

  axis = axes[1, 2]
  before_after(axis, 'fetch', lambda r: r['scored'])
  style(axis, 'But goals rise only for some',
        'Goals per episode', percent=True)
  axis.set_ylim(0, 0.6)

  handles = [Line2D([], [], color=color, linewidth=2, label=label)
             for _, label, color in ARMS]
  handles += [Line2D([], [], linestyle='', marker=marker, color=MUTED,
                     markerfacecolor='white', markersize=8, label=label)
              for _, marker, label in DEFENCES]
  figure.legend(handles=handles, loc='lower center', ncol=6, frameon=False,
                fontsize=9, labelcolor=MUTED)
  figure.text(0.02, 0.055, 'Arrows run from normal play (open marker) to the '
              'intervention (arrow head).', fontsize=9, color=MUTED)
  figure.tight_layout(rect=(0, 0.08, 1, 0.95))
  figure.savefig(HERE + '/behaviour_tests.png', dpi=150, facecolor='white')


if __name__ == '__main__':
  main()
