import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

df = pd.read_csv('output.csv')


def means_data(column: str):
  # Sort unique values so the line plot connects points cleanly from left to right
  x_vals = np.sort(df[column].unique())
  means = []
  stds = []

  for val in x_vals:
    subset = df[df[column] == val]['max_horizontal_acceleration']
    means.append(subset.mean())
    stds.append(subset.std(ddof=1))

  return x_vals, means, stds


# 1. Global Styling
plt.rcParams.update({
    'font.sans-serif': ['Inter', 'DejaVu Sans', 'Arial'],
    'axes.edgecolor': '#CBD5E1',
    'axes.linewidth': 0.8,
})

# 2. Organize Data
plot_configs = [
    {'col': 'length', 'xlabel': 'Bob Length', 'title': 'Bob Length'},
    {'col': 'mass', 'xlabel': 'Bob Mass', 'title': 'Bob Mass'},
    {'col': 'links', 'xlabel': 'Bob Count', 'title': 'Bob Count'},
    {
        'col': 'a_cm',
        'xlabel': 'Horizontal Displacement (Fraction of Length)',
        'title': 'Horizontal COM Displacement',
    },
    {
        'col': 'b_cm',
        'xlabel': 'Vertical Displacement (Fraction of Length)',
        'title': 'Vertical COM Displacement',
    },
]

datasets = []
for cfg in plot_configs:
  x, y, err = means_data(cfg['col'])
  datasets.append({
      'x': x,
      'y': y,
      'error': err,
      'xlabel': cfg['xlabel'],
      'title': cfg['title'],
  })

# 3. Create Figure
fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=150, constrained_layout=True)
fig.suptitle(
    r'Maximum Acceleration Sensitivity Analysis',
    fontsize=15,
    fontweight='bold',
    color='#0F172A',
)

# 4. Plot Each Subplot
for ax, item in zip(axes.flat, datasets):
  if 'vline' in item:
    ax.axvline(
        item['vline'], color='#94A3B8', linestyle=':', linewidth=1.1, zorder=1
    )

  # Combine line, markers, and error bars into a single clean call
  ax.errorbar(
      item['x'],
      item['y'],
      yerr=item['error'],
      color='#2563EB',
      linewidth=2,
      marker='o',
      markersize=6,
      markerfacecolor='#2563EB',
      markeredgecolor='white',
      markeredgewidth=1.2,
      capsize=4,
      elinewidth=1.2,
      zorder=3,
  )

  ax.set_title(
      item['title'], fontsize=11.5, fontweight='semibold', color='#1E293B', pad=10
  )
  ax.set_xlabel(item['xlabel'], fontsize=9.5, color='#475569', labelpad=6)
  ax.set_ylabel(
      r'$a$ ($\mathrm{m /s^2}$)',
      fontsize=9.5,
      color='#475569',
  )

  # Styling & Grid
  ax.grid(True, linestyle='--', linewidth=0.6, color='#E2E8F0', zorder=0)
  ax.spines['top'].set_visible(False)
  ax.spines['right'].set_visible(False)
  ax.tick_params(colors='#475569', labelsize=8.5)
  ax.margins(x=0.08, y=0.12)

# Hide the unused 6th subplot in the bottom-right
axes[1, 2].axis('off')

fig.savefig('comparator_one_pendulum.png')