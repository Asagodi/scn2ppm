"""Re-render the basin map with short-period (cached) + long-period
(classified) attractors merged into a single image."""
import sys
sys.path.insert(0, '.')
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import style
style.setup()
mpl.rcParams['text.usetex'] = False


_here = os.path.dirname(os.path.abspath(__file__))
_basin_cache = os.path.normpath(os.path.join(_here, '_basin_map_wide_cache.json'))
_classify = os.path.normpath(os.path.join(_here, '_diverged_classify.json'))

with open(_basin_cache) as f:
    basin_data = json.load(f)
with open(_classify) as f:
    classify_data = json.load(f)

# Reconstruct: merge cells. Map each (i,j) to its canonical word.
RES = 80
SCALE = 3.0
cell_word = {}
for entry in basin_data['grid']:
    i, j, w = entry
    if w is not None:
        cell_word[(i, j)] = tuple(w)
# Populate diverged cells from classification
for d in classify_data['details']:
    i, j = d['i'], d['j']
    if d['outcome'] == 'long_period' and 'canonical' in d.get('info', {}):
        cell_word[(i, j)] = tuple(d['info']['canonical'])
    # everything else (admissibility_failure, norm_blowup, bounded_aperiodic)
    # we leave un-set; render as 'unclassified' below

# Count basins
basin_count = {}
for w in cell_word.values():
    basin_count[w] = basin_count.get(w, 0) + 1
total_classified = sum(basin_count.values())
total_cells = RES * RES
unclassified = total_cells - total_classified

# Sort and show all attractors that get >= 0.3% of basin (rest as 'other')
sorted_attrs = sorted(basin_count.items(), key=lambda kv: -kv[1])
threshold = 0.003 * total_classified
keep = [a for a in sorted_attrs if a[1] >= threshold]
rest = [a for a in sorted_attrs if a[1] < threshold]
SHOW_TOP = len(keep)
has_other = len(rest) > 0
print(f"Total attractors found: {len(sorted_attrs)}")
print(f"  Showing top {SHOW_TOP} (>= {100*threshold/total_classified:.1f}% basin); "
      f"{len(rest)} grouped as 'other'")
for i, (w, c) in enumerate(keep):
    print(f"  #{i+1}: period {len(w):>4}, {len(set(w))} unique, "
          f"basin {c}/{total_classified} ({100*c/total_classified:.2f}%)")
if rest:
    rest_count = sum(c for _, c in rest)
    print(f"  other: {rest_count} cells, {100*rest_count/total_classified:.2f}%")
print(f"  unclassified: {unclassified} cells ({100*unclassified/total_cells:.2f}%)")

# Build color grid
top_to_idx = {a[0]: i for i, a in enumerate(keep)}
OTHER = SHOW_TOP if has_other else None
UNCLASS = SHOW_TOP + (1 if has_other else 0)
color_grid = np.full((RES, RES), UNCLASS, dtype=int)
for (i, j), w in cell_word.items():
    if w in top_to_idx:
        color_grid[j, i] = top_to_idx[w]
    else:
        color_grid[j, i] = OTHER

# Build colour list. Use tab20 for first 20, then tab20b for more
def get_color(idx):
    if idx < 20:
        return mpl.cm.tab20(idx / 20.0)
    elif idx < 40:
        return mpl.cm.tab20b((idx - 20) / 20.0)
    else:
        return mpl.cm.tab20c((idx - 40) / 20.0)

cmap_list = [get_color(i) for i in range(SHOW_TOP)]
if has_other:
    cmap_list.append((0.55, 0.55, 0.55, 1.0))   # gray "other"
cmap_list.append((0, 0, 0, 1))                  # black "unclassified"

n_colors = len(cmap_list)
boundaries = np.arange(-0.5, n_colors + 0.5)
norm = mpl.colors.BoundaryNorm(boundaries, n_colors)
custom_cmap = mpl.colors.ListedColormap(cmap_list)

xs = np.linspace(-SCALE, SCALE, RES)
ys = np.linspace(-SCALE, SCALE, RES)

# Fonts sized for a 0.75-textwidth include in the paper — the figure sits
# small on the page, so labels need to be big to remain legible. All prose
# context (N, K, half-angle, "on a 2D slice of the 49-D tangent space",
# "short and long-period orbits merged") lives in the LaTeX caption; the
# figure carries no title so the plot area maximises usable space.
fig, ax = plt.subplots(figsize=(8.5, 6.8))
ax.imshow(color_grid, origin='lower',
          extent=[xs[0], xs[-1], ys[0], ys[-1]],
          cmap=custom_cmap, norm=norm,
          interpolation='nearest', aspect='equal')
# $u_1, u_2$: two random unit tangent vectors on bound $\mathcal{B}_1$ that
# span the 2D slice; a $(\xi_1,\xi_2)$ point corresponds to
# $\xi = \xi_1 u_1 + \xi_2 u_2$ in the 49-D tangent space of $\mathcal{B}_1$.
ax.set_xlabel(r'$\xi_1$ (slice basis vector $u_1$)', fontsize=17)
ax.set_ylabel(r'$\xi_2$ (slice basis vector $u_2$)', fontsize=17)
ax.tick_params(labelsize=14)

from matplotlib.patches import Patch
legend_elements = []
for i, (w, count) in enumerate(keep):
    pct = 100 * count / total_classified
    # Explicit legend: period L (letters per cycle), symbol count K_act
    # (distinct neurons that fire), basin fraction of the slice.
    label = f'#{i+1}: $L{{=}}{len(w)}$, $K_{{\\mathrm{{act}}}}{{=}}{len(set(w))}$, {pct:.1f}%'
    legend_elements.append(Patch(facecolor=cmap_list[i], label=label))
if has_other:
    n_rest = len(rest)
    rest_count = sum(c for _, c in rest)
    pct = 100 * rest_count / total_classified
    legend_elements.append(Patch(facecolor=cmap_list[SHOW_TOP],
                                  label=f'other ({n_rest} attractors, {pct:.1f}%)'))
legend_elements.append(Patch(facecolor=cmap_list[-1], label='unclassified'))
ax.legend(handles=legend_elements, loc='center left',
          bbox_to_anchor=(1.02, 0.5), fontsize=13, framealpha=0.95,
          title=r'Attractor: period $L$, active neurons $K_{\mathrm{act}}$, basin fraction',
          title_fontsize=13)

plt.tight_layout()
_out = os.path.normpath(os.path.join(_here, '..', 'figures', 'basin_map_wide.pdf'))
plt.savefig(_out, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved {_out}")
