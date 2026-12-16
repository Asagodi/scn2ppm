"""2-neuron SCN connectivity diagram, Convention B (post-swap).

E defines bound normals (encoders), D defines post-spike readout jumps.
Recurrent weight from neuron j to neuron i (via the shared readout y):
   W_{ij} = -E_i^T D_j
so W_ii is self-inhibition and W_ij (i != j) is the coupling from j to i.
"""

import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import style

style.setup()

# --- Same connectivity as fig_overview_nonAE.py ---
E_ANG_1, E_ANG_2 = 29.32, 71.32
D_ANG_1, D_ANG_2 = 15.0, 62.0
E1 = np.array([np.cos(np.deg2rad(E_ANG_1)), np.sin(np.deg2rad(E_ANG_1))])
E2 = np.array([np.cos(np.deg2rad(E_ANG_2)), np.sin(np.deg2rad(E_ANG_2))])
D1 = np.array([np.cos(np.deg2rad(D_ANG_1)), np.sin(np.deg2rad(D_ANG_1))])
D2 = np.array([np.cos(np.deg2rad(D_ANG_2)), np.sin(np.deg2rad(D_ANG_2))])

W = -np.array([[E1 @ D1, E1 @ D2],
                [E2 @ D1, E2 @ D2]])
print('W = -E^T D (rows = target neuron, cols = source neuron):')
print(W)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5),
                          gridspec_kw={'width_ratios': [1.2, 1.0]})

# ═════════════════════════════════════════════════════════════════════
# (a) Recurrent graph: neurons + W_ij edges
# ═════════════════════════════════════════════════════════════════════
ax = axes[0]
n1 = np.array([-1.5, 0.0])
n2 = np.array([+1.5, 0.0])
R = 0.55

C1 = style.NEURON_COLORS[0]
C2 = style.NEURON_COLORS[1]

# Cross arrows first, so the neurons cover the arrow tails.
def edge(ax, src, dst, radius, rad, color, lw=1.8):
    d = dst - src
    L = np.linalg.norm(d)
    u = d / L
    p0 = src + radius * u
    p1 = dst - radius * u
    ax.add_patch(FancyArrowPatch(p0, p1,
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle='-|>', mutation_scale=18, color=color, lw=lw))

# W_21: from n1 to n2, upper arc
edge(ax, n1, n2, R, -0.35, 'k')
ax.text(0, 0.95, f'$W_{{21}} = {W[1,0]:+.2f}$', ha='center', fontsize=15,
        bbox=dict(fc='white', ec='none', pad=1.5))

# W_12: from n2 to n1, lower arc (mirror)
edge(ax, n2, n1, R, -0.35, 'k')
ax.text(0, -0.95, f'$W_{{12}} = {W[0,1]:+.2f}$', ha='center', fontsize=15,
        bbox=dict(fc='white', ec='none', pad=1.5))

# Self-loops W_ii: proper arc above each neuron, arrowhead re-entering the top.
def self_loop(ax, pos, R, color, label):
    # Bezier from RIGHT-top back to LEFT-top with a big upward bulge.
    # rad < 0 makes arc3 bulge to the "right" of the start->end direction;
    # start->end is leftward, so right of leftward = north (upward). Good.
    start = pos + np.array([+0.16, R + 0.02])
    end   = pos + np.array([-0.16, R + 0.02])
    ax.add_patch(FancyArrowPatch(start, end,
        connectionstyle='arc3,rad=-1.4',
        arrowstyle='-|>', mutation_scale=18, color=color, lw=1.8))
    ax.text(pos[0], pos[1] + R + 0.85, label, ha='center', va='bottom',
            fontsize=14)

self_loop(ax, n1, R, 'k', f'$W_{{11}} = {W[0,0]:+.2f}$')
self_loop(ax, n2, R, 'k', f'$W_{{22}} = {W[1,1]:+.2f}$')

# Neuron bodies drawn on top so arrows appear tucked under the circles.
for pos, color, lbl in [(n1, C1, '1'), (n2, C2, '2')]:
    ax.add_patch(Circle(pos, R, fc=color, ec='k', lw=1.8, alpha=0.95, zorder=5))
    ax.text(pos[0], pos[1], lbl, ha='center', va='center', fontsize=28,
            fontweight='bold', color='w', zorder=6)

# Input arrows: external x -> neuron via encoder E_i. Enter from BELOW.
for pos, col, i in [(n1, C1, 1), (n2, C2, 2)]:
    start = pos + np.array([0.0, -1.6])
    end   = pos + np.array([0.0, -R - 0.05])
    ax.add_patch(FancyArrowPatch(start, end,
        arrowstyle='-|>', mutation_scale=15, color=col,
        lw=1.5, linestyle='--', alpha=0.9))
    ax.text(pos[0] + 0.18, pos[1] - 1.0,
            f'$\\mathbf{{E}}_{i}^{{\\top}}\\mathbf{{x}}$',
            ha='left', va='center', fontsize=14, color=col, fontweight='bold')

ax.set_xlim(-3.5, 3.5)
ax.set_ylim(-2.2, 2.4)
ax.set_aspect('equal')
ax.axis('off')
style.panel_label(ax, 'a', subtitle='Recurrent connectivity', fontsize=20, y=0.98)

# ═════════════════════════════════════════════════════════════════════
# (b) Geometry: E (bound normal) and D (jump) vectors
# ═════════════════════════════════════════════════════════════════════
ax = axes[1]
ax.axhline(0, color='k', lw=0.5, alpha=0.4)
ax.axvline(0, color='k', lw=0.5, alpha=0.4)

for i, (E, D, col) in enumerate([(E1, D1, C1), (E2, D2, C2)]):
    # All four arrows unit-norm: tips on the unit circle.
    ax.annotate('', xy=1.0*E, xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color=col, lw=1.8,
                                linestyle='--', alpha=0.9))
    ax.annotate('', xy=1.0*D, xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color=col, lw=2.2))
    ax.text(1.05*E[0], 1.05*E[1] + 0.04,
            f'$\\mathbf{{E}}_{i+1}$',
            color=col, fontsize=16, fontweight='bold',
            ha='left', va='center')
    ax.text(1.05*D[0], 1.05*D[1] - 0.04,
            f'$\\mathbf{{D}}_{i+1}$',
            color=col, fontsize=16, fontweight='bold',
            ha='left', va='center')

ax.set_xlim(-0.65, 1.15)
ax.set_ylim(-0.15, 1.15)
ax.set_xlabel('$y_1$')
ax.set_ylabel('$y_2$')
ax.set_aspect('equal')
ax.set_xticks([-0.5, 0, 0.5, 1.0])
ax.set_yticks([0, 0.5, 1.0])
style.panel_label(ax, 'b', subtitle='Encoder + decoder directions',
                    fontsize=20, y=0.98)

fig.tight_layout(w_pad=1.8)

_here = os.path.dirname(os.path.abspath(__file__))
_out = os.path.normpath(os.path.join(_here, '..', 'figures', 'scn_connectivity_convB.pdf'))
fig.savefig(_out, dpi=300, bbox_inches='tight', pad_inches=0.02)
print(f'Saved {_out}')
_out_png = _out.replace('.pdf', '.png')
fig.savefig(_out_png, dpi=200, bbox_inches='tight', pad_inches=0.02)
print(f'Saved {_out_png}')
