"""The 800-sample regime survey, on its own, for the appendix.

This was panel (a) of the old Figure 3 (chaos_figure.pdf). The main-text
figure now shows the add-a-neuron sweep, so the survey moves to
Appendix app:chaos-details, where it still carries the evidence for the
dichotomy of Theorem thm:cone.

It replots the cached scan rather than recomputing it, so the numbers are
identical to the published ones. Those were produced under the 'skip' reset
rule, before the 2026-11-04 correction, which is noted in the caption.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import style

style.setup()

CACHE = os.path.join(_HERE, '.cache_chaos.npz')
z = np.load(CACHE)
min_cos, lam_max = z['min_cos'], z['lam_max']
paper_min_cos = float(z['paper_min_cos'])
paper_lam_max = float(z['paper_lam_max'])

finite = np.isfinite(lam_max)
chaotic = finite & (lam_max > 0)
regular = finite & (lam_max <= 0)
col_reg, col_chaos = style.COLORS['dark'], style.COLORS['red']

fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.scatter(min_cos[regular], lam_max[regular], marker='o', s=32, c=col_reg,
           alpha=0.5, linewidths=0, label='regular')
ax.scatter(min_cos[chaotic], lam_max[chaotic], marker='s', s=56, c=col_chaos,
           alpha=0.55, linewidths=0, label='chaotic')
ax.axhline(0, color=style.COLORS['gray'], lw=0.7, ls='--', zorder=0)
ax.axvline(0, color=style.COLORS['gray'], lw=0.7, ls=':', zorder=0)
ax.scatter([paper_min_cos], [paper_lam_max], marker='s', s=56, c=col_chaos,
           linewidths=0, zorder=4)
ax.scatter([paper_min_cos], [paper_lam_max], marker='s', s=220,
           facecolors='none', edgecolors=style.COLORS['accent'],
           linewidths=2.0, zorder=5, label='worked case')
ax.set_xlabel(r'$\min_{i<j}\ \cos\psi_{ij}$')
ax.set_ylabel(r'$\lambda_{\max}$ (nats per spike)')
ax.legend(loc='lower right', frameon=False)

print('%d samples, %d chaotic, %d with all cosines positive'
      % (finite.sum(), chaotic.sum(), (finite & (min_cos > 0)).sum()))
print('chaotic cases with a positive minimum cosine: %d'
      % (chaotic & (min_cos > 0)).sum())
print('chaotic exponents: %s'
      % np.array2string(np.sort(lam_max[chaotic]), precision=4))

fig.tight_layout(pad=0.4)
OUT = os.path.normpath(os.path.join(_HERE, '..', 'figures', 'chaos_scan.pdf'))
fig.savefig(OUT)
fig.savefig(OUT.replace('.pdf', '.png'), dpi=200)
print('Saved', OUT)
