"""Devil's staircase as a function of the inter-decoder angle psi.

We hold theta_1, alpha_1, alpha_2 fixed (asymmetric drives), and sweep psi.
The rotation number rho(psi) is a continuous staircase by the same general
argument as for alpha_2 (Theorem 3), but its monotonicity is geometry-
dependent: rho(psi) typically rises, reaches a maximum, then falls as the
decoder geometry rotates past optimum and D_2^T y^+ changes sign."""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from scn import make_2d_system, to_internal, get_firing_ratios
import style

style.setup()
mpl.rcParams['text.usetex'] = False

THETA1 = 0.0      # parameters where rho(psi) is empirically non-monotone
# Manuscript convention: the drives are effective thresholds, alpha < 0.
ALPHA1 = -0.7
ALPHA2 = -1.0

INV_PI = 1.0 / np.pi


def firing_ratio(psi, n_warm=4000, n_word=4000):
    s = make_2d_system(THETA1, psi, *to_internal([ALPHA1, ALPHA2]))
    ratios, _ = get_firing_ratios(s, n_transient=n_warm, n_record=n_word)
    return ratios[1]


# Full sweep + dense zoom around the peak
psi_grid_full = np.linspace(0.02 * np.pi, 0.48 * np.pi, 400)
rho_full = np.array([firing_ratio(p) for p in psi_grid_full])
print(f"full sweep: rho range [{rho_full.min():.3f}, {rho_full.max():.3f}]")

# Locate the peak and zoom on a window around it
imax = int(np.argmax(rho_full))
psi_peak = psi_grid_full[imax]
print(f"peak at psi/pi = {psi_peak/np.pi:.4f}, rho = {rho_full[imax]:.4f}")

# Zoom window: from just before the peak to a quarter of the way down
psi_zoom_lo = max(0.02 * np.pi, psi_peak - 0.04 * np.pi)
psi_zoom_hi = min(0.48 * np.pi, psi_peak + 0.06 * np.pi)
psi_zoom = np.linspace(psi_zoom_lo, psi_zoom_hi, 500)
rho_zoom = np.array([firing_ratio(p, n_warm=6000, n_word=6000) for p in psi_zoom])

diffs_full = np.diff(rho_full)
n_drops_full = int((diffs_full < -1e-3).sum())
diffs_zoom = np.diff(rho_zoom)
n_drops_zoom = int((diffs_zoom < -1e-3).sum())
print(f"full sweep: {n_drops_full} downward steps >1e-3 out of {len(diffs_full)}")
print(f"zoom    : {n_drops_zoom} downward steps >1e-3 out of {len(diffs_zoom)}")

# Two panels: full sweep on the left, zoomed region on the right.
fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.6),
                        gridspec_kw={'width_ratios': [1.0, 1.0]})

ax = axs[0]
ax.plot(psi_grid_full / np.pi, rho_full, color=style.COLORS['dark'], lw=0.9)
ax.axvspan(psi_zoom_lo / np.pi, psi_zoom_hi / np.pi,
           color=style.COLORS['accent'], alpha=0.12)
ax.set_xlabel(r'$\psi/\pi$')
ax.set_ylabel(r'$\rho(\psi)$')
ax.set_title(rf'Full sweep ($\theta_1{{=}}{THETA1}$, $\alpha_1{{=}}{ALPHA1}$, $\alpha_2{{=}}{ALPHA2}$)',
             fontsize=10)
ax.set_xlim(0.0, 0.5)
ax.set_ylim(-0.02, 1.02)
ax.annotate('peak', xy=(psi_peak/np.pi, rho_full[imax]),
            xytext=(psi_peak/np.pi + 0.07, rho_full[imax] + 0.05),
            fontsize=9, arrowprops=dict(arrowstyle='->', lw=0.7))

ax = axs[1]
ax.plot(psi_zoom / np.pi, rho_zoom, color=style.COLORS['dark'], lw=1.1,
        marker='o', markersize=2.5, markerfacecolor=style.COLORS['dark'],
        markeredgewidth=0)
ax.set_xlabel(r'$\psi/\pi$')
ax.set_ylabel(r'$\rho(\psi)$')
ax.set_title(rf'Zoom around peak: {n_drops_zoom} downward steps visible',
             fontsize=10)
ax.set_xlim(psi_zoom_lo / np.pi, psi_zoom_hi / np.pi)

fig.tight_layout()

_here = os.path.dirname(os.path.abspath(__file__))
_out = os.path.normpath(os.path.join(_here, '..', 'figures', 'psi_staircase.pdf'))
os.makedirs(os.path.dirname(_out), exist_ok=True)
fig.savefig(_out, dpi=300, bbox_inches='tight')
print(f"Saved {_out}")
