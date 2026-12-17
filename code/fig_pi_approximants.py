"""Devil's-staircase convergence of Farey approximants to 1/pi.

For the K=N=2 system with psi=0.4*pi, alpha_1=1, we use the exact (mpmath
50-digit) plateau-centre alpha_2 for the semi-convergents (7m+1)/(22m+3)
of the path from 7/22 toward 1/pi (m=0..15 gives 7/22, 8/25, 15/47, 22/69,
29/91, ..., 106/333) and then the convergent 113/355.

We plot:
    (a) the staircase fragment, marking the CF convergents 1/3, 7/22,
        106/333, 113/355,
    (b) plateau widths vs q (clean geometric decay), and
    (c) alpha_2 distance to the eventual irrational-realisation point
        alpha_2(1/pi).

The plateau alpha_2 values were located via a Sturmian-word + admissibility
Farey cascade in 300-digit mpmath; double precision cannot resolve them.
"""

import os
import sys
sys.path.insert(0, '.')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from scn import make_2d_system, to_internal, get_firing_ratios
import style

style.setup()   # CMU font + rcParams inherited from style.py

THETA1 = 0.25
PSI = 0.4 * np.pi
ALPHA1 = -1.0                 # manuscript convention: alpha < 0
INV_PI = 1.0 / np.pi

# ------------------------------------------------------------------
# Plateau alpha_2 centres located by mpmath cascade at dps=300.
# (left + right) / 2 of each plateau. Values truncated to 50 digits.
# 7/22 right edge ~= 0.5223343802940303852301165223341492397534560143...
# The 1/3 centre is a wide plateau midpoint.
# ------------------------------------------------------------------
CENTERS = [
    (1,   3,   "0.53627124296868428012786677147852382"),
    (7,   22,  "0.522193625969538862008331642442721"),
    (29,  91,  "0.5223343802942304217445992554026915818410320901"),
    (36,  113, "0.5223343802940306841976365272317522669834235991"),
    (43,  135, "0.5223343802940303856769428342657914043118501667"),
    (50,  157, "0.5223343802940303852307843331820673105666037074"),
    (57,  179, "0.5223343802940303852301175204206913440146322546"),
    (64,  201, "0.5223343802940303852301165238258541867983642921"),
    (71,  223, "0.5223343802940303852301165223363786893604479174"),
    (78,  245, "0.5223343802940303852301165223341525718102142646"),
    (85,  267, "0.5223343802940303852301165223341492447334305360"),
    (92,  289, "0.5223343802940303852301165223341492397608989086"),
    (99,  311, "0.5223343802940303852301165223341492397534671382"),
    (106, 333, "0.5223343802940303852301165223341492397534560309"),
    (113, 355, "0.5223343802940303852301165223341492397534560143"),
]

# Plateau widths
WIDTHS = {
    (29,  91):  3.99e-13,
    (36,  113): 5.96e-16,
    (43,  135): 8.91e-19,
    (50,  157): 1.33e-21,
    (57,  179): 1.99e-24,
    (64,  201): 2.97e-27,
    (71,  223): 4.45e-30,
    (78,  245): 6.64e-33,
    (85,  267): 9.93e-36,
    (92,  289): 1.48e-38,
    (99,  311): 2.22e-41,
    (106, 333): 3.32e-44,
    (113, 355): 4.95e-47,
}

# CF convergents of 1/pi
CF_CONVERGENTS = {(1, 3), (7, 22), (106, 333), (113, 355)}


def firing_ratio(a2, n_warm=600, n_word=600):
    s = make_2d_system(THETA1, PSI, *to_internal([ALPHA1, a2]))
    ratios, _ = get_firing_ratios(s, n_transient=n_warm, n_record=n_word)
    return ratios[1]


# ------------------------------------------------------------------
# Convert mpmath alpha_2 to float for plotting / staircase markers.
# We also compute |alpha_2 - alpha_2*| using mpmath, where alpha_2* is
# our deepest plateau (113/355) as a proxy for alpha_2(1/pi).
# ------------------------------------------------------------------
from mpmath import mpf, mp
mp.dps = 60

centers_mpf = [(p, q, mpf(s)) for p, q, s in CENTERS]
alpha_star = centers_mpf[-1][2]  # 113/355 center as the proxy

print(f"target rho = 1/pi = {INV_PI:.15f}")
print(f"{'p/q':>10}  {'alpha_2 (float)':>22}  {'rho = p/q':>16}  {'|a - a*|':>10}")
for p, q, a in centers_mpf:
    diff = float(abs(a - alpha_star))
    print(f"{p:>4}/{q:<4}  {float(a):.20f}  {p/q:>16.13f}  {diff:.2e}")


# ------------------------------------------------------------------
# Figure: three panels
# ------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3),
                        gridspec_kw={'width_ratios': [1.2, 1.0, 1.0]})

# --- Panel A: staircase chunk with CF convergents marked (no labels; see caption) ---
ax = axs[0]
alphas_plot = np.linspace(-0.65, -0.30, 700)
rhos_plot = np.array([firing_ratio(a) for a in alphas_plot])
ax.plot(alphas_plot, rhos_plot, color=style.COLORS['dark'], lw=0.8)
ax.axhline(INV_PI, color=style.COLORS['red'], lw=0.9, ls=':', alpha=0.7)

for p, q, a in centers_mpf:
    if (p, q) in CF_CONVERGENTS:
        ax.plot(float(a), p / q, 'o', color=style.COLORS['accent'], ms=6,
                markeredgecolor='k', markeredgewidth=0.5, zorder=10)

ax.set_xlabel(r'$\alpha_2$', fontsize=17)
ax.set_ylabel(r'$\rho$', fontsize=17)
ax.set_xlim(-0.65, -0.30)
ax.set_ylim(-0.01, 0.55)
ax.tick_params(labelsize=13)

# --- Panel B: plateau widths vs q (no legend, no annotations; see caption) ---
ax = axs[1]
q_vals = []
w_vals = []
for (p, q), w in WIDTHS.items():
    q_vals.append(q)
    w_vals.append(w)
q_arr = np.array(q_vals)
w_arr = np.array(w_vals)

ax.semilogy(q_arr, w_arr, 'o-', color=style.COLORS['accent'], ms=5,
            markeredgecolor='k', markeredgewidth=0.4, lw=1.1)
# Reference geometric decay w0 * r^((q-91)/22) with r ~ 1.49e-3
ref = w_arr[0] * (1.49e-3) ** ((q_arr - q_arr[0]) / 22.0)
ax.semilogy(q_arr, ref, 'k--', lw=0.9, alpha=0.7)

ax.set_xlabel(r'$q$ (denominator)', fontsize=17)
ax.set_ylabel(r'plateau width in $\alpha_2$', fontsize=17)
ax.set_xlim(80, 380)
ax.tick_params(labelsize=13)
ax.grid(which='both', alpha=0.2)

# --- Panel C: two convergence traces (colour-coded, described in caption) ---
ax = axs[2]
diffs = []
qs2 = []
for p, q, a in centers_mpf:
    diffs.append(float(abs(a - alpha_star)))
    qs2.append(q)
qs2 = np.array(qs2)
diffs = np.array(diffs)
mask = diffs > 0
ax.loglog(qs2[mask], diffs[mask], 'o-', color=style.COLORS['accent'], ms=5,
          markeredgecolor='k', markeredgewidth=0.4, lw=1.1)

# CF distance to 1/pi
cf_dist = np.array([abs(p / q - INV_PI) for p, q, _ in centers_mpf])
mask2 = cf_dist > 0
ax.loglog(qs2[mask2], cf_dist[mask2], 's', color=style.COLORS['red'], ms=4,
          markeredgecolor='k', markeredgewidth=0.4, alpha=0.7)

ax.set_xlabel(r'$q$', fontsize=17)
ax.set_ylabel('distance', fontsize=17)
ax.set_xlim(2, 500)
ax.tick_params(labelsize=13)
ax.grid(which='both', alpha=0.2)

fig.tight_layout()
# Panel labels: consistent with the rest of the paper (bold, upper-left).
for _ax, _l in zip(axs, 'abc'):
    style.panel_label(_ax, _l, fontsize=15, y=1.03)

_here = os.path.dirname(os.path.abspath(__file__))
_out = os.path.normpath(os.path.join(_here, '..', 'figures', 'pi_approximants.pdf'))
os.makedirs(os.path.dirname(_out), exist_ok=True)
fig.savefig(_out, dpi=300, bbox_inches='tight')
print(f"Saved {_out}")
