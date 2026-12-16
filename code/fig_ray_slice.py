"""Two figures: why the spike-then-decay step is a matrix, and why the
eigenvalue ratios of that matrix govern an orbit's stability.

Companion to derivation_tikz.pdf, which tracks one step in the readout plane.
These two show the object the step really acts on, the ray through the origin,
and then what a whole cycle does to those rays.

ray_slice.pdf
  (a) The landing point is fixed by the ray, not by the point on it:
      y' = alpha_j y+ / (D_j^T y+) is invariant under y+ -> s y+. Note the
      limit of that statement: rescaling divides every decay factor by s, so
      their ordering survives, but a bound with c_j > 1 at y+ can drop below
      1 at s y+ and take over the step. Which bound is reached is therefore
      ray-invariant only among the bounds still ahead, which is why the panel
      is drawn with K = 2, where no third bound can come in.
  (b) A point of a bound is a ray; the step carries rays to rays, and that
      assignment is the single matrix M_{j<-i} acting on (xi, 1). Equally
      spaced starting points arrive unequally spaced, which is the projective
      nonlinearity made visible.

eigenray.pdf
  (a) One cycle of those matrices multiplies into M_sigma, which leaves two
      rays invariant and stretches them by mu_1 and mu_2. The periodic orbit
      sits where the dominant one meets the bound. This panel exists to
      introduce u_1, u_2 and the two stretches before anything is done with
      them.
  (b) A neighbour of the orbit on the bound returns closer every cycle. Its
      ray turns onto u_1, and on the bound the gap to the orbit is multiplied
      by mu_2/mu_1 each time.

Everything is drawn in the readout plane. This is exact rather than an
analogy: y -> (U_i^T y, D_i^T y / alpha_i) is linear, carries the bound to the
slice {last coordinate = 1} and rays to rays, so homogeneous coordinates on a
bound are the readout itself in a different frame. The matrix drawn in
eigenray.pdf is M_sigma in that frame, with the same eigenvalues.

Conventions. One network throughout, so the four panels are the same circuit
seen from different places. theta1 only rotates the picture, since every
quantity is built from inner products: ray_slice uses 20 deg to put the decay
ray on a diagonal, eigenray uses 90 deg to lay the bound flat so the gaps
compare along one line. An eigenvector carries no scale, so u_1 and u_2 are
drawn at the length the panel uses and the arrows are true scale. Each panel
is framed to its own content at a shared axes aspect, so panels in one figure
share a shape but not a zoom. The figures are built near their printed width
(one beamer textwidth is about 14.5 cm) so the type lands at slide-body size.

Geometry: K = N = 2, decoder angle psi = 70 deg, drives alpha = (0.6, 0.6),
word sigma = (1, 2). That choice was picked against three competing demands:
mu_2/mu_1 near 0.5, so the gap in eigenray (b) roughly halves and stays
visible for several cycles; mu_1 near 1, so the stretch along the orbit ray
fits in the panel; and a wide admissible fan on the source bound with the
image points well separated, so the redistribution in ray_slice (b) reads.
Numbers come from scn.py, not from placed points.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import scn
import style

style.setup()

C = style.COLORS
NV = '#152B4A'        # dark navy, as in derivation_tikz.tex
BI = C['red']         # bound i
BJ = C['blue']        # bound j
AC = C['accent']      # readout, spike, decay
GY = C['gray']
GR = C['green']

FS = 18               # point and vector labels
FS_SM = 16            # secondary labels
FS_CAP = 18           # panel captions
FS_TTL = 20           # panel titles

PSI = np.deg2rad(70.0)
ALPHA = (0.6, 0.6)
WORD = [0, 1]

SYS_AB = scn.make_2d_system(np.deg2rad(20.0), PSI, *ALPHA)   # ray_slice
SYS_CD = scn.make_2d_system(np.deg2rad(90.0), PSI, *ALPHA)   # eigenray


# ── Geometry helpers ─────────────────────────────────────────────────────
def pt(s, b, xi):
    """Point on bound b at tangent coordinate xi."""
    return s['alphas'][b] * s['DS'][b] + s['ES'][b].ravel() * xi


def coord(s, b, y):
    """Tangent coordinate of readout y in bound b's frame."""
    return float(s['ES'][b].ravel() @ y)


def to_bound(s, b, y):
    """Slide y along its ray until it meets bound b."""
    return y * (s['alphas'][b] / (s['DS'][b] @ y))


def return_matrix(s):
    """One cycle of WORD, written in the readout frame of bound b_0.

    T carries the readout to homogeneous coordinates on the bound, so this is
    M_sigma in a different basis: same eigenvalues, eigenvectors as rays you
    can draw.
    """
    T = np.vstack([s['ES'][0].T, s['DS'][0][None, :] / s['alphas'][0]])
    return np.linalg.inv(T) @ scn.return_map(WORD, s) @ T


def bound_seg(ax, s, b, lo, hi, color, lw=2.4, label=None, lab_xi=None,
              lab_off=(0.0, 0.0)):
    p, q = pt(s, b, lo), pt(s, b, hi)
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, zorder=3,
            solid_capstyle='round')
    if label is not None:
        m = pt(s, b, hi if lab_xi is None else lab_xi)
        ax.text(m[0] + lab_off[0], m[1] + lab_off[1], label, color=color,
                fontsize=FS, ha='center', va='center', zorder=6)


def ray(ax, y, t0=0.0, t1=1.0, **kw):
    """Segment of the ray through y, parameterised as t*y."""
    kw.setdefault('color', GY)
    kw.setdefault('lw', 1.1)
    kw.setdefault('ls', (0, (4, 3)))
    kw.setdefault('zorder', 1)
    ax.plot([t0 * y[0], t1 * y[0]], [t0 * y[1], t1 * y[1]], **kw)


def arrow(ax, p, q, color, lw=1.9, shrink=5.0, ms=11, zorder=5, ls='-',
          alpha=1.0, style_='-|>', conn=None):
    kw = dict(arrowstyle=style_, mutation_scale=ms, color=color, lw=lw,
              shrinkA=shrink, shrinkB=shrink, zorder=zorder, linestyle=ls,
              alpha=alpha, joinstyle='round')
    if conn is not None:
        kw['connectionstyle'] = conn
    ax.add_patch(FancyArrowPatch((p[0], p[1]), (q[0], q[1]), **kw))


def origin(ax, off=(-0.04, -0.04), ha='right', va='top'):
    ax.plot(0, 0, 'o', color=NV, ms=6.5, zorder=6)
    ax.text(off[0], off[1], r'$\mathbf{0}$', color=NV, fontsize=FS_SM,
            ha=ha, va=va, zorder=6)


def frame(ax, x0, x1, y0, y1, aspect, pad=0.04):
    """Fit the content box, then grow the short side to the shared aspect."""
    w, h = (x1 - x0) * (1 + pad), (y1 - y0) * (1 + pad)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    ax.set_xlim(cx - w / 2, cx + w / 2)
    ax.set_ylim(cy - h / 2, cy + h / 2)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def caption(ax, text, y=-0.03):
    ax.text(0.5, y, text, transform=ax.transAxes, ha='center', va='top',
            fontsize=FS_CAP, color=NV, linespacing=1.4)


def finish(fig, axes, subs, name, w_pad=1.1):
    for a, l, s_ in zip(axes, 'abcd', subs):
        style.panel_label(a, l, subtitle=s_, fontsize=FS_TTL, y=1.02)
    fig.tight_layout(w_pad=w_pad, pad=0.3)
    here = os.path.dirname(os.path.abspath(__file__))
    for ext in ('pdf', 'png'):
        out = os.path.normpath(os.path.join(here, '..', 'figures',
                                            f'{name}.{ext}'))
        fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.03)
        print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════
# Figure 1: the step is a matrix on rays
# ═════════════════════════════════════════════════════════════════════════
S = SYS_AB
_orb, _, _ = scn.eigenvector_orbit(WORD, S)
YA, _, XIA = _orb[0]
YB = _orb[1][0]
YP = (S['alphas'][0] + 1) * S['DS'][0] + S['ES'][0].ravel() * XIA[0]

A1 = 1.14
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9))

# ── (a) Only the ray matters ─────────────────────────────────────────────
ax = axes[0]
S_EXTRA = (1.20, 1.40)

bound_seg(ax, S, 0, -0.25, 1.35, BI, label=r'$\mathcal{B}_i$', lab_xi=1.35,
          lab_off=(-0.13, 0.09))
bound_seg(ax, S, 1, -1.50, 0.18, BJ, label=r'$\mathcal{B}_j$', lab_xi=-1.50,
          lab_off=(0.10, -0.14))
origin(ax)
ray(ax, YP, 0.0, max(S_EXTRA) + 0.10, color=GY, lw=1.2)

arrow(ax, YA, YP, AC, lw=1.5, shrink=7, alpha=0.40)
ax.plot(*YA, 'o', color=BI, ms=8.5, zorder=6)
ax.text(YA[0] - 0.11, YA[1] + 0.02, r'$\mathbf{y}$', color=BI, fontsize=FS,
        ha='right', va='bottom', zorder=6)

for s_ in S_EXTRA:
    ax.plot(*(s_ * YP), 'o', mfc='white', mec=AC, mew=1.6, ms=7.5, zorder=6)
ax.plot(*YP, 'o', color=AC, ms=8.5, zorder=6)
ax.text(YP[0] + 0.10, YP[1] - 0.04, r'$\mathbf{y}^+$', color=AC, fontsize=FS,
        ha='left', va='top', zorder=6)
ax.text(S_EXTRA[-1] * YP[0] + 0.07, S_EXTRA[-1] * YP[1] + 0.05,
        r'$s\,\mathbf{y}^+$', color=AC, fontsize=FS_SM, ha='left',
        va='bottom', zorder=6)

arrow(ax, S_EXTRA[-1] * YP, YB, AC, lw=2.1, shrink=8, ms=12)
ax.plot(*YB, 'o', color=BJ, ms=9.5, zorder=7)
ax.text(YB[0] + 0.06, YB[1] - 0.10, r"$\mathbf{y}'$", color=BJ, fontsize=FS,
        ha='center', va='top', zorder=7)

caption(ax, r"$\mathbf{y}'=\alpha_j\,\mathbf{y}^+\!/"
            r"(\mathbf{D}_j^{\!\top}\mathbf{y}^+)$")
frame(ax, -0.24, 2.02, -0.18, 1.78, A1)

# ── (b) One matrix on rays ───────────────────────────────────────────────
ax = axes[1]
XIS = np.linspace(0.15, 1.05, 5)
COLS = [plt.get_cmap('viridis')(v) for v in np.linspace(0.08, 0.86, len(XIS))]

bound_seg(ax, S, 0, 0.00, 1.25, BI, label=r'$\mathcal{B}_i$', lab_xi=1.25,
          lab_off=(-0.13, 0.09))
bound_seg(ax, S, 1, -1.42, 0.10, BJ, label=r'$\mathcal{B}_j$', lab_xi=-1.42,
          lab_off=(0.10, -0.14))
origin(ax)

for xi, col in zip(XIS, COLS):
    p = pt(S, 0, xi)
    xi_n, bj = scn.step(np.array([xi]), 0, S)
    assert bj == 1, f'xi={xi} lands on bound {bj}, not 1'
    q = pt(S, 1, float(xi_n[0]))
    ray(ax, p, 0.0, 1.0, color=col, lw=1.2, ls=(0, (3, 2.6)), zorder=2)
    ray(ax, q, 0.0, 1.0, color=col, lw=1.6, ls='-', zorder=2)
    ax.plot(*p, 'o', color=col, ms=7.5, mec='white', mew=0.8, zorder=6)
    ax.plot(*q, 'o', color=col, ms=7.5, mec='white', mew=0.8, zorder=6)

arrow(ax, pt(S, 0, 1.12) + np.array([0.15, 0.05]),
      pt(S, 1, -1.10) + np.array([0.05, 0.30]), NV, lw=1.9, shrink=3, ms=13,
      conn='arc3,rad=-0.30', zorder=7)
ax.text(0.68, 0.84, r'$\mathbf{M}_{j\leftarrow i}$', transform=ax.transAxes,
        color=NV, fontsize=FS + 2, ha='center', va='bottom', zorder=7)

caption(ax, r'$\tilde{\boldsymbol{\xi}}=(\boldsymbol{\xi}^{\!\top}\!,1)^'
            r"{\!\top}$,   $\tilde{\boldsymbol{\xi}}'\propto"
            r'\mathbf{M}_{j\leftarrow i}\,\tilde{\boldsymbol{\xi}}$')
frame(ax, -0.18, 1.74, -0.16, 1.56, A1)

finish(fig, axes, ['Only the ray matters', 'One matrix on rays'],
       'ray_slice')

# ═════════════════════════════════════════════════════════════════════════
# Figure 2: a cycle, its two rays, and what neighbours do
# ═════════════════════════════════════════════════════════════════════════
S = SYS_CD
_orb, EVALS, _ = scn.eigenvector_orbit(WORD, S)
Y0, _, XI0 = _orb[0]
MU1, MU2 = EVALS[0].real, EVALS[1].real
RATIO = MU2 / MU1

A_SIG = return_matrix(S)
_w, _V = np.linalg.eig(A_SIG)
_o = np.argsort(np.abs(_w))[::-1]
U1 = _V[:, _o[0]].real
U2 = _V[:, _o[1]].real
U1 = U1 / np.linalg.norm(U1) * np.linalg.norm(Y0)   # u_1 reaches the orbit
U2 = U2 / np.linalg.norm(U2) * 0.70                 # u_2 at the drawn length
if U1 @ Y0 < 0:
    U1 = -U1
if U2[0] < 0:
    U2 = -U2

# Keep this near the panels' own content aspect: a wider view box than the
# drawing needs costs magnification, since the slide fixes the panel width.
A2 = 1.30
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5))

# ── (a) The orbit is a fixed ray ─────────────────────────────────────────
ax = axes[0]
bound_seg(ax, S, 0, -0.22, 1.00, BI, label=r'$\mathcal{B}_{b_0}$',
          lab_xi=-0.22, lab_off=(0.02, 0.13))
origin(ax, off=(0.05, -0.02), ha='left')

ray(ax, U1, 0.0, 1.46, color=NV, lw=1.4, ls='-', zorder=2)
ray(ax, U2, 0.0, 1.20, color=GR, lw=1.4, ls='-', zorder=2)

# The tie between the two coordinate systems, which is the point of the panel:
# u_1 is the arrow from the origin to the orbit's point on the bound, and xi*
# is that same point measured along the bound from its foot. One is a vector,
# the other a position, and they name the same state.
_FOOT = S['alphas'][0] * S['DS'][0]
ax.plot([0, _FOOT[0]], [0, _FOOT[1]], color=GY, lw=1.0, ls=(0, (3, 2.5)),
        zorder=1)
ax.plot(*_FOOT, 'o', color=NV, ms=6, zorder=7)
ax.text(_FOOT[0] + 0.04, _FOOT[1] - 0.08, r'$\boldsymbol{\xi}=0$', color=NV,
        fontsize=FS_SM, ha='left', va='top', zorder=7)

arrow(ax, np.zeros(2), U1, NV, lw=2.0, shrink=5)
_m = 0.5 * U1
ax.text(_m[0] + 0.12, _m[1] + 0.09, r'$\mathbf{u}_1$', color=NV, fontsize=FS,
        ha='center', va='center', zorder=7)

_n = S['DS'][0] * 0.10
_p, _q = _FOOT + _n, Y0 + _n
ax.add_patch(FancyArrowPatch((_p[0], _p[1]), (_q[0], _q[1]),
                             arrowstyle='|-|,widthA=2.6,widthB=2.6',
                             mutation_scale=4, color=NV, lw=1.6,
                             shrinkA=0, shrinkB=0, zorder=6))
ax.text(0.5 * (_p[0] + _q[0]), _p[1] + 0.05, r'$\boldsymbol{\xi}^*$',
        color=NV, fontsize=FS, ha='center', va='bottom', zorder=7)

arrow(ax, Y0, MU1 * Y0, NV, lw=2.0, shrink=6)
ax.text(MU1 * Y0[0] + 0.06, MU1 * Y0[1] + 0.01, r'$\times\,\mu_1$', color=NV,
        fontsize=FS, ha='left', va='center', zorder=7)
arrow(ax, U2, MU2 * U2, GR, lw=2.0, shrink=6)
ax.text(U2[0] + 0.07, U2[1] - 0.02, r'$\times\,\mu_2$', color=GR,
        fontsize=FS, ha='left', va='top', zorder=7)

ax.text(1.16 * U2[0] + 0.05, 1.16 * U2[1] + 0.02, r'$\mathbf{u}_2$',
        color=GR, fontsize=FS, ha='left', va='bottom', zorder=7)

ax.plot(*Y0, 'o', color=NV, ms=9, zorder=8)
ax.plot(*(MU1 * Y0), 'o', mfc='white', mec=NV, mew=1.7, ms=7.5, zorder=8)
ax.plot(*U2, 'o', mfc='white', mec=GR, mew=1.7, ms=7.5, zorder=8)
ax.plot(*(MU2 * U2), 'o', mfc='white', mec=GR, mew=1.7, ms=7.5, zorder=8)

caption(ax, r'$\mathbf{M}_\sigma\,\mathbf{u}_k=\mu_k\,\mathbf{u}_k$,'
            r'   $|\mu_1|>|\mu_2|$'
            '\n'
            r'$\boldsymbol{\xi}^*$ : where $\mathbf{u}_1$ meets '
            r'$\mathcal{B}_{b_0}$')
frame(ax, -1.06, 0.74, -0.20, 1.00, A2)

# ── (b) Neighbours fall onto it ──────────────────────────────────────────
ax = axes[1]
# A real trajectory, not the linearisation: step the actual map and insist it
# keeps firing the prescribed word, so the dots are a trajectory the network
# would run. Past a starting gap of about 0.47 it leaves the branch.
GAP0 = 0.46
_xi, ITER = XI0[0] + GAP0, [XI0[0] + GAP0]
for _k in range(3):
    for _b in WORD:                      # one cycle = one pass of the word
        _nxt, _bj = scn.step(np.array([_xi]), _b, S)
        assert _bj == WORD[(WORD.index(_b) + 1) % len(WORD)], (
            f'neighbour left the word at cycle {_k}, bound {_b} -> {_bj}')
        _xi = float(_nxt[0])
    ITER.append(_xi)

bound_seg(ax, S, 0, -0.22, 1.18, BI, label=r'$\mathcal{B}_{b_0}$',
          lab_xi=-0.22, lab_off=(0.02, 0.13))
origin(ax, off=(0.05, -0.02), ha='left')
ray(ax, U1, 0.0, 1.30, color=NV, lw=1.4, ls='-', zorder=2)
# Below the bound, everything to the right of u_1 is clear of the fan.
ax.text(0.55 * U1[0] + 0.06, 0.55 * U1[1], r'$\mathbf{u}_1$', color=NV,
        fontsize=FS, ha='left', va='center', zorder=7)

for k, xi in enumerate(ITER):
    p = pt(S, 0, xi)
    ray(ax, p, 0.0, 1.0, color=GR, lw=1.1, ls=(0, (3, 2.6)), zorder=1)
    ax.plot(*p, 'o', color=GR, ms=8 if k == 0 else 7, zorder=8)

# Only the first hop carries an arrow: three of them crowd a span that is
# shrinking by design, and the dot spacing already reads as the decay.
_p0, _p1 = pt(S, 0, ITER[0]), pt(S, 0, ITER[1])
arrow(ax, _p0 + np.array([0.0, 0.06]), _p1 + np.array([0.0, 0.06]), GR,
      lw=1.6, shrink=1, ms=10, conn='arc3,rad=0.50', zorder=6)
ax.text(0.5 * (_p0[0] + _p1[0]), _p0[1] + 0.21, 'one cycle', color=GR,
        fontsize=FS_SM, ha='center', va='bottom', zorder=9)

ax.plot(*Y0, 'o', color=NV, ms=9, zorder=9)
ax.text(Y0[0] + 0.06, Y0[1] + 0.05, r'$\boldsymbol{\xi}^*$', color=NV,
        fontsize=FS, ha='left', va='bottom', zorder=9)
ax.text(_p0[0], _p0[1] - 0.07, 'start', color=GR, fontsize=FS_SM,
        ha='center', va='top', zorder=9)

caption(ax, r'the gap closes by $\mu_2/\mu_1$ each cycle')
frame(ax, -1.26, 0.26, -0.20, 1.00, A2)

finish(fig, axes, ['The orbit is a fixed ray', 'Neighbours fall onto it'],
       'eigenray')

# ── Diagnostics ──────────────────────────────────────────────────────────
print(f'  mu1={MU1:.4f}  mu2={MU2:.4f}  mu2/mu1={RATIO:.4f}  '
      f'margin={scn.admissibility_margin(WORD, SYS_CD):.4f}')
print('  gaps:', '  '.join(f'{x - XI0[0]:+.4f}' for x in ITER))
print('  drawn shrinks:', '  '.join(
    f'{(ITER[k + 1] - XI0[0]) / (ITER[k] - XI0[0]):.4f}'
    for k in range(len(ITER) - 1)))
