"""Figure 3 (add_neuron.pdf): what adding a third neuron does to a two-neuron SCN.

Two neurons with decoders at 71.87 and 41.09 degrees make a regular network. A
third decoder is added at angle theta, swept from 130 to 150 degrees, and the
network passes from periodic through a cascade of longer periods into chaos.

  (a) The connectivity the third neuron adds. W_ij = -D_i.D_j, so the diagonal
      is -1 and the 1-2 entry is fixed at -0.86. Only the entries that touch
      neuron 3 move with theta, and the two of them move over different ranges.
  (b) The Lyapunov exponent across theta, measured by accumulating the exact
      per-step Jacobian, and in closed form wherever the orbit is periodic:
      for a period-L orbit the return map is projective with matrix M, so the
      multiplier is |mu_2/mu_1| and the exponent is log|mu_2/mu_1| / L. The two
      agree to five decimals wherever both are defined, which is the check that
      the measured curve is not a numerical artefact.
  (c) A horseshoe at the second return. Two intervals on the first bound whose
      F^2 images each cover both of them give a 2x2 all-ones covering matrix,
      hence a semi-conjugacy onto the full 2-shift and entropy at least log 2.
      The intervals are searched for and their covering margins verified here,
      not hardcoded.
  (d,e,f) The orbit in the readout plane at three values of theta, with the
      period reported by the same closed-form route as panel (b).

The configuration is trial 258 of k3_chaotic.npz, the same one covering.py and
onestep_iter.py analyse. Figure numbering is 1 = 71.87 deg, 2 = 41.09 deg,
3 = the added decoder; the npz stores them in the order 1, 3, 2.

The theta sweep is the slow part and is cached next to this script.

Convention A (autoencoder): the decoder is the bound normal, alpha > 0, and
neuron i fires when D_i.y >= alpha_i. This figure predates the encoder
convention of Figure 1 and has not been migrated; see audit_alpha_convention.py.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle, Circle, Arc
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scn
import style

style.setup()
scn.RESET_RULE = 'immediate'

CACHE = os.path.join(HERE, '.cache_add_neuron.npz')
OUT = os.path.normpath(os.path.join(HERE, '..', 'figures', 'add_neuron.pdf'))

# ---------------------------------------------------------------------------
# the system
# ---------------------------------------------------------------------------
_z = np.load(os.path.join(HERE, 'k3_chaotic.npz'))
_D, _AL = _z['D'][0], _z['alphas'][0]            # trial 258
_ANG = np.degrees(np.arctan2(_D[:, 1], _D[:, 0]))

# npz order is (neuron 1, the added neuron, neuron 2); relabel to figure order
ANG1, ANG2, ANG_STORED = _ANG[0], _ANG[2], _ANG[1]
AL1, AL2, AL3 = _AL[0], _AL[2], _AL[1]

THETA_LO, THETA_HI = 130.0, 150.0
THETA_CONE = ANG2 + 90.0          # D_2.D_3 changes sign: the cone is lost
THETA_SHOW = (142.0, 143.5, 145.0)
THETA_HORSESHOE = 145.0

COL = [style.NEURON_COLORS[i] for i in range(3)]      # 1 blue, 2 orange, 3 green
NV, GY = style.COLORS['dark'], style.COLORS['gray']
C_IA, C_IB = '#000000', '#8E44AD'                     # I_a black, I_b purple
YELLOW, GREYFILL = '#F7E600', '#BFBFBF'


def build(theta):
    """The three-neuron system with the added decoder at angle theta."""
    ang = [ANG1, ANG2, float(theta)]
    Dm = [np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))]) for a in ang]
    return {'DS': Dm, 'ES': [scn.tangent_frame(d) for d in Dm],
            'alphas': [AL1, AL2, AL3], 'K': 3, 'N': 2}


def weights(theta):
    """W_ij = -D_i.D_j in figure numbering."""
    S = build(theta)
    D = np.array(S['DS'])
    return -(D @ D.T)


# ---------------------------------------------------------------------------
# numerics
# ---------------------------------------------------------------------------
def settle(S, n=6000, xi0=0.05):
    xi, bi = np.array([float(xi0)]), 0
    for _ in range(n):
        r = scn.step(xi, bi, S)
        if r[0] is None:
            return None, -1
        xi, bi = r
    return xi, bi


def lyap_measured(S, n_transient=4000, n_record=20000):
    """Exponent per SPIKE, by accumulating the exact per-step Jacobian.

    A reset can push another neuron over threshold, so one step can emit
    several spikes. Normalising by spikes rather than steps is what makes the
    axis label honest; in the cone regime the two coincide.
    """
    xi, bi = settle(S, n_transient)
    if xi is None:
        return np.nan
    total, spikes = 0.0, 0
    for _ in range(n_record):
        out = scn.step_jacobian(xi, bi, S)
        xi_new, bi_new, J = out[0], out[1], out[2]
        if xi_new is None or J is None:
            return np.nan
        _, _, casc = scn.step(xi, bi, S, return_spikes=True)
        total += np.log(max(abs(float(J[0, 0])), 1e-300))
        spikes += 1 + len(casc)
        xi, bi = xi_new, bi_new
    return total / spikes if spikes else np.nan


def itinerary(S, n_transient=6000, n_record=4000):
    """Transitions (bi, bj, cascade) and the xi before each, along the attractor."""
    xi, bi = settle(S, n_transient)
    if xi is None:
        return [], np.zeros(0)
    out, xis = [], []
    for _ in range(n_record):
        r = scn.step(xi, bi, S, return_spikes=True)
        if r[0] is None:
            break
        xi_new, bj, casc = r
        out.append((bi, bj, tuple(casc)))
        xis.append(float(np.atleast_1d(xi)[0]))
        xi, bi = xi_new, bj
    return out, np.array(xis)


def detect_period(trans, xis, max_period=400, tol=1e-9):
    """Period of the orbit, or 0.

    The symbol sequence repeating is not enough: with three bounds a chaotic
    orbit can run through a repeating window of bounds while xi keeps moving,
    which reports a short spurious period at exactly the angles where the
    figure needs to say "aperiodic". The state itself has to come back, so a
    candidate L is accepted only if xi returns to within tol.
    """
    key = [(b, c) for _, b, c in trans]
    n = len(key)
    for L in range(1, min(max_period, n // 3) + 1):
        tail = key[-3 * L:]
        if not (tail[:L] == tail[L:2 * L] == tail[2 * L:3 * L]):
            continue
        back = xis[-3 * L:]
        if np.max(np.abs(back[:L] - back[L:2 * L])) < tol:
            return L
    return 0


def lyap_closed(S):
    """log|mu_2/mu_1| per spike for a periodic orbit, else (nan, 0, 0).

    Composes the branch transition matrices around one period, carrying each
    branch's cascade, which return_map() does not do.
    """
    trans, xis = itinerary(S)
    L = detect_period(trans, xis)
    if not L:
        return np.nan, 0, 0
    cyc = trans[-L:]
    M = np.eye(S['N'])
    spikes = 0
    for bi, bj, casc in cyc:
        M = scn.transition_matrix(bi, bj, S, cascade=casc) @ M
        spikes += 1 + len(casc)
    ev = np.sort(np.abs(np.linalg.eigvals(M)))[::-1]
    if ev[0] <= 0 or not np.isfinite(ev).all():
        return np.nan, L, spikes
    return float(np.log(ev[1] / ev[0]) / spikes), L, spikes


def nth_return(S, xi0, n=1, maxit=900):
    """xi after the n-th return to bound 0, or nan."""
    xi, b, seen = np.array([float(xi0)]), 0, 0
    for _ in range(maxit):
        r = scn.step(xi, b, S)
        if r[0] is None:
            return np.nan
        xi, b = r
        if b == 0:
            seen += 1
            if seen == n:
                return float(xi[0])
    return np.nan


def attractor_range(S, n_transient=20000, n_record=120000):
    xi, bi = settle(S, n_transient)
    vis = []
    for _ in range(n_record):
        if bi == 0:
            vis.append(float(np.atleast_1d(xi)[0]))
        r = scn.step(xi, bi, S)
        if r[0] is None:
            break
        xi, bi = r
    return np.array(vis)


# ---------------------------------------------------------------------------
# panel (c): find two intervals whose F^2 images cover both
# ---------------------------------------------------------------------------
def monotone_branches(S, lo, hi, n=2400, min_width=2e-3, jump_tol=0.04):
    """Maximal runs of xi on which F^2 is continuous AND monotone.

    The map is piecewise projective, so the pieces are separated by partition
    boundaries. A branch therefore ends at a jump, and also wherever the slope
    changes sign, since a turning point means the grid has stepped across a
    boundary too narrow to resolve. Requiring monotonicity is what keeps a
    reported interval from being two branches glued into a V, whose image is a
    union rather than an interval and would not justify a covering.
    """
    g = np.linspace(lo, hi, n)
    f = np.array([nth_return(S, x, 2) for x in g])

    cuts = [0]
    for k in range(1, n):
        if not (np.isfinite(f[k]) and np.isfinite(f[k - 1])):
            cuts.append(k)
        elif abs(f[k] - f[k - 1]) > jump_tol:
            cuts.append(k)
        elif k >= 2 and np.isfinite(f[k - 2]):
            d1, d2 = f[k - 1] - f[k - 2], f[k] - f[k - 1]
            if d1 * d2 < 0:
                cuts.append(k)
    cuts.append(n)

    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        gs, fs = g[a:b], f[a:b]
        if len(gs) < 4 or not np.isfinite(fs).all():
            continue
        if gs[-1] - gs[0] < min_width:
            continue
        out.append((gs[0], gs[-1], fs[0], fs[-1]))
    return out


def find_horseshoe(S, lo, hi):
    """Two branches each of whose F^2 image covers both branches.

    Returns (Ia, Ib, margin) with the intervals ordered left to right and
    margin the smallest overshoot of any of the four coverings. A positive
    margin is what an interval-arithmetic version would be asked to certify.
    """
    brs = monotone_branches(S, lo, hi)
    best = None
    for i in range(len(brs)):
        for j in range(i + 1, len(brs)):
            A, B = brs[i], brs[j]
            Ia, Ib = (A[0], A[1]), (B[0], B[1])
            fa = (min(A[2], A[3]), max(A[2], A[3]))
            fb = (min(B[2], B[3]), max(B[2], B[3]))
            m = min(Ia[0] - fa[0], fa[1] - Ia[1],
                    Ib[0] - fa[0], fa[1] - Ib[1],
                    Ia[0] - fb[0], fb[1] - Ia[1],
                    Ib[0] - fb[0], fb[1] - Ib[1])
            if m <= 0:
                continue
            gap = max(Ib[0] - Ia[1], Ia[0] - Ib[1])
            if gap <= 0:
                continue        # overlapping or touching: not two distinct legs
            # Among valid witnesses prefer the widest-separated pair. Any
            # positive margin already proves the covering; separation is what
            # makes the two legs legible as distinct pieces of the partition.
            if best is None or gap > best[3]:
                best = (Ia, Ib, m, gap)
    return None if best is None else (best[0], best[1], best[2])


# ---------------------------------------------------------------------------
# the theta sweep, cached
# ---------------------------------------------------------------------------
def sweep(n_measured=420, n_closed=95, force=False):
    if os.path.exists(CACHE) and not force:
        z = np.load(CACHE)
        if len(z['th_m']) == n_measured:
            return z['th_m'], z['lam_m'], z['th_c'], z['lam_c']
    th_m = np.linspace(THETA_LO, THETA_HI, n_measured)
    lam_m = np.empty(n_measured)
    for k, t in enumerate(th_m):
        lam_m[k] = lyap_measured(build(t))
        if (k + 1) % 40 == 0:
            print('  measured %d/%d' % (k + 1, n_measured))
    th_c = np.linspace(THETA_LO, THETA_HI, n_closed)
    lam_c = np.empty(n_closed)
    for k, t in enumerate(th_c):
        lam_c[k] = lyap_closed(build(t))[0]
        if (k + 1) % 30 == 0:
            print('  closed form %d/%d' % (k + 1, n_closed))
    np.savez(CACHE, th_m=th_m, lam_m=lam_m, th_c=th_c, lam_c=lam_c)
    return th_m, lam_m, th_c, lam_c


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------
def panel_a(ax_m, ax_v):
    """Matrix, decoder sketch and network graph."""
    W_lo, W_hi = weights(THETA_LO), weights(THETA_HI)
    rng13 = sorted([W_lo[0, 2], W_hi[0, 2]])
    rng23 = sorted([W_lo[1, 2], W_hi[1, 2]])

    # --- the matrix --------------------------------------------------------
    ax_m.set_xlim(-0.08, 3.08); ax_m.set_ylim(3.08, -0.08)
    ax_m.set_aspect('equal'); ax_m.axis('off')
    fixed = {(0, 0): -1.0, (1, 1): -1.0, (2, 2): -1.0,
             (0, 1): W_lo[0, 1], (1, 0): W_lo[1, 0]}
    for i in range(3):
        for j in range(3):
            if (i, j) in fixed:
                v = fixed[(i, j)]
                shade = 0.23 + 0.20 * (v + 1.0) / 0.2 if v > -1 else 0.23
                fc, tc, txt = str(shade), 'white', (r'$%g$' % round(v, 2))
            elif {i, j} == {0, 2}:
                fc, tc, txt = GREYFILL, None, None
            else:
                fc, tc, txt = YELLOW, None, None
            ax_m.add_patch(Rectangle((j, i), 1, 1, fc=fc, ec='white', lw=2.0))
            if txt:
                ax_m.text(j + 0.5, i + 0.5, txt, ha='center', va='center',
                          color=tc, fontsize=13)
    for i in range(3):
        ax_m.text(-0.30, i + 0.5, '%d' % (i + 1), ha='right', va='center',
                  color=COL[i], fontsize=15)
    ax_m.add_patch(Rectangle((0, 0), 3, 3, fc='none', ec='black', lw=2.0))

    # --- the two varying ranges -------------------------------------------
    ax_v.set_xlim(0, 1); ax_v.set_ylim(0, 1); ax_v.axis('off')
    for k, (fc, r) in enumerate([(YELLOW, rng23), (GREYFILL, rng13)]):
        y = 0.70 - 0.46 * k
        ax_v.add_patch(Rectangle((0.02, y - 0.13), 0.16, 0.30,
                                 fc=fc, ec='black', lw=1.8))
        ax_v.text(0.24, y + 0.02, r'$%+.2f$ to $%+.2f$' % (r[0], r[1]),
                  ha='left', va='center', fontsize=14)


def draw_vectors(ax):
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-0.35, 1.30)
    ax.set_aspect('equal'); ax.axis('off')
    for ang, c in [(ANG1, COL[0]), (ANG2, COL[1]), (ANG_STORED, COL[2])]:
        v = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
        ax.annotate('', xy=tuple(v), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='-|>', color=c, lw=2.6,
                                    mutation_scale=18, shrinkA=0, shrinkB=0))
    ax.add_patch(Arc((0, 0), 1.05, 1.05, theta1=ANG2, theta2=ANG_STORED,
                     color=GY, lw=1.6))
    mid = np.deg2rad(0.5 * (ANG2 + ANG_STORED))
    ax.text(0.62 * np.cos(mid) - 0.10, 0.62 * np.sin(mid) + 0.06,
            r'$\theta$', color=GY, fontsize=17, ha='center', va='bottom')


def draw_graph(ax):
    ax.set_xlim(-1.35, 2.05); ax.set_ylim(-1.35, 1.05)
    ax.set_aspect('equal'); ax.axis('off')
    pos = {0: (-0.80, 0.52), 1: (0.80, 0.52), 2: (0.0, -0.80)}
    edges = [((0, 1), '0.28', 7.0), ((0, 2), GREYFILL, 5.5),
             ((1, 2), YELLOW, 5.5)]
    for (a, b), c, lw in edges:
        xa, ya = pos[a]; xb, yb = pos[b]
        ax.plot([xa, xb], [ya, yb], color='black', lw=lw + 2.2,
                solid_capstyle='round', zorder=1)
        ax.plot([xa, xb], [ya, yb], color=c, lw=lw,
                solid_capstyle='round', zorder=2)
    for i, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.36, fc='white', ec=COL[i], lw=3.4,
                            zorder=3))
        ax.text(x, y, '%d' % (i + 1), ha='center', va='center',
                color=COL[i], fontsize=16, zorder=4)
    ax.text(pos[2][0] + 0.50, pos[2][1], 'added', color=COL[2],
            fontsize=15, ha='left', va='center')


def panel_b(ax, th_m, lam_m, th_c, lam_c):
    ax.axhline(0.0, color=GY, ls='--', lw=1.1, zorder=1)
    ax.axvline(THETA_CONE, color=NV, ls=':', lw=1.4, zorder=1)
    ax.plot(th_m, lam_m, '-', color=NV, lw=2.0, label='measured', zorder=3)
    ok = np.isfinite(lam_c)
    ax.plot(th_c[ok], lam_c[ok], 'o', mfc='none', mec='#E377C2', mew=1.1,
            ms=4.5, label='closed form', linestyle='none', zorder=4)
    ax.set_xlabel(r'angle of the added decoder, $\theta$ (deg)')
    ax.set_ylabel(r'$\lambda_{\max}$ (nats per spike)')

    span = np.nanmax(lam_m) - np.nanmin(lam_m)
    ax.set_xlim(THETA_LO - 0.7, THETA_HI + 0.4)
    ax.set_ylim(np.nanmin(lam_m) - 0.08 * span, np.nanmax(lam_m) + 0.20 * span)
    ax.text(THETA_CONE - 0.40, ax.get_ylim()[0] + 0.03 * span, 'cone lost',
            rotation=90, ha='right', va='bottom', color=NV, fontsize=13)

    for t, lab in zip(THETA_SHOW, ['(d)', '(e)', '(f)']):
        k = int(np.argmin(np.abs(th_m - t)))
        ax.plot([t], [lam_m[k]], marker='v', color='black', ms=9, zorder=6,
                linestyle='none',
                label='drawn below' if lab == '(d)' else None)
        ax.annotate(lab, (t, lam_m[k]), textcoords='offset points',
                    xytext=(-2, 11), ha='center', fontsize=13)
    ax.legend(loc='upper left', frameon=False, fontsize=13)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def panel_c(ax, S, found):
    (ia, ib, margin) = found
    lo = min(ia[0], ib[0]); hi = max(ia[1], ib[1])
    pad = 0.55 * (hi - lo)
    xlo, xhi = lo - pad, hi + pad
    ax.axvspan(ia[0], ia[1], color=C_IA, alpha=0.13, lw=0)
    ax.axvspan(ib[0], ib[1], color=C_IB, alpha=0.13, lw=0)
    ax.axhspan(ia[0], ia[1], color=C_IA, alpha=0.13, lw=0)
    ax.axhspan(ib[0], ib[1], color=C_IB, alpha=0.13, lw=0)
    for I, c in [(ia, C_IA), (ib, C_IB)]:
        g = np.linspace(I[0], I[1], 160)
        f = np.array([nth_return(S, x, 2) for x in g])
        ax.plot(g, f, '-', color=c, lw=3.0, solid_capstyle='butt', zorder=4)
    lim = ax.get_ylim()
    d = np.linspace(min(xlo, lim[0]), max(xhi, lim[1]), 2)
    ax.plot(d, d, ls='--', lw=1.1, color=GY, zorder=1)
    ax.set_xlim(xlo, xhi)
    ax.set_xlabel(r'$\xi$')
    ax.set_ylabel(r'$F^2(\xi)$')
    ax.text(0.5 * (ia[0] + ia[1]), ax.get_ylim()[1], r'$I_a$', color=C_IA,
            ha='center', va='bottom', fontsize=14)
    ax.text(0.5 * (ib[0] + ib[1]), ax.get_ylim()[1], r'$I_b$', color=C_IB,
            ha='center', va='bottom', fontsize=14)
    ax.text(xlo, 0.5 * (ia[0] + ia[1]), r'$I_a$', color=C_IA,
            ha='left', va='bottom', fontsize=14)
    ax.text(xlo, 0.5 * (ib[0] + ib[1]), r'$I_b$', color=C_IB,
            ha='left', va='bottom', fontsize=14)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))


def plane_point(S, b, xi):
    return S['alphas'][b] * S['DS'][b] + S['ES'][b].ravel() * xi


def panel_orbit(ax, theta, n_steps=900, n_transient=4000, marks=None):
    S = build(theta)
    xi, bi = settle(S, n_transient)
    path, lands = [], {0: [], 1: [], 2: []}
    for _ in range(n_steps):
        y = plane_point(S, bi, float(np.atleast_1d(xi)[0]))
        lands[bi].append(y)
        path += [y, y + S['DS'][bi]]
        r = scn.step(xi, bi, S)
        if r[0] is None:
            break
        xi, bi = r
    P = np.array(path)
    ax.plot(P[:, 0], P[:, 1], '-', color=GY, lw=0.5, alpha=0.75, zorder=2)

    xl = (P[:, 0].min(), P[:, 0].max())
    yl = (P[:, 1].min(), P[:, 1].max())
    mx, my = 0.10 * (xl[1] - xl[0]), 0.10 * (yl[1] - yl[0])
    for b in range(3):
        d, a = S['DS'][b], S['alphas'][b]
        t = np.linspace(-6, 6, 2)
        foot = a * d
        tang = S['ES'][b].ravel()
        L = np.array([foot + tang * s for s in t])
        ax.plot(L[:, 0], L[:, 1], '-', color=COL[b], lw=1.5, alpha=0.65,
                zorder=1)
        if lands[b]:
            A = np.array(lands[b])
            ax.plot(A[:, 0], A[:, 1], '.', color=COL[b], ms=4.0, zorder=5,
                    linestyle='none')
    # the two horseshoe intervals, drawn where they live on the first bound,
    # so panel (c)'s abstract xi-intervals can be found in the plane
    if marks:
        for I, c, nm, dy in [(marks[0], C_IA, r'$I_a$', -0.13),
                             (marks[1], C_IB, r'$I_b$', 0.13)]:
            P0 = plane_point(S, 0, I[0])
            P1 = plane_point(S, 0, I[1])
            ax.plot([P0[0], P1[0]], [P0[1], P1[1]], '-', color=c, lw=4.0,
                    solid_capstyle='butt', zorder=7)
            mid = 0.5 * (P0 + P1)
            ax.annotate(nm, xy=tuple(mid), xycoords='data',
                        xytext=(-38, 26 * (1 if dy > 0 else -1) - 6),
                        textcoords='offset points', color=c, fontsize=14,
                        ha='center', va='center',
                        arrowprops=dict(arrowstyle='-', color=c, lw=1.2))

    ax.set_xlim(xl[0] - mx, xl[1] + mx)
    ax.set_ylim(yl[0] - my, yl[1] + my)
    ax.set_xlabel(r'$y_1$'); ax.set_ylabel(r'$y_2$')
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    return S


def main():
    print('configuration: trial %d' % _z['trial'][0])
    print('  decoders  1 %.4f deg, 2 %.4f deg, added = theta' % (ANG1, ANG2))
    print('  drives    %.6f %.6f %.6f' % (AL1, AL2, AL3))
    print('  cone lost at theta = %.4f deg' % THETA_CONE)

    print('theta sweep')
    th_m, lam_m, th_c, lam_c = sweep()

    print('horseshoe search at theta = %.2f' % THETA_HORSESHOE)
    Sh = build(THETA_HORSESHOE)
    vis = attractor_range(Sh)
    found = find_horseshoe(Sh, vis.min(), vis.max())
    if found is None:
        raise SystemExit('no covering pair found; widen the scan')
    (ia, ib, margin) = found
    print('  I_a = [%.5f, %.5f]' % ia)
    print('  I_b = [%.5f, %.5f]' % ib)
    print('  smallest covering margin = %.2e  (positive = covering holds)' % margin)

    fig = plt.figure(figsize=(15.2, 10.7))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.12],
                  hspace=0.36, wspace=0.40)

    ga = GridSpecFromSubplotSpec(3, 2, subplot_spec=gs[0, 0],
                                 height_ratios=[1.0, 0.44, 0.80],
                                 hspace=0.12, wspace=0.05)
    ax_m = fig.add_subplot(ga[0, :])
    ax_v = fig.add_subplot(ga[1, :])
    ax_s = fig.add_subplot(ga[2, 0])
    ax_g = fig.add_subplot(ga[2, 1])
    panel_a(ax_m, ax_v)
    draw_vectors(ax_s)
    draw_graph(ax_g)
    style.panel_label(ax_m, 'a', subtitle='What the neuron adds', y=1.06)

    ax_b = fig.add_subplot(gs[0, 1])
    panel_b(ax_b, th_m, lam_m, th_c, lam_c)
    style.panel_label(ax_b, 'b', subtitle=r'The exponent across $\theta$')

    ax_c = fig.add_subplot(gs[0, 2])
    panel_c(ax_c, Sh, found)
    style.panel_label(ax_c, 'c', subtitle=r'A horseshoe at $F^2$')

    for k, (t, L) in enumerate(zip(THETA_SHOW, 'def')):
        ax = fig.add_subplot(gs[1, k])
        panel_orbit(ax, t, marks=(ia, ib) if t == THETA_HORSESHOE else None)
        _, per, _ = lyap_closed(build(t))
        what = 'period %d' % per if per else 'aperiodic'
        style.panel_label(ax, L,
                          subtitle=r'$\theta=%g^\circ$: %s' % (t, what))

    fig.savefig(OUT, dpi=300, bbox_inches='tight')
    fig.savefig(OUT.replace('.pdf', '.png'), dpi=200, bbox_inches='tight')
    print('Saved', OUT)


if __name__ == '__main__':
    main()
