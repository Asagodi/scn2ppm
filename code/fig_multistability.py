"""Multistability at fixed parameters: from a symmetric pair to a ring of states.

All four panels are drawn by this one script into a single figure, so panel labels
and subtitles align exactly (no LaTeX-side minipage composition).

  (a) Chirality pair   - K=N=3 symmetric SCN, alpha=0.7: the two mirror-image orbits
                         sigma=(1,2,3) and (1,3,2), top-down along the (1,1,1) axis.
                         Same construction as fig_multistability_topdown.py.
  (b) Ring of states   - K=8 neurons, N=5: eight coexisting orbits, each using two
                         neighbouring neurons, whose mean readouts lie on a circle.
  (c) Overlap          - each neuron fires in exactly two states; neighbours share one.
  (d) Convergence      - random initial conditions settle onto the eight states.

Ring construction (Convention B, constant input on the drive axis):
  E_i = (e0, e1 cos th_i, e1 sin th_i, e2 cos 2th_i, e2 sin 2th_i)   (unit norm)
  D_i = (d0, -d1 cos th_i, -d1 sin th_i, d2 cos 2th_i, d2 sin 2th_i)
  V_i = E_i.(x - y); spike when E_i.y = alpha; dy/dt = -y; spike of i: y -> y + D_i.
The interaction profile g(m) = E_{i+m}.D_i = A - B cos(m u) + |C| cos(2 m u), u = 2 pi/K,
gives two-neuron states when g(1) < g(0) < g(2), i.e.
  (1-cos u)/(1-cos 2u) < |C|/B < (1-cos 2u)/(1-cos 4u)   (for K=8: 0.293 ... 0.500).
Two harmonics, hence N=5, are needed: one harmonic makes g a single cosine, which
cannot satisfy both inequalities.
"""

import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scn import step as scn_step
import style

style.setup()

PI = np.pi

# ══════════════════════════════════════════════════════════════════════════
# (a) Chirality pair: K = N = 3 symmetric SCN
# ══════════════════════════════════════════════════════════════════════════
NEURON_COL = {1: '#B03A2E', 2: '#1F4E79', 3: '#1E7A48'}
ORBIT_COL = {'A': '#F5F5F5', 'B': '#2C3E50'}
DECAY_COL = '#7F8C8D'
ALPHA3 = 0.7


def make_3d_symmetric(alphas, cos_psi_target=0.507):
    """Three unit decoders on a cone about (1,1,1), with tangent frames."""
    axis = np.array([1, 1, 1]) / np.sqrt(3)
    ct = np.sqrt((1 - cos_psi_target) / 1.5)
    st = np.sqrt(1 - ct ** 2)
    e = [np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.])]
    e_perp = [ei - (ei @ axis) * axis for ei in e]
    e_perp = [ei / np.linalg.norm(ei) for ei in e_perp]
    DS = [ct * e_perp[i] + st * axis for i in range(3)]
    DS = [d / np.linalg.norm(d) for d in DS]

    def tangent_frame(d):
        z = np.array([0., 0, 1.]) if abs(d[2]) < 0.9 else np.array([0., 1., 0])
        u1 = np.cross(d, z); u1 /= np.linalg.norm(u1)
        u2 = np.cross(d, u1); u2 /= np.linalg.norm(u2)
        return np.column_stack([u1, u2])

    ES = [tangent_frame(d) for d in DS]
    cos_psi = np.array([[DS[i] @ DS[j] for j in range(3)] for i in range(3)])
    return {'DS': DS, 'ES': ES, 'alphas': list(alphas), 'K': 3, 'N': 3,
            'cos_psi_matrix': cos_psi}


SYS3 = make_3d_symmetric([ALPHA3] * 3)
DS3, ES3, AL3 = SYS3['DS'], SYS3['ES'], SYS3['alphas']
AXIS = np.array([1, 1, 1]) / np.sqrt(3)
_E1 = DS3[0] - (DS3[0] @ AXIS) * AXIS
_E1 /= np.linalg.norm(_E1)
_E2 = np.cross(AXIS, _E1)
proj3 = lambda y: np.array([y @ _E1, y @ _E2])


def simulate_orbit3(bi0, xi0, n_warm=2000):
    xi, bi = np.array(xi0), bi0
    for _ in range(n_warm):
        xi_next, bj = scn_step(xi, bi, SYS3)
        if bj is None or bj < 0:
            return None
        xi, bi = xi_next, bj
    ys, bs = [], []
    for _ in range(9):
        ys.append(AL3[bi] * DS3[bi] + ES3[bi] @ xi)
        bs.append(bi)
        xi_next, bj = scn_step(xi, bi, SYS3)
        if bj is None or bj < 0:
            break
        xi, bi = xi_next, bj
    return np.array(ys), np.array(bs)


def chirality_orbits():
    """The two mirror-image period-3 orbits, found from random starts."""
    np.random.seed(0)
    orbA = orbB = None
    for _ in range(80):
        xi0 = np.random.uniform(-0.4, 0.4, size=2)
        for bi0 in (0, 1, 2):
            r = simulate_orbit3(bi0, xi0)
            if r is None:
                continue
            w = tuple(r[1][:3])
            can = min(w[i:] + w[:i] for i in range(3))
            if can == (0, 1, 2) and orbA is None:
                orbA = r
            elif can == (0, 2, 1) and orbB is None:
                orbB = r
        if orbA is not None and orbB is not None:
            break
    return orbA, orbB


def segments3(orb):
    ys, bs = orb
    return [(ys[k], ys[k] + DS3[bs[k]], ys[(k + 1) % len(ys)], bs[k]) for k in range(3)]


def panel_chirality(ax):
    orbA, orbB = chirality_orbits()
    segsA, segsB = segments3(orbA), segments3(orbB)
    z_spike = orbA[0][0] @ AXIS
    lim = 0.5

    def bound_endpoints(i, z, half=lim * 1.6):
        dp = proj3(DS3[i])
        n_hat = dp / (np.linalg.norm(dp) + 1e-9)
        tangent = np.array([-n_hat[1], n_hat[0]])
        center = ((AL3[i] - z * (DS3[i] @ AXIS)) / np.linalg.norm(dp)) * n_hat
        return center - half * tangent, center + half * tangent

    pts = {key: {b: y for y, b in zip(*orb)} for key, orb in (('A', orbA), ('B', orbB))}
    for i in range(3):
        col = NEURON_COL[i + 1]
        p1, p2 = bound_endpoints(i, z_spike)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], ls=(0, (6, 4)), color=col, lw=2.0,
                alpha=0.85, zorder=2)
        mid = 0.5 * (proj3(pts['A'][i]) + proj3(pts['B'][i]))
        n_hat = proj3(DS3[i]) / np.linalg.norm(proj3(DS3[i]))
        lab = mid - n_hat * 0.06
        ax.text(lab[0], lab[1], rf'$\mathcal{{B}}_{{{i + 1}}}$', color=col, fontsize=16,
                ha='center', va='center', style='italic', weight='bold',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec=col, lw=1.2, alpha=0.95))
    ax.axhline(0, color='#cccccc', ls=':', lw=0.8, alpha=0.5, zorder=1)
    for segs in (segsA, segsB):
        for y_pre, y_post, y_next, bi in segs:
            ax.annotate('', xy=proj3(y_post), xytext=proj3(y_pre),
                        arrowprops=dict(arrowstyle='-|>', color=NEURON_COL[bi + 1], lw=2.4,
                                        mutation_scale=18), zorder=6)
            ax.annotate('', xy=proj3(y_next), xytext=proj3(y_post),
                        arrowprops=dict(arrowstyle='-|>', color=DECAY_COL, lw=1.5,
                                        mutation_scale=16, alpha=0.85), zorder=5)
    for segs, key, txt in ((segsA, 'A', '#111'), (segsB, 'B', '#F5F5F5')):
        for y_pre, _, _, bi in segs:
            p = proj3(y_pre)
            ax.plot(p[0], p[1], 'o', color=ORBIT_COL[key], markersize=15, mec='#111',
                    mew=1.3, zorder=10)
            ax.text(p[0], p[1], str(bi + 1), color=txt, ha='center', va='center',
                    fontsize=10, weight='bold', zorder=11)
    ax.plot(0, 0, marker='+', color='#333', markersize=13, mew=2.2, zorder=15)
    ax.text(0.02, 0.02, r'$\bar{y}$', fontsize=14, ha='left', va='bottom', color='#333',
            weight='bold')
    ax.legend(handles=[
        Line2D([0], [0], marker='o', color='w', mec='#111', mew=1.3, mfc=ORBIT_COL['A'],
               markersize=13, label=r'$\sigma=(1,2,3)$', linestyle=''),
        Line2D([0], [0], marker='o', color='w', mec='#111', mew=1.3, mfc=ORBIT_COL['B'],
               markersize=13, label=r'$\sigma=(1,3,2)$', linestyle=''),
        Line2D([0], [0], color=NEURON_COL[1], lw=2.6, label='spike'),
        Line2D([0], [0], color=DECAY_COL, lw=2.0, label='decay'),
    ], loc='lower left', fontsize=11, framealpha=0.96, edgecolor='#888')
    ax.set_aspect('equal')
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xticks([]); ax.set_yticks([])


# ══════════════════════════════════════════════════════════════════════════
# (b)-(d) Ring of two-neuron states: K = 8 neurons, N = 5
# ══════════════════════════════════════════════════════════════════════════
K, ALPHA, RATIO = 8, 0.5, 0.40
TH = 2 * PI * np.arange(K) / K
E0, E1c = 0.8, 0.5
E2c = np.sqrt(1 - E0 ** 2 - E1c ** 2)
D1c = 0.6
D2c = RATIO * E1c * D1c / E2c
D0c = np.sqrt(1 - D1c ** 2 - D2c ** 2)
E = np.stack([np.full(K, E0), E1c * np.cos(TH), E1c * np.sin(TH),
              E2c * np.cos(2 * TH), E2c * np.sin(2 * TH)], 1)
D = np.stack([np.full(K, D0c), -D1c * np.cos(TH), -D1c * np.sin(TH),
              D2c * np.cos(2 * TH), D2c * np.sin(2 * TH)], 1)


def state_colors(angles):
    """Cyclic CIELAB wheel: hue encodes the state's angle on the ring."""
    try:
        from skimage.color import lab2rgb
    except ImportError:
        def lab2rgb(lab):
            L, a_, b_ = lab[..., 0], lab[..., 1], lab[..., 2]
            fy = (L + 16) / 116
            fx, fz = fy + a_ / 500, fy - b_ / 200
            finv = lambda t: np.where(t > 6 / 29, t ** 3, 3 * (6 / 29) ** 2 * (t - 4 / 29))
            xyz = np.stack([0.95047 * finv(fx), finv(fy), 1.08883 * finv(fz)], -1)
            M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415],
                          [0.0557, -0.2040, 1.0570]])
            lin = xyz @ M.T
            return np.where(lin <= 0.0031308, 12.92 * lin,
                            1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    angles = np.asarray(angles, dtype=float)
    lab = np.column_stack((np.full_like(angles, 65.0), 60 * np.cos(angles),
                           60 * np.sin(angles))).reshape(1, -1, 3)
    return np.clip(lab2rgb(lab)[0], 0, 1)


def ring_step(y):
    p = E @ y
    tj = np.full(K, np.inf)
    past = p <= ALPHA
    tj[past] = 0.0
    ok = ~past
    tj[ok] = np.log(p[ok] / ALPHA)
    j = int(np.argmin(tj))
    return j, tj[j], y * np.exp(-tj[j]) + D[j]


def ring_orbit(y, n_transient=2500, n_record=700):
    ys, js, dts = [], [], []
    for it in range(n_transient + n_record):
        j, dt, y = ring_step(y)
        if it >= n_transient:
            ys.append(y.copy()); js.append(j); dts.append(dt)
    ys, js, dts = np.array(ys), np.array(js), np.array(dts)
    for m in range(1, n_record // 2):
        if np.abs(ys[-1] - ys[-1 - m]).max() < 1e-8 * (1 + np.abs(ys[-1]).max()):
            n = np.bincount(js[-m:], minlength=K)
            P = dts[-m:].sum()
            post = ys[-m:]
            pre = np.vstack([ys[-m - 1], post[:-1]]) * np.exp(-dts[-m:])[:, None]
            return dict(j=js[-m:], post=post, pre=pre, P=P, rate=n / P, ybar=n @ D / P,
                        key=frozenset(tuple(np.round(v, 6)) for v in post))
    return None


def ring_states(rng):
    states = {}
    while len(states) < K:
        y0 = np.concatenate([[ALPHA / E0 + abs(rng.normal(0, 1.5))], rng.normal(0, 0.8, 4)])
        o = ring_orbit(y0)
        if o is not None:
            states.setdefault(o['key'], o)
    out = sorted(states.values(), key=lambda s: np.arctan2(s['ybar'][2], s['ybar'][1]) % (2 * PI))
    ang = np.array([np.arctan2(s['ybar'][2], s['ybar'][1]) % (2 * PI) for s in out])
    return out, ang


def panel_ring(ax, states, cols):
    for s, col in zip(states, cols):
        for k in range(len(s['j'])):
            a_, b_, c_ = s['post'][k - 1], s['pre'][k], s['post'][k]
            ax.plot([a_[1], b_[1]], [a_[2], b_[2]], [a_[0], b_[0]], color=col, lw=1.2,
                    ls='--', alpha=0.9)
            ax.plot([b_[1], c_[1]], [b_[2], c_[2]], [b_[0], c_[0]], color=col, lw=2.6)
        ax.scatter(s['ybar'][1], s['ybar'][2], s['ybar'][0], s=70, color=col,
                   edgecolor='k', linewidth=0.9, depthshade=False)
    tt = np.linspace(0, 2 * PI, 200)
    rho = np.mean([np.hypot(s['ybar'][1], s['ybar'][2]) for s in states])
    zb = np.mean([s['ybar'][0] for s in states])
    ax.plot(rho * np.cos(tt), rho * np.sin(tt), np.full_like(tt, zb), color='0.5',
            lw=1.1, ls='--')
    ax.set_xlabel('$y_1$', labelpad=2); ax.set_ylabel('$y_2$', labelpad=2)
    ax.set_zlabel('$y_0$', labelpad=2)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.set_major_locator(MaxNLocator(3))
    ax.view_init(elev=22, azim=-60)
    ax.set_box_aspect((1, 1, 0.9))


def panel_overlap(ax, states, ang, cols):
    act = [np.nonzero(s['rate'])[0] for s in states]
    for si, (a_, col) in enumerate(zip(act, cols)):
        for i in a_:
            ax.plot(ang[si], i + 1, 'o', ms=11, mfc=col, mec='k', mew=0.9, zorder=3)
    for i in range(K):
        ss = [si for si in range(K) if i in act[si]]
        lo, hi = ang[ss].min(), ang[ss].max()
        if hi - lo > PI:
            lo, hi = hi - 2 * PI, lo
        ax.plot([lo, hi], [i + 1, i + 1], color='0.75', lw=6, solid_capstyle='round', zorder=1)
        if lo < 0:
            ax.plot([lo + 2 * PI, hi + 2 * PI], [i + 1, i + 1], color='0.75', lw=6,
                    solid_capstyle='round', zorder=1)
    ax.set_xlim(0, 2 * PI); ax.set_xticks([0, PI, 2 * PI])
    ax.set_xticklabels(['0', r'$\pi$', r'$2\pi$'])
    ax.set_ylim(0.3, K + 0.7); ax.set_yticks([1, 4, 8])
    ax.set_xlabel('state angle (rad)'); ax.set_ylabel('neuron')
    return act


def panel_convergence(ax, ang, cols, rng, t_end=25.0, n_runs=200):
    counts = np.zeros(K, int)
    for _ in range(n_runs):
        y = np.concatenate([[ALPHA / E0 + abs(rng.normal(0, 1.5))], rng.normal(0, 0.9, 4)])
        t, rec = 0.0, []
        while t < t_end:
            j, dt, y = ring_step(y)
            t += dt
            rec.append((t, np.arctan2(y[2], y[1]) % (2 * PI)))
        rec = np.array(rec)
        fin = int(np.argmin(np.abs((ang - rec[-1, 1] + PI) % (2 * PI) - PI)))
        counts[fin] += 1
        a_ = rec[:, 1]
        br = np.nonzero(np.abs(np.diff(a_)) > PI)[0] + 1
        ax.plot(np.insert(rec[:, 0], br, np.nan), np.insert(a_, br, np.nan),
                color=cols[fin], lw=0.7, alpha=0.8)
    ax.scatter(np.full(K, t_end), ang, s=45, c=cols, edgecolors='k', linewidths=0.9,
               zorder=4, clip_on=False)
    ax.set_xlim(0, t_end); ax.set_ylim(0, 2 * PI)
    ax.set_yticks([0, PI, 2 * PI]); ax.set_yticklabels(['0', r'$\pi$', r'$2\pi$'])
    ax.set_xlabel(r'time ($\tau$)'); ax.set_ylabel('readout azimuth (rad)')
    ax.xaxis.set_major_locator(MaxNLocator(4))
    return counts


def make_figure():
    """Draw all four panels into one figure and save it."""
    rng = np.random.RandomState(3)
    states, ang = ring_states(rng)
    cols = state_colors(ang)

    fig = plt.figure(figsize=(13.0, 9.8))
    axA = fig.add_subplot(2, 2, 1)
    axB = fig.add_subplot(2, 2, 2, projection='3d')
    axC = fig.add_subplot(2, 2, 3)
    axD = fig.add_subplot(2, 2, 4)

    panel_chirality(axA)
    panel_ring(axB, states, cols)
    act = panel_overlap(axC, states, ang, cols)
    counts = panel_convergence(axD, ang, cols, rng)

    for ax, letter, sub in ((axA, 'a', 'Chirality pair'), (axB, 'b', 'Ring of states'),
                            (axC, 'c', 'Overlap'), (axD, 'd', 'Convergence')):
        style.panel_label(ax, letter, subtitle=sub, fontsize=18, y=1.02)

    g = E @ D[0]
    margin = min(min(E[k] @ y - ALPHA for k in range(K) if k not in act[0])
                 for y in np.vstack([states[0]['post'], states[0]['pre']]))
    print(f"profile g(0..3) = {np.round(g[:4], 3)}  (needs g(1) < g(0) < g(2))")
    print(f"states: {[tuple(a + 1) for a in act]}")
    print(f"period {states[0]['P']:.4f}, rates {np.round(states[0]['rate'][act[0]], 3)}, "
          f"silent neurons stay >= {margin:.3f} below threshold")
    print(f"basins over 200 runs: {counts}")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.normpath(os.path.join(here, '..', '..', 'overleaf', 'figures',
                                        'multistability_combined.pdf'))
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f'Saved {out}')


if __name__ == '__main__':
    make_figure()
