"""Ring-structured multistability: K coexisting two-neuron orbits in an autonomous SCN.

Convention B, N = 5 latent dimensions, K = 8 neurons, constant input on the drive axis:
    E_i = (e0, e1 cos th_i, e1 sin th_i, e2 cos 2th_i, e2 sin 2th_i)      (unit norm)
    D_i = (d0, -d1 cos th_i, -d1 sin th_i,  d2 cos 2th_i,  d2 sin 2th_i)
    V_i = E_i.(x - y),  spike when E_i.y = alpha_i = alpha,  dy/dt = -y,  spike of i: y -> y + D_i.
The interaction profile depends only on the index distance,
    g(m) = E_{i+m}.D_i = A - B cos(m u) + |C| cos(2 m u),   u = 2 pi / K,
with A = e0 d0, B = e1 d1, |C| = e2 d2.  A state made of two neighbouring neurons requires
    g(1) < g(0)  (the neighbour joins in)   and   g(2) > g(0)  (distance >= 2 stays subthreshold),
i.e. (1-cos u)/(1-cos 2u) < |C|/B < (1-cos 2u)/(1-cos 4u); for K = 8 that window is 0.293 ... 0.500.
Two harmonics (hence N = 5) are needed: with a single harmonic g is one cosine and cannot satisfy both.

Panels:
  (a) Ring of states   - all K orbits in the drive axis + first harmonic plane
  (b) Geometry         - one state with its bounds and decoders (as in Figure 2a)
  (c) Overlap          - which states each neuron fires in
  (d) Convergence      - readout azimuth from random initial conditions
"""

import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import style

style.setup()

# ── Parameters ──
K, N, ALPHA, RATIO = 8, 5, 0.5, 0.40
TH = 2 * np.pi * np.arange(K) / K
E0, E1 = 0.8, 0.5
E2 = np.sqrt(1 - E0 ** 2 - E1 ** 2)
D1 = 0.6
D2 = RATIO * E1 * D1 / E2
D0 = np.sqrt(1 - D1 ** 2 - D2 ** 2)

E = np.stack([np.full(K, E0), E1 * np.cos(TH), E1 * np.sin(TH),
              E2 * np.cos(2 * TH), E2 * np.sin(2 * TH)], 1)
D = np.stack([np.full(K, D0), -D1 * np.cos(TH), -D1 * np.sin(TH),
              D2 * np.cos(2 * TH), D2 * np.sin(2 * TH)], 1)
PI = np.pi


def state_colors(angles):
    """Cyclic CIELAB wheel: hue encodes the state's angle on the ring."""
    try:
        from skimage.color import lab2rgb
    except ImportError:                                   # inline sRGB conversion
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
    lab = np.column_stack((np.full_like(angles, 65.0),
                           60 * np.cos(angles), 60 * np.sin(angles))).reshape(1, -1, 3)
    return np.clip(lab2rgb(lab)[0], 0, 1)


def step(y):
    """One spike: whichever neuron reaches its bound first, then the jump."""
    p = E @ y
    tj = np.full(K, np.inf)
    past = p <= ALPHA
    tj[past] = 0.0
    ok = ~past
    tj[ok] = np.log(p[ok] / ALPHA)
    j = int(np.argmin(tj))
    return j, tj[j], y * np.exp(-tj[j]) + D[j]


def orbit_from(y, n_transient=2500, n_record=700):
    """Run to the attractor, then return one period (spikes, jumps, decays)."""
    ys, js, dts = [], [], []
    for it in range(n_transient + n_record):
        j, dt, y = step(y)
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


# ── Collect the K coexisting states, then transients from random starts ──
rng = np.random.RandomState(3)
states = {}
while len(states) < K:
    y0 = np.concatenate([[ALPHA / E0 + abs(rng.normal(0, 1.5))], rng.normal(0, 0.8, N - 1)])
    o = orbit_from(y0)
    if o is not None:
        states.setdefault(o['key'], o)
states = sorted(states.values(), key=lambda s: np.arctan2(s['ybar'][2], s['ybar'][1]) % (2 * PI))
SANG = np.array([np.arctan2(s['ybar'][2], s['ybar'][1]) % (2 * PI) for s in states])
SCOL = state_colors(SANG)
ACT = [np.nonzero(s['rate'])[0] for s in states]

T_END, N_RUNS = 25.0, 200
runs = []
for _ in range(N_RUNS):
    y = np.concatenate([[ALPHA / E0 + abs(rng.normal(0, 1.5))], rng.normal(0, 0.9, N - 1)])
    t, rec = 0.0, []
    while t < T_END:
        j, dt, y = step(y)
        t += dt
        rec.append((t, np.arctan2(y[2], y[1]) % (2 * PI)))
    rec = np.array(rec)
    runs.append((rec, int(np.argmin(np.abs((SANG - rec[-1, 1] + PI) % (2 * PI) - PI)))))

g = E @ D[0]
margin = min(min(E[k] @ y - ALPHA for k in range(K) if k not in ACT[0])
             for y in np.vstack([states[0]['post'], states[0]['pre']]))
print(f"profile g(0..3) = {np.round(g[:4], 3)}  (needs g(1) < g(0) < g(2))")
print(f"states: {[tuple(a + 1) for a in ACT]}")
print(f"period {states[0]['P']:.4f}, rates {np.round(states[0]['rate'][ACT[0]], 3)}, "
      f"silent neurons stay >= {margin:.3f} below threshold")
print(f"basins over {N_RUNS} runs: {np.bincount([f for _, f in runs], minlength=K)}")

# ── Figure: 2 x 2 at \textwidth ──
fig = plt.figure(figsize=(13.0, 9.6))
axA = fig.add_subplot(2, 2, 1, projection='3d')
axB = fig.add_subplot(2, 2, 2)
axC = fig.add_subplot(2, 2, 3)
axD = fig.add_subplot(2, 2, 4)

# (a) Ring of states: solid = spike jump, dashed = decay between spikes
for s, col in zip(states, SCOL):
    for k in range(len(s['j'])):
        a_, b_, c_ = s['post'][k - 1], s['pre'][k], s['post'][k]
        axA.plot([a_[1], b_[1]], [a_[2], b_[2]], [a_[0], b_[0]], color=col, lw=1.2, ls='--', alpha=0.9)
        axA.plot([b_[1], c_[1]], [b_[2], c_[2]], [b_[0], c_[0]], color=col, lw=2.6)
    axA.scatter(s['ybar'][1], s['ybar'][2], s['ybar'][0], s=70, color=col,
                edgecolor='k', linewidth=0.9, depthshade=False)
tt = np.linspace(0, 2 * PI, 200)
rho = np.mean([np.hypot(s['ybar'][1], s['ybar'][2]) for s in states])
zb = np.mean([s['ybar'][0] for s in states])
axA.plot(rho * np.cos(tt), rho * np.sin(tt), np.full_like(tt, zb), color='0.5', lw=1.1, ls='--')
axA.set_xlabel('$y_1$', labelpad=2); axA.set_ylabel('$y_2$', labelpad=2)
axA.set_zlabel('$y_0$', labelpad=2)
for _a in (axA.xaxis, axA.yaxis, axA.zaxis):
    _a.set_major_locator(MaxNLocator(3))
axA.view_init(elev=22, azim=-60)
axA.set_box_aspect((1, 1, 0.9))

# (b) Geometry of one state: its orbit lies exactly in the plane of its two decoders
s0 = states[0]
p, q = ACT[0]
u1 = D[p] / np.linalg.norm(D[p])
w = D[q] - (D[q] @ u1) * u1
u2 = w / np.linalg.norm(w)
proj = lambda y: np.array([y @ u1, y @ u2])
pts = np.array([proj(y) for y in np.vstack([s0['post'], s0['pre']])])
ctr, ext = pts.mean(0), 2.2 * np.abs(pts - pts.mean(0)).max()
for i in range(K):
    n = np.array([E[i] @ u1, E[i] @ u2])
    nn = np.linalg.norm(n)
    if nn < 1e-9:
        continue
    foot, tv = ALPHA * n / nn ** 2, np.array([-n[1], n[0]]) / nn
    on = i in (p, q)
    col = style.NEURON_COLORS[[p, q].index(i)] if on else '0.72'
    axB.plot([foot[0] - ext * tv[0], foot[0] + ext * tv[0]],
             [foot[1] - ext * tv[1], foot[1] + ext * tv[1]],
             color=col, lw=1.6 if on else 1.0, zorder=3 if on else 1,
             label=rf'$\mathcal{{B}}_{{{i + 1}}}$' if on else None)
    if on:
        dd = proj(D[i])
        axB.annotate('', xy=foot + 0.42 * dd, xytext=foot,
                     arrowprops=dict(arrowstyle='->', color=col, lw=2.0))
        axB.text(*(foot + 0.52 * dd + 0.05 * tv), rf'$\mathbf{{D}}_{{{i + 1}}}$',
                 fontsize=15, color=col, fontweight='bold')
for k in range(len(s0['j'])):
    col = style.NEURON_COLORS[[p, q].index(s0['j'][k])]
    y0_, y1_ = proj(s0['pre'][k]), proj(s0['post'][k])
    axB.annotate('', xy=y1_, xytext=y0_,
                 arrowprops=dict(arrowstyle='->', color=col, lw=1.5, alpha=0.95))
    nxt = proj(s0['pre'][(k + 1) % len(s0['j'])])
    axB.plot([y1_[0], nxt[0]], [y1_[1], nxt[1]], color='gray', lw=0.7, alpha=0.5, ls='--')
for k in range(len(s0['j'])):
    y0_ = proj(s0['pre'][k])
    axB.plot(y0_[0], y0_[1], 'o', color=style.NEURON_COLORS[[p, q].index(s0['j'][k])],
             ms=6, markeredgecolor='k', markeredgewidth=0.6, zorder=12)
axB.set_xlim(ctr[0] - 0.75 * ext, ctr[0] + 0.75 * ext)
axB.set_ylim(ctr[1] - 0.75 * ext, ctr[1] + 0.75 * ext)
axB.set_aspect('equal')
axB.xaxis.set_major_locator(MaxNLocator(3)); axB.yaxis.set_major_locator(MaxNLocator(3))
axB.set_xlabel(r'$\yy\cdot\vv{u}_1$' if False else r'$y\cdot u_1$')
axB.set_ylabel(r'$y\cdot u_2$')
_leg = axB.legend(fontsize=13, loc='upper left', framealpha=0.85)
for _t, _c in zip(_leg.get_texts(), style.NEURON_COLORS[:2]):
    _t.set_color(_c); _t.set_fontweight('bold')

# (c) Overlap: each neuron fires in exactly two states, neighbours share one
for si, (a_, col) in enumerate(zip(ACT, SCOL)):
    for i in a_:
        axC.plot(SANG[si], i + 1, 'o', ms=11, mfc=col, mec='k', mew=0.9, zorder=3)
for i in range(K):
    ss = [si for si in range(K) if i in ACT[si]]
    lo, hi = SANG[ss].min(), SANG[ss].max()
    if hi - lo > PI:
        lo, hi = hi - 2 * PI, lo
    axC.plot([lo, hi], [i + 1, i + 1], color='0.75', lw=6, solid_capstyle='round', zorder=1)
    if lo < 0:
        axC.plot([lo + 2 * PI, hi + 2 * PI], [i + 1, i + 1], color='0.75', lw=6,
                 solid_capstyle='round', zorder=1)
axC.set_xlim(0, 2 * PI); axC.set_xticks([0, PI, 2 * PI]); axC.set_xticklabels(['0', r'$\pi$', r'$2\pi$'])
axC.set_ylim(0.3, K + 0.7); axC.set_yticks([1, 4, 8])
axC.set_xlabel('state angle (rad)'); axC.set_ylabel('neuron')

# (d) Convergence of the readout azimuth from random initial conditions
for rec, fin in runs:
    a_ = rec[:, 1]
    br = np.nonzero(np.abs(np.diff(a_)) > PI)[0] + 1
    axD.plot(np.insert(rec[:, 0], br, np.nan), np.insert(a_, br, np.nan),
             color=SCOL[fin], lw=0.7, alpha=0.8)
axD.scatter(np.full(K, T_END), SANG, s=45, c=SCOL, edgecolors='k', linewidths=0.9,
            zorder=4, clip_on=False)
axD.set_xlim(0, T_END); axD.set_ylim(0, 2 * PI)
axD.set_yticks([0, PI, 2 * PI]); axD.set_yticklabels(['0', r'$\pi$', r'$2\pi$'])
axD.set_xlabel(r'time ($\tau$)'); axD.set_ylabel('readout azimuth (rad)')
axD.xaxis.set_major_locator(MaxNLocator(4))

for _ax, _l, _s in zip([axA, axB, axC, axD], 'abcd',
                       ['Ring of states', 'Geometry', 'Overlap', 'Convergence']):
    style.panel_label(_ax, _l, subtitle=_s, fontsize=18, y=1.02)

fig.tight_layout(rect=[0, 0, 1, 0.97])
_here = os.path.dirname(os.path.abspath(__file__))
_out = os.path.normpath(os.path.join(_here, '..', '..', 'overleaf', 'figures', 'ring_multistability.pdf'))
fig.savefig(_out, dpi=300, bbox_inches='tight', pad_inches=0.02)
print(f"Saved {_out}")
