"""Line attractor figure v2: 3 different 3D views of the polygon tube
on top, 3 corresponding temporal firing-pattern traces underneath.
Zoomed in on the polygon. Each column corresponds to one highlighted orbit
at a specific t-value, color-linked between 3D and temporal panels."""
import sys
sys.path.insert(0, '.')
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import style
style.setup()
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False


def make_3d_system(angles, alphas):
    DS = []
    for i in range(3):
        th, ph = angles[2 * i], angles[2 * i + 1]
        d = np.array([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)])
        DS.append(d / np.linalg.norm(d))
    ES = []
    for d in DS:
        A = np.eye(3) - np.outer(d, d)
        Q, _ = np.linalg.qr(A)
        ES.append(Q[:, :2])
    return {'DS': DS, 'ES': ES, 'alphas': list(alphas), 'K': 3, 'N': 3}


def transition_matrix(i, j, sys):
    DS, ES, al = sys['DS'], sys['ES'], sys['alphas']
    aip1 = al[i] + 1.0
    M = np.zeros((3, 3))
    M[:2, :2] = al[j] * (ES[j].T @ ES[i])
    M[:2, 2] = al[j] * aip1 * (ES[j].T @ DS[i])
    M[2, :2] = DS[j] @ ES[i]
    M[2, 2] = aip1 * (DS[j] @ DS[i])
    return M


def M_sigma(word, sys):
    M = np.eye(3)
    for k in range(len(word)):
        i, j = word[k], word[(k + 1) % len(word)]
        M = transition_matrix(i, j, sys) @ M
    return M


_here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_here, '_period3_ca_params.json')) as f:
    params = json.load(f)
angles, alphas, word = params['angles'], params['alphas'], params['word']
s = make_3d_system(angles, alphas)
DS, ES, al = s['DS'], s['ES'], s['alphas']
M = M_sigma(word, s)
eigvals_full, eigvecs_full = np.linalg.eig(M)
order = np.argsort(-np.abs(eigvals_full))
mu1 = eigvals_full[order[0]].real
mu3 = eigvals_full[order[2]].real

R_mat = M - mu1 * np.eye(3)
_, _, Vt = np.linalg.svd(R_mat)
V_svd = Vt[-2:, :].T
v_eig = eigvecs_full[:, order[0]].real
v_eig = v_eig / np.linalg.norm(v_eig)
v_perp = V_svd[:, 0] - (V_svd[:, 0] @ v_eig) * v_eig
if np.linalg.norm(v_perp) < 1e-9:
    v_perp = V_svd[:, 1] - (V_svd[:, 1] @ v_eig) * v_eig
v_perp = v_perp / np.linalg.norm(v_perp)
V = np.column_stack([v_eig, v_perp])

neuron_colors = style.NEURON_COLORS[:3]


def orbit_for_t(t):
    w0 = V @ np.array([1.0, t])
    if abs(w0[2]) < 1e-9:
        return None
    xi = w0[:2] / w0[2]
    pts = []
    for k in range(len(word)):
        i = word[k]
        j = word[(k + 1) % len(word)]
        y = al[i] * DS[i] + ES[i] @ xi
        pts.append((y.copy(), i, xi.copy()))
        T = transition_matrix(i, j, s)
        u = T @ np.array([xi[0], xi[1], 1.0])
        if abs(u[2]) < 1e-9:
            return pts
        xi = u[:2] / u[2]
    return pts


# Polygon tube samples
N_TUBE = 20
t_tube = np.linspace(-0.13, 0.025, N_TUBE)
orbits_tube = [orbit_for_t(t) for t in t_tube]

# Highlighted orbits
t_highlight = [-0.10, 0.0, 0.02]
hl_colors = ['#7B2CBF', '#FB8500', '#06A77D']   # purple, orange, teal
orbits_hl = [orbit_for_t(t) for t in t_highlight]


def draw_polygon_tube(ax):
    # Collect endpoints per step
    L = len(word)
    y_starts = [[] for _ in range(L)]
    yp_arr = [[] for _ in range(L)]
    for orbit in orbits_tube:
        for k in range(L):
            y, bi, xi = orbit[k]
            yp = y + DS[bi]
            y_starts[k].append(y)
            yp_arr[k].append(yp)
    y_starts = [np.array(s) for s in y_starts]
    yp_arr = [np.array(s) for s in yp_arr]

    # Colored spike ribbons
    for k in range(L):
        bi = word[k]
        quads = []
        for n in range(N_TUBE - 1):
            quad = [y_starts[k][n], yp_arr[k][n],
                    yp_arr[k][n + 1], y_starts[k][n + 1]]
            quads.append([q.tolist() for q in quad])
        ax.add_collection3d(Poly3DCollection(quads, alpha=0.30,
                                              facecolor=neuron_colors[bi],
                                              edgecolor=neuron_colors[bi],
                                              linewidths=0.3))

    # Grey decay ribbons
    for k in range(L):
        quads = []
        for n in range(N_TUBE - 1):
            quad = [yp_arr[k][n], y_starts[(k + 1) % L][n],
                    y_starts[(k + 1) % L][n + 1], yp_arr[k][n + 1]]
            quads.append([q.tolist() for q in quad])
        ax.add_collection3d(Poly3DCollection(quads, alpha=0.18,
                                              facecolor='0.45',
                                              edgecolor='0.45',
                                              linewidths=0.25))

    # Highlighted orbits (bold lines)
    for orbit, col in zip(orbits_hl, hl_colors):
        if orbit is None:
            continue
        L = len(orbit)
        for k in range(L):
            y, bi, xi = orbit[k]
            yp = y + DS[bi]
            ax.plot([y[0], yp[0]], [y[1], yp[1]], [y[2], yp[2]],
                    color=col, lw=2.6, alpha=0.95, zorder=20,
                    solid_capstyle='round')
            y_next = orbit[(k + 1) % L][0]
            ax.plot([yp[0], y_next[0]], [yp[1], y_next[1]], [yp[2], y_next[2]],
                    color=col, lw=2.0, alpha=0.75, ls='--', zorder=19)
        for k in range(L):
            y, bi, xi = orbit[k]
            ax.scatter([y[0]], [y[1]], [y[2]], color=col, s=55,
                        edgecolors='k', linewidths=0.7, zorder=25,
                        depthshade=False)

    ax.scatter([0], [0], [0], color='k', s=30, depthshade=False,
                edgecolors='white', linewidths=0.6, zorder=100)

    # Tight zoom based on all orbit data
    all_pts = []
    for orbit in orbits_tube:
        for (y, bi, xi) in orbit:
            all_pts.append(y)
            all_pts.append(y + DS[bi])
    all_pts.append(np.zeros(3))
    all_pts = np.array(all_pts)
    pad = 0.10
    rng = np.ptp(all_pts, axis=0)
    cx = (all_pts.max(axis=0) + all_pts.min(axis=0)) / 2
    half = rng.max() / 2 * (1 + pad)
    ax.set_xlim(cx[0] - half, cx[0] + half)
    ax.set_ylim(cx[1] - half, cx[1] + half)
    ax.set_zlim(cx[2] - half, cx[2] + half)

    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('')
    try:
        ax.set_box_aspect((1, 1, 1), zoom=1.4)
    except TypeError:
        pass


def draw_firing_pattern(ax, orbit, hl_col, n_periods=2):
    L = len(orbit)
    ys = [orbit[k % L][0] for k in range(L * n_periods)]
    bis = [orbit[k % L][1] for k in range(L * n_periods)]
    n_show = L * n_periods
    steps = np.arange(n_show)
    for j in range(3):
        dty = np.array([DS[j] @ y for y in ys])
        ax.plot(steps, dty, color=neuron_colors[j], lw=1.4, alpha=0.65)
        ax.axhline(al[j], color=neuron_colors[j], ls='--', lw=0.7, alpha=0.45)
    for n in range(n_show):
        bi = bis[n]
        ax.plot(n, DS[bi] @ ys[n], 'o', color=neuron_colors[bi], ms=5,
                markeredgecolor='k', markeredgewidth=0.4, zorder=5)
    ax.set_xlim(-0.5, n_show - 0.5)
    ax.set_xticks(np.arange(0, n_show + 1, L))
    ax.set_xlabel('$n$', fontsize=10)
    # Frame color signals which highlighted orbit this is
    for spine in ax.spines.values():
        spine.set_edgecolor(hl_col)
        spine.set_linewidth(1.6)
    ax.tick_params(axis='both', labelsize=8)


# 3 views (different elevation/azimuth)
views = [
    (elev := 20, azim := 45),
    (45, 90),
    (10, 130),
]
view_titles = [r'view: $\mathrm{elev}{=}20,\ \mathrm{azim}{=}45$',
               r'view: $\mathrm{elev}{=}45,\ \mathrm{azim}{=}90$',
               r'view: $\mathrm{elev}{=}10,\ \mathrm{azim}{=}130$']

# Compute shared y-lim for firing-pattern panels
all_dty = []
for orbit in orbits_hl:
    if orbit is None:
        continue
    for (y, bi, xi) in orbit:
        for j in range(3):
            all_dty.append(DS[j] @ y)
ymin, ymax = min(all_dty), max(all_dty)
ylim = (ymin - 0.15 * (ymax - ymin), ymax + 0.15 * (ymax - ymin))

# 2-row figure
fig = plt.figure(figsize=(13, 7.5))
gs = fig.add_gridspec(2, 3, height_ratios=[2.3, 1.0], hspace=0.25, wspace=0.10)

# Top row: 3 different 3D views
for c, (ev, az) in enumerate(views):
    ax3d = fig.add_subplot(gs[0, c], projection='3d')
    draw_polygon_tube(ax3d)
    ax3d.view_init(elev=ev, azim=az)
    ax3d.set_title(view_titles[c], fontsize=9, pad=-4)

# Bottom row: 3 temporal traces, one per highlighted orbit (color-linked)
for c, (orbit, hl_col, t) in enumerate(zip(orbits_hl, hl_colors, t_highlight)):
    axt = fig.add_subplot(gs[1, c])
    draw_firing_pattern(axt, orbit, hl_col)
    axt.set_ylim(ylim)
    if c == 0:
        axt.set_ylabel(r'$\mathbf{D}_j^\top \mathbf{y}$', fontsize=10)
    else:
        axt.set_yticklabels([])
    axt.set_title(rf'$t = {t:+.2f}$', fontsize=9, pad=2, color=hl_col)

plt.tight_layout()
_out = os.path.normpath(os.path.join(_here, '..', 'figures',
                                       'period3_ca_polygons.pdf'))
plt.savefig(_out, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved {_out}")
