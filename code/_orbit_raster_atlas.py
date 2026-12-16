"""Plot the temporal firing pattern for each attractor of the wide-cone
N=50, K=10 network (and one or two other interesting networks for comparison)."""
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


def make_cone_system(K, N, seed, max_halfangle):
    rng = np.random.default_rng(seed)
    ref = rng.standard_normal(N); ref /= np.linalg.norm(ref)
    A = np.eye(N) - np.outer(ref, ref)
    Q, _ = np.linalg.qr(A)
    U_ref = Q[:, :N - 1]
    DS = []
    for _ in range(K):
        u = rng.standard_normal(N - 1); u /= np.linalg.norm(u)
        theta = max_halfangle * np.sqrt(rng.random())
        d = np.cos(theta) * ref + np.sin(theta) * (U_ref @ u)
        d /= np.linalg.norm(d)
        DS.append(d)
    cos_psi = np.array([[d1 @ d2 for d2 in DS] for d1 in DS])
    ES = []
    for d in DS:
        A = np.eye(N) - np.outer(d, d)
        Q, _ = np.linalg.qr(A)
        ES.append(Q[:, :N - 1])
    alphas = rng.uniform(0.5, 1.5, K).tolist()
    return {'DS': DS, 'ES': ES, 'alphas': alphas, 'K': K, 'N': N,
            'cos_psi_matrix': cos_psi}


def transition_matrix(i, j, sys):
    DS, ES, al = sys['DS'], sys['ES'], sys['alphas']
    N = sys['N']
    aip1 = al[i] + 1.0
    M = np.zeros((N, N))
    M[:N - 1, :N - 1] = al[j] * (ES[j].T @ ES[i])
    M[:N - 1, N - 1] = al[j] * aip1 * (ES[j].T @ DS[i])
    M[N - 1, :N - 1] = DS[j] @ ES[i]
    M[N - 1, N - 1] = aip1 * (DS[j] @ DS[i])
    return M


def M_sigma(word, sys):
    M = np.eye(sys['N'])
    for k in range(len(word)):
        i, j = word[k], word[(k + 1) % len(word)]
        M = transition_matrix(i, j, sys) @ M
    return M


def scn_step(xi, bi, sys):
    DS, ES, al = sys['DS'], sys['ES'], sys['alphas']
    yp = (al[bi] + 1) * DS[bi] + ES[bi] @ xi
    best_j, best_c = -1, -np.inf
    for j in range(sys['K']):
        dyp = DS[j] @ yp
        if dyp <= 1e-12:
            continue
        c = al[j] / dyp
        if 0 < c <= 1.0 + 1e-12 and c > best_c:
            best_c, best_j = c, j
    if best_j < 0:
        return None, -1
    return ES[best_j].T @ (best_c * yp), best_j


def simulate_word(sys, xi0, bi0, n_warm=4000, n_record=120):
    xi, bi = xi0.copy(), bi0
    for _ in range(n_warm):
        out = scn_step(xi, bi, sys)
        if out[1] < 0:
            return None
        xi, bi = out
    seq = []
    for _ in range(n_record):
        seq.append(bi)
        out = scn_step(xi, bi, sys)
        if out[1] < 0:
            break
        xi, bi = out
    for p in range(1, min(len(seq) // 3, 35)):
        if seq[:p] == seq[p:2 * p] == seq[2 * p:3 * p]:
            return seq[:p]
    return None


def canonical(word):
    rots = [tuple(word[i:] + word[:i]) for i in range(len(word))]
    return min(rots)


def orbit_y_positions(word, sys):
    M = M_sigma(word, sys)
    eigvals, eigvecs = np.linalg.eig(M)
    order = np.argsort(-np.abs(eigvals))
    v = eigvecs[:, order[0]].real
    if abs(v[-1]) < 1e-12:
        return None
    xi = v[:-1] / v[-1]
    DS, ES, al = sys['DS'], sys['ES'], sys['alphas']
    ys = []
    for k in range(len(word)):
        i = word[k]
        j = word[(k + 1) % len(word)]
        y = al[i] * DS[i] + ES[i] @ xi
        ys.append(y)
        T = transition_matrix(i, j, sys)
        u = T @ np.concatenate([xi, [1.0]])
        if abs(u[-1]) < 1e-9:
            return None
        xi = u[:-1] / u[-1]
    return ys


def find_atlas(sys, n_ics=400):
    rng = np.random.default_rng(1234)
    basin = {}
    for _ in range(n_ics):
        xi0 = rng.standard_normal(sys['N'] - 1) * (0.5 + 2.0 * rng.random())
        bi0 = rng.integers(sys['K'])
        w = simulate_word(sys, xi0, bi0)
        if w is None:
            continue
        c = canonical(w)
        basin[c] = basin.get(c, 0) + 1
    return basin


def render_orbit_raster(ax, word, ys, sys, label=None):
    """Render the temporal firing pattern of orbit `word` with positions `ys`
    over n_periods periods. Y-axis = neuron index, x-axis = step n."""
    K = sys['K']
    DS, al = sys['DS'], sys['alphas']
    L = len(word)
    n_periods = 2
    n_show = L * n_periods
    for p in range(n_periods):
        for k in range(L):
            i = word[k]
            n = p * L + k
            # Spike marker
            ax.scatter(n, i, marker='|', s=120, color=style.NEURON_COLORS[i % 3]
                       if K <= 3 else mpl.cm.tab20(i / 20.0), linewidths=2.2,
                       zorder=5)
    # Background: light line per neuron level
    for i in range(K):
        ax.axhline(i, color='0.92', lw=0.5, zorder=0)
    ax.set_xlim(-0.5, n_show - 0.5)
    ax.set_ylim(-0.7, K - 0.3)
    ax.set_xticks(np.arange(0, n_show + 1, L))
    ax.set_yticks(range(K))
    ax.set_yticklabels([f'{i}' for i in range(K)], fontsize=7)
    ax.set_xlabel('step $n$', fontsize=8)
    ax.set_ylabel('neuron', fontsize=8)
    ax.tick_params(axis='x', labelsize=7)
    if label:
        ax.set_title(label, fontsize=8, pad=2)


if __name__ == '__main__':
    # Build the wide-cone network
    print("=== Wide-cone network: N=50, K=10, seed=7974288, halfangle=1.156 ===")
    s_wide = make_cone_system(K=10, N=50, seed=7974288,
                              max_halfangle=1.1553566635680308)
    atlas_wide = find_atlas(s_wide, n_ics=400)
    print(f"  {len(atlas_wide)} distinct attractors found")

    sorted_attrs = sorted(atlas_wide.items(), key=lambda kv: -kv[1])[:12]
    n_attrs = len(sorted_attrs)
    print(f"  rendering top {n_attrs}")

    ncols = 4
    nrows = int(np.ceil(n_attrs / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 1.8 * nrows),
                             squeeze=False)
    total_basin = sum(c for _, c in atlas_wide.items())
    for idx, (w, count) in enumerate(sorted_attrs):
        r, c = idx // ncols, idx % ncols
        ax = axes[r, c]
        word = list(w)
        ys = orbit_y_positions(word, s_wide)
        pct = 100 * count / total_basin
        label = (f'#{idx+1}: period {len(w)}, {len(set(w))} unique, basin {pct:.1f}%')
        render_orbit_raster(ax, word, ys, s_wide, label=label)
    for idx in range(n_attrs, nrows * ncols):
        r, c = idx // ncols, idx % ncols
        axes[r, c].set_visible(False)
    fig.suptitle('Atlas of attractors at $N{=}50,\\ K{=}10$ (wide cone, half-angle $1.16$ rad)',
                  fontsize=11, y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    _here = os.path.dirname(os.path.abspath(__file__))
    _out = os.path.normpath(os.path.join(_here, '..', 'figures',
                                          'orbit_atlas_wide_N50.pdf'))
    plt.savefig(_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {_out}")
