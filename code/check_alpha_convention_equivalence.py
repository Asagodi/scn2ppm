"""Is the alpha-sign migration a relabelling, or does it move the dynamics?

The code writes a bound as {y : D_i.y = alpha_i} with alpha_i > 0, and decays
y toward the origin until some D_j.y falls to alpha_j from above. The
manuscript writes {y : E_i.y = alpha_i} with alpha_i < 0, and the state rises
to the bound from below. Two identifications could connect them:

  (A)  E := -D,  alpha := -alpha,  y unchanged, D unchanged
  (B)  E := D,   D := -D,  alpha := -alpha,  y := -y   (a mirror)

Under (A) every computed quantity should be bit-for-bit what the old code
produces, because

    bound    E_i.y = alpha_i^new  <=>  -D_i.y = -alpha_i^old  <=>  D_i.y = alpha_i^old
    firing   E_i.y >= alpha_i^new <=>  D_i.y <= alpha_i^old
    decay    c_j = alpha_j^new/(E_j.y+) = (-alpha_j^old)/(-D_j.y+) = alpha_j^old/(D_j.y+)
    reset    W_ii = E_i.D_i = -1, so (alpha_i^new + W_ii) E_i = (alpha_i^old + 1) D_i

so the readout, the post-spike readout, the decay factors, the tangent
coordinate and the firing word are all unchanged. If that holds, the
migration costs nothing numerically: the orbit pictures in y-space stay as
they are and only the alpha-parameterised plots mirror, which also predicts
that a staircase rising in alpha^old falls in alpha^new.

This script checks (A) against the existing Convention A core, step by step
along real trajectories, for the two-neuron and three-neuron systems the
paper uses.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scn


def new_convention_step(y, bi, E, D, alpha):
    """One spike-then-decay step written directly in the manuscript's terms.

    No reference to the old code: bound normal is the encoder, alpha < 0, the
    spike adds the decoder, and the next firer is the neuron whose bound the
    decaying readout reaches first.
    """
    yp = y + D[bi]                       # spike: the readout jumps by D_i
    best_c, bj = -np.inf, -1
    for j in range(len(E)):
        if alpha[j] >= 0:                # inactive in this convention
            continue
        den = E[j] @ yp
        if den >= -1e-12:                # not on the firing side
            continue
        c = alpha[j] / den               # y -> c y brings E_j.y up to alpha_j
        if 0 < c <= 1.0 + 1e-10 and c > best_c:
            best_c, bj = c, j
    if bj < 0:
        return None, -1
    return best_c * yp, bj


def run(system, n_steps=400):
    """Old core and new-convention step, side by side from the same state."""
    D = [np.asarray(d, float) for d in system['DS']]
    al_old = list(system['alphas'])
    E = [-d for d in D]                       # identification (A)
    al_new = [-a for a in al_old]

    xi, bi = np.array([0.05] * (system['N'] - 1)), 0
    for _ in range(200):                      # settle on the attractor
        r = scn.step(xi, bi, system)
        if r[0] is None:
            return None
        xi, bi = r

    y = al_old[bi] * D[bi] + (system['ES'][bi] @ xi).ravel()
    worst_y, worst_c, word_old, word_new = 0.0, 0.0, [], []

    for _ in range(n_steps):
        r_old = scn.step(xi, bi, system)
        y_new, bj_new = new_convention_step(y, bi, E, D, al_new)
        if r_old[0] is None or y_new is None:
            break
        xi_old, bj_old = r_old
        word_old.append(bj_old)
        word_new.append(bj_new)

        # the old code's state, mapped into the plane for comparison
        y_old = al_old[bj_old] * D[bj_old] + (system['ES'][bj_old] @ xi_old).ravel()
        worst_y = max(worst_y, float(np.max(np.abs(y_old - y_new))))

        # and the decay factor each one chose
        yp = (al_old[bi] + 1) * D[bi] + (system['ES'][bi] @ xi).ravel()
        c_old = al_old[bj_old] / (D[bj_old] @ yp)
        c_new = al_new[bj_new] / (E[bj_new] @ (y + D[bi]))
        worst_c = max(worst_c, abs(c_old - c_new))

        xi, bi, y = xi_old, bj_old, y_new

    return worst_y, worst_c, word_old, word_new


def two_neuron(a1, a2, psi=0.4 * np.pi):
    return scn.make_2d_system(0.0, psi, a1, a2)


def three_neuron():
    z = np.load(os.path.join(HERE, 'k3_chaotic.npz'))
    D, AL = z['D'][0], z['alphas'][0]
    return {'DS': [d for d in D], 'ES': [scn.tangent_frame(d) for d in D],
            'alphas': list(AL), 'K': 3, 'N': 2}


def main():
    scn.RESET_RULE = 'immediate'
    # The chaotic system gets a shorter horizon. The two conventions are
    # evaluated by different arithmetic, so they differ in the last bit, and
    # on a chaotic orbit that difference grows at the system's own Lyapunov
    # rate: measured here it runs 2e-16 -> 4e-06 over 200 spikes, which is
    # 0.118 nats per spike, and the firing words still agree for 257. Past
    # that the comparison measures floating point, not the conventions.
    # tol is what amplified roundoff can reach by the horizon, not a fudge:
    # the regular orbits contract, so they stay at 1e-16 however long they run.
    cases = [('2-neuron, the Figure 2 working point', two_neuron(1.0, 0.49), 400, 1e-12),
             ('2-neuron, a staircase plateau', two_neuron(1.0, 0.8), 400, 1e-12),
             ('2-neuron, symmetric drives', two_neuron(0.7, 0.7), 400, 1e-12),
             ('3-neuron chaotic, trial 258', three_neuron(), 150, 1e-7)]

    ok = True
    print('identification (A):  E := -D,  alpha := -alpha,  y and D unchanged')
    print()
    for name, S, horizon, tol in cases:
        out = run(S, n_steps=horizon)
        if out is None:
            print('  %-38s no trajectory' % name)
            ok = False
            continue
        dy, dc, w_old, w_new = out
        same = (w_old == w_new)
        print('  %-38s  |dy| %.1e   |dc| %.1e   word %s (%d spikes)'
              % (name, dy, dc, 'same' if same else 'DIFFERS', len(w_old)))
        ok = ok and same and dy < tol and dc < tol

    print()
    if ok:
        print('PASS: the migration is a relabelling. Same readout, same decay')
        print('      factors, same firing word. Orbit pictures in y-space do')
        print('      not change; only alpha-parameterised plots mirror.')
    else:
        print('FAIL: the two conventions do not agree under (A).')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
