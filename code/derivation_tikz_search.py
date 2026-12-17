"""Pick the Figure 1 geometry in the encoder convention.

Drawing frame (unchanged from the published figure): B_i is the horizontal
line Y2 = 0, the origin sits at (0,-0.5), B_j has slope -1.732 through
(0,0.5).  That fixes the encoders:

    E_i = unit(270 deg),  E_j = unit(210 deg),  alpha = -0.5

so cos psi = E_i.E_j = 0.5 > 0, the origin lies on the firing side, and a
spike must carry the state up and away from it.  Decoders are the
autoencoder ones turned by t_i, t_j:

    D_i = unit(90 + t_i),  D_j = unit(30 + t_j)

t = 0 gives back D = -E, where the jump is perpendicular to its own bound.
We want |t| large enough for that right angle to be visibly gone, and the
off-diagonal weights W_ij = E_i.D_j large enough that the two neurons stay
coupled.  Those pull against each other: W_ji vanishes at t_i = +30 and
W_ij at t_j = -30.
"""
import numpy as np

ALPHA = -0.5
E_ANG = (270.0, 210.0)


def unit(deg):
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


def setup(ti, tj):
    E = [unit(E_ANG[0]), unit(E_ANG[1])]
    D = [unit(90.0 + ti), unit(30.0 + tj)]
    U = [np.array([-E[k][1], E[k][0]]) for k in (0, 1)]   # E rotated +90
    return E, D, U


def nxt(y, E, al):
    """Decay from y to the next threshold crossing. Returns (c, which, y_each)."""
    cs = []
    for k in (0, 1):
        s = float(E[k] @ y)
        c = al / s if abs(s) > 1e-12 else -1.0
        cs.append(c if 1e-9 < c < 1.0 - 1e-12 else -1.0)
    k = int(np.argmax(cs))
    return (cs[k], k, cs) if cs[k] > 0 else (None, None, cs)


def two_step(xi, E, D, U, al):
    """Fire i at xi on B_i, decay, fire j, decay back. Returns the new xi."""
    y = al * E[0] + xi * U[0]
    y1 = y + D[0]
    c, k, _ = nxt(y1, E, al)
    if c is None or k != 1:
        return None, None
    y2 = c * y1
    y3 = y2 + D[1]
    c2, k2, _ = nxt(y3, E, al)
    if c2 is None or k2 != 0:
        return None, None
    y4 = c2 * y3
    return float(U[0] @ y4), (y, y1, y2, y3, y4)


def fixed_point(E, D, U, al):
    """Iterate the two-step map to its fixed point."""
    for seed in (-0.9, -0.5, -0.2, 0.2, 0.5, 0.9):
        xi = seed
        for _ in range(400):
            nx, _ = two_step(xi, E, D, U, al)
            if nx is None:
                break
            if abs(nx - xi) < 1e-13:
                h = 1e-6
                a, _ = two_step(xi + h, E, D, U, al)
                b, _ = two_step(xi - h, E, D, U, al)
                if a is None or b is None:
                    break
                return xi, abs((a - b) / (2 * h))
            xi = nx
    return None, None


rows = []
for ti in range(-40, 41, 5):
    for tj in range(-40, 41, 5):
        E, D, U = setup(ti, tj)
        W = np.array([[float(E[a] @ D[b]) for b in (0, 1)] for a in (0, 1)])
        if W[0, 0] >= 0 or W[1, 1] >= 0:
            continue
        xi, slope = fixed_point(E, D, U, ALPHA)
        if xi is None or slope >= 1.0:
            continue
        _, pts = two_step(xi, E, D, U, ALPHA)
        y, y1, y2, y3, y4 = pts
        # the losing candidate on B_i, for panel (f)
        c_lose = ALPHA / float(E[0] @ y1)
        y_lose = c_lose * y1
        sep = float(np.linalg.norm(y2 - y_lose))
        reach = max(float(np.linalg.norm(p)) for p in pts)
        oblique = min(abs(ti), abs(tj))
        coupling = min(abs(W[0, 1]), abs(W[1, 0]))
        if oblique < 15 or coupling < 0.25 or sep < 0.10 or reach > 2.2:
            continue
        rows.append((oblique, coupling, sep, reach, ti, tj, xi, slope, W))

rows.sort(key=lambda r: (-r[0], -r[1], -r[2]))
print('%4s %4s  %8s %8s %7s %7s  %7s %6s' %
      ('t_i', 't_j', 'oblique', 'couple', 'sep', 'reach', 'xi*', 'slope'))
for r in rows[:18]:
    print('%4d %4d  %8d %8.3f %7.3f %7.3f  %+7.3f %6.3f'
          % (r[4], r[5], r[0], r[1], r[2], r[3], r[6], r[7]))
print('\n%d candidates' % len(rows))
if rows:
    b = rows[0]
    print('\nbest: t_i=%d t_j=%d\nW =\n%s' % (b[4], b[5], np.round(b[8], 3)))
