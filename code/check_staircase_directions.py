"""Check every direction claim in the staircase proof, in the new convention.

New convention: E_i unit, D_i = -E_i (two-neuron setting), W_ij = E_i.D_j,
alpha_i < 0 effective thresholds, neuron i fires when E_i.y >= alpha_i,
between spikes y decays toward 0 so E_i.y rises toward 0.
"""
import math

PSI = 0.7            # radians, in (0, pi/2), so cos psi > 0
A1 = -1.0
C, S = math.cos(PSI), math.sin(PSI)
W11 = -1.0           # E_1 . D_1 = -|E_1|^2
P = A1 + W11         # the post-spike coefficient (alpha_1 + W_11)

E1 = (1.0, 0.0)
E2 = (C, S)
U1 = (0.0, 1.0)      # unit, orthogonal to E_1; E_2 . U_1 = sin psi
D1 = (-E1[0], -E1[1])
D2 = (-E2[0], -E2[1])

dot = lambda a, b: a[0] * b[0] + a[1] * b[1]

WIN_LO, WIN_HI = A1 / C, A1 * C          # the window W = (lo, hi]


def step(y, a2):
    """One spike-and-decay event. Returns (next_y, index_of_firing_neuron)."""
    best_c, best_j = -1.0, None
    for j, (E, a) in enumerate(((E1, A1), (E2, a2))):
        s = dot(E, y)
        if abs(s) < 1e-15:
            continue
        c = a / s
        if 1e-12 < c <= 1.0 + 1e-12 and c > best_c:
            best_c, best_j = c, j
    if best_j is None:
        return None, None
    y = (best_c * y[0], best_c * y[1])
    D = D1 if best_j == 0 else D2
    return (y[0] + D[0], y[1] + D[1]), best_j


def rho(a2, n=20000, burn=2000):
    """Firing ratio: neuron-2 spikes per neuron-1 spike."""
    y = (A1 + W11, -0.3)                  # just after a neuron-1 spike
    n1 = n2 = 0
    for k in range(n + burn):
        y, j = step(y, a2)
        if y is None:
            return float('nan')
        if k >= burn:
            if j == 0:
                n1 += 1
            else:
                n2 += 1
    return n2 / n1 if n1 else float('inf')


def xi_part(a2):
    return P * (a2 / A1 - C) / S


def F_cross(xi, a2):
    """The claimed new-convention closed form."""
    num = A1 * (2 * xi * (S * S - a2) + P * math.sin(2 * PSI))
    den = xi * math.sin(2 * PSI) + 2 * P * (C * C - a2)
    return num / den


print('psi = %.3f rad   alpha_1 = %.1f   W_11 = %.1f   P = %.1f' % (PSI, A1, W11, P))
print('window W = (%.4f, %.4f]' % (WIN_LO, WIN_HI))
print()

# ---- 1. the self transition ------------------------------------------------
c1 = A1 / P
print('1. self map  xi -> %.4f * xi   (c_1 = alpha_1/(alpha_1+W_11))' % c1)
for xi in (-2.0, -1.0, -0.4):
    print('     xi = %+.3f  ->  %+.3f   %s' % (xi, c1 * xi,
          'INCREASES' if c1 * xi > xi else 'decreases'))
print()

# ---- 2. is c_2 increasing or decreasing in alpha_2? ------------------------
print('2. c_2 = alpha_2 / (E_2.y+)   at xi = -0.5')
xi = -0.5
yp = (P + 0.0, xi)                        # y+ = P E_1 + U_1 xi
s2 = dot(E2, yp)
print('     E_2.y+ = %+.4f   (sign decides)' % s2)
prev = None
for a2 in (-1.30, -1.20, -1.10, -1.00, -0.90):
    c2 = a2 / s2
    flag = '' if prev is None else ('up' if c2 > prev else 'DOWN')
    print('     alpha_2 = %+.2f   c_2 = %.5f  %s' % (a2, c2, flag))
    prev = c2
print()

# ---- 3. which side of xi_part is the cross cell? ---------------------------
a2 = -1.15
xp = xi_part(a2)
print('3. alpha_2 = %+.2f   xi_part = %+.4f' % (a2, xp))
for xi in (xp - 0.4, xp - 0.05, xp + 0.05, xp + 0.4):
    yp = (P, xi)
    c1v = A1 / dot(E1, yp)
    c2v = a2 / dot(E2, yp)
    who = 'neuron 2 (cross)' if c2v > c1v else 'neuron 1 (self)'
    print('     xi = %+.4f  (%s xi_part)   c_1=%.4f  c_2=%.4f  -> %s'
          % (xi, '<' if xi < xp else '>', c1v, c2v, who))
print()

# ---- 4. rho over the window ------------------------------------------------
print('4. rho(alpha_2) across W   (expect NON-INCREASING in alpha_2)')
grid = [WIN_LO + (WIN_HI - WIN_LO) * k / 12.0 for k in range(1, 13)]
vals = []
for a2 in grid:
    r = rho(a2, n=6000, burn=600)
    vals.append(r)
    print('     alpha_2 = %+.4f   rho = %.4f' % (a2, r))
drops = sum(1 for a, b in zip(vals, vals[1:]) if b > a + 1e-6)
print('     violations of non-increasing: %d' % drops)
print('     rho at upper endpoint %.4f = %.4f  (expect 0)' % (WIN_HI, rho(WIN_HI, 4000, 400)))
near_lo = WIN_LO + 1e-4 * (WIN_HI - WIN_LO)
print('     rho just above lower endpoint    = %.4f  (expect ->1)' % rho(near_lo, 4000, 400))
print()

# ---- 5. F_cross against direct simulation ----------------------------------
print('5. F_cross formula vs two-step simulation')
a2 = -1.15
for xi in (-0.10, -0.25, -0.45):
    yp = (P, xi)
    c2v = a2 / dot(E2, yp)
    y = (c2v * yp[0] + D2[0], c2v * yp[1] + D2[1])    # on B_2, neuron 2 spiked
    c1v = A1 / dot(E1, y)
    y = (c1v * y[0], c1v * y[1])                       # back on B_1
    sim = dot(U1, y)
    print('     xi = %+.3f   sim = %+.6f   formula = %+.6f   %s'
          % (xi, sim, F_cross(xi, a2), 'OK' if abs(sim - F_cross(xi, a2)) < 1e-9 else 'MISMATCH'))
print()

# ---- 6. sign of dF_cross/dalpha_2 on the cross cell ------------------------
print('6. dF_cross/dalpha_2 on the cross cell (expect < 0)')
for a2 in (-1.35, -1.15, -0.95):
    xp = xi_part(a2)
    for xi in (xp + 0.05, xp + 0.5):
        h = 1e-6
        d = (F_cross(xi, a2 + h) - F_cross(xi, a2 - h)) / (2 * h)
        t = xi / P
        g = math.sin(2 * PSI) * (1 - t * t) - 2 * t * math.cos(2 * PSI)
        print('     alpha_2=%+.2f xi=%+.4f  dF/da2 = %+.5f   g(t) = %+.5f   %s'
              % (a2, xi, d, g, 'OK' if d < 0 and g > 0 else 'CHECK'))
print()

# ---- 7. the cross-cell inequality ------------------------------------------
print('7. xi_part >= P tan(psi)  <=>  alpha_2 >= alpha_1/cos(psi) ?')
for a2 in (WIN_LO - 0.05, WIN_LO + 1e-9, -1.2, WIN_HI):
    lhs = xi_part(a2) >= P * math.tan(PSI) - 1e-12
    rhs = a2 >= A1 / C - 1e-12
    print('     alpha_2 = %+.4f   xi_part=%+.4f  P tan psi=%+.4f   lhs=%s rhs=%s  %s'
          % (a2, xi_part(a2), P * math.tan(PSI), lhs, rhs, 'OK' if lhs == rhs else 'MISMATCH'))
