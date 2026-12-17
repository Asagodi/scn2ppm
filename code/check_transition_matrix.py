"""Check the transition matrix of eq:Mji against the map it represents.

The manuscript builds the spike-then-decay step in the encoder convention

    bound   B_i = {y : E_i.y = alpha_i},   alpha_i < 0
    state   y   = alpha_i E_i + U_i xi
    spike   y+  = (alpha_i + W_ii) E_i + U_i (xi + beta_i)
            with W_ii = E_i.D_i  and  beta_i = U_i^T D_i
    decay   y'  = c_j y+,   c_j = alpha_j / (E_j^T y+)
    land    xi' = U_j^T y'

and then writes the step in homogeneous coordinates as xi~' propto M xi~.
Expanding numerator and denominator in xi gives

        ( alpha_j R_ji   alpha_j[(alpha_i+W_ii) w_ji + R_ji beta_i] )
    M = (                                                           )
        ( v_ji^T         (alpha_i+W_ii) cos psi_ji + v_ji^T beta_i  )

with R_ji = U_j^T U_i, w_ji = U_j^T E_i, v_ji = U_i^T E_j and
cos psi_ji = E_j^T E_i.

This script exists because the bottom-right entry was printed as
v_ji^T (xi + beta_i). A matrix entry cannot depend on xi, and the v_ji^T xi
part is already carried by the bottom-left block, so the xi was a
transcription slip from the denominator one line above, where it is correct.
Both facts below are checked rather than argued:

  1. the corrected entry reproduces the map, the printed one does not;
  2. the determinant identity stated just after eq:Mji,
     det M = alpha_j^(K-1) (alpha_i + W_ii) det[U_j E_j]^T [U_i E_i],
     holds for the corrected matrix, which is the independent sign that the
     paper derived it from that form.

Encoders and decoders are drawn independently, so this covers the general
case and not only the autoencoder E = -D.
"""
import numpy as np

K = 4                      # latent dimension; xi has K-1 components
N_TRIALS = 400
SEED = 7


def frame(e, rng):
    """Orthonormal U whose columns span the complement of e."""
    Q, _ = np.linalg.qr(np.column_stack([e, rng.standard_normal((K, K - 1))]))
    U = Q[:, 1:]
    return U * np.sign(np.dot(Q[:, 0], e))


def build(aj, Rji, ai, Wii, wji, beta, vji, cpsi, bottom_right):
    M = np.zeros((K, K))
    M[:K - 1, :K - 1] = aj * Rji
    M[:K - 1, K - 1] = aj * ((ai + Wii) * wji + Rji @ beta)
    M[K - 1, :K - 1] = vji
    M[K - 1, K - 1] = bottom_right
    return M


def dehomogenise(M, xi):
    t = M @ np.append(xi, 1.0)
    return t[:-1] / t[-1]


def main():
    rng = np.random.default_rng(SEED)
    err_fixed, err_printed, err_det = [], [], []

    for _ in range(N_TRIALS):
        Ei = rng.standard_normal(K); Ei /= np.linalg.norm(Ei)
        Ej = rng.standard_normal(K); Ej /= np.linalg.norm(Ej)
        Di = rng.standard_normal(K) * 0.7
        ai = -abs(rng.normal(1.0, 0.3))
        aj = -abs(rng.normal(1.0, 0.3))
        Ui, Uj = frame(Ei, rng), frame(Ej, rng)

        Wii, beta = Ei @ Di, Ui.T @ Di
        Rji, wji, vji, cpsi = Uj.T @ Ui, Uj.T @ Ei, Ui.T @ Ej, Ej @ Ei

        def direct(xi):
            yp = (ai + Wii) * Ei + Ui @ (xi + beta)
            return Uj.T @ ((aj / (Ej @ yp)) * yp)

        M_fixed = build(aj, Rji, ai, Wii, wji, beta, vji, cpsi,
                        (ai + Wii) * cpsi + vji @ beta)

        for _ in range(5):
            xi = rng.standard_normal(K - 1) * 0.4
            ref = direct(xi)
            err_fixed.append(np.max(np.abs(dehomogenise(M_fixed, xi) - ref)))
            # The printed entry depends on xi, so read it in the only way that
            # could work: evaluate it at the xi being mapped.
            M_printed = build(aj, Rji, ai, Wii, wji, beta, vji, cpsi,
                              (ai + Wii) * cpsi + vji @ (xi + beta))
            err_printed.append(
                np.max(np.abs(dehomogenise(M_printed, xi) - ref)))

        claim = (aj ** (K - 1) * (ai + Wii)
                 * np.linalg.det(np.column_stack([Uj, Ej]).T
                                 @ np.column_stack([Ui, Ei])))
        err_det.append(abs(np.linalg.det(M_fixed) - claim)
                       / max(abs(claim), 1e-12))

    print('K = %d, %d random systems, alpha < 0, E and D independent'
          % (K, N_TRIALS))
    print()
    print('  bottom-right = (a_i+W_ii)cos psi + v^T beta      max err %.2e'
          % max(err_fixed))
    print('  bottom-right = (a_i+W_ii)cos psi + v^T(xi+beta)  max err %.2e'
          % max(err_printed))
    print('  determinant identity, relative                   max err %.2e'
          % max(err_det))
    print()
    ok = max(err_fixed) < 1e-9 and max(err_det) < 1e-9 and max(err_printed) > 1e-6
    print('PASS: the corrected entry reproduces the map and the determinant,'
          ' the printed one does not' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
