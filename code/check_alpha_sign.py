"""Does flipping the drive signs work, or does the core reject them?

Runs the published 2-neuron working point through scn.step with the positive
drives the figures use, then with the mirrored negative drives the manuscript
declares, and reports whether each produces an orbit.
"""
import numpy as np
import scn

THETA1, PSI = 0.0, 0.4 * np.pi
A1, A2 = 1.0, 0.49          # the Figure 2 working point, as the caption prints it


def try_run(a1, a2, label):
    sys = scn.make_2d_system(THETA1, PSI, a1, a2)
    xi = np.zeros(sys['N'] - 1)
    fired = []
    bi = 0
    for _ in range(12):
        out = scn.step(xi, bi, sys)
        xi, bj = out[0], out[1]
        if bj < 0:
            break
        fired.append(bj)
        bi = bj
    print("  %-28s alphas=(%+.2f,%+.2f)  steps=%2d  word=%s"
          % (label, a1, a2, len(fired), fired if fired else "NOTHING FIRES"))
    return len(fired)


print("Convention A core (scn.step), the path every paper figure uses")
n_pos = try_run(A1, A2, "positive, as drawn")
n_neg = try_run(-A1, -A2, "negated, as declared")

print()
print("the guard at scn.py:196 is `if al[j] <= 0: continue`")
print("=> with alpha < 0 every neuron is skipped: %s"
      % ("confirmed, no orbit" if n_neg == 0 else "NOT confirmed, it ran"))

print()
print("Convention B path (scn.step_B), same mirrored drives")
try:
    encs = [-d for d in scn.make_2d_system(THETA1, PSI, A1, A2)['DS']]
    decs = scn.make_2d_system(THETA1, PSI, A1, A2)['DS']
    sysB = scn.make_system_B(encs, decs, [-A1, -A2])
    xi = np.zeros(sysB['N'] - 1)
    bi, fired = 0, []
    for _ in range(12):
        xi, bj = scn.step_B(xi, bi, sysB)
        if bj < 0:
            break
        fired.append(bj)
        bi = bj
    print("  step_B with E=-D, alpha<0        steps=%2d  word=%s"
          % (len(fired), fired if fired else "NOTHING FIRES"))
except Exception as e:
    print("  step_B raised: %s: %s" % (type(e).__name__, e))
