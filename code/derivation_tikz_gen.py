"""Regenerate Figure 1 in the encoder convention.

Convention (matches the manuscript):
    bound  B_k = {y : E_k.y = alpha_k},  normal E_k,  alpha_k < 0
    fires  when E_k.y >= alpha_k;  a spike adds D_k, changing E_k.y by
           W_kk = E_k.D_k < 0, which pushes the state back below the bound
    decay  y -> c y with c falling from 1, so E_k.y rises toward 0 and
           reaches the bound from below
    voltage V_k = F_k.x + E_k.y,  with F = -E and T_k = 1/2

Because E and D are now different vectors the jump +D_i is no longer
perpendicular to its own bound: that is the point of the redraw.

The drawing frame is the published one and is NOT changed: B_i is the
horizontal line Y2 = 0, the origin sits at (0,-0.5), B_j runs through
(0,0.5) with slope -sqrt(3), and the feet land where they always did.
Only the orbit and the jump directions move.
"""
import io
import os

import numpy as np

# ---- geometry -----------------------------------------------------------
ALPHA = -0.5
T_THR = 0.5
E_ANG = (270.0, 210.0)        # encoders: normals of B_i and B_j
TURN = (20.0, -20.0)          # decoders turned off -E by this much
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "derivation_tikz.tex")

NS = 26                       # trace samples per inter-spike interval
T0, DT = -0.300, 0.288        # drawing-time of the first spike, and the gap
TMAX = 1.148


def unit(deg):
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


E = [unit(E_ANG[0]), unit(E_ANG[1])]
D = [unit(E_ANG[0] + 180.0 + TURN[0]), unit(E_ANG[1] + 180.0 + TURN[1])]
U = [np.array([-E[k][1], E[k][0]]) for k in (0, 1)]
W = np.array([[float(E[a] @ D[b]) for b in (0, 1)] for a in (0, 1)])
AL = np.array([ALPHA, ALPHA])

# x enters only through F.x; with F = -E and alpha_k = T_k - F_k.x we need
# E_k.x = -(T_k - alpha_k), which pins x exactly.
XVEC = np.linalg.solve(np.array(E), np.array([-(T_THR - ALPHA)] * 2))


def P(y):
    """true plane -> drawing frame"""
    return (float(y[0]), float(y[1]) - 0.5)


def fmt(y):
    return "(%.3f,%.3f)" % P(y)


def nxt(y):
    cs = [AL[k] / float(E[k] @ y) for k in (0, 1)]
    cs = [c if 1e-9 < c < 1.0 - 1e-9 else -1.0 for c in cs]
    k = int(np.argmax(cs))
    return cs[k], k, cs


# ---- the period-2 orbit -------------------------------------------------
def two_step(xi):
    y = AL[0] * E[0] + xi * U[0]
    y1 = y + D[0]
    c, k, _ = nxt(y1)
    y2 = c * y1
    y3 = y2 + D[1]
    c2, k2, _ = nxt(y3)
    return float(U[0] @ (c2 * y3)), (y, y1, y2, y3, k, k2)


xi = 0.5
for _ in range(500):
    nx, _ = two_step(xi)
    if abs(nx - xi) < 1e-14:
        break
    xi = nx
_, (Y, YP, YW, YP2, k1, k2) = two_step(xi)
assert k1 == 1 and k2 == 0, "orbit does not alternate"
c_lose = AL[0] / float(E[0] @ YP)
YL = c_lose * YP                      # the rejected candidate, on B_i
FI = AL[0] * E[0]                     # foot of B_i
FJ = AL[1] * E[1]                     # foot of B_j

print("W =\n%s" % np.round(W, 3))
print("x = (%.3f, %.3f)   xi* = %.4f" % (XVEC[0], XVEC[1], xi))
for nm, p in (("y", Y), ("y+", YP), ("y'", YW), ("y'_i", YL), ("y'+", YP2),
              ("foot_i", FI), ("foot_j", FJ)):
    print("  %-7s true (%+.3f,%+.3f)   draw (%+.3f,%+.3f)"
          % (nm, p[0], p[1], P(p)[0], P(p)[1]))
print("  jump i is %.1f deg off the normal of its own bound"
      % np.degrees(np.arccos(abs(float(E[0] @ D[0])))))

# ---- traces for panels (a) and (b) --------------------------------------
lam = -np.log(float(AL[1] / (E[1] @ YP))) / DT
spikes, volt, read = [], ([], []), ([], [])
tt = []
y = Y.copy()
t = T0
fired = 0
for n in range(6):
    v_before = [float(E[k] @ (y - XVEC)) for k in (0, 1)]
    y = y + D[fired]
    v_after = [float(E[k] @ (y - XVEC)) for k in (0, 1)]
    spikes.append((t, fired))
    for k in (0, 1):
        volt[k].extend([(t, v_before[k]), (t, v_after[k])])
    read[0].append((t, float(y[0])))
    read[1].append((t, float(y[1])))
    c, nf, _ = nxt(y)
    for s in range(1, NS + 1):
        dt = DT * s / NS
        ys = np.exp(-lam * dt) * y
        ts = t + dt
        if ts > TMAX:
            break
        tt.append(ts)
        for k in (0, 1):
            volt[k].append((ts, float(E[k] @ (ys - XVEC))))
        read[0].append((ts, float(ys[0])))
        read[1].append((ts, float(ys[1])))
    y = np.exp(-lam * DT) * y
    t += DT
    fired = nf

# affine maps into the published panel boxes
vmin = min(v for s in volt for _, v in s)
A_V = (0.812 - (-0.335)) / (T_THR - vmin)
B_V = 0.812 - A_V * T_THR
rmin = min(v for s in read for _, v in s)
rmax = max(v for s in read for _, v in s)
A_R = (0.76 - (-0.38)) / (rmax - rmin)
B_R = -0.38 - A_R * rmin


def curve(pts, a, b):
    return " ".join("(%.3f,%.3f)" % (t, a * v + b) for t, v in pts)


# ---- emit ---------------------------------------------------------------
L = []
add = L.append
add(r"% GENERATED FILE -- do not edit by hand.")
add(r"% Written by derivation_tikz_gen.py; edit that and rerun it instead.")
add(r"% 12pt base: at \textwidth this figure is scaled to about 0.7, so 10pt text")
add(r"% would print at 7pt against a 12pt body.")
add(r"\documentclass[border=2mm,12pt]{standalone}")
add(r"% (was: \usepackage{mathptmx} -- Times; removed to use default CMU per paper)")
add(r"\usepackage{amsmath,amssymb,bm}")
add(r"\usepackage{tikz}")
add(r"\usetikzlibrary{arrows.meta,calc,decorations.pathreplacing}")
add("")
add(r"\definecolor{bR}{HTML}{E74C3C}")
add(r"\definecolor{bB}{HTML}{2980B9}")
add(r"\definecolor{gG}{HTML}{27AE60}")
add(r"\definecolor{nv}{HTML}{152B4A}")
add(r"% The parts of the path no single neuron owns: the state after a spike and")
add(r"% the decay back onto a bound. Black, so that red and blue stay reserved")
add(r"% for the two neurons and whichever one acted.")
add(r"\definecolor{ac}{HTML}{000000}")
add(r"\definecolor{mu}{HTML}{AAAAAA}")
add("")
add(r"\newcommand{\vv}[1]{\mathbf{#1}}")
add(r"\newcommand{\DD}{\vv{D}}")
add(r"\newcommand{\EE}{\vv{E}}")
add(r"\newcommand{\FF}{\vv{F}}")
add(r"\newcommand{\yy}{\vv{y}}")
add(r"\newcommand{\xxi}{\boldsymbol{\xi}}")
add(r"\newcommand{\xx}{\vv{x}}")
add("")
add(r"\begin{document}")
add(r"\begin{tikzpicture}[>=Stealth, font=\small, scale=1.8]")

BI = r"(-0.5,0) -- (1.2,0)"
BJ = r"(-0.40,1.193) -- (0.606,-0.55)"
ORG = "(%.3f,%.3f)" % P(np.zeros(2))

# ---------------- (a) Voltages -------------------------------------------
add("")
add(r"% (a) Voltages")
add(r"\begin{scope}[shift={(0.000,0.000)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(a) Voltages};")
add("")
add(r"  \draw[nv, line width=0.7pt] (-0.30,-0.45) -- (-0.30,0.95);")
add(r"  \draw[nv, line width=0.7pt] (-0.30,-0.45) -- (1.15,-0.45);")
add(r"  \node[nv, font=\scriptsize, left=1pt] at (-0.30,0.25) {$V$};")
add("")
add(r"  % threshold")
add(r"  \draw[mu, dashed, line width=0.7pt] (-0.30,0.812) -- (1.15,0.812);")
add(r"  \node[nv, font=\scriptsize, right=1pt] at (1.15,0.812) {$T$};")
add("")
for k, col in ((0, "bR"), (1, "bB")):
    add(r"  \draw[%s, line width=1pt] plot coordinates {%s};"
        % (col, curve(volt[k], A_V, B_V)))
add("")
add(r"  % spikes, one tick per firing, coloured by which neuron fired")
for t, f in spikes:
    add(r"  \draw[%s, line width=1.2pt] (%.3f,-0.49) -- (%.3f,-0.58);"
        % ("bR" if f == 0 else "bB", t, t))
add("")
add(r"  \node[nv, font=\footnotesize] at (0.2, -0.85) {$V_k = \FF_k^\top\xx + \EE_k^\top\yy$};")
add(r"\end{scope}")

# ---------------- (b) Readout --------------------------------------------
xd = [A_R * float(XVEC[i]) + B_R for i in (0, 1)]
# Label each curve where the two run furthest apart, pushed away from the
# other one, so neither label can land on a curve or outside the box.
cand = [(abs(v1 - v2), t1, A_R * v1 + B_R, A_R * v2 + B_R)
        for (t1, v1), (_, v2) in zip(read[0], read[1])
        if T0 + 2 * DT + 0.03 < t1 < T0 + 3 * DT - 0.03]
_, t_lab, y1d, y2d = max(cand)
up = 0.13
lab1 = (t_lab, min(0.90, y1d + up) if y1d > y2d else max(-0.42, y1d - up))
lab2 = (t_lab, min(0.90, y2d + up) if y2d > y1d else max(-0.42, y2d - up))
add("")
add(r"% (b) Readout")
add(r"\begin{scope}[shift={(2.309,0.000)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(b) Readout};")
add("")
add(r"  \draw[nv, line width=0.7pt] (-0.30,-0.45) -- (-0.30,0.95);")
add(r"  \draw[nv, line width=0.7pt] (-0.30,-0.45) -- (1.15,-0.45);")
add("")
add(r"  % the target the spikes are chasing")
for i in (0, 1):
    add(r"  \draw[mu, dashed, line width=0.7pt] (-0.30,%.3f) -- (1.15,%.3f);" % (xd[i], xd[i]))
for i in (0, 1):
    add(r"  \node[mu, font=\scriptsize, right=1pt] at (1.15,%.3f) {$x_%d$};" % (xd[i], i + 1))
add("")
add(r"  \draw[nv, line width=1pt] plot coordinates {%s};" % curve(read[0], A_R, B_R))
add(r"  \draw[nv, line width=1pt, dash pattern=on 2.2pt off 1.3pt] plot coordinates {%s};"
    % curve(read[1], A_R, B_R))
add("")
add(r"  \node[nv, font=\scriptsize] at (%.3f,%.3f) {$y_2$};" % lab2)
add(r"  \node[nv, font=\scriptsize] at (%.3f,%.3f) {$y_1$};" % lab1)
add("")
add(r"  \node[nv, font=\footnotesize] at (0.2, -0.85)")
add(r"    {$\dot{\yy}=-\lambda\yy+\vv{D}\vv{s}(t)$};")
add(r"\end{scope}")

# ---------------- (c) Setup ----------------------------------------------
add("")
add(r"% (c) Setup")
add(r"\begin{scope}[shift={(4.618,0.000)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(c) Setup};")
add("")
add(r"  \draw[bR, line width=1.5pt] %s;" % BI)
add(r"  \node[bR, font=\small, above=1pt] at (1.00,0) {$\mathcal{B}_i$};")
add(r"  \draw[bB, line width=1.5pt] %s;" % BJ)
add(r"  \node[bB, font=\small, right=1pt] at (-0.33,1.06) {$\mathcal{B}_j$};")
add("")
add(r"  % Origin")
add(r"  \fill[nv] %s circle (1.5pt);" % ORG)
add(r"  \node[nv, font=\scriptsize, left=2pt] at %s {$\vv{0}$};" % ORG)
add("")
add(r"  % Foot of B_i, at alpha_i E_i")
add(r"  \draw[bR, line width=1.1pt, fill=white] %s circle (2.2pt);" % fmt(FI))
add("")
add(r"  % alpha_i E_i: origin to foot. alpha_i < 0, so it runs against E_i.")
add(r"  \draw[->, nv, line width=1pt] (0,-0.5) -- (0,-0.1);")
add(r"  \node[nv, font=\scriptsize, left=2pt] at (0,-0.30) {$\alpha_i\EE_i$};")
add("")
add(r"  % the bound's normal is the encoder; parked at the far end of B_i,")
add(r"  % which is the only part of this panel with room for it")
add(r"  \draw[->, bR, line width=0.9pt] (1.06,0) -- (1.06,-0.26);")
add(r"  \node[bR, font=\scriptsize, right=1pt] at (1.06,-0.16) {$\EE_i$};")
add("")
add(r"  % U_i along the bound, in the direction xi increases")
add(r"  \draw[->, gG, line width=1pt] (0,0) -- (0.25,0);")
add(r"  \node[gG, font=\scriptsize, above=2pt] at (0.19,0.02) {$\vv{U}_i$};")
add("")
add(r"  \fill[bR] %s circle (2.5pt);" % fmt(Y))
add(r"  \node[bR, font=\small, above=3pt] at %s {$\yy$};" % fmt(Y))
add("")
add(r"  \draw[gG, decorate, decoration={brace, amplitude=3pt, mirror, raise=4pt}]")
add(r"    (0,0) -- %s;" % fmt(Y))
add(r"  \node[gG, font=\small, below=12pt] at (%.3f,0.04) {$\xxi$};" % (P(Y)[0] / 2))
add("")
add(r"  \node[nv, font=\footnotesize] at (0.2, -0.85) {$\yy = \alpha_i\EE_i + \vv{U}_i\xxi$};")
add(r"\end{scope}")


def trim(p, q, a, b):
    """segment from p to q, pulled in by a at the start and b at the end"""
    u, v = np.array(P(p)), np.array(P(q))
    d = v - u
    n = np.linalg.norm(d)
    d = d / n
    return ("(%.3f,%.3f)" % tuple(u + a * d), "(%.3f,%.3f)" % tuple(v - b * d))


# ---------------- (d) Spike ----------------------------------------------
s, e = trim(Y, YP, 0.08, 0.08)
mp = (np.array(P(Y)) + np.array(P(YP))) / 2
add("")
add(r"% (d) Spike")
add(r"\begin{scope}[shift={(6.927,0.000)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(d) Spike};")
add("")
add(r"  \draw[bR, line width=1.5pt] %s;" % BI)
add("")
add(r"  \draw[bB, line width=0.8pt, opacity=0.4] %s;" % BJ)
add("")
add(r"  \fill[nv] %s circle (1.5pt);" % ORG)
add("")
add(r"  \fill[mu] %s circle (1.8pt);" % fmt(Y))
add("")
add(r"  \fill[ac] %s circle (2.5pt);" % fmt(YP))
add(r"  \node[ac, font=\small, above left=0pt] at %s {$\yy^+$};" % fmt(YP))
add("")
add(r"  % the jump is NOT perpendicular to its own bound: E_i and D_i differ")
add(r"  \draw[->, bR, line width=1.8pt] %s -- %s;" % (s, e))
add(r"  \node[bR, font=\small, right=2pt] at (%.3f,%.3f) {$+\DD_i$};" % (mp[0], mp[1]))
add("")
add(r"  \node[nv, font=\footnotesize] at (0.2, -0.85) {$\yy^+ = \yy + \DD_i$};")
add(r"\end{scope}")

# ---------------- (e) Decay ----------------------------------------------
s, e = trim(YP, YW, 0.05, 0.06)
far = YW + 0.42 * (np.zeros(2) - YW)
add("")
add(r"% (e) Decay")
add(r"\begin{scope}[shift={(0.000,-2.803)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(e) Decay};")
add("")
add(r"  \draw[bR, line width=0.8pt, opacity=0.4] %s;" % BI)
add("")
add(r"  \draw[bB, line width=1.5pt] %s;" % BJ)
add("")
add(r"  \fill[nv] %s circle (1.5pt);" % ORG)
add("")
add(r"  \fill[ac] %s circle (2.5pt);" % fmt(YP))
add(r"  \node[ac, font=\small, above left=0pt] at %s {$\yy^+$};" % fmt(YP))
add("")
add(r"  % decay runs straight at the origin, so the winner and the loser")
add(r"  % both sit on this one ray")
add(r"  \draw[->, ac, line width=1.5pt] %s -- %s;" % (s, e))
add(r"  \draw[mu, dashed, line width=0.5pt] %s -- %s;" % (fmt(YW), fmt(far)))
add("")
add(r"  \fill[bB] %s circle (2.5pt);" % fmt(YW))
add(r"  \node[bB, font=\small, right=3pt] at %s {$\yy'_j$};" % fmt(YW))
add("")
add(r"  \fill[bR, opacity=0.5] %s circle (1.5pt);" % fmt(YL))
add(r"  \node[bR, opacity=0.7, font=\scriptsize, below left=0pt] at %s {$\yy'_i$};" % fmt(YL))
add("")
add(r"  \node[nv, font=\footnotesize, anchor=west, fill=white, inner sep=1pt]")
add(r"    at (-0.48, 0.62) {$c_j > c_i$};")
add(r"  \node[nv, font=\footnotesize] at (0.2, -0.85) {$\yy' = c_j\yy^+$};")
add(r"\end{scope}")

# ---------------- (f) Choose ---------------------------------------------
s, e = trim(YP, YW, 0.05, 0.06)
add("")
add(r"% (f) Choose")
add(r"\begin{scope}[shift={(2.309,-2.803)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(f) Choose};")
add("")
add(r"  \draw[bR, line width=1.5pt] %s;" % BI)
add("")
add(r"  \draw[bB, line width=1.5pt] %s;" % BJ)
add("")
add(r"  \fill[nv] %s circle (1.5pt);" % ORG)
add("")
add(r"  \fill[ac] %s circle (2pt);" % fmt(YP))
add(r"  \node[ac, font=\small, above left=0pt] at %s {$\yy^+$};" % fmt(YP))
add("")
add(r"  % solid as far as the winner, dashed on to the one it beat")
add(r"  \draw[->, ac, line width=1.2pt] %s -- %s;" % (s, e))
add(r"  \draw[ac, dashed, line width=0.8pt, opacity=0.5] %s -- %s;" % (fmt(YW), fmt(YL)))
add("")
add(r"  \fill[bB] %s circle (3pt);" % fmt(YW))
add(r"  \node[bB, font=\small, right=3pt] at %s {$\yy'_j$};" % fmt(YW))
add("")
add(r"  \fill[bR, opacity=0.5] %s circle (2pt);" % fmt(YL))
add(r"  \node[bR, font=\scriptsize, opacity=0.7, below=2pt] at %s {$\yy'_i$};" % fmt(YL))
add("")
add(r"  \node[nv, font=\footnotesize, align=center] at (0.25, -0.90)")
add(r"    {$j^* = \arg\max_k\, c_k$};")
add(r"\end{scope}")

# ---------------- (g) Land -----------------------------------------------
d = np.array(P(YW)) - np.array(P(FJ))
perp = np.array([d[1], -d[0]]) / np.linalg.norm(d)
lab = (np.array(P(FJ)) + np.array(P(YW))) / 2 + 0.24 * perp
add("")
add(r"% (g) Land")
add(r"\begin{scope}[shift={(4.618,-2.803)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(g) Land};")
add("")
add(r"  \draw[bR, line width=0.8pt, opacity=0.4] %s;" % BI)
add("")
add(r"  \draw[bB, line width=1.5pt] %s;" % BJ)
add("")
add(r"  \fill[nv] %s circle (1.5pt);" % ORG)
add("")
add(r"  % Foot of B_j, at alpha_j E_j")
add(r"  \draw[bB, line width=1.1pt, fill=white] %s circle (2.2pt);" % fmt(FJ))
add("")
add(r"  \fill[bB] %s circle (2.5pt);" % fmt(YW))
add(r"  \node[bB, font=\small, below left=0pt] at %s {$\yy'$};" % fmt(YW))
add("")
add(r"  \draw[gG, decorate, decoration={brace, amplitude=3pt, mirror, raise=6pt}]")
add(r"    %s -- %s;" % (fmt(FJ), fmt(YW)))
add(r"  \node[gG, font=\small] at (%.3f,%.3f) {$\xxi'$};" % (lab[0], lab[1]))
add("")
add(r"  \node[nv, font=\footnotesize] at (0.2, -0.85) {$\xxi' = \vv{U}_j^\top\yy'$};")
add(r"\end{scope}")

# ---------------- (h) Compose --------------------------------------------
add("")
add(r"% (h) Compose")
add(r"\begin{scope}[shift={(6.927,-2.803)}]")
add(r"  \node[font=\Large\bfseries, nv] at (0.35, 1.4) {(h) Compose};")
add("")
add(r"  \draw[bR, line width=1.0pt, opacity=0.4] %s;" % BI)
add("")
add(r"  \draw[bB, line width=1.0pt, opacity=0.4] %s;" % BJ)
add("")
add(r"  \fill[nv] %s circle (1.5pt);" % ORG)
add("")
add(r"  % the full period: spike by i, decay, spike by j, decay back to the start")
for p, q, col, a, b in ((Y, YP, "bR", 0.06, 0.07), (YP, YW, "ac", 0.05, 0.06),
                        (YW, YP2, "bB", 0.06, 0.07), (YP2, Y, "ac", 0.05, 0.06)):
    s, e = trim(p, q, a, b)
    op = "0.8" if col != "ac" else "0.7"
    add(r"  \draw[->, %s, line width=1pt, opacity=%s] %s -- %s;" % (col, op, s, e))
add("")
add(r"  % the states, over the path, so no arrowhead covers the point it reaches")
add(r"  \fill[ac, opacity=0.6] %s circle (1.8pt);" % fmt(YP))
add(r"  \fill[ac, opacity=0.6] %s circle (1.8pt);" % fmt(YP2))
add(r"  \fill[bR] %s circle (2.5pt);" % fmt(Y))
add(r"  \fill[bB] %s circle (2.5pt);" % fmt(YW))
add(r"  \node[bR, font=\small, below right=2pt] at %s {$\yy$};" % fmt(Y))
add(r"  \node[bB, font=\small, below left=0pt] at %s {$\yy'$};" % fmt(YW))
add(r"  \node[ac, font=\scriptsize, opacity=0.8, above right=1pt] at %s {$\yy'^+$};" % fmt(YP2))
add("")
add(r"  \node[nv, font=\footnotesize] at (0.2, -0.85) {$\vv{M}_\sigma = \vv{M}_{i\leftarrow j}\vv{M}_{j\leftarrow i}$};")
add(r"\end{scope}")
add(r"\end{tikzpicture}")
add(r"\end{document}")

io.open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\nwrote %s  (%d lines)" % (OUT, len(L)))
