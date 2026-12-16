"""Draw SCN bound planes in 3D, showing only the part of each that is in front.

Matplotlib's 3D engine composites whole artists by a single depth key, so a
set of interpenetrating translucent planes is painted in an order that is
wrong almost everywhere: a plane in front for part of the view is drawn
behind for all of it, or over trajectory ink it should sit behind.

The fix, taken from fig_simon_box6.py so the figures agree: cut each plane
down to the region actually visible, and draw only that. For planes i and j,
the hidden part of i is where j projects over i AND i lies farther along the
view direction. That is a convex polygon intersected with a half-plane, so
it stays convex, and subtracting those regions from i's patch leaves exactly
what is seen. Some cuts follow the line where two planes cross and are
parallel to neither patch, which is correct: that line is where the planes
really do change places.

The axes must use an orthographic projection, since the chart-to-screen map
has to be affine to be inverted, and must be built with
computed_zorder=False so the explicit order is kept.
"""

import numpy as np
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _area(poly):
    if len(poly) < 3:
        return 0.0
    p = np.array(poly)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1))
                     - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def _ccw(poly):
    a = sum((poly[i][0] * poly[(i + 1) % len(poly)][1]
             - poly[(i + 1) % len(poly)][0] * poly[i][1])
            for i in range(len(poly)))
    return poly if a >= 0 else poly[::-1]


def clip_convex(subject, clipper):
    """Sutherland-Hodgman: intersect a polygon with a convex one."""
    clipper = _ccw(list(clipper))
    out = list(subject)
    for k in range(len(clipper)):
        a, b = clipper[k], clipper[(k + 1) % len(clipper)]

        def side(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        src, out = out, []
        if not src:
            break
        s = src[-1]
        for e in src:
            se, ss = side(e), side(s)
            if se >= -1e-12:
                if ss < -1e-12:
                    t = ss / (ss - se)
                    out.append((s[0] + t * (e[0] - s[0]),
                                s[1] + t * (e[1] - s[1])))
                out.append(e)
            elif ss >= -1e-12:
                t = ss / (ss - se)
                out.append((s[0] + t * (e[0] - s[0]),
                            s[1] + t * (e[1] - s[1])))
            s = e
    return out


def clip_halfplane(poly, f):
    """Keep the part of a polygon where the affine functional f is non-negative."""
    out, n = [], len(poly)
    if n == 0:
        return out
    for k in range(n):
        s, e = poly[k - 1], poly[k]
        fs, fe = f(*s), f(*e)
        if fe >= 0:
            if fs < 0:
                t = fs / (fs - fe)
                out.append((s[0] + t * (e[0] - s[0]),
                            s[1] + t * (e[1] - s[1])))
            out.append(e)
        elif fs >= 0:
            t = fs / (fs - fe)
            out.append((s[0] + t * (e[0] - s[0]),
                        s[1] + t * (e[1] - s[1])))
    return out


def convex_difference(poly, cut):
    """poly minus a convex region, as a list of disjoint convex pieces."""
    cut = _ccw(list(cut))
    pieces, inside_so_far = [], []
    for k in range(len(cut)):
        a, b = cut[k], cut[(k + 1) % len(cut)]

        def outside(u, v, a=a, b=b):
            return -((b[0] - a[0]) * (v - a[1]) - (b[1] - a[1]) * (u - a[0]))

        piece = clip_halfplane(poly, outside)
        for (a2, b2) in inside_so_far:
            def inside(u, v, a=a2, b=b2):
                return (b[0] - a[0]) * (v - a[1]) - (b[1] - a[1]) * (u - a[0])
            piece = clip_halfplane(piece, inside)
        if len(piece) >= 3:
            pieces.append(piece)
        inside_so_far.append((a, b))
    return pieces


def draw_visible_planes(ax, DS, ES, alphas, rects, colors, alpha=0.42,
                        order=None, zbase=1.0):
    """Draw each bound only where it is in front.

    Parameters
    ----------
    ax : 3D axes, built with computed_zorder=False and proj_type 'ortho',
        with its view angle and limits already set: the projection is read
        off the axes, so calling this earlier uses the wrong one.
    DS, ES, alphas : the system's decoders, tangent frames (N x N-1) and
        drives, as in scn.py.
    rects : one (u0, u1, v0, v1) per bound, the patch extent in that
        bound's tangent chart.
    colors : one colour per bound.
    order : painting order, back to front; defaults to the natural order.
    """
    K = len(DS)
    order = list(range(K)) if order is None else list(order)
    M = ax.get_proj()
    el, az = np.radians(ax.elev), np.radians(ax.azim)
    view = np.array([np.cos(el) * np.cos(az),
                     np.cos(el) * np.sin(az), np.sin(el)])

    def to3d(i, u, v):
        return alphas[i] * DS[i] + u * ES[i][:, 0] + v * ES[i][:, 1]

    def screen(p):
        x, y, _ = proj3d.proj_transform(p[0], p[1], p[2], M)
        return np.array([x, y])

    maps = []
    for i in range(K):
        o = screen(to3d(i, 0, 0))
        maps.append((o, np.column_stack([screen(to3d(i, 1, 0)) - o,
                                         screen(to3d(i, 0, 1)) - o])))

    def rect(i):
        u0, u1, v0, v1 = rects[i]
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]

    def overlap(i, j):
        a0, a1, b0, b1 = rects[j]
        quad = [to3d(j, a0, b0), to3d(j, a1, b0),
                to3d(j, a1, b1), to3d(j, a0, b1)]
        o_i, A_i = maps[i]
        Ainv = np.linalg.inv(A_i)
        return clip_convex(rect(i),
                           [tuple(Ainv @ (screen(p) - o_i)) for p in quad])

    def hidden_exact(i, j):
        dn = float(DS[j] @ view)

        def behind(u, v):
            s = float(alphas[j] - DS[j] @ to3d(i, u, v))
            return s / dn if abs(dn) > 1e-12 else -1.0

        return clip_halfplane(overlap(i, j), behind)

    for i in range(K):
        pieces = [rect(i)]
        for j in range(K):
            if j == i:
                continue
            hidden = hidden_exact(i, j)
            if len(hidden) < 3:
                continue
            pieces = [q for p in pieces for q in convex_difference(p, hidden)]
        # Cutting one quad from another leaves zero-width slivers along the
        # shared edges. They carry no ink but each costs a Poly3DCollection.
        pieces = [p for p in pieces if _area(p) > 1e-6 * _area(rect(i))]
        for p in pieces:
            pts = [to3d(i, u, v) for (u, v) in p]
            ax.add_collection3d(Poly3DCollection(
                # No edge: the pieces subdivide one plane, so outlining each
                # would draw seams across its interior.
                [np.array(pts).tolist()], facecolor=colors[i],
                edgecolor='none', alpha=alpha,
                zorder=zbase + 0.2 * order.index(i)))
