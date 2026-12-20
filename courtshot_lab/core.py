"""courtshot-lab core: exact finite-court analogue of NESTS.

Paper: Yen, Hu & Lee, "Reading the Court: A Nonparametric Framework for
Testing and Localizing Differences in Shot Patterns" (arXiv:2612.29394).

NESTS = NSKIE intensity surfaces (nearest-neighbour sharpened kernel
estimator, Definition 1) + two grey-scale Delta statistics (Definition 2,
linear- and log-spaced intensity levels) + depth-based KS in polar
coordinates (DKSP, Section 3.4), combined by a nonparametric combination
(NPC) permutation test with Tippett's minimum-p rule (Section 3.5,
Algorithm 1).

Exact analogue used here (declared simplifications, mechanism preserved):

* The court is a finite W x H grid of cells with integer coordinates.
  A shot pattern is a multiset of cells; sample sizes are conditioned on,
  exactly as in Section 3.1/3.5.
* The Gaussian kernel is replaced by the rational kernel
  ``w(d2) = 1 / (1 + d2 / h2)`` so every weight is a ``Fraction``.
  The sharpening pilot uses ``h2 / 2`` (paper: ``h_s = h / sqrt(2)``).
  Sharpened points, surfaces and Delta values are therefore exact
  rationals.  ``k = n`` is full Choi-Hall sharpening; ``k = 1`` is the
  plain kernel estimator (the only neighbour is the point itself).
* The grey-scale Delta distance transform uses Manhattan distance on
  the grid (integer) instead of Euclidean; ``p = 1`` so Delta itself is
  an exact Fraction.  Log-spaced levels are replaced by an exact
  geometric ladder with ratio 2 from ``M / 2**(nz-1)`` to ``M``.
* DKSP depths need only the *order* of radii and angles: radii are
  ordered by squared distance (exact) and angles by half-plane + cross
  product (exact), so ``T_DKSP`` is an exact Fraction.
* The permutation distribution is enumerated in full
  (``C(n+m, n)`` labellings, grouped by count split with multiplicity),
  giving exact p-values, and on a 3x2 court the exact Type I error /
  power of every method is computed by enumerating all count vectors
  under finite cell distributions (multinomial weights, exact).

A float fast path mirrors the same statistics for Monte Carlo at
larger n; tests cross-check float against exact.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import combinations

F = Fraction

__all__ = [
    "cells", "basket_point", "compositions", "multinomial_weight",
    "points_of_counts", "kernel_w", "sharpen", "surface",
    "levels_linear", "levels_geometric", "delta_g", "delta_parts",
    "angle_cmp", "depths", "dksp", "Params", "stats3",
    "splits_of_pooled", "npc_from_stats", "exact_oracle",
    "estimator_exact", "make_dist", "stats3_float", "mc_power",
    "localize_argmax", "b_permutation_spread",
]


# ---------------------------------------------------------------- court

def cells(W, H):
    """Court cells (x, y), x = 0..W-1 away from basket, y = 0..H-1."""
    return [(x, y) for y in range(H) for x in range(W)]


def basket_point(W, H):
    """Basket just outside the x=0 edge, centred vertically."""
    return (F(-1), F(H - 1, 2))


def compositions(n, k):
    """All count vectors of total n over k cells (tuples)."""
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in compositions(n - first, k - 1):
            yield (first,) + rest


def multinomial_weight(counts, probs):
    """Exact P(count vector) under iid draws from probs (Fractions)."""
    n = sum(counts)
    w = F(math.factorial(n))
    for c, p in zip(counts, probs):
        if c:
            if p == 0:
                return F(0)
            w = w * p ** c / math.factorial(c)
    return w


def points_of_counts(counts, court):
    pts = []
    for c, cell in zip(counts, court):
        pts.extend([(F(cell[0]), F(cell[1]))] * c)
    return pts


def make_dist(court, weight_fn):
    """Normalised exact cell distribution from a weight function."""
    ws = [F(weight_fn(x, y)) for (x, y) in court]
    tot = sum(ws)
    return [w / tot for w in ws]


# ------------------------------------------------------- NSKIE analogue

def kernel_w(d2, h2):
    """Rational kernel 1 / (1 + d2/h2); exact for Fraction inputs."""
    return 1 / (1 + d2 / h2)


def _d2(p, q):
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2


def sharpen(points, k, h2):
    """Nearest-neighbour sharpening (Definition 1 analogue).

    Each point moves by the pilot-kernel-weighted average displacement
    toward its k nearest observations (itself included).  Pilot
    bandwidth squared is h2/2, mirroring h_s = h/sqrt(2).
    """
    n = len(points)
    k = min(k, n)
    pilot_h2 = h2 / 2
    out = []
    for i, x in enumerate(points):
        order = sorted(range(n), key=lambda j: (_d2(x, points[j]), j))
        num_x = num_y = den = F(0)
        for j in order[:k]:
            w = kernel_w(_d2(x, points[j]), pilot_h2)
            num_x += w * (points[j][0] - x[0])
            num_y += w * (points[j][1] - x[1])
            den += w
        out.append((x[0] + num_x / den, x[1] + num_y / den))
    return out


def surface(points, court, h2, k=None, normalize=True):
    """Kernel intensity surface on court cells (exact Fractions).

    k=None: plain KIE.  k>=1: NSKIE with k-neighbour sharpening
    (k=1 coincides with KIE).  normalize rescales the surface to sum
    to 1 over the court (discrete edge correction analogue).
    """
    pts = points if k is None else sharpen(points, k, h2)
    n = len(pts)
    vals = []
    for cell in court:
        c = (F(cell[0]), F(cell[1]))
        vals.append(sum(kernel_w(_d2(c, p), h2) for p in pts) / n)
    if normalize:
        tot = sum(vals)
        vals = [v / tot for v in vals]
    return vals


# --------------------------------------------------- grey-scale Delta

def levels_linear(M, nz):
    return [M * j / nz for j in range(1, nz + 1)]


def levels_geometric(M, nz, ratio=2):
    """Exact geometric ladder M/ratio^(nz-1) .. M (log-scale analogue)."""
    return [M / F(ratio) ** (nz - j) for j in range(1, nz + 1)]


def _dist_transform(court, W, H, inside):
    """Manhattan distance from each cell to the inside set (None=inf)."""
    from collections import deque
    idx = {(x, y): i for i, (x, y) in enumerate(court)}
    dist = [0 if inside[i] else None for i in range(len(court))]
    queue = deque(i for i in range(len(court)) if inside[i])
    while queue:
        i = queue.popleft()
        x, y = court[i]
        for nb in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            j = idx.get(nb)
            if j is not None and dist[j] is None:
                dist[j] = dist[i] + 1
                queue.append(j)
    return dist


_DSTAR_CACHE = {}


def _dstar(f, court, W, H, levels, cap):
    """d*((v, z), Gamma_f) for every cell v and level z (exact)."""
    key = (tuple(f), tuple(levels), cap, W, H)
    if key in _DSTAR_CACHE:
        return _DSTAR_CACHE[key]
    # distance transform for each threshold level z'
    transforms = []
    for zp in levels:
        inside = [fv >= zp for fv in f]
        transforms.append(_dist_transform(court, W, H, inside))
    out = []  # out[zi][cell]
    for z in levels:
        row = []
        for v in range(len(court)):
            best = cap
            for zp, tr in zip(levels, transforms):
                d = tr[v]
                if d is None:
                    continue
                cand = max(F(d), abs(z - zp))
                if cand < best:
                    best = cand
            row.append(best)
        out.append(row)
    _DSTAR_CACHE[key] = out
    return out


def delta_parts(fA, fG, court, W, H, levels, cap):
    """(Delta_g p=1, per-level contributions, per-cell contributions)."""
    dA = _dstar(fA, court, W, H, levels, cap)
    dG = _dstar(fG, court, W, H, levels, cap)
    nz, nv = len(levels), len(court)
    per_level = []
    per_cell = [F(0)] * nv
    for zi in range(nz):
        s = F(0)
        for v in range(nv):
            diff = abs(dA[zi][v] - dG[zi][v])
            s += diff
            per_cell[v] += diff / nz
        per_level.append(s / nv)
    delta = sum(per_level) / nz
    return delta, per_level, per_cell


def delta_g(fA, fG, court, W, H, levels, cap):
    return delta_parts(fA, fG, court, W, H, levels, cap)[0]


# ---------------------------------------------------------------- DKSP

def angle_cmp(v, w):
    """Compare polar angles of vectors v, w in [0, 2pi), exactly."""
    def half(u):
        return 0 if (u[1] > 0 or (u[1] == 0 and u[0] > 0)) else 1
    hv, hw = half(v), half(w)
    if hv != hw:
        return -1 if hv < hw else 1
    cross = v[0] * w[1] - v[1] * w[0]
    if cross > 0:
        return -1  # w is counterclockwise from v within the half-plane
    if cross < 0:
        return 1
    return 0  # same direction (angle tie)


def depths(points, basket):
    """Halfspace depths (D_r, D_theta) of pooled points, exact."""
    vecs = [(p[0] - basket[0], p[1] - basket[1]) for p in points]
    r2 = [v[0] ** 2 + v[1] ** 2 for v in vecs]
    N = len(points)
    out = []
    for i in range(N):
        le_r = sum(1 for j in range(N) if r2[j] <= r2[i])
        ge_r = sum(1 for j in range(N) if r2[j] >= r2[i])
        le_t = sum(1 for j in range(N) if angle_cmp(vecs[j], vecs[i]) <= 0)
        ge_t = sum(1 for j in range(N) if angle_cmp(vecs[j], vecs[i]) >= 0)
        out.append((F(min(le_r, ge_r), N), F(min(le_t, ge_t), N)))
    return out


def dksp(points1, points2, basket):
    """Depth-based KS statistic T_DKSP (Section 3.4), exact Fraction."""
    pooled = list(points1) + list(points2)
    dep = depths(pooled, basket)
    n1, n2 = len(points1), len(points2)
    d1, d2 = dep[:n1], dep[n1:]

    def omega(sample):
        best = F(0)
        for d in sample:
            for s1 in (1, -1):
                for s2 in (1, -1):
                    def inside(e, d=d, s1=s1, s2=s2):
                        ok1 = e[0] >= d[0] if s1 > 0 else e[0] <= d[0]
                        ok2 = e[1] >= d[1] if s2 > 0 else e[1] <= d[1]
                        return ok1 and ok2
                    p1 = F(sum(1 for e in d1 if inside(e)), n1)
                    p2 = F(sum(1 for e in d2 if inside(e)), n2)
                    if abs(p1 - p2) > best:
                        best = abs(p1 - p2)
        return best

    return (omega(d1) + omega(d2)) / 2


# ------------------------------------------------------------- NESTS core

class Params:
    """NESTS analogue parameters."""

    def __init__(self, W=4, H=3, h2=F(1), k=None, nz=8, cap=F(2)):
        self.W, self.H = W, H
        self.court = cells(W, H)
        self.basket = basket_point(W, H)
        self.h2 = F(h2)
        self.k = k
        self.nz = nz
        self.cap = F(cap)

    def key(self):
        return (self.W, self.H, self.h2, self.k, self.nz, self.cap)


def stats3(points1, points2, par):
    """(Delta_linear, Delta_log, T_DKSP), all exact Fractions."""
    f1 = surface(points1, par.court, par.h2, par.k)
    f2 = surface(points2, par.court, par.h2, par.k)
    M = max(max(f1), max(f2))
    dlin = delta_g(f1, f2, par.court, par.W, par.H,
                   levels_linear(M, par.nz), par.cap)
    dlog = delta_g(f1, f2, par.court, par.W, par.H,
                   levels_geometric(M, par.nz), par.cap)
    return (dlin, dlog, dksp(points1, points2, par.basket))


def splits_of_pooled(pooled_counts, n1):
    """Distinct count splits (A, multiplicity) of pooled into n1 + rest."""
    k = len(pooled_counts)
    out = []

    def rec(i, remaining, cur, mult):
        if i == k:
            if remaining == 0:
                out.append((tuple(cur), mult))
            return
        for a in range(min(pooled_counts[i], remaining) + 1):
            cur.append(a)
            rec(i + 1, remaining - a, cur,
                mult * math.comb(pooled_counts[i], a))
            cur.pop()

    rec(0, n1, [], 1)
    return out


def npc_from_stats(split_stats, observed):
    """NPC p-values from enumerated labelling statistics.

    split_stats: list of (stats_tuple, multiplicity) over all labellings
    (observed labelling included).  observed: stats tuple of the actual
    labelling.  Returns dict with per-statistic p, Tippett combined p,
    Fisher combined p (float statistic, exact count), Bonferroni and
    naive minimum-p (both from the observed per-statistic p-values).
    """
    pvals = _rank_pvalues(split_stats)
    minp = [min(pv) for pv in pvals]
    fisher = [-2.0 * sum(math.log(float(p)) for p in pv) for pv in pvals]
    mults = [m for _s, m in split_stats]
    # observed labelling: first entry matching observed stats
    obs_idx = next(i for i, (s, _m) in enumerate(split_stats)
                   if s == observed)
    p_tippett = _tail_probs(minp, mults, "le")[obs_idx]
    p_fisher = _tail_probs(fisher, mults, "ge")[obs_idx]
    obs_p = pvals[obs_idx]
    return {
        "p_linear": obs_p[0], "p_log": obs_p[1], "p_dksp": obs_p[2],
        "min_p": minp[obs_idx], "p_tippett": p_tippett,
        "p_fisher": p_fisher,
        "p_bonferroni": min(F(1), 3 * minp[obs_idx]),
        "p_naive": minp[obs_idx],
    }



def _rank_pvalues(split_stats):
    """Per-statistic permutation p-value of every labelling (rank based)."""
    total = sum(m for _s, m in split_stats)
    cols = []
    for v in range(3):
        agg = {}
        for s, m in split_stats:
            agg[s[v]] = agg.get(s[v], 0) + m
        cum = {}
        run = 0
        for val in sorted(agg, reverse=True):
            run += agg[val]
            cum[val] = F(run, total)
        cols.append(cum)
    return [[cols[v][s[v]] for v in range(3)] for s, _m in split_stats]


def _tail_probs(values, mults, direction):
    """For each entry: weighted fraction <= value (direction='le')
    or >= value ('ge'), ties included."""
    total = sum(mults)
    agg = {}
    for val, m in zip(values, mults):
        agg[val] = agg.get(val, 0) + m
    cum = {}
    run = 0
    for val in sorted(agg, reverse=(direction == "ge")):
        run += agg[val]
        cum[val] = F(run, total)
    return [cum[v] for v in values]

# ------------------------------------------------------- exact oracle

class _Oracle:
    """Caches per pooled count vector: split -> NPC p-value dict."""

    def __init__(self, par, n1):
        self.par = par
        self.n1 = n1
        self._surf = {}
        self._delta = {}
        self._dksp = {}
        self._pooled = {}
        self._depths = {}

    def surf(self, counts):
        if counts not in self._surf:
            pts = points_of_counts(counts, self.par.court)
            self._surf[counts] = surface(pts, self.par.court,
                                         self.par.h2, self.par.k)
        return self._surf[counts]

    def stats_for_split(self, pooled, a_counts):
        b_counts = tuple(p - a for p, a in zip(pooled, a_counts))
        key = (a_counts, b_counts) if a_counts <= b_counts else (b_counts, a_counts)
        if key not in self._delta:
            if a_counts == b_counts:
                self._delta[key] = (F(0), F(0))
            else:
                f1, f2 = self.surf(key[0]), self.surf(key[1])
                M = max(max(f1), max(f2))
                par = self.par
                dlin = delta_g(f1, f2, par.court, par.W, par.H,
                               levels_linear(M, par.nz), par.cap)
                dlog = delta_g(f1, f2, par.court, par.W, par.H,
                               levels_geometric(M, par.nz), par.cap)
                self._delta[key] = (dlin, dlog)
        dkey = (pooled, a_counts)
        if dkey not in self._dksp:
            self._dksp[dkey] = self._dksp_counts(pooled, a_counts)
        dlin, dlog = self._delta[key]
        return (dlin, dlog, self._dksp[dkey])

    def _cell_depths(self, pooled):
        """Depth vector of each court cell under the pooled multiset."""
        if pooled not in self._depths:
            court = self.par.court
            basket = self.par.basket
            vecs = [(F(x) - basket[0], F(y) - basket[1]) for (x, y) in court]
            r2 = [v[0] ** 2 + v[1] ** 2 for v in vecs]
            N = sum(pooled)
            dep = []
            for i in range(len(court)):
                le_r = sum(pooled[j] for j in range(len(court)) if r2[j] <= r2[i])
                ge_r = sum(pooled[j] for j in range(len(court)) if r2[j] >= r2[i])
                le_t = sum(pooled[j] for j in range(len(court))
                           if angle_cmp(vecs[j], vecs[i]) <= 0)
                ge_t = sum(pooled[j] for j in range(len(court))
                           if angle_cmp(vecs[j], vecs[i]) >= 0)
                dep.append((F(min(le_r, ge_r), N), F(min(le_t, ge_t), N)))
            self._depths[pooled] = dep
        return self._depths[pooled]

    def _dksp_counts(self, pooled, a_counts):
        dep = self._cell_depths(pooled)
        b_counts = [p - a for p, a in zip(pooled, a_counts)]
        n1, n2 = sum(a_counts), sum(b_counts)
        # aggregate identical depth vectors
        def agg(counts):
            out = {}
            for c, d in zip(counts, dep):
                if c:
                    out[d] = out.get(d, 0) + c
            return out
        A, B = agg(a_counts), agg(b_counts)

        def omega(sample):
            best = F(0)
            for d in sample:
                for s1 in (1, -1):
                    for s2 in (1, -1):
                        def inside(e, d=d, s1=s1, s2=s2):
                            ok1 = e[0] >= d[0] if s1 > 0 else e[0] <= d[0]
                            ok2 = e[1] >= d[1] if s2 > 0 else e[1] <= d[1]
                            return ok1 and ok2
                        p1 = F(sum(c for e, c in A.items() if inside(e)), n1)
                        p2 = F(sum(c for e, c in B.items() if inside(e)), n2)
                        if abs(p1 - p2) > best:
                            best = abs(p1 - p2)
            return best

        return (omega(A) + omega(B)) / 2

    def pooled_pvalues(self, pooled):
        if pooled not in self._pooled:
            splits = splits_of_pooled(pooled, self.n1)
            split_stats = [(self.stats_for_split(pooled, a), m)
                           for a, m in splits]
            pvals = _rank_pvalues(split_stats)
            minp = [min(pv) for pv in pvals]
            fisher = [-2.0 * sum(math.log(float(p)) for p in pv)
                      for pv in pvals]
            mults = [m for _s, m in split_stats]
            tip = _tail_probs(minp, mults, "le")
            fis = _tail_probs(fisher, mults, "ge")
            table = {}
            for (a, _m), (stats, _mm), pv, mp, pt, pf in zip(
                    splits, split_stats, pvals, minp, tip, fis):
                table[a] = {
                    "stats": stats,
                    "p_linear": pv[0], "p_log": pv[1], "p_dksp": pv[2],
                    "min_p": mp, "p_tippett": pt, "p_fisher": pf,
                    "p_bonferroni": min(F(1), 3 * mp),
                    "p_naive": mp,
                }
            self._pooled[pooled] = table
        return self._pooled[pooled]


_ORACLE_CACHE = {}

METHODS = ["p_linear", "p_log", "p_dksp", "p_tippett", "p_fisher",
            "p_bonferroni", "p_naive"]


def exact_oracle(p_dist, q_dist, n, m, par, alpha=F(1, 20)):
    """Exact rejection probabilities of every method at level alpha.

    Enumerates all count vectors A (size n, from p) and B (size m,
    from q) on par's court with multinomial weights; each pair's
    p-values come from the fully enumerated permutation distribution.
    Also returns exact E[min_p], the p_tippett distribution summary
    P(p_tippett <= t) at t in {alpha/2, alpha, 2*alpha}, and the
    joint rejection overlap of the three single statistics.
    """
    court = par.court
    kcells = len(court)
    okey = (par.key(), n)
    if okey not in _ORACLE_CACHE:
        _ORACLE_CACHE[okey] = _Oracle(par, n)
    oracle = _ORACLE_CACHE[okey]
    counts_n = list(compositions(n, kcells))
    counts_m = list(compositions(m, kcells))
    w_n = [(a, multinomial_weight(a, p_dist)) for a in counts_n]
    w_m = [(b, multinomial_weight(b, q_dist)) for b in counts_m]
    rej = {meth: F(0) for meth in METHODS}
    e_minp = F(0)
    size_curve = {t: F(0) for t in (alpha / 2, alpha, 2 * alpha)}
    overlap = {}
    for a, wa in w_n:
        if wa == 0:
            continue
        for b, wb in w_m:
            if wb == 0:
                continue
            w = wa * wb
            pooled = tuple(x + y for x, y in zip(a, b))
            pv = oracle.pooled_pvalues(pooled)[a]
            for meth in METHODS:
                if pv[meth] <= alpha:
                    rej[meth] += w
            e_minp += w * pv["min_p"]
            for t in size_curve:
                if pv["p_tippett"] <= t:
                    size_curve[t] += w
            key = tuple(1 if pv[meth] <= alpha else 0
                        for meth in ("p_linear", "p_log", "p_dksp"))
            overlap[key] = overlap.get(key, F(0)) + w
    return {"rej": rej, "e_min_p": e_minp, "size_curve": size_curve,
            "overlap": overlap}


def estimator_exact(p_dist, n, par, ks):
    """Exact ISE/IAE/peak-bias of KIE vs NSKIE(k) by full enumeration.

    ks: list of k values (None = KIE).  Returns {k: dict} with exact
    Fraction E[ISE], E[IAE], bias and variance at the modal cell.
    """
    court = par.court
    peak = max(range(len(court)), key=lambda i: p_dist[i])
    acc = {k: {"ise": F(0), "iae": F(0), "e_peak": F(0), "e_peak2": F(0)}
           for k in ks}
    for counts in compositions(n, len(court)):
        w = multinomial_weight(counts, p_dist)
        if w == 0:
            continue
        pts = points_of_counts(counts, court)
        for k in ks:
            f = surface(pts, court, par.h2, k)
            acc[k]["ise"] += w * sum((f[i] - p_dist[i]) ** 2
                                     for i in range(len(court)))
            acc[k]["iae"] += w * sum(abs(f[i] - p_dist[i])
                                     for i in range(len(court)))
            acc[k]["e_peak"] += w * f[peak]
            acc[k]["e_peak2"] += w * f[peak] ** 2
    for k in ks:
        acc[k]["bias_peak"] = acc[k]["e_peak"] - p_dist[peak]
        acc[k]["var_peak"] = acc[k]["e_peak2"] - acc[k]["e_peak"] ** 2
        acc[k]["peak"] = peak
    return acc


# --------------------------------------------------------- float path

def _sharpen_f(points, k, h2):
    n = len(points)
    k = min(k, n)
    ph2 = h2 / 2.0
    out = []
    for x in points:
        order = sorted(range(n),
                       key=lambda j: ((x[0] - points[j][0]) ** 2
                                      + (x[1] - points[j][1]) ** 2, j))
        sx = sy = den = 0.0
        for j in order[:k]:
            d2 = (x[0] - points[j][0]) ** 2 + (x[1] - points[j][1]) ** 2
            w = 1.0 / (1.0 + d2 / ph2)
            sx += w * (points[j][0] - x[0])
            sy += w * (points[j][1] - x[1])
            den += w
        out.append((x[0] + sx / den, x[1] + sy / den))
    return out


def _surface_f(points, court, h2, k):
    pts = points if k is None else _sharpen_f(points, k, h2)
    n = len(pts)
    vals = []
    for (cx, cy) in court:
        vals.append(sum(1.0 / (1.0 + ((cx - px) ** 2 + (cy - py) ** 2) / h2)
                        for px, py in pts) / n)
    tot = sum(vals)
    return [v / tot for v in vals]


_MASK_CACHE = {}


def _delta_f(fA, fG, court, W, H, levels, cap):
    def dstar(f):
        transforms = []
        for zp in levels:
            mask = (W, H, tuple(fv >= zp for fv in f))
            if mask not in _MASK_CACHE:
                _MASK_CACHE[mask] = _dist_transform(court, W, H, list(mask[2]))
            transforms.append(_MASK_CACHE[mask])
        out = []
        for z in levels:
            row = []
            for v in range(len(court)):
                best = cap
                for zp, tr in zip(levels, transforms):
                    if tr[v] is None:
                        continue
                    cand = max(float(tr[v]), abs(z - zp))
                    if cand < best:
                        best = cand
                row.append(best)
            out.append(row)
        return out

    dA, dG = dstar(fA), dstar(fG)
    nz, nv = len(levels), len(court)
    return sum(abs(dA[zi][v] - dG[zi][v])
               for zi in range(nz) for v in range(nv)) / (nz * nv)


def _dksp_f(points1, points2, basket):
    import bisect
    pooled = list(points1) + list(points2)
    vecs = [(p[0] - basket[0], p[1] - basket[1]) for p in pooled]
    r2 = [v[0] ** 2 + v[1] ** 2 for v in vecs]
    ang = [math.atan2(v[1], v[0]) % (2 * math.pi) for v in vecs]
    N = len(pooled)
    sr = sorted(r2)
    sa = sorted(ang)
    dep = []
    for i in range(N):
        dr = min(bisect.bisect_right(sr, r2[i]),
                 N - bisect.bisect_left(sr, r2[i])) / N
        dt = min(bisect.bisect_right(sa, ang[i] + 1e-12),
                 N - bisect.bisect_left(sa, ang[i] - 1e-12)) / N
        dep.append((dr, dt))
    n1, n2 = len(points1), len(points2)

    def agg(ds):
        out = {}
        for d in ds:
            out[d] = out.get(d, 0) + 1
        return out

    A, B = agg(dep[:n1]), agg(dep[n1:])

    def omega(sample):
        best = 0.0
        for d in sample:
            for s1 in (1, -1):
                for s2 in (1, -1):
                    def inside(e, d=d, s1=s1, s2=s2):
                        ok1 = e[0] >= d[0] if s1 > 0 else e[0] <= d[0]
                        ok2 = e[1] >= d[1] if s2 > 0 else e[1] <= d[1]
                        return ok1 and ok2
                    p1 = sum(c for e, c in A.items() if inside(e)) / n1
                    p2 = sum(c for e, c in B.items() if inside(e)) / n2
                    best = max(best, abs(p1 - p2))
        return best

    return (omega(A) + omega(B)) / 2


def stats3_float(points1, points2, par):
    """Float mirror of stats3 (points as float pairs)."""
    court = par.court
    h2 = float(par.h2)
    f1 = _surface_f(points1, court, h2, par.k)
    f2 = _surface_f(points2, court, h2, par.k)
    M = max(max(f1), max(f2))
    cap = float(par.cap)
    lin = [M * j / par.nz for j in range(1, par.nz + 1)]
    geo = [M / 2.0 ** (par.nz - j) for j in range(1, par.nz + 1)]
    basket = (float(par.basket[0]), float(par.basket[1]))
    return (_delta_f(f1, f2, court, par.W, par.H, lin, cap),
            _delta_f(f1, f2, court, par.W, par.H, geo, cap),
            _dksp_f(points1, points2, basket))


def _npc_float(stats_list):
    """Paper-style NPC p-values from B+1 statistic triples (float)."""
    import bisect
    B1 = len(stats_list)
    sorted_cols = [sorted(s[v] for s in stats_list) for v in range(3)]
    pvals = [[(B1 - bisect.bisect_left(sorted_cols[v], stats[v])) / B1
              for v in range(3)] for stats in stats_list]
    minp = [min(pv) for pv in pvals]
    fisher = [-2.0 * sum(math.log(p) for p in pv) for pv in pvals]
    return {
        "p_linear": pvals[0][0], "p_log": pvals[0][1],
        "p_dksp": pvals[0][2], "min_p": minp[0],
        "p_tippett": sum(1 for mp in minp if mp <= minp[0]) / B1,
        "p_fisher": sum(1 for fv in fisher if fv >= fisher[0] - 1e-12) / B1,
        "p_bonferroni": min(1.0, 3 * minp[0]),
        "p_naive": minp[0],
    }


def mc_power(p_dist, q_dist, n, m, par, reps=200, B=199, seed=1,
             alpha=0.05, cluster_q=0):
    """Monte Carlo rejection rates (float path, B permutations).

    p_dist/q_dist: float cell probabilities.  cluster_q > 0 makes the
    second sample clustered: with that many 'parent' draws, each shot
    copies a uniformly chosen parent cell (same marginal q, dependent
    shots) -- exchangeability then fails under a common marginal.
    """
    rng = random.Random(seed)
    court = par.court
    cum_p = []
    s = 0.0
    for p in p_dist:
        s += p
        cum_p.append(s)
    cum_q = []
    s = 0.0
    for p in q_dist:
        s += p
        cum_q.append(s)

    def draw(cum):
        u = rng.random()
        for i, c in enumerate(cum):
            if u <= c:
                return court[i]
        return court[-1]

    rej = {meth: 0 for meth in METHODS}
    for _ in range(reps):
        s1 = [draw(cum_p) for _ in range(n)]
        if cluster_q:
            parents = [draw(cum_q) for _ in range(cluster_q)]
            s2 = [parents[rng.randrange(cluster_q)] for _ in range(m)]
        else:
            s2 = [draw(cum_q) for _ in range(m)]
        pooled = s1 + s2
        stats_list = [stats3_float(s1, s2, par)]
        idx = list(range(n + m))
        for _b in range(B):
            rng.shuffle(idx)
            a = [pooled[i] for i in idx[:n]]
            b = [pooled[i] for i in idx[n:]]
            stats_list.append(stats3_float(a, b, par))
        pv = _npc_float(stats_list)
        for meth in METHODS:
            if pv[meth] <= alpha:
                rej[meth] += 1
    return {meth: rej[meth] / reps for meth in METHODS}


def localize_argmax(points1, points2, par, scale="linear"):
    """Cell with largest Delta contribution (exact), and naive argmax."""
    f1 = surface(points1, par.court, par.h2, par.k)
    f2 = surface(points2, par.court, par.h2, par.k)
    M = max(max(f1), max(f2))
    levels = (levels_linear(M, par.nz) if scale == "linear"
              else levels_geometric(M, par.nz))
    _d, per_level, per_cell = delta_parts(f1, f2, par.court, par.W,
                                          par.H, levels, par.cap)
    best_cell = max(range(len(par.court)), key=lambda i: per_cell[i])
    best_level = max(range(par.nz), key=lambda i: per_level[i])
    naive = max(range(len(par.court)), key=lambda i: abs(f1[i] - f2[i]))
    return {"cell": best_cell, "level_idx": best_level,
            "per_cell": per_cell, "per_level": per_level,
            "naive_cell": naive, "f1": f1, "f2": f2}


def b_permutation_spread(split_stats, observed, Bs, reps=400, seed=7):
    """Distribution of Monte Carlo p_tippett for each B vs exact p.

    split_stats/observed as in npc_from_stats.  Each replicate draws B
    labellings with replacement from the exact permutation distribution
    (plus the observed, paper style) and recomputes the NPC p-value.
    """
    rng = random.Random(seed)
    exact = npc_from_stats(split_stats, observed)["p_tippett"]
    population = []
    for stats, mult in split_stats:
        population.extend([stats] * mult)
    out = {"exact": exact}
    for B in Bs:
        vals = []
        for _ in range(reps):
            drawn = [observed] + [population[rng.randrange(len(population))]
                                  for _ in range(B)]
            vals.append(_npc_float(
                [tuple(float(x) for x in s) for s in drawn])["p_tippett"])
        vals.sort()
        out[B] = {
            "mean": sum(vals) / reps,
            "q10": vals[reps // 10], "q90": vals[9 * reps // 10],
            "frac_le_005": sum(1 for v in vals if v <= 0.05) / reps,
        }
    return out
