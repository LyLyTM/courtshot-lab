"""Benchmarks for courtshot-lab: 15 tables.

Exact tables enumerate every count vector / labelling on a 3x2 court
(n=m=4) with Fraction arithmetic; Monte Carlo tables use the float
path on a 4x3 court with B=99 permutations (paper uses B=499 and
n=500; exact enumeration elsewhere removes permutation noise).
Run: python3 benchmarks/bench_courtshot.py
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fractions import Fraction as F

from courtshot_lab.core import (
    METHODS, Params, delta_g, delta_parts, estimator_exact, exact_oracle,
    levels_geometric, levels_linear, localize_argmax, make_dist,
    mc_power, points_of_counts, sharpen, splits_of_pooled, stats3,
    surface, b_permutation_spread,
)

T0 = time.time()


def show(title):
    print(f"\n== {title}  [{time.time() - T0:.0f}s]", flush=True)


def row(name, rej):
    print(f"{name:28s} " + " ".join(
        f"{m.replace('p_', '')}={float(rej[m]):.4f}" for m in METHODS))


PAR = Params(W=3, H=2, h2=F(1), k=3, nz=6, cap=F(2))
COURT = PAR.court
RIM = make_dist(COURT, lambda x, y: [6, 3, 1][x])
ARC = make_dist(COURT, lambda x, y: [1, 3, 6][x])
UNIF = make_dist(COURT, lambda x, y: 1)
CORNER = make_dist(COURT, lambda x, y: [6, 3, 1][x] + (6 if (x, y) == (2, 0) else 0))
ASYM = make_dist(COURT, lambda x, y: [6, 3, 1][x] * (3 if y == 0 else 1))
MIRROR = make_dist(COURT, lambda x, y: [6, 3, 1][x] * (1 if y == 0 else 3))
ANG1 = make_dist(COURT, lambda x, y: 4 if y == 0 else 1)
ANG2 = make_dist(COURT, lambda x, y: 1 if y == 0 else 4)
CHECK = make_dist(COURT, lambda x, y: 4 if (x + y) % 2 == 0 else 1)
CHECK2 = make_dist(COURT, lambda x, y: 1 if (x + y) % 2 == 0 else 4)

# ------------------------------------------------------------ Table 1
show("Table 1: exact Type I error, 3x2 court, n=m=4, alpha=0.05")
nulls = {}
for name, p in [("null rim", RIM), ("null uniform", UNIF),
                ("null asym", ASYM)]:
    nulls[name] = exact_oracle(p, p, 4, 4, PAR)
    row(name, nulls[name]["rej"])

# ------------------------------------------------------------ Table 2
show("Table 2: exact power, n=m=4, alpha=0.05")
alts = {}
for name, p, q in [("rim vs arc", RIM, ARC),
                   ("corner bump", RIM, CORNER),
                   ("mirror flip", ASYM, MIRROR),
                   ("angular flip", ANG1, ANG2),
                   ("checkerboard flip", CHECK, CHECK2),
                   ("uniform vs rim", UNIF, RIM)]:
    alts[name] = exact_oracle(p, q, 4, 4, PAR)
    row(name, alts[name]["rej"])

# ------------------------------------------------------------ Table 3
show("Table 3: exact rejection vs alpha (discreteness at n=m=4)")
for name, p, q in [("rim vs arc", RIM, ARC), ("mirror flip", ASYM, MIRROR),
                   ("null rim", RIM, RIM)]:
    for alpha in (F(1, 100), F(1, 20), F(1, 10), F(1, 5)):
        r = exact_oracle(p, q, 4, 4, PAR, alpha=alpha)
        print(f"{name:14s} alpha={float(alpha):.2f} "
              f"tippett={float(r['rej']['p_tippett']):.4f} "
              f"fisher={float(r['rej']['p_fisher']):.4f} "
              f"naive={float(r['rej']['p_naive']):.4f} "
              f"bonf={float(r['rej']['p_bonferroni']):.4f}")

# ------------------------------------------------------------ Table 4
show("Table 4: dependence among the three statistics (exact)")
for name, r in [("null rim", nulls["null rim"]),
                ("rim vs arc", alts["rim vs arc"])]:
    print(f"{name}: E[min_p]={float(r['e_min_p']):.4f} "
          f"P(p_tippett<=t) " + " ".join(
              f"t={float(t):.3f}:{float(v):.4f}"
              for t, v in r["size_curve"].items()))
    ov = sorted(r["overlap"].items(), key=lambda kv: -float(kv[1]))
    print("  joint rejection (lin,log,dksp): " + "  ".join(
        f"{k}={float(v):.4f}" for k, v in ov if v > 0))

# ------------------------------------------------------------ Table 5
show("Table 5: estimator exact ISE/IAE/peak bias, KIE vs NSKIE(k)")
for dname, p in [("rim", RIM), ("asym", ASYM)]:
    for n in (4, 6):
        est = estimator_exact(p, n, PAR, [None, 1, 2, 3, 4, 6])
        for k, v in est.items():
            if k is not None and k > n:
                continue
            print(f"{dname:5s} n={n} k={str(k):4s} ISE={float(v['ise']):.5f} "
                  f"IAE={float(v['iae']):.4f} bias_peak={float(v['bias_peak']):+.4f} "
                  f"sd_peak={float(v['var_peak']) ** 0.5:.4f}")

# ------------------------------------------------------------ Table 6
show("Table 6: estimator exact ISE vs bandwidth h2 (rim, n=6)")
for h2 in (F(1, 4), F(1, 2), F(1), F(2), F(4)):
    par = Params(W=3, H=2, h2=h2, k=3, nz=6, cap=F(2))
    est = estimator_exact(RIM, 6, par, [None, 3, 6])
    print(f"h2={float(h2):.2f} " + "  ".join(
        f"k={k}:ISE={float(v['ise']):.5f}" for k, v in est.items()))

# ------------------------------------------------------------ Table 7
show("Table 7: Delta geometry on constructed surfaces (exact)")
def surf_of(spec, k=3):
    pts = []
    for (x, y), c in spec.items():
        pts.extend([(F(x), F(y))] * c)
    return surface(pts, COURT, F(1), k=k)

base = surf_of({(0, 0): 4, (0, 1): 4})
pairs = [
    ("peak shift +1x", base, surf_of({(1, 0): 4, (1, 1): 4})),
    ("peak shift +2x", base, surf_of({(2, 0): 4, (2, 1): 4})),
    ("peak shrink", base, surf_of({(0, 0): 2, (0, 1): 2, (1, 0): 2, (1, 1): 2})),
    ("low corner bump", base, surf_of({(0, 0): 3, (0, 1): 3, (2, 0): 2})),
    ("mirror", surf_of({(0, 0): 6, (1, 0): 2}), surf_of({(0, 1): 6, (1, 1): 2})),
]
for name, fa, fb in pairs:
    M = max(max(fa), max(fb))
    dlin, plin, _ = delta_parts(fa, fb, COURT, 3, 2, levels_linear(M, 6), F(2))
    dlog, plog, _ = delta_parts(fa, fb, COURT, 3, 2, levels_geometric(M, 6), F(2))
    zlin = max(range(6), key=lambda i: plin[i])
    zlog = max(range(6), key=lambda i: plog[i])
    print(f"{name:18s} Delta_lin={float(dlin):.5f} (level {zlin}) "
          f"Delta_log={float(dlog):.5f} (level {zlog})")
fa, fb = pairs[1][1], pairs[1][2]
M = max(max(fa), max(fb))
for cap in (F(1, 20), F(1, 10), F(1, 4), F(1, 2), F(2)):
    d = delta_g(fa, fb, COURT, 3, 2, levels_linear(M, 6), cap)
    print(f"peak shift +2x cap={float(cap):.2f} Delta_lin={float(d):.5f}")
for nz in (2, 3, 6, 12, 24):
    d = delta_g(fa, fb, COURT, 3, 2, levels_linear(M, nz), F(2))
    print(f"peak shift +2x nz={nz:2d} Delta_lin={float(d):.5f}")

# ------------------------------------------------------------ Table 8
show("Table 8: localization of a planted corner bump (exact argmax)")
par8 = Params(W=4, H=3, h2=F(1), k=6, nz=8, cap=F(2))
court8 = par8.court
bump_cell = court8.index((3, 0))
p8 = make_dist(court8, lambda x, y: [8, 4, 2, 1][x])
q8 = make_dist(court8, lambda x, y: [8, 4, 2, 1][x] + (10 if (x, y) == (3, 0) else 0))
rng = random.Random(11)
def draw(dist, n):
    cum, s = [], 0.0
    for v in dist:
        s += float(v)
        cum.append(s)
    out = []
    for _ in range(n):
        u = rng.random()
        i = next(i for i, c in enumerate(cum) if u <= c)
        out.append((F(court8[i][0]), F(court8[i][1])))
    return out

for n in (12, 24):
    hits = {"linear": 0, "geometric": 0, "naive": 0, "region": 0}
    reps = 200
    for _ in range(reps):
        s1, s2 = draw(p8, n), draw(q8, n)
        for scale in ("linear", "geometric"):
            loc = localize_argmax(s1, s2, par8, scale=scale)
            if loc["cell"] == bump_cell:
                hits[scale] += 1
            if scale == "linear":
                if loc["naive_cell"] == bump_cell:
                    hits["naive"] += 1
                cx, cy = court8[loc["cell"]]
                if abs(cx - 3) + abs(cy - 0) <= 1:
                    hits["region"] += 1
    print(f"n={n} reps={reps} argmax=bump cell: " +
          " ".join(f"{k}={v / reps:.3f}" for k, v in hits.items()))

# ------------------------------------------------------------ Table 9
show("Table 9: Monte Carlo B permutations vs exact p (one pooled sample)")
pooled_counts = (5, 2, 0, 1, 0, 0)
split_stats = []
for a, m in splits_of_pooled(pooled_counts, 4):
    b = tuple(p - x for p, x in zip(pooled_counts, a))
    s = stats3(points_of_counts(a, COURT), points_of_counts(b, COURT), PAR)
    split_stats.append((s, m))
obs = max(split_stats, key=lambda t: t[0][0] + t[0][2])[0]
out = b_permutation_spread(split_stats, obs, [19, 99, 299, 499], reps=300)
print(f"exact p_tippett={float(out['exact']):.4f}")
for B in (19, 99, 299, 499):
    v = out[B]
    print(f"B={B:3d} mean={v['mean']:.4f} q10={v['q10']:.4f} "
          f"q90={v['q90']:.4f} P(p<=0.05)={v['frac_le_005']:.3f}")

# ----------------------------------------------------------- Table 10
show("Table 10: MC size/power, 4x3 court, n=m=12, B=99, reps=60 (null 120)")
par10 = Params(W=4, H=3, h2=F(1), k=6, nz=8, cap=F(2))
court10 = par10.court
def fdist(fn):
    return [float(v) for v in make_dist(court10, fn)]
rim10 = fdist(lambda x, y: [8, 4, 2, 1][x])
arc10 = fdist(lambda x, y: [1, 2, 4, 8][x])
corner10 = fdist(lambda x, y: [8, 4, 2, 1][x] + (10 if (x, y) == (3, 0) else 0))
asym10 = fdist(lambda x, y: [8, 4, 2, 1][x] * (3 if y == 0 else 1))
mirror10 = fdist(lambda x, y: [8, 4, 2, 1][x] * (1 if y == 2 else 1))
check10 = fdist(lambda x, y: 4 if (x + y) % 2 == 0 else 1)
check10b = fdist(lambda x, y: 1 if (x + y) % 2 == 0 else 4)
mc10 = {}
for name, p, q in [("null rim", rim10, rim10), ("rim vs arc", rim10, arc10),
                   ("corner bump", rim10, corner10),
                   ("mirror flip", asym10, mirror10),
                   ("checkerboard", check10, check10b)]:
    mc10[name] = mc_power(p, q, 12, 12, par10,
                          reps=120 if name.startswith("null") else 60,
                          B=99, seed=21)
    row(name, mc10[name])

# ----------------------------------------------------------- Table 11
show("Table 11: MC power vs n (rim vs arc, 4x3, B=99, reps=60)")
mod_arc = fdist(lambda x, y: [2, 3, 4, 6][x])
for n in (8, 12, 20):
    r = mc_power(rim10, mod_arc, n, n, par10, reps=60, B=99, seed=31)
    row(f"n=m={n}", r)

# ----------------------------------------------------------- Table 12
show("Table 12: clustered shots (exchangeability fails) + unequal n")
r = mc_power(rim10, rim10, 12, 12, par10, reps=60, B=99, seed=41,
             cluster_q=3)
row("null, sample2 clustered(3)", r)
r = mc_power(rim10, rim10, 12, 12, par10, reps=60, B=99, seed=43,
             cluster_q=6)
row("null, sample2 clustered(6)", r)
r = mc_power(rim10, arc10, 6, 18, par10, reps=60, B=99, seed=47)
row("rim vs arc n=6,m=18", r)
r = mc_power(rim10, rim10, 6, 18, par10, reps=60, B=99, seed=53)
row("null n=6,m=18", r)

# ----------------------------------------------------------- Table 13
show("Table 13: exact oracle sensitivity to k / h2 / cap (n=m=4)")
for name, par in [("base k=3 h2=1 cap=2", PAR),
                  ("k=None (KIE)", Params(W=3, H=2, h2=F(1), k=None, nz=6, cap=F(2))),
                  ("h2=1/4", Params(W=3, H=2, h2=F(1, 4), k=3, nz=6, cap=F(2))),
                  ("cap=1/2", Params(W=3, H=2, h2=F(1), k=3, nz=6, cap=F(1, 2)))]:
    size = exact_oracle(RIM, RIM, 4, 4, par)["rej"]
    power = exact_oracle(RIM, ARC, 4, 4, par)["rej"]
    mir = exact_oracle(ASYM, MIRROR, 4, 4, par)["rej"]
    print(f"{name:22s} size_tip={float(size['p_tippett']):.4f} "
          f"rimarc_tip={float(power['p_tippett']):.4f} "
          f"rimarc_fis={float(power['p_fisher']):.4f} "
          f"mirror_tip={float(mir['p_tippett']):.4f}")

# ----------------------------------------------------------- Table 14
show("Table 14: sharpening displacement and peak (deterministic)")
pts14 = [(F(0), F(0))] * 6 + [(F(0), F(1))] * 4 + [(F(2), F(0))] * 2
for k in (1, 2, 4, 8, 12):
    sh = sharpen(pts14, k, F(1))
    disp = [float(abs(a[0] - b[0]) + abs(a[1] - b[1]))
            for a, b in zip(sh, pts14)]
    f = surface(pts14, COURT, F(1), k=k)
    print(f"k={k:2d} mean|disp|={sum(disp) / len(disp):.4f} "
          f"max|disp|={max(disp):.4f} peak={float(max(f)):.4f} "
          f"corner(2,0)={float(f[COURT.index((2, 0))]):.4f}")
f = surface(pts14, COURT, F(1), k=None)
print(f"KIE peak={float(max(f)):.4f} corner(2,0)={float(f[COURT.index((2, 0))]):.4f}")

# ----------------------------------------------------------- Table 15
show("Table 15: Fisher vs Tippett vs best single (summary of Tables 2,10)")
for name, r in alts.items():
    rej = r["rej"]
    best = max(float(rej[m]) for m in ("p_linear", "p_log", "p_dksp"))
    print(f"exact {name:18s} best_single={best:.4f} "
          f"tippett={float(rej['p_tippett']):.4f} "
          f"fisher={float(rej['p_fisher']):.4f} "
          f"fisher-tippett={float(rej['p_fisher'] - rej['p_tippett']):+.4f}")
for name, rej in mc10.items():
    if name.startswith("null"):
        continue
    best = max(rej[m] for m in ("p_linear", "p_log", "p_dksp"))
    print(f"MC    {name:18s} best_single={best:.4f} "
          f"tippett={rej['p_tippett']:.4f} fisher={rej['p_fisher']:.4f} "
          f"fisher-tippett={rej['p_fisher'] - rej['p_tippett']:+.4f}")

print(f"\nDone in {time.time() - T0:.0f}s")
