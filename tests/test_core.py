"""Tests for courtshot-lab (exact finite-court NESTS analogue)."""
import math
import random
import unittest
from fractions import Fraction as F

from courtshot_lab.core import (
    Params, angle_cmp, b_permutation_spread, cells, compositions,
    delta_g, delta_parts, depths, dksp, estimator_exact, exact_oracle,
    kernel_w, levels_geometric, levels_linear, localize_argmax,
    make_dist, mc_power, multinomial_weight, npc_from_stats,
    points_of_counts, sharpen, splits_of_pooled, stats3, stats3_float,
    surface,
)

PAR = Params(W=3, H=2, h2=F(1), k=3, nz=6, cap=F(2))
COURT = PAR.court
RIM = make_dist(COURT, lambda x, y: [6, 3, 1][x])
ARC = make_dist(COURT, lambda x, y: [1, 3, 6][x])


def pts(spec):
    out = []
    for (x, y), c in spec.items():
        out.extend([(F(x), F(y))] * c)
    return out


class TestCourtAndDist(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(len(cells(4, 3)), 12)
        self.assertEqual(cells(3, 2)[0], (0, 0))

    def test_compositions_count(self):
        self.assertEqual(len(list(compositions(4, 6))), math.comb(9, 5))
        self.assertTrue(all(sum(c) == 4 for c in compositions(4, 6)))

    def test_multinomial_weights_sum_one(self):
        tot = sum(multinomial_weight(c, RIM) for c in compositions(4, 6))
        self.assertEqual(tot, 1)

    def test_make_dist_normalised(self):
        self.assertEqual(sum(RIM), 1)
        self.assertTrue(all(p > 0 for p in RIM))


class TestSharpening(unittest.TestCase):
    def test_k1_is_plain_kie(self):
        p = pts({(0, 0): 3, (2, 1): 1})
        self.assertEqual(surface(p, COURT, F(1), k=1),
                         surface(p, COURT, F(1), k=None))

    def test_surface_sums_to_one(self):
        p = pts({(0, 0): 2, (1, 1): 2})
        for k in (None, 2, 4):
            self.assertEqual(sum(surface(p, COURT, F(1), k=k)), 1)

    def test_sharpening_moves_toward_cluster(self):
        p = pts({(0, 0): 3, (2, 0): 1})
        sh = sharpen(p, 4, F(1))
        # the isolated point moves left, cluster points move right a bit
        self.assertLess(sh[3][0], 2)
        self.assertGreater(sh[0][0], 0)

    def test_sharpening_raises_peak(self):
        p = pts({(0, 0): 3, (0, 1): 1})
        kie = surface(p, COURT, F(1), k=None)
        nskie = surface(p, COURT, F(1), k=4)
        self.assertGreater(max(nskie), max(kie))

    def test_kernel_decreasing(self):
        self.assertGreater(kernel_w(F(0), F(1)), kernel_w(F(1), F(1)))
        self.assertEqual(kernel_w(F(0), F(1)), 1)


class TestDelta(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(levels_linear(F(1, 2), 4),
                         [F(1, 8), F(1, 4), F(3, 8), F(1, 2)])
        geo = levels_geometric(F(1, 2), 4)
        self.assertEqual(geo[-1], F(1, 2))
        self.assertEqual(geo[1] / geo[0], 2)

    def test_delta_self_zero(self):
        f = surface(pts({(0, 0): 2, (2, 1): 2}), COURT, F(1), k=3)
        M = max(f)
        self.assertEqual(delta_g(f, f, COURT, 3, 2,
                                 levels_linear(M, 6), F(2)), 0)

    def test_delta_symmetric_and_positive(self):
        f1 = surface(pts({(0, 0): 4}), COURT, F(1), k=3)
        f2 = surface(pts({(2, 1): 4}), COURT, F(1), k=3)
        M = max(max(f1), max(f2))
        lv = levels_linear(M, 6)
        d12 = delta_g(f1, f2, COURT, 3, 2, lv, F(2))
        d21 = delta_g(f2, f1, COURT, 3, 2, lv, F(2))
        self.assertEqual(d12, d21)
        self.assertGreater(d12, 0)

    def test_delta_triangle_inequality(self):
        rng = random.Random(3)
        surfs = []
        for _ in range(3):
            spec = {}
            for _i in range(5):
                c = COURT[rng.randrange(6)]
                spec[c] = spec.get(c, 0) + 1
            surfs.append(surface(pts(spec), COURT, F(1), k=3))
        M = max(max(f) for f in surfs)
        lv = levels_geometric(M, 6)
        d = lambda a, b: delta_g(a, b, COURT, 3, 2, lv, F(2))  # noqa: E731
        self.assertLessEqual(d(surfs[0], surfs[2]),
                             d(surfs[0], surfs[1]) + d(surfs[1], surfs[2]))

    def test_delta_parts_consistent(self):
        f1 = surface(pts({(0, 0): 3, (1, 0): 1}), COURT, F(1), k=3)
        f2 = surface(pts({(2, 1): 3, (1, 1): 1}), COURT, F(1), k=3)
        M = max(max(f1), max(f2))
        d, per_level, per_cell = delta_parts(
            f1, f2, COURT, 3, 2, levels_linear(M, 6), F(2))
        self.assertEqual(d, sum(per_level) / 6)
        self.assertEqual(d, sum(per_cell) / 6)

    def test_cap_bounds_delta(self):
        f1 = surface(pts({(0, 0): 4}), COURT, F(1), k=None)
        f2 = surface(pts({(2, 1): 4}), COURT, F(1), k=None)
        M = max(max(f1), max(f2))
        small = delta_g(f1, f2, COURT, 3, 2, levels_linear(M, 6), F(1, 4))
        big = delta_g(f1, f2, COURT, 3, 2, levels_linear(M, 6), F(4))
        self.assertLess(small, big)
        self.assertLessEqual(small, F(1, 4))


class TestDksp(unittest.TestCase):
    def test_angle_cmp(self):
        self.assertEqual(angle_cmp((F(1), F(0)), (F(0), F(1))), -1)
        self.assertEqual(angle_cmp((F(0), F(1)), (F(-1), F(0))), -1)
        self.assertEqual(angle_cmp((F(-1), F(0)), (F(0), F(-1))), -1)
        self.assertEqual(angle_cmp((F(2), F(2)), (F(1), F(1))), 0)

    def test_depths_in_unit_interval(self):
        p = pts({(0, 0): 2, (2, 1): 2, (1, 0): 1})
        for dr, dt in depths(p, PAR.basket):
            # ties can push halfspace depth above 1/2 (up to 1)
            self.assertTrue(0 < dr <= 1)
            self.assertTrue(0 < dt <= 1)

    def test_dksp_identical_samples_zero(self):
        p = pts({(0, 0): 2, (2, 1): 2})
        self.assertEqual(dksp(p, list(p), PAR.basket), 0)

    def test_dksp_separated_samples_large(self):
        p1 = pts({(0, 0): 3, (0, 1): 1})
        p2 = pts({(2, 0): 3, (2, 1): 1})
        self.assertEqual(dksp(p1, p2, PAR.basket), F(3, 4))

    def test_dksp_depth_collapse_two_point_masses(self):
        # Two pure point masses at opposite court corners both get depth
        # vector (1/2, 1/2): DKSP is exactly blind to this alternative.
        p1 = pts({(0, 0): 4})
        p2 = pts({(2, 1): 4})
        self.assertEqual(dksp(p1, p2, PAR.basket), 0)


class TestNpcAndOracle(unittest.TestCase):
    def test_splits_multiplicity(self):
        pooled = (3, 2, 1, 1, 1, 0)
        splits = splits_of_pooled(pooled, 4)
        self.assertEqual(sum(m for _a, m in splits), math.comb(8, 4))

    def test_npc_pvalues_valid(self):
        pooled_counts = (4, 1, 0, 1, 1, 1)
        split_stats = []
        for a, m in splits_of_pooled(pooled_counts, 4):
            b = tuple(p - x for p, x in zip(pooled_counts, a))
            s = stats3(points_of_counts(a, COURT),
                       points_of_counts(b, COURT), PAR)
            split_stats.append((s, m))
        obs = split_stats[0][0]
        pv = npc_from_stats(split_stats, obs)
        for v in pv.values():
            self.assertTrue(0 < v <= 1)
        self.assertEqual(pv["p_naive"],
                         min(pv["p_linear"], pv["p_log"], pv["p_dksp"]))
        self.assertGreaterEqual(pv["p_bonferroni"], pv["p_naive"])

    def test_exact_size_controlled(self):
        r = exact_oracle(RIM, RIM, 4, 4, PAR)
        for meth in ("p_linear", "p_log", "p_dksp", "p_tippett",
                     "p_fisher", "p_bonferroni"):
            self.assertLessEqual(r["rej"][meth], F(1, 20), meth)
        # naive minimum-p is anti-conservative relative to Tippett NPC
        self.assertGreater(r["rej"]["p_naive"], r["rej"]["p_tippett"])

    def test_exact_power_beats_size(self):
        size = exact_oracle(RIM, RIM, 4, 4, PAR)["rej"]
        power = exact_oracle(RIM, ARC, 4, 4, PAR)["rej"]
        for meth in ("p_linear", "p_tippett", "p_fisher"):
            self.assertGreater(power[meth], size[meth], meth)

    def test_estimator_k1_equals_kie_and_sharpening_helps(self):
        est = estimator_exact(RIM, 4, PAR, [None, 1, 3])
        self.assertEqual(est[None]["ise"], est[1]["ise"])
        self.assertLess(est[3]["ise"], est[None]["ise"])
        self.assertLess(est[None]["bias_peak"], 0)  # peak underestimated
        self.assertGreater(est[3]["bias_peak"], est[None]["bias_peak"])


class TestFloatAndMc(unittest.TestCase):
    def test_float_matches_exact(self):
        s1 = pts({(0, 0): 3, (1, 1): 1})
        s2 = pts({(2, 0): 2, (2, 1): 2})
        exact = stats3(s1, s2, PAR)
        flt = stats3_float([(float(x), float(y)) for x, y in s1],
                           [(float(x), float(y)) for x, y in s2], PAR)
        for e, f in zip(exact, flt):
            self.assertAlmostEqual(float(e), f, places=9)

    def test_mc_smoke(self):
        p = [float(v) for v in RIM]
        r = mc_power(p, p, 8, 8, PAR, reps=10, B=19, seed=5)
        for v in r.values():
            self.assertTrue(0.0 <= v <= 1.0)

    def test_localize_planted_bump(self):
        # sample 2 has a strong corner-three bump at cell (2, 0)
        s1 = pts({(0, 0): 6, (0, 1): 6, (1, 0): 2, (1, 1): 2})
        s2 = pts({(0, 0): 4, (0, 1): 4, (2, 0): 8})
        par = Params(W=3, H=2, h2=F(1), k=4, nz=8, cap=F(2))
        loc = localize_argmax(s1, s2, par, scale="geometric"
                              if False else "linear")
        self.assertEqual(COURT[loc["cell"]], (2, 0))

    def test_b_spread_mean_near_exact(self):
        pooled_counts = (5, 1, 0, 1, 1, 0)
        split_stats = []
        for a, m in splits_of_pooled(pooled_counts, 4):
            b = tuple(p - x for p, x in zip(pooled_counts, a))
            s = stats3(points_of_counts(a, COURT),
                       points_of_counts(b, COURT), PAR)
            split_stats.append((s, m))
        obs = max(split_stats, key=lambda t: t[0][0])[0]
        out = b_permutation_spread(split_stats, obs, [99], reps=60, seed=2)
        self.assertAlmostEqual(out[99]["mean"], float(out["exact"]),
                               delta=0.08)


if __name__ == "__main__":
    unittest.main()
