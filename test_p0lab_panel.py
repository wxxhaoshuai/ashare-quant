"""No real returns. Verify tie handling, universe changes and calendar cutoffs."""

import unittest
from fractions import Fraction

import numpy as np
import pandas as pd

from alpha.common import read
from p0lab import PLAN, panel


def make(days=7):
    gen = np.random.default_rng(12345)
    weeks = []
    for i, date in enumerate(pd.date_range("2023-01-06", periods=days, freq="W-FRI")):
        n = 15 + i % 3
        batch = pd.DataFrame(
            {
                "code": [str(j) for j in range(n)],
                "signal": str(date.date()),
                "epoch": "validation",
                "price": gen.integers(0, 6, n),
            }
        )
        for col in panel.META:
            if col not in batch:
                batch[col] = 0
        for key in panel.registry():
            batch[key] = gen.integers(0, 10, n).astype(float)
        weeks.append(batch[panel.META + list(panel.registry())])
    return pd.concat(weeks, ignore_index=True)


def exact(group, s, k):
    v = group[k]
    n = int(v.count())
    return Fraction(int(2 * (v < v.loc[s]).sum() + (v == v.loc[s]).sum()), 2 * n)


class Matched(unittest.TestCase):
    def setUp(self):
        self.cfg = read(PLAN)
        self.frame = make()

    def test_correct_ranks_for_partial_history(self):
        frame, flags, coverage = panel.score(self.frame, self.cfg)
        self.assertEqual(len(coverage), 7 * 12)
        self.assertFalse(coverage.warm.iloc[:36].any())
        self.assertFalse(frame.price_ready.iloc[:48].any())
        self.assertFalse(flags.filter(regex="^s_").iloc[:48].any(axis=None))
        for sig, g in frame.groupby("signal"):
            prior = [
                grp.set_index("code") for d, grp in frame.groupby("signal") if d <= sig
            ][-4:]
            for z in g.itertuples():
                ok = len(prior) == 4 and all(z.code in x.index for x in prior)
                cur = prior[-1]
                expected = (
                    sum(exact(q, z.code, "price") for q in prior) / 4
                    if ok
                    else exact(cur, z.code, "price")
                )
                self.assertEqual(ok, z.price_ready)
                self.assertEqual(float(expected), z.avg4)
                if ok:
                    self.assertEqual(
                        z.s_y_entropy,
                        float(
                            1 - sum(exact(q, z.code, "y_entropy") for q in prior) / 4
                        ),
                    )
                    self.assertEqual(
                        z.s_x_price_mass,
                        float(sum(exact(q, z.code, "x_price_mass") for q in prior) / 4),
                    )
                else:
                    self.assertTrue(pd.isna(z.s_y_entropy))
                ref = exact(cur, z.code, "avg4")
                test = (
                    exact(cur, z.code, "s_y_entropy")
                    if flags.s_y_entropy.iloc[z.Index]
                    else ref
                )
                self.assertEqual(z.mix_s_y_entropy, float((4 * ref + test) / 5))

    def test_isolating_future_and_disqualified_week(self):
        d = self.frame.signal.unique()
        frame = self.frame.copy()
        frame.loc[frame.signal.eq(d[1]) & (frame.code.astype(int) < 4), "y_excess"] = (
            np.nan
        )
        scores, flags, _ = panel.score(frame, self.cfg)
        prefix = frame[frame.signal <= d[4]].copy()
        cut = panel.score(prefix, self.cfg)
        pd.testing.assert_frame_equal(
            scores.iloc[: len(prefix)], cut[0], check_exact=True
        )
        self.assertFalse(flags.s_y_excess[frame.signal <= d[4]].any())
        self.assertTrue(flags.s_y_excess[frame.signal == d[5]].any())
        self.assertFalse(flags.y_excess[frame.signal == d[1]].any())
        self.assertTrue(scores.s_y_excess[frame.signal == d[4]].isna().all())

    def test_discontinuity_and_strict_input(self):
        frame = self.frame.copy()
        frame.loc[frame.signal.eq(frame.signal.max()), "signal"] = "2023-05-26"
        scored, _, coverage = panel.score(frame, self.cfg)
        self.assertFalse(coverage.warm.iloc[-1])
        self.assertFalse(scored.price_ready.iloc[-1])
        for bad in (
            frame.assign(y20=0),
            frame.iloc[::-1],
            pd.concat([frame, frame], ignore_index=True),
        ):
            with self.assertRaises(ValueError):
                panel.score(bad, self.cfg)
        frame.loc[0, "epoch"] = "recent"
        with self.assertRaises(ValueError):
            panel.score(frame, self.cfg)

    def test_35_day_upper_boundary_and_exactly_eighty_percent(self):
        frame = make(4)
        frame.loc[frame.signal.eq(frame.signal.max()), "signal"] = "2023-02-10"
        frame.loc[:2, "y_lead"] = np.nan
        scored, flags, coverage = panel.score(frame, self.cfg)
        self.assertTrue(coverage.warm.iloc[-1])
        self.assertEqual(flags.y_lead.iloc[:15].sum(), 12)
        self.assertEqual(flags.s_y_lead.iloc[-15:].sum(), 12)
        self.assertEqual(scored.s_y_lead.notna().sum(), 12)


if __name__ == "__main__":
    unittest.main()
