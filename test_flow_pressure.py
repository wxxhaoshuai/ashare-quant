"""Independent day-by-day checks of P0 and the four five-session pressure votes."""

import json
import unittest
from math import fsum, isfinite
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import pandas as pd

from features import Panel
from flow.features import extra_values, future
from flow.pressure import PRESSURE, daily, from_panel
from growth.exits import extensions
from ingest import DATA, ROOT, sha
from universe import calendar

ARCHIVE = ROOT / "artifacts/growth"
MANIFEST = ARCHIVE / "completed.json"


def one_window(items):
    """Scalar reference on individual raw bars. No production ranking or classifier."""
    accepted = []
    for high, low, close, prev, cash, trading in items:
        if (
            not trading
            or min(low, prev, cash) <= 0
            or not all(isfinite(x) for x in (low, high, prev, close, cash))
        ):
            accepted.append(None)
            continue
        location = 0 if high == low else 2 * (close - low) / (high - low) - 1
        change = 1 if close > prev else -1 if close < prev else 0
        vote = change if change * location > 0 else 0
        accepted.append((cash, location, change, vote))

    def describe(group):
        total = fsum(row[0] for row in group)
        clv = fsum(x[0] * x[1] for x in group) / total
        direction = fsum(x[0] * x[2] for x in group) / total
        sign = (
            1
            if min(clv, direction) > 1e-12
            else -1
            if max(clv, direction) < -1e-12
            else 0
        )
        return clv, direction, sign

    selected = [r for r in accepted if r]
    result = {
        "valid_days": len(selected),
        "buy_days": sum(r[3] == 1 for r in selected),
        "sell_days": sum(r[3] == -1 for r in selected),
        "amount20": fsum(r[0] for r in selected),
    }
    directions = []
    for n in range(4):
        batch = [r for r in accepted[5 * n : 5 * n + 5] if r]
        clv, direction, sign = describe(batch) if len(batch) >= 4 else (np.nan,) * 3
        directions.append(sign)
        result[f"clv{n + 1}"] = clv
        result[f"dir{n + 1}"] = direction
        result[f"p{n + 1}"] = sign
    if not all(map(isfinite, directions)):
        return {**result, **dict.fromkeys(PRESSURE[:7], np.nan), "label": 2}
    x, y, whole = describe(selected)
    last = directions[-1]
    label = last if last == whole and directions.count(last) >= 3 else 0
    return {
        **result,
        "label": label,
        "close20": x,
        "up20": y,
        "close5": result["clv4"],
        "up5": result["dir4"],
        "segments": sum(directions) / 4,
        "agreement": fmean(x[3] for x in selected),
        "volume_ratio": fmean(r[0] for r in accepted[-5:] if r)
        / fmean(r[0] for r in accepted[:-5] if r),
    }


UP = (110, 90, 110, 100, 100, True)
DOWN = (110, 90, 90, 100, 100, True)
FLAT = (110, 90, 100, 100, 100, True)
HALT = (0, 0, 0, 0, 0, False)


def measure(rows):
    return daily(*(np.array([col]) for col in zip(*rows, strict=True))).iloc[0]


class Boundaries(unittest.TestCase):
    def test_last_block_majority_and_amount_weighted_veto(self):
        # Three signs suffice even when disjoint, but the final block and total
        # both must agree. A dominant first block can overrule the other three.
        for blocks, label in [
            ([UP, DOWN, UP, UP], 1),
            ([DOWN, UP, DOWN, DOWN], -1),
            ([UP, UP, UP, DOWN], 0),
            ([FLAT, UP, FLAT, UP], 0),
            ([(*DOWN[:4], 1000, True), UP, UP, UP], 0),
        ]:
            with self.subTest(blocks=blocks):
                rows = [item for item in blocks for _ in range(5)]
                self.assertEqual(measure(rows).label, label)

    def test_reference_price_flat_and_one_price_sessions(self):
        # A split can lower the quoted price while the ex-date return is positive.
        split = (60, 45, 60, 55, 300, True)
        item = measure([UP] * 15 + [split] * 5)
        self.assertEqual((item.label, item.up20, item.volume_ratio), (1, 1, 3))
        for price, move in ((110, 1), (90, -1)):
            item = measure([(price, price, price, 100, 50, True)] * 20)
            self.assertEqual(
                (item.close20, item.up20, item.label, item.agreement), (0, move, 0, 0)
            )
        for previous in (110, 120):
            item = measure([(110, 90, 110, previous, 100, True)] * 20)
            self.assertEqual((item.label, item.buy_days, item.sell_days), (0, 0, 0))

    def test_missing_sessions_stay_in_their_block(self):
        items = ([HALT] + [UP] * 4) * 4
        result = measure(items)
        self.assertEqual(
            (result.valid_days, result.label, result.agreement), (16, 1, 1)
        )
        for missing in (
            HALT,
            (*UP[:4], np.nan, True),
            (*UP[:4], 0, True),
            (*UP[:3], 0, 100, True),
        ):
            items[1] = missing
            r = measure(items)
            self.assertEqual((r.valid_days, r.label, r.p4), (15, 2, 1))
            self.assertTrue(np.isnan(r.p1))
            self.assertTrue(r[PRESSURE[:7]].isna().all())
        self.assertEqual(measure([HALT] * 20).label, 2)
        with self.assertRaises(ValueError):
            measure([UP] * 19)
        with self.assertRaises(ValueError):
            measure([(110, 90, 111, 100, 10, True)] + [UP] * 19)

    def test_previous_and_future_anomalies_are_excluded(self):
        bad = (1, 5, 99, 1, 99, True)
        rows = [bad] + [UP] * 19 + [DOWN, bad]
        p = SimpleNamespace(days=list(range(len(rows))))
        for col, values in zip(
            ["h", "low", "c", "prev", "amount", "active"],
            zip(*rows, strict=True),
            strict=True,
        ):
            setattr(p, col, np.array(values)[:, None])
        query = pd.DataFrame({"t": [20], "j": [0]}, index=[8])
        first = from_panel(p, query)
        self.assertEqual(first.loc[8, "up5"], 0.6)
        self.assertEqual(first.loc[8, "up20"], 0.9)
        p.amount[21, 0] = 10**15
        p.c[21, 0] = -1
        pd.testing.assert_frame_equal(first, from_panel(p, query), check_exact=True)
        with self.assertRaises(ValueError):
            from_panel(p, query.assign(t=18))

        for j in (-1, 1, 0.5):
            with self.assertRaises(ValueError):
                from_panel(p, query.assign(j=j))
        with self.assertRaises(ValueError):
            measure([(*UP[:5], np.nan)] + [UP] * 19)


@unittest.skipUnless(
    MANIFEST.is_file() and (DATA / "growth/values.parquet").exists(),
    "需要二期股票池和历史换手明细",
)
class DevelopmentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = json.loads(MANIFEST.read_bytes())
        root = ARCHIVE / spec["id"][:20]

        def read(name, columns):
            path = root / name
            if sha(path) != spec["files"][name]:
                raise ValueError("历史截面被改动")
            return pd.read_parquet(path, columns=columns)

        keys = ["t", "j"]
        cls.rows = read("scores.parquet", keys + ["code", "execute", "signal"])
        old = read("training_outcomes.parquet", keys + ["gain"])
        cls.gain = cls.rows[keys].merge(old, how="left", validate="1:1").gain
        cls.days = [d for d in calendar() if d <= "2024-12-31"]
        for phase, name in [("dev", "bars"), ("growth", "values")]:
            meta = json.loads((DATA / phase / "manifest.json").read_bytes())
            file = f"data/{phase}/{name}.parquet"
            if sha(ROOT / file) != meta["outputs"][file]:
                raise ValueError("历史明细被改动")
        raw = pd.concat(
            [pd.read_parquet(DATA / "dev/bars.parquet"), extensions()],
            ignore_index=True,
        )
        cls.p = Panel(raw, cls.days)
        cls.observed = from_panel(cls.p, cls.rows)
        cls.raw = raw.set_index(["code", "date"], verify_integrity=True)

    @classmethod
    def tearDownClass(cls):
        del cls.raw, cls.p, cls.rows, cls.gain, cls.observed

    def test_population_and_forward_open_returns(self):
        z = self.rows
        p = self.p
        t, j = z.t.to_numpy(), z.j.to_numpy()
        self.assertEqual((len(z), z.t.nunique()), (116541, 408))
        np.testing.assert_array_equal(np.array(self.days)[t], z.signal)
        np.testing.assert_array_equal(np.array(self.days)[t + 1], z.execute)
        np.testing.assert_array_equal(p.codes[j], z.code)
        self.assertEqual(
            self.observed.label.value_counts().to_dict(),
            {1: 11215, -1: 12334, 0: 92941, 2: 51},
        )
        # Reconstruct each twenty-session return using the unadjusted opening
        # prices and intervening reference changes. No stored factors or ranks.
        matured = np.flatnonzero(t + 21 < len(self.days))
        live = matured[
            p.open_active[t[matured] + 1, j[matured]]
            & p.open_active[t[matured] + 21, j[matured]]
        ]
        self.assertEqual((len(t) - len(matured), len(matured) - len(live)), (1184, 453))
        start = t[live] + 1
        col = j[live]
        gain = np.full(len(z), np.nan)
        value = p.o[start + 20, col] / p.o[start, col]
        for day in range(20):
            value *= p.c[start + day, col] / p.prev[start + day + 1, col]
        gain[live] = value - 1
        for actual in [future(p, z).gain, self.gain]:
            np.testing.assert_allclose(actual, gain, rtol=0, atol=1e-12)
        # All observable returns in the same week form the reference pool.
        outcomes = z.assign(label=self.observed.label, ret=gain).dropna(subset=["ret"])
        pool = outcomes.groupby("signal").ret.mean()
        self.assertEqual(len(pool), 404)
        for direction, n, dates, wins, excess in [
            (1, 11107, 402, 204, 0.00007874566796662288),
            (-1, 12189, 388, 180, -0.00040822351856192673),
        ]:
            selected = outcomes.loc[outcomes.label == direction]
            weekly = selected.groupby("signal").ret.mean()
            delta = weekly - pool.loc[weekly.index]
            self.assertEqual(
                (len(selected), len(weekly), sum(delta > 0)), (n, dates, wins)
            )
            self.assertAlmostEqual(delta.mean(), excess, places=12)

    def test_each_year_and_direction_from_raw_quotes(self):
        table = self.rows.assign(
            year=self.rows.execute.str[:4], direction=self.observed.label
        )
        # Beginning, middle and end observations per year and label, plus every
        # insufficient window. Read by ticker and calendar day, not panel offset.
        sample = set(table.index[table.direction == 2])
        for _, section in table.groupby(["year", "direction"]):
            sample.update(section.index[[0, len(section) // 2, -1]])
        fields = ["high", "low", "close", "preclose", "amount", "tradestatus"]
        vals = pd.read_parquet(
            DATA / "growth/values.parquet", columns=["code", "date", "turn"]
        ).set_index(["code", "date"])
        x = table.loc[sorted(sample)]
        prev = pd.read_parquet(
            DATA / "dev/features.parquet",
            columns=["t", "j", "momentum", "medium", "volatility"],
        )
        x = x.join(prev.set_index(["t", "j"]), on=["t", "j"], validate="1:1")
        params = extra_values(SimpleNamespace(panel=self.p, days=self.days), x, False)
        for ix, row in x.iterrows():
            with self.subTest(code=row.code, signal=row.signal):
                days = self.days[row.t - 59 : row.t + 1]
                index = pd.MultiIndex.from_product(
                    [[row.code], days], names=["code", "date"]
                )
                raw = self.raw.loc[index[-20:], fields]
                expected = one_window(raw.itertuples(index=False, name=None))
                np.testing.assert_allclose(
                    self.observed.loc[ix, list(expected)].to_numpy(float),
                    list(expected.values()),
                    rtol=1e-12,
                    atol=1e-12,
                )
                turn = vals.loc[index, "turn"]
                ratio = (
                    turn.tail(5).mean() / turn.mean()
                    if turn.tail(5).count() >= 4
                    else np.nan
                )
                self.assertEqual(params.loc[ix, "value_date"], days[-21])
                np.testing.assert_allclose(
                    params.loc[ix, ["turn_20", "turn_ratio"]].to_numpy(float),
                    [turn.tail(20).mean(), ratio],
                    rtol=1e-10,
                    atol=1e-12,
                )
