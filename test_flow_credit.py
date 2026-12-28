"""Independent, offline replication of the dated credit/price-pressure overlay."""

import itertools
import json
import unittest
from decimal import Decimal
from fractions import Fraction
from statistics import median
from types import SimpleNamespace

import numpy as np
import pandas as pd

from features import Market
from flow import credit, margin, pressure
from ingest import DATA, ROOT
from universe import Universe, calendar

DAY = "2026-12-11"


def direction(pieces, total):
    if pieces[-1] == 1 and total > 0 and pieces.count(1) >= 3:
        return 1
    if pieces[-1] == -1 and total < 0 and pieces.count(-1) >= 3:
        return -1
    return 0


def sign(v):
    return int(v > 0) - int(v < 0)


def split_period(days):
    return [days[i : i + 5] for i in range(0, 20, 5)]


def exchange_inputs():
    """Assemble the dated pool independently of the production Panel."""
    cfg = json.loads((ROOT / "experiment.json").read_text())
    dates = [x for x in calendar() if x <= DAY][-121:]
    members = set(Universe().members(DAY, DAY))
    frame = pd.read_parquet(
        DATA / "all/bars.parquet",
        filters=[("date", ">=", dates[0]), ("date", "<=", DAY)],
    )
    quotes = {(r.code, r.date): r for r in frame.itertuples() if r.code in members}
    eligible = []
    for c in sorted(members):
        if any((c, d) not in quotes or quotes[c, d].close <= 0 for d in dates):
            continue
        today = quotes[c, DAY]
        if not today.tradestatus or today.isST:
            continue
        if (
            sum(bool(quotes[c, d].tradestatus) for d in dates[-60:])
            < cfg["min_active_60"]
        ):
            continue
        if (
            sum(Decimal(str(quotes[c, d].amount)) for d in dates[-20:])
            < 20 * cfg["min_daily_amount_20"]
        ):
            continue
        eligible.append(c)
    return eligible, dates, quotes


def pressure_vote(c, window, quotes):
    """Accumulate exact fractions over each segment. Skip invalid observations."""

    def pulse(rows):
        total = sum(Decimal(str(r.amount)) for r in rows)
        if not total:
            return 0
        close, up = Fraction(0), Fraction(0)
        for r in rows:
            weight = Fraction(Decimal(str(r.amount))) / Fraction(total)
            if r.high != r.low:
                close += weight * Fraction(2 * r.close - r.high - r.low, r.high - r.low)
            up += weight * sign(r.close - r.preclose)
        if min(up, close) > 1e-12:
            return 1
        if max(up, close) < -1e-12:
            return -1
        return 0

    parts = []
    all_rows = []
    for block in split_period(window):
        runs = [
            quotes[c, d]
            for d in block
            if quotes[c, d].tradestatus
            and min(quotes[c, d].amount, quotes[c, d].low, quotes[c, d].preclose) > 0
        ]
        if len(runs) < 4:
            return 2
        parts.append(pulse(runs))
        all_rows.extend(runs)
    return direction(parts, pulse(all_rows))


def reference():
    """Exact integer/decimal sums; no call to production aggregation or classification."""
    codes, dates, quotes = exchange_inputs()
    # Full raw replay, workbook matching and SHA verification is in test_flow_margin.
    values = pd.read_parquet(margin.TABLE)
    data = {
        (x.code, x.date): x
        for x in values.itertuples()
        if x.code in codes and x.date < DAY
    }
    prior = dates[-22]
    days = dates[-21:-1]
    blocks = split_period(days)
    results = []
    for c in codes:
        series = [data[c, d] for d in [prior, *days]]
        totals = [
            sum(int(data[c, d].buy) for d in days),
            sum(Decimal(str(quotes[c, d].amount)) for d in days),
        ]
        deltas = [series[j].balance - series[j - 5].balance for j in (5, 10, 15, 20)]
        residual = [
            today.balance - yesterday.balance - today.buy + int(today.repay)
            for yesterday, today in itertools.pairwise(series)
            if pd.notna(today.repay)
        ]
        alert = any(abs(v) > 100 for v in residual)
        row = {
            "code": c,
            "margin_buy": totals[0],
            "margin_value": float(totals[1]),
            "balance_alert": alert,
            "balance_state": 2
            if alert
            else direction([sign(x) for x in deltas], sum(deltas)),
            "balance_delta": None if alert else sum(deltas),
            "balance_last": series[-1].balance,
            "balance_checked": len(residual) == 20 and not alert,
            "price": pressure_vote(c, dates[-20:], quotes),
        }
        for prefix, excluded in [("", set()), ("clean_", {"2026-12-01", "2026-12-02"})]:
            for j, span in enumerate([days, *blocks]):
                included = [d for d in span if d not in excluded]
                n = sum(int(data[c, d].buy) for d in included)
                den = sum(Decimal(str(quotes[c, d].amount)) for d in included)
                row[prefix + ("buy_share" if not j else f"share{j}")] = Fraction(
                    n
                ) / Fraction(den)
        results.append(row)
    centers = {}
    for prefix, flag in [("", "financing"), ("clean_", "sensitivity")]:
        fields = [
            prefix + k for k in ("buy_share", "share1", "share2", "share3", "share4")
        ]
        centers.update({k: median([r[k] for r in results]) for k in fields})
        for r in results:
            total, *parts = [sign(r[k] - centers[k]) for k in fields]
            r[flag] = direction(parts, total)
            r[prefix + "high_blocks"] = parts.count(1)
    for row in results:
        row["overlap"] = row["price"] == row["financing"] == 1
        row["aligned"] = row["overlap"] and row["sensitivity"] == 1
        for k in centers:
            row[k] = float(row[k])
    return pd.DataFrame(results), {k: float(v) for k, v in centers.items()}


class CreditCases(unittest.TestCase):
    def setUp(self):
        self.dates = (
            pd.bdate_range("2026-11-12", periods=23).strftime("%Y-%m-%d").tolist()
        )
        self.assertEqual(self.dates[21], DAY)
        self.codes = ["sh.600001", "sz.000001", "sz.000002"]
        self.panel = SimpleNamespace(
            t={d: i for i, d in enumerate(self.dates)},
            days=self.dates,
            j={c: i for i, c in enumerate(self.codes)},
            amount=np.full((23, 3), 100.0),
        )
        self.audit = {"summary": {"balance_alert_days": []}, "detail_alert_yuan": 100}
        self.data = pd.DataFrame(
            [
                (c, d, 30 - i * 10, 1000 + j, 29 if i == 0 else None)
                for i, c in enumerate(self.codes)
                for j, d in enumerate(self.dates)
            ],
            columns=["code", "date", "buy", "balance", "repay"],
        )

    def observe(self, data=None):
        return credit.measure(
            self.panel, DAY, self.codes, self.data if data is None else data, self.audit
        )

    def test_signals_and_cutoffs(self):
        result, summary, daily = self.observe()
        self.assertEqual(result.financing.tolist(), [1, 0, -1])
        self.assertEqual(result.high_blocks.tolist(), [4, 0, 0])
        self.assertEqual(result.balance_checked.tolist(), [True, False, False])
        self.assertEqual(result.balance_state.tolist(), [1, 1, 1])
        self.assertEqual(result.balance_delta.tolist(), [20, 20, 20])
        self.assertEqual(summary["first"], "2026-11-13")
        self.assertEqual(summary["last"], "2026-12-10")
        self.assertEqual(
            summary["blocks"],
            [
                ["2026-11-13", "2026-11-19"],
                ["2026-11-20", "2026-11-26"],
                ["2026-11-27", "2026-12-03"],
                ["2026-12-04", "2026-12-10"],
            ],
        )
        self.assertEqual(len(daily), 63)
        self.assertEqual(daily.date.min(), "2026-11-12")
        self.assertTrue((daily.date < DAY).all())
        self.assertEqual(daily.residual.notna().sum(), 20)
        with self.assertRaises(ValueError):
            credit.measure(self.panel, "2026-12-10", self.codes, self.data, self.audit)

    def test_future_prices_or_records_and_unrelated_duplicates_cannot_change_signal(
        self,
    ):
        expected, meta, expected_daily = self.observe()
        extra = pd.concat(
            [
                self.data[self.data.date >= DAY],
                self.data.iloc[:2].assign(code="sz.000999"),
            ]
        )
        # Duplicate, invalid, post-cutoff rows must never be inspected.
        extra = extra.assign(buy=-1, balance=-1, repay=-1)
        changed = pd.concat(
            [self.data[self.data.date < DAY], extra, extra], ignore_index=True
        )
        self.panel.amount[21:] = np.nan
        self.audit["summary"]["balance_alert_days"] = [self.dates[0], *self.dates[21:]]
        out, current, daily = self.observe(changed)
        pd.testing.assert_frame_equal(out, expected)
        pd.testing.assert_frame_equal(daily, expected_daily)
        self.assertEqual(current, meta)
        with self.assertRaises(ValueError):
            self.observe(pd.concat([changed, self.data.iloc[[20]]]))

    def test_unavailable_and_zero(self):
        g = self.data.drop(index=3)
        out, summary, _ = self.observe(g)
        self.assertEqual(summary["matched"], 2)
        self.assertEqual(summary["affected"], 0)
        self.assertEqual(out.balance_state.iloc[0], 2)
        self.assertEqual(out.financing.iloc[0], 2)
        self.assertFalse(out.balance_checked.iloc[0] or out.balance_alert.iloc[0])
        self.assertTrue(pd.isna(out.margin_buy.iloc[0]))
        self.data.loc[self.data.code == self.codes[-1], "buy"] = 0
        out, summary, _ = self.observe()
        self.assertEqual(summary["matched"], 3)
        self.assertEqual(out.margin_buy.iloc[-1], 0)
        self.assertEqual(out.financing.iloc[-1], -1)
        self.assertEqual(out.buy_share.iloc[-1], 0)

    def test_balance_anchor_missing_or_discrepant(self):
        out, _, _ = self.observe(self.data.drop(index=0))
        self.assertEqual(out.financing.iloc[0], 1)
        self.assertEqual(out.balance_state.iloc[0], 2)
        self.assertFalse(out.balance_alert.iloc[0])
        self.data.loc[2, "repay"] = np.nan
        out, _, _ = self.observe()
        self.assertEqual(out.balance_state.iloc[0], 2)
        self.assertFalse(out.balance_checked.iloc[0] or out.balance_alert.iloc[0])
        self.data.loc[2, "repay"] = 129
        out, _, _ = self.observe()
        self.assertEqual(out.balance_state.iloc[0], 1)
        self.data.loc[2, "repay"] = 130
        out, summary, _ = self.observe()
        self.assertEqual(out.balance_state.iloc[0], 2)
        self.assertTrue(out.balance_alert.iloc[0])
        self.assertFalse(out.balance_checked.iloc[0])
        self.assertTrue(pd.isna(out.balance_delta.iloc[0]))
        self.assertEqual(out.financing.iloc[0], 1)
        self.assertEqual(summary["affected"], 1)

    def test_nonfinite_turnover_or_unusable_money(self):
        for v in [np.inf, 0, -1, np.nan]:
            with self.subTest(amount=v):
                self.panel.amount[1, 0] = v
                out, meta, _ = self.observe()
                self.assertEqual(meta["matched"], 2)
                self.assertEqual(out.financing.iloc[0], 2)
                self.assertEqual(out.sensitivity.iloc[0], 2)
                self.assertTrue(
                    out.loc[0, ["margin_buy", "share1", "high_blocks", "buy_share"]]
                    .isna()
                    .all()
                )
        self.panel.amount[1, 0] = 100.0
        for key, v in [("buy", -1), ("buy", 101), ("balance", -1)]:
            data = self.data.copy()
            data.loc[1, key] = v
            with self.subTest(key=key, value=v), self.assertRaises(ValueError):
                self.observe(data)

    def test_ratio_of_totals_is_not_mean_daily_ratio(self):
        self.panel.amount[1, 0] = 1_000
        out, _, _ = self.observe()
        self.assertEqual(out.loc[0, "margin_value"], 2_900)
        self.assertAlmostEqual(out.loc[0, "share1"], 150 / 1_400)
        self.assertAlmostEqual(out.loc[0, "buy_share"], 600 / 2_900)
        self.assertNotAlmostEqual(out.loc[0, "buy_share"], (0.03 + 19 * 0.30) / 20)

    def test_last_segment_and_ties(self):
        high, mid, low = self.codes
        self.data.loc[self.data.date.isin(self.dates[16:21]), "buy"] = 20
        out, _, _ = self.observe()
        self.assertEqual(out.high_blocks.tolist(), [3, 0, 0])
        self.assertEqual(out.financing.tolist(), [0, 0, 0])
        # The final segment wins, but a tie on the full-window ratio is neutral.
        mask = self.data.code == high
        self.data.loc[mask, "buy"] = 25
        self.data.loc[mask & self.data.date.isin(self.dates[1:6]), "buy"] = 5
        self.data.loc[self.data.code == low, "buy"] = 0
        out, meta, _ = self.observe()
        self.assertEqual(meta["median"], 0.2)
        self.assertEqual(out.loc[0, "high_blocks"], 3)
        self.assertEqual(out.loc[0, "financing"], 0)
        self.assertEqual(out.loc[1, "code"], mid)

    def test_sensitivity_uses_same_dates_in_both_markets(self):
        for i in [0, 1]:
            data = self.data.copy()
            data.loc[data.code == self.codes[0], "buy"] = 20
            mask = data.code == self.codes[i]
            data.loc[mask, "buy"] = 25
            # 3 positive blocks, a negative last block that flips after removing a zero.
            data.loc[mask & data.date.isin(self.dates[16:21]), "buy"] = 21
            data.loc[mask & data.date.eq(self.dates[20]), "buy"] = 0
            self.audit["summary"]["balance_alert_days"] = [self.dates[20]]
            r, _, _ = self.observe(data)
            self.assertEqual(r.financing.iloc[i], 0)
            self.assertEqual(r.sensitivity.iloc[i], 1)
        self.audit["summary"]["balance_alert_days"] = self.dates[17:20]
        with self.assertRaises(ValueError):
            self.observe()


@unittest.skipUnless(margin.MANIFEST.is_file(), "需要本地固定融资快照")
class CurrentPool(unittest.TestCase):
    def test_decimal_reproduction_from_raw_bars_and_margin(self):
        oracle, centers = reference()
        market = Market("all")
        p = market.panel
        t = p.t[DAY]
        ids = p.eligible(t, market.universe.members(DAY, DAY), market.cfg)
        selected = pd.DataFrame(
            {
                "t": t,
                "j": ids,
                "code": p.codes[ids],
                "signal": DAY,
                "sample": "snapshot",
            }
        )
        self.assertEqual(sorted(selected.code.tolist()), oracle.code.tolist())
        self.assertEqual(len(selected), 298)
        out, summary, _ = credit.credit(market, selected)
        self.assertEqual(out.code.tolist(), selected.code.tolist())
        out["price"] = pressure.from_panel(p, selected)["label"]
        out["overlap"] = out.price.eq(1) & out.financing.eq(1)
        out["aligned"] = out.overlap & out.sensitivity.eq(1)
        out = out.sort_values("code").reset_index(drop=True)
        self.assertEqual(summary["alerts"], ["2026-12-01", "2026-12-02"])
        self.assertEqual(summary["matched"], 298)
        self.assertEqual(summary["affected"], 186)
        self.assertAlmostEqual(summary["median"], centers["buy_share"], 14)
        for i, v in enumerate(summary["medians"], 1):
            self.assertAlmostEqual(v, centers[f"share{i}"], 14)
        for key in out.columns:
            with self.subTest(key=key):
                pd.testing.assert_series_equal(
                    out[key], oracle[key], check_dtype=False, atol=1e-12, rtol=1e-13
                )
        self.assertEqual(int(out.aligned.sum()), 9)
        self.assertFalse(out.loc[out.aligned, "balance_state"].eq(1).any())


if __name__ == "__main__":
    unittest.main()
