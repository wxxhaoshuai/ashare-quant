"""Independent reconstruction of the critical minute from daily quantities and one-minute bars."""

import json
import unittest

import pandas as pd

from ingest import DATA, ROOT
from quality.intraday import clocks, prices

PUBLISHED = ROOT / "reports/quality.json"
TAPE = DATA / "quality/one/2024-02-05"


class MinuteBoundaries(unittest.TestCase):
    def test_clock_includes_auction_and_skips_lunch(self):
        actual = clocks("2024-02-05", 1).strftime("%H:%M").tolist()
        self.assertEqual(len(actual), 241)
        self.assertEqual(actual[0], "09:30")
        self.assertEqual(actual[120:122], ["11:30", "13:01"])
        self.assertEqual(actual[-1], "15:00")
        self.assertEqual(len(clocks("2024-02-05", 5)), 48)

    def test_invalid_prices(self):
        for price in (0, float("nan"), 4.019, 6.00):
            with self.subTest(price=price), self.assertRaises(ValueError):
                prices(pd.DataFrame([{"open": 4, "high": 5, "low": 3, "close": price}]))


@unittest.skipUnless(PUBLISHED.is_file() and TAPE.is_dir(), "缺少研究页或分时凭证")
class MinuteProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads(PUBLISHED.read_bytes())
        cls.major = cls.result["intraday"]["one"]
        cls.normal = cls.result["groups"]["statistical"]["accounts"]["1"]["A"]
        cls.hold = pd.read_csv(ROOT / "reports/quality_positions.csv")
        cls.ledger = pd.read_csv(ROOT / "reports/quality_nav.csv")

    def positions(self, d):
        def section(df):
            return df.loc[
                (df.口径 == "统计预期")
                & (df.分组 == "A")
                & (df.费用倍数 == 1)
                & (df.日期 == d)
            ]

        p = section(self.hold).set_index("代码")
        balance = section(self.ledger).iloc[0]
        self.assertEqual(len(p), balance.持仓数)
        self.assertTrue(p.index.is_unique)
        return p.股数, int(balance.现金_分 + balance.应收_分)

    def test_day_recomputed_from_original_minute_rows(self):
        d = "2024-02-05"
        counts, cash = self.positions(d)
        daily = pd.read_parquet(
            DATA / "dev/bars.parquet", filters=[("date", "==", d)]
        ).set_index("code")
        columns = {}
        for c in counts.index:
            f = pd.read_parquet(TAPE / f"{c}.parquet").set_index("timestamp")
            self.assertEqual(set(f.index.strftime("%Y-%m-%d")), {d})
            self.assertEqual(len(f), 241)
            self.assertEqual(int(f.volume.sum()), int(daily.loc[c, "volume"]))
            observed = [
                round(z * 100)
                for z in (f.open.iloc[0], f.high.max(), f.low.min(), f.close.iloc[-1])
            ]
            self.assertEqual(
                observed, daily.loc[c, ["open", "high", "low", "close"]].tolist()
            )
            columns[c] = (f.close * 100).round().astype("int64")
        values = pd.DataFrame(columns).dot(counts) + cash
        self.assertEqual(values.tolist(), self.major["equity"])
        self.assertEqual(values.idxmin().strftime("%H:%M"), "10:52")
        self.assertEqual(values.min(), 79_020_662)
        self.assertEqual(
            values.iloc[-1], self.normal["equity"][self.result["dates"].index(d)]
        )
        self.assertTrue(self.major["verified"])
        self.assertTrue(all(x["volume"] > 0 for x in self.major["components"]))

    def test_high_from_pretrade_shares_and_raw_open(self):
        old, prior_money = self.positions("2021-07-22")
        df = pd.read_parquet(
            DATA / "dev/bars.parquet", filters=[("date", "==", "2021-07-23")]
        ).set_index("code")
        ex = json.loads((DATA / "dev/actions.json").read_bytes())
        self.assertFalse(
            [x for x in ex if x["ex"] == "2021-07-23" and x["code"] in old.index]
        )
        high = int(prior_money + old.dot(df.open.reindex(old.index)))
        self.assertEqual(high, 107_001_857)
        self.assertEqual(high, self.major["peak_fen"])
        self.assertEqual(sum(4 * (high - x) > high for x in self.major["equity"]), 37)
        self.assertGreater(self.major["lower"], 0.25)
        self.assertAlmostEqual(self.major["lower"], (high - 79_020_662) / high)
        self.assertLess(self.normal["summary"]["open_dd"], 0.25)
        self.assertLess(self.major["lower"], self.normal["summary"]["upper_dd"])
        self.assertEqual(
            self.result["intraday"]["five"]["dates"][2]["price_conflicts"], 15
        )


if __name__ == "__main__":
    unittest.main()
