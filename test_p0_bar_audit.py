"""In-memory fixtures only. No local market archive or outcome data required."""

import json
import unittest
from unittest.mock import patch

import pandas as pd

from p0 import bar_audit as audit


def row(day, code, reason="ok", v=0, a=0):
    return {
        "signal": day,
        "code": code,
        "reason": reason,
        "rows": 48,
        "strict": False,
        "auction_delta_fen": 0,
        "open_fen": 1000,
        "volume": 100_000,
        "amount": 1_000_000,
        "volume_delta": v,
        "amount_delta": a,
        "volume_fraction": v / 100_000,
        "amount_fraction": a / 1_000_000,
    }


class TestBarAudit(unittest.TestCase):
    def test_exclusive_reasons_overlaps_and_pool_denominator(self):
        day = "2024-01-05"
        frame = pd.DataFrame(
            [
                row(day, "sz.000001", "daily_volume", 5_000, 50_051),
                row(day, "sz.000002", "daily_volume", 4_800, 48_048),
                row(day, "sz.000003", "daily_volume", -5_000, -50_051),
                row(day, "sz.000004", "daily_close", 5_000, 50_051),
                row(day, "sh.600000", "ok", 500, 5_000),
            ]
        )
        annual, result = audit._summarize(frame, 0.8)
        sz = annual.set_index("market").loc["sz"]
        self.assertEqual((sz.both_over, sz.daily_volume, sz.daily_close), (4, 3, 1))
        self.assertEqual(sz.first_volume_both_positive, 2)
        self.assertEqual((sz.excess_over_4800, sz.excess_away_from_open), (1, 1))
        self.assertEqual(annual.both_over.sum(), 4)
        focus = result["focus_2024"]
        self.assertEqual(focus["max_coverage_ceiling_sz_volume"], 0.4)
        self.assertEqual(focus["weeks_blocked_by_sz_volume_alone"], 1)
        self.assertEqual(focus["max_coverage"], 0.2)
        json.dumps(result, allow_nan=False)

    def test_gate_equality_and_streak_break(self):
        day = "2024-01-05"
        frame = pd.DataFrame(
            [row(day, "sz.000001", "daily_volume", 1_000, 10_000)]
            + [row(day, f"sh.60000{i}") for i in range(4)]
        )
        _, result = audit._summarize(frame, 0.8)
        self.assertEqual(result["focus_2024"]["weeks_covered"], 1)
        self.assertEqual(result["focus_2024"]["weeks_blocked_by_sz_volume_alone"], 0)
        days = ["2023-12-22", "2023-12-29", "2024-01-05", "2024-01-12"]
        sz = pd.DataFrame(
            [
                row(d, "sz.000001", "daily_volume", 1_000, a)
                for d, a in zip(days, [10_000, 5_000, 10_000, 10_000])
            ]
        )
        self.assertEqual(
            audit._streak(sz.iloc[::-1]),
            {"first": days[2], "last": days[3], "weeks": 2},
        )
        self.assertIsNone(audit._streak(sz.iloc[1:2]))

    def test_replay_rejected_bars_without_scoring(self):
        day, code = "2024-01-05", "sz.000001"
        bars = pd.DataFrame(
            {
                "date": day,
                "code": code,
                "adjustflag": "3",
                "time": [day.replace("-", "") + t for t in audit.mf.ENDS],
                "open": 10,
                "high": 10,
                "low": 10,
                "close": 10,
                "volume": 100,
                "amount": 1000,
            }
        )
        daily = pd.DataFrame(
            [
                {
                    "date": day,
                    "code": code,
                    "tradestatus": True,
                    "open_active": True,
                    "open": 1000,
                    "high": 1000,
                    "low": 1000,
                    "close": 1000,
                    "volume": 4000,
                    "amount": 40000,
                }
            ]
        )
        record = row(day, code, "daily_volume", 800, 8_000)
        record.update(
            sample="dev",
            volume_fraction=0.2,
            amount_fraction=0.2,
            high_gap_fen=0,
            low_gap_fen=0,
        )
        record.update(dict.fromkeys(audit.mf.FACTORS))
        manifest = {
            "summary": {
                "sha256": "table",
                "prior": {
                    "data/dev/bars.parquet": "daily",
                    "data/all/bars.parquet": "daily",
                },
            },
            "inputs": [
                {
                    "file": f"raw/{code}/{day}_{day}.parquet",
                    "sha256": "bars",
                    "rows": 48,
                }
            ],
        }
        files = {
            audit.minutes.MANIFEST_SHA[False]: json.dumps(manifest).encode(),
            "daily": daily.to_parquet(index=False),
            "bars": bars.to_parquet(index=False),
            "table": pd.DataFrame([record]).to_parquet(index=False),
        }
        with (
            patch.object(
                audit.minutes, "_verified", side_effect=lambda path, key: files[key]
            ),
            patch.object(audit.mf, "formula", side_effect=AssertionError("不可评分")),
        ):
            self.assertEqual(audit._replay().reason.tolist(), ["daily_volume"])
            files["table"] = pd.DataFrame([dict(record, amount_delta=0)]).to_parquet(
                index=False
            )
            with self.assertRaisesRegex(ValueError, "差额不符"):
                audit._replay()
            bars.loc[0, "time"] = bars.time.iloc[1]
            files["bars"] = bars.to_parquet(index=False)
            with self.assertRaisesRegex(ValueError, "时刻"):
                audit._replay()


if __name__ == "__main__":
    unittest.main()
