"""Synthetic future snapshots only. No connection to a quote or account service."""

import json
import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha import safeguard, shadow, validation
from forward.clock_cn import CN, shift
from p0 import WATCH
from p0 import follow as study


def clock(h, status="pending"):
    return {
        "horizon": h,
        "entry": safeguard.SESSION,
        "end": shadow.DUE[h],
        "status": status,
        "used": 0,
    }


class Follow(unittest.TestCase):
    def setUp(self):
        self.code = [f"sz.{i + 1:06d}" for i in range(300)]
        self.x = pd.DataFrame(
            {
                "code": self.code,
                "industry": "甲",
                "active_factor": np.arange(300, dtype=float),
                "inactive_factor": np.nan,
            }
        )
        for k in validation.CONTROLS:
            self.x[k] = 1.0
        self.groups = {}
        for key, active in (("active_factor", True), ("inactive_factor", False)):
            base = np.arange(300) < 20
            self.groups[key] = pd.DataFrame(
                {
                    "code": self.code,
                    "member_price": base,
                    "member_single": np.roll(base, 20) if active else base,
                    "used": active,
                }
            )
        self.cfg = {"minimum_names": 100, "quantile": 0.2, "minimum_coverage": 0.8}
        self.frozen = self.enterContext(
            patch.object(
                study, "_frozen", return_value=(self.x, self.groups, [-1, 1], self.cfg)
            )
        )
        self.records = self.enterContext(patch.object(shadow, "follow"))
        self.now = self.enterContext(
            patch.object(
                shadow, "now", return_value=datetime(2027, 1, 27, 16, tzinfo=CN)
            )
        )
        self.read = self.enterContext(patch.object(study.daily, "read"))
        self.verify = self.enterContext(patch.object(study.daily, "verify"))

    def snapshot(self, h=5, missing=(), halt=(), locked=()):
        day = shadow.DUE[h]
        dates = [shift(safeguard.SESSION, i) for i in range(h + 1)]
        values = np.arange(300) + 10000
        y = values / 10000 - 1
        bars = pd.DataFrame(
            {
                "code": np.tile(self.code, len(dates)),
                "date": np.repeat(dates, 300),
                "open": 10000,
                "close": 10000,
                "preclose": 10000,
                "open_active": True,
                "isST": False,
            }
        )
        bars.loc[bars.date == day, "open"] = values
        for i in missing:
            bars = bars[bars.code != self.code[i]]
        for i in halt:
            bars.loc[
                (bars.code == self.code[i]) & (bars.date == day), "open_active"
            ] = False
        for i in locked:
            bars.loc[(bars.code == self.code[i]) & (bars.date == dates[0]), "open"] = (
                11000
            )
        y[[*missing, *halt, *locked]] = np.nan
        used = int(np.isfinite(y).sum())
        base = y[:20][np.isfinite(y[:20])]
        item = clock(h, "observed" if used >= 240 else "insufficient")
        item.update(
            snapshot=day,
            checksum="archive-A",
            used=used,
            eligible=300,
            baskets={
                "price": {
                    "used": len(base),
                    "eligible": 20,
                    "gross": float(base.mean()) if len(base) >= 16 else None,
                }
            },
        )
        meta = {"sha256": "archive-A", "day": day, "days": dates}
        self.verify.return_value = meta.copy()
        self.read.return_value = (bars, None, meta)
        self.records.return_value = [
            item if k == h else clock(k, "need_snapshot" if k < h else "pending")
            for k in (5, 20)
        ]
        return item

    def test_pending_and_missing_snapshot_are_not_observations(self):
        self.records.return_value = [clock(5, "need_snapshot"), clock(20)]
        a, b = study.follow()
        self.assertEqual((a["status"], b["status"]), ("need_snapshot", "pending"))
        for row in (a, b):
            self.assertEqual(row["eligible"], 300)
            self.assertIsNone(row["used"])
            self.assertIsNone(row["missing"])
            item = row["items"]["active_factor"]
            self.assertTrue(item["active"])
            self.assertEqual(item["eligible"], 20)
            for key in (
                "used",
                "base_used",
                "gross",
                "base_gross",
                "difference",
                "paired",
                "rank_ic",
                "missing",
            ):
                self.assertIsNone(item[key])
        self.verify.assert_not_called()
        self.read.assert_not_called()

    def test_removed_halted_or_direction_limited_no_replacements(self):
        self.snapshot(missing=[0, 20], halt=[21], locked=[22, 23])
        result = study.follow()
        json.dumps(result, allow_nan=False)
        row = result[0]
        self.assertEqual(row["used"], 295)
        item = row["items"]["active_factor"]
        self.assertEqual(
            (item["eligible"], item["used"], item["base_used"]), (20, 16, 19)
        )
        self.assertEqual(item["base_missing"], self.code[:1])
        self.assertEqual(item["missing"], self.code[20:24])
        self.assertEqual(item["paired"], 295)
        self.assertAlmostEqual(item["gross"], 31.5 / 10000)
        self.assertAlmostEqual(item["base_gross"], 10 / 10000)
        self.assertAlmostEqual(item["difference"], 21.5 / 10000)
        self.assertAlmostEqual(item["rank_ic"], -1.0)
        self.verify.assert_called_once_with(shadow.DUE[5])
        self.read.assert_called_once_with(shadow.DUE[5])

    def test_group_minimum_and_pool_minimum_independent(self):
        for missing, field in ((range(5), "base_gross"), (range(20, 25), "gross")):
            self.snapshot(missing=missing)
            item = study.follow()[0]["items"]["active_factor"]
            self.assertIsNone(item[field])
            self.assertIsNone(item["difference"])
            self.assertIn("不足16", item["reason"])
        self.snapshot(missing=range(240, 300))
        x = study.follow()[0]
        self.assertEqual(x["used"], 240)
        self.assertIsNotNone(x["items"]["active_factor"]["difference"])
        self.snapshot(missing=range(239, 300))
        x = study.follow()[0]
        self.assertEqual((x["status"], x["used"]), ("insufficient", 239))
        item = x["items"]["active_factor"]
        self.assertEqual((item["used"], item["base_used"]), (20, 20))
        self.assertEqual(item["paired"], 239)
        for k in ("gross", "base_gross", "rank_ic", "difference"):
            self.assertIsNone(item[k])

    def test_control_missing_and_small_industry_exclusion(self):
        self.snapshot(missing=range(242, 300))
        self.x.loc[0, "industry"] = "乙"
        self.x.loc[1:2, "price"] = np.nan
        item = study.follow()[0]["items"]["active_factor"]
        self.assertEqual(item["paired"], 239)
        self.assertIsNone(item["rank_ic"])
        self.assertIsNotNone(item["difference"])

    def test_twenty_sessions_and_no_delta_for_fallback(self):
        self.snapshot(h=20)
        first, last = study.follow()
        self.assertEqual(first["status"], "need_snapshot")
        self.assertEqual(last["end"], shadow.DUE[20])
        self.assertEqual(last["used"], 300)
        inactive = last["items"]["inactive_factor"]
        self.assertFalse(inactive["active"])
        self.assertEqual(inactive["gross"], inactive["base_gross"])
        self.assertIsNone(inactive["difference"])
        self.assertIsNone(inactive["rank_ic"])
        self.assertIn("未启用", inactive["reason"])

    def test_early_access_blocked_and_snapshot_reverified(self):
        self.snapshot()
        self.now.return_value = datetime(2027, 1, 5, 14, 59, tzinfo=CN)
        with self.assertRaisesRegex(ValueError, "未到期"):
            study.follow()
        self.verify.assert_not_called()
        self.now.return_value = datetime(2027, 1, 5, 15, tzinfo=CN)
        r = self.snapshot()
        r["checksum"] = "different"
        with self.assertRaisesRegex(ValueError, "指纹"):
            study.follow()
        r = self.snapshot()
        r["baskets"]["price"]["used"] = 19
        with self.assertRaisesRegex(ValueError, "原价量"):
            study.follow()
        self.snapshot()
        self.verify.side_effect = ValueError("核验失败")
        with self.assertRaisesRegex(ValueError, "核验失败"):
            study.follow()

    def test_reject_wrong_horizon_or_aggregate(self):
        self.records.return_value = [clock(5), clock(5)]
        with self.assertRaisesRegex(ValueError, "期限"):
            study.follow()
        self.snapshot()["used"] = 299
        with self.assertRaisesRegex(ValueError, "股票数"):
            study.follow()
        self.snapshot()["status"] = "insufficient"
        with self.assertRaisesRegex(ValueError, "全池覆盖"):
            study.follow()


class ReadOnlyArchive(unittest.TestCase):
    @unittest.skipUnless((WATCH / "complete.json").is_file(), "未安装事前封存档案")
    def test_real_registration_before_maturity_no_account_access(self):
        with (
            patch.object(
                shadow, "now", return_value=datetime(2026, 12, 28, 10, tzinfo=CN)
            ),
            patch.object(
                safeguard, "check", side_effect=AssertionError("不得打开账户")
            ),
            patch.object(study.daily, "verify") as verify,
            patch.object(study.daily, "read") as read,
        ):
            rows = study.follow()
        verify.assert_not_called()
        read.assert_not_called()
        self.assertEqual([x["status"] for x in rows], ["pending", "pending"])
        for r in rows:
            self.assertEqual(len(r["items"]), 27)
            self.assertTrue(all(a["eligible"] == 20 for a in r["items"].values()))

    def test_reject_registration_tamper_before_daily_check(self):
        with (
            patch.object(study.freeze, "protocol"),
            patch.object(
                study.freeze, "watch_check", side_effect=ValueError("名单已变")
            ),
            patch.object(shadow, "follow") as check,
            self.assertRaisesRegex(ValueError, "名单已变"),
        ):
            study.follow()
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
