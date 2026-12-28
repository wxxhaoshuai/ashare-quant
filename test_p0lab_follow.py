"""Static-basket outcomes. Missing data never become zero profit."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha import safeguard, shadow
from p0lab import BASE, SLOW, follow

KEY = "s_y_lead"


class Follow(TestCase):
    def setUp(self):
        seq = np.arange(300)
        self.z = pd.DataFrame({"code": seq.astype(str)})
        self.g = {
            key: self.z.assign(used=True, member=(seq >= i * 20) & (seq < (i + 1) * 20))
            for i, key in enumerate([BASE, SLOW, KEY])
        }
        self.rec = {
            "horizon": 5,
            "entry": safeguard.SESSION,
            "end": shadow.DUE[5],
            "status": "pending",
        }
        self.y = seq / 1000

    def observe(self, status="observed"):
        x = self.y[:20]
        n = int(np.isfinite(x).sum())
        record = {
            **self.rec,
            "status": status,
            "snapshot": shadow.DUE[5],
            "checksum": "a",
            "baskets": {
                BASE: {
                    "eligible": 20,
                    "used": n,
                    "gross": float(x[np.isfinite(x)].mean()) if n >= 16 else None,
                }
            },
        }
        with patch.object(follow, "_snapshot", return_value=self.y):
            return follow.evaluate(self.z, self.g, record)

    def test_pending_or_bad_date(self):
        with patch.object(follow, "_snapshot", side_effect=AssertionError):
            for status in ["pending", "need_snapshot"]:
                out = follow.evaluate(self.z, self.g, {**self.rec, "status": status})
                self.assertIsNone(out["baskets"][KEY]["gross"])
                self.assertIsNone(out["differences"][KEY][SLOW])
            with self.assertRaises(ValueError):
                follow.evaluate(self.z, self.g, {**self.rec, "end": shadow.DUE[20]})

    def test_pairing_subgroup_and_global_coverage(self):
        self.y[20:24] = np.nan
        self.y[244:] = np.nan
        answer = self.observe()
        self.assertEqual(answer["used"], 240)
        self.assertAlmostEqual(answer["differences"][KEY][SLOW], 0.018)
        self.assertAlmostEqual(answer["differences"][KEY][BASE], 0.04)
        self.y[24] = np.nan
        self.y[244] = 0.244
        next_row = self.observe()
        self.assertIsNone(next_row["differences"][KEY][SLOW])
        self.assertEqual(
            next_row["baskets"][SLOW]["missing"], ["20", "21", "22", "23", "24"]
        )
        self.assertAlmostEqual(next_row["differences"][KEY][BASE], 0.04)
        self.y[244] = np.nan
        with self.assertRaises(ValueError):
            self.observe()
        data = self.observe("insufficient")
        self.assertTrue(all(x["gross"] is None for x in data["baskets"].values()))
        self.assertIsNone(data["differences"][KEY][BASE])

    def test_inactive_fallback_never_credited_with_smoothing(self):
        self.g[KEY] = self.g[SLOW].assign(used=False)
        answer = self.observe()
        self.assertAlmostEqual(answer["differences"][SLOW][BASE], 0.02)
        self.assertEqual(answer["differences"][KEY], {SLOW: None, BASE: None})
        self.g[KEY] = self.g[BASE].assign(used=False)
        with self.assertRaises(ValueError):
            self.observe()
