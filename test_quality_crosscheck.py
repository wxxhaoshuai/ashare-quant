"""Independent checks for the frozen online ratings, primary event study and controls."""

import hashlib
import json
import sqlite3
import unittest
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from math import prod
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

from quality import diagnostics, study

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "artifacts/quality/source"
RATINGS = ROOT / "quality/reads"
QUOTES = ROOT / "data"

# This query deliberately does not import the candidate-selection SQL, the event
# classifier, or the event statistics from the implementation under test.
QUERY = """
SELECT e.key, e.code, e.id, d.sha, e.date, e.cutoff, o.entry, o.exit, o.excess,
       o.stock, o.market, o.reason, c.signal, c.industry_date,
       a.known_day=e.date AND a.low=e.low AND a.high=e.high AND
       d.low=e.low AND d.high=e.high AND
       e.low>e.expected+max(1000000000,(abs(e.expected)+9)/10) AS confirmed,
       COALESCE(c.state IN ('震荡','偏强') AND c.industry_rank BETWEEN 1 AND c.ranked/2
             AND julianday(e.date)-julianday(c.signal) BETWEEN 1 AND 14
             AND c.industry_date < c.signal, 0) AS env,
       f.low > s.actual AS higher, s.within_range
FROM events e
JOIN documents d ON e.id=d.id
LEFT JOIN financial a ON e.code=a.code AND e.period=a.period AND a.kind='forecast'
LEFT JOIN event_context c ON c.event_key=e.key
LEFT JOIN outcomes o ON o.event_key=e.key AND o.horizon=20
LEFT JOIN settlements s ON s.event_key=e.key
LEFT JOIN financial f ON f.code=e.code AND f.kind='actual'
 AND f.period=date(e.period,'+1 year') AND f.low=f.high AND f.known_day<='2026-12-15'
WHERE e.mode=? AND e.member=1 AND e.eligible=1 AND e.direction='above'
"""


def independent_rows(db, mode):
    """Assign aliases using only the original hash seed, PDF hashes and answer files."""
    rows = [dict(x) for x in db.execute(QUERY, (mode,))]

    def alias(row):
        raw = f'["quality-01","{mode}","{row["sha"]}"]'
        return hashlib.sha256(raw.encode()).digest()

    rows.sort(key=alias)
    lines = (RATINGS / f"{mode}.txt").read_text(encoding="utf-8").splitlines()
    for row, line in zip(rows, lines, strict=True):
        number, rating, *_ = line.split()
        row["alias"] = number
        row["arms"] = {"A"}
        if rating[1] == "H":
            row["arms"].add("B")
        if row["env"]:
            row["arms"].add("D")
            if "B" in row["arms"]:
                row["arms"].add("C")
    return rows


@unittest.skipUnless(
    (ARCHIVE / "earnings.sqlite3").is_file(), "需要已冻结的第五阶段历史库"
)
class FrozenEventChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        uri = (ARCHIVE / "earnings.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            cls.source = {
                m: independent_rows(db, m) for m in ("analyst", "statistical")
            }
        cls.record = study.before_returns()
        # Load already saved results when available. On a first build, run the event
        # study directly without writing or requiring a published dashboard.
        path = ARCHIVE.parent / "replay.json"
        if path.exists():
            cls.results = json.loads(path.read_bytes())["groups"]
        else:
            from quality.market import history

            cases = study.with_outcomes(history(), cls.record)
            cls.results = {
                m: {"events": rows, "events_summary": study.analyze(rows)}
                for m, rows in cases.items()
            }

    def test_identity_and_timing(self):
        for mode, size in [("analyst", 14), ("statistical", 540)]:
            rows = self.source[mode]
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["key"] for r in rows}), size)
            actual = self.record[mode]
            self.assertEqual(len(actual), size)
            for i, (src, item) in enumerate(zip(rows, actual, strict=True), 1):
                self.assertEqual(src["alias"], f"{i:03}")
                self.assertEqual(
                    (src["key"], src["alias"]), (item["key"], item["alias"])
                )
                self.assertEqual(src["arms"], set(item["arms"]))
                self.assertEqual(src["confirmed"], 1)
                self.assertLess(src["cutoff"], src["date"])
                self.assertLess(src["date"], src["entry"])
                if src["signal"]:
                    self.assertLess(src["industry_date"], src["signal"])
                    self.assertLess(src["signal"], src["date"])
                self.assertFalse(
                    {"windows", "settlement", "next_year", "exit", "excess"}
                    & item.keys()
                )
        ratings = [
            {r["id"]: "B" in r["arms"] for r in group} for group in self.source.values()
        ]
        shared = ratings[0].keys() & ratings[1].keys()
        self.assertEqual(len(shared), 8)
        self.assertEqual(sum(ratings[0][k] != ratings[1][k] for k in shared), 1)

    def test_prices_rebuilt_from_daily_files(self):
        # Use the benchmark date index directly, not the strategy's calendar or
        # adjusted closing-price panel. No exit-extension issuers in this sample.
        ref = pd.read_parquet(QUOTES / "benchmarks_all.parquet", columns=["H00300"])[
            "H00300"
        ]
        dates = ref.index.tolist()
        weekly = {}
        for d in dates:
            weekly[date.fromisoformat(d).isocalendar()[:2]] = d
        ends = list(weekly.values())
        fields = ["code", "date", "close", "preclose", "tradestatus"]
        parts = [
            pd.read_parquet(
                QUOTES / phase / "bars.parquet",
                columns=fields,
                filters=[("date", ">=", start), ("date", "<=", end)],
            )
            for phase, start, end in [
                ("dev", "2021-01-01", "2024-12-31"),
                ("all", "2025-01-01", "2026-12-11"),
            ]
        ]
        bars = pd.concat(parts).set_index(["code", "date"], verify_integrity=True)
        closes = bars["close"]
        previous = bars["preclose"]
        active = bars["tradestatus"]
        missing = []
        for mode, rows in self.source.items():
            observed = {
                r["key"]: r["windows"]["20"] for r in self.results[mode]["events"]
            }
            for r in rows:
                c = ("sh." if r["code"].startswith("6") else "sz.") + r["code"]
                i = bisect_right(dates, r["date"])
                self.assertEqual((r["entry"], r["exit"]), (dates[i], dates[i + 20]))
                prior = ends[bisect_left(ends, r["date"]) - 1]
                lag = (date.fromisoformat(r["date"]) - date.fromisoformat(prior)).days
                self.assertEqual(r["signal"], prior if lag <= 14 else None)
                window = dates[i : i + 21]
                saved = observed[r["key"]]
                self.assertEqual(saved["excess"], r["excess"])
                if not all(active.at[c, d] for d in window):
                    missing.append(r["key"])
                    self.assertEqual(r["reason"], "窗口内停牌")
                    self.assertIsNone(r["excess"])
                    continue
                stock = (
                    prod(closes.at[c, d] / previous.at[c, d] for d in window[1:]) - 1
                )
                index = ref.iloc[i + 20] / ref.iloc[i] - 1
                self.assertAlmostEqual(stock, r["stock"], places=9)
                self.assertAlmostEqual(index, r["market"], places=9)
                self.assertAlmostEqual(stock - index, r["excess"], places=9)
        self.assertEqual(missing, ["statistical-1224959799"])

    def test_all_arms_and_entry_vintages(self):
        for mode, rows in self.source.items():
            data = self.results[mode]["events_summary"]
            self.assertEqual(data, study.analyze(self.results[mode]["events"]))
            full = data["horizons"]["20"]
            expected = (
                [(14, 8), (2, 2), (0, 0), (5, 2)]
                if mode == "analyst"
                else [(539, 248), (127, 59), (29, 12), (150, 54)]
            )
            self.assertEqual(
                [(full[a]["n"], full[a]["positive"]) for a in "ABCD"], expected
            )
            groups = defaultdict(list)
            for r in rows:
                y = r["entry"][:4]
                groups[y].append(r)
                groups["2021–2024" if int(y) < 2025 else "2025–2026"].append(r)
            self.assertEqual(groups.keys(), data["periods"].keys())
            groups["all"] = rows
            for name, items in groups.items():
                table = full if name == "all" else data["periods"][name]
                for arm in "ABCD":
                    with self.subTest(mode=mode, period=name, arm=arm):
                        selected = [x for x in items if arm in x["arms"]]
                        values = [
                            x["stock"] - x["market"]
                            for x in selected
                            if x["excess"] is not None
                        ]
                        later = [
                            r["higher"] for r in selected if r["higher"] is not None
                        ]
                        actual = table[arm]
                        self.assertEqual(actual["eligible"], len(selected))
                        self.assertEqual(actual["n"], len(values))
                        self.assertEqual(actual["positive"], sum(x > 0 for x in values))
                        self.assertEqual(actual["comparable"], len(later))
                        self.assertEqual(actual["higher"], sum(later))
                        self.assertEqual(
                            actual["within"], sum(r["within_range"] for r in selected)
                        )
                        if values:
                            self.assertAlmostEqual(
                                actual["mean"], fmean(values), delta=5.2e-9
                            )
                            self.assertAlmostEqual(
                                actual["win"],
                                fmean(x > 0 for x in values),
                                delta=5.1e-7,
                            )
                        else:
                            self.assertIsNone(actual.get("mean"))
                            self.assertIsNone(actual.get("win"))

    def test_paired_bootstrap_by_block_counts(self):
        # Same random draws, different arithmetic: multiply independent child
        # and full-parent totals by quarter frequencies, never resample arms separately.
        source = self.source["statistical"]
        results = self.results["statistical"]["events_summary"]["contrasts"]["20"]
        for pair in ("BA", "CB", "CD", "DA"):
            right = pair[1]
            buckets = defaultdict(list)
            for row in source:
                if right in row["arms"] and row["excess"] is not None:
                    d = row["entry"]
                    buckets[d[:4] + "Q" + str((int(d[5:7]) + 2) // 3)].append(row)
            keys = sorted(buckets)
            groups = [
                [r["excess"] for r in buckets[k] if arm in r["arms"]]
                for arm in pair
                for k in keys
            ]
            n = len(keys)
            counts = np.array([len(g) for g in groups]).reshape(2, n)
            sums = np.array([sum(g) for g in groups]).reshape(2, n)
            expected = results[pair]
            child_mean, parent_mean = sums.sum(axis=1) / counts.sum(axis=1)
            effect = child_mean - parent_mean
            self.assertAlmostEqual(effect, expected["delta"], places=9)
            for i, k in enumerate(keys):
                include = np.arange(n) != i
                keep, base = sums[:, include].sum(axis=1) / counts[:, include].sum(
                    axis=1
                )
                self.assertAlmostEqual(keep - base, expected["dropped"][k], places=9)
            sample = np.random.default_rng(20261215).integers(n, size=(5000, n))
            weights = np.array([np.bincount(x, minlength=n) for x in sample]).T
            numerator = sums @ weights
            denominator = counts @ weights
            valid = (denominator[0] > 0) & (denominator[1] > denominator[0])
            kept, all_events = numerator[:, valid] / denominator[:, valid]
            interval = np.percentile(kept - all_events, [2.5, 97.5])
            self.assertEqual(valid.sum(), expected["valid_draws"])
            np.testing.assert_allclose(
                interval, expected["interval"], atol=1e-9, rtol=0
            )
        analyst = self.results["analyst"]["events_summary"]["contrasts"]["20"]
        self.assertIsNone(analyst["BA"]["interval"])
        self.assertIsNone(analyst["CD"]["delta"])

    def test_control_coverage_and_net_rank(self):
        if "random" not in self.results["analyst"]:
            self.skipTest("需要完整账户对照")
        for mode, rows in self.source.items():
            group = self.results[mode]
            for pair in ["BA", "CD"]:
                left, right = pair
                bucket = group["random"][pair]
                sample = bucket["draws"]
                summary = bucket["summary"]
                target = Counter(r["entry"] for r in rows if left in r["arms"])
                pool = Counter(r["entry"] for r in rows if right in r["arms"])
                mixed = {d for d in target if target[d] < pool[d]}
                if not mixed:
                    self.assertIsNone(summary)
                    self.assertEqual(sample, [])
                    continue
                self.assertEqual(summary["days"], len(target))
                self.assertEqual(summary["mixed"], len(mixed))
                self.assertEqual(summary["free"], sum(target[d] for d in mixed))
                self.assertEqual({x["eligible"] for x in sample}, {target.total()})
                final = group["accounts"]["1"][left]["summary"]["end_fen"]
                self.assertEqual(
                    summary["lower"], sum(x["final_fen"] < final for x in sample)
                )
                self.assertEqual(
                    summary["tied"], sum(x["final_fen"] == final for x in sample)
                )

    def test_profit_persistence_event_and_issuer_weights(self):
        for mode, rows in self.source.items():
            actual = diagnostics.persistence(self.results[mode]["events"])
            rates = {}
            for arm, name in [("A", "unscreened"), ("B", "screened")]:
                issuers = defaultdict(list)
                for row in rows:
                    if arm in row["arms"] and row["higher"] is not None:
                        issuers[row["code"]].append(row["higher"])
                rates[arm] = fmean(y for group in issuers.values() for y in group)
                self.assertAlmostEqual(
                    actual[name], fmean(map(fmean, issuers.values()))
                )
            self.assertAlmostEqual(actual["event_delta"], rates["B"] - rates["A"])


class ControlChecks(unittest.TestCase):
    def test_date_conditioned_enumeration_and_random_draws(self):
        pool = {2: ["y", "x", "w"], 4: ["c", "b", "a"], 6: ["z"], 7: ["never"]}
        target = {2: ["y", "x"], 4: ["c"], 6: ["z"]}
        total, mixed, iterator = diagnostics.draws(pool, target, 4)
        exact = list(iterator)
        self.assertEqual((total, mixed, len(exact)), (9, 2, 9))
        self.assertEqual(len({(r[2], r[4]) for r in exact}), 9)
        samples = list(diagnostics.draws(pool, target, 4, count=6)[2])
        self.assertEqual(len(samples), 6)
        self.assertEqual(samples, list(diagnostics.draws(pool, target, 4, count=6)[2]))
        for draw in exact + samples:
            self.assertEqual(draw.keys(), target.keys())
            for t, x in draw.items():
                self.assertEqual(len(x), len(target[t]))
                self.assertEqual(list(x), [v for v in pool[t] if v in x])
        with self.assertRaises(ValueError):
            diagnostics.draws(pool, {2: ["y", "y"]}, 4)
        with self.assertRaises(ValueError):
            diagnostics.draws(pool, {2: ["invalid"]}, 4)
        with self.assertRaises(ValueError):
            diagnostics.draws(pool, {9: ["x"]}, 4)
