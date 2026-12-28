"""Independent cross-checks of pre-open observations, with no network or trading."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from flow import OUT
from forward import HOME
from forward.scores import (
    FIT,
    INDEX,
    _context,
    _features,
    _models,
    _predict,
    _validate,
    score,
)
from ingest import DATA
from universe import anchor, calendar


def fixture(count=299):
    """Recreate a short incoming file, not a copy of the old feature table."""
    dates = [d for d in calendar() if d <= FIT][-count:]
    raw = pd.read_parquet(DATA / "raw/sectors/2026-09-30.parquet")
    members = raw[raw.code.isin(anchor())].rename(columns={"code_name": "name"})
    members = members[["code", "name", "industry"]]
    x = pd.read_parquet(DATA / "all/bars.parquet")
    x = x[x.code.isin(members.code) & x.date.isin(dates)]
    raw_values = pd.read_parquet(DATA / "flow/values.parquet")
    bars = x.merge(raw_values, on=["date", "code"], how="left", validate="one_to_one")
    benchmark = pd.read_parquet(DATA / "benchmarks_all.parquet").loc[dates, "000300"]
    idx = pd.DataFrame(
        {
            "date": dates,
            "code": INDEX,
            "close": (benchmark * 100).round().astype(int).to_numpy(),
        }
    )
    meta = {
        "day": FIT,
        "days": dates,
        "first": dates[0],
        "last": FIT,
        "membership_day": FIT,
        "industry_day": "2026-09-30",
    }
    return pd.concat([bars, idx], ignore_index=True), members, meta


@unittest.skipUnless((OUT / "completed.json").is_file(), "需要第六期已封存模型")
class ForwardInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars, cls.names, cls.meta = fixture()
        table, cls.info = score(FIT, cls.bars, cls.names, cls.meta)
        cls.now = table.set_index("code").sort_index()
        archive = pd.read_parquet(OUT / "scores.parquet")
        cls.reference = (
            archive.loc[archive["sample"].eq("snapshot")].set_index("code").sort_index()
        )

    def test_sealed_signals_context_and_explanations(self):
        ref, now = self.reference, self.now
        self.assertEqual(len(now), 298)
        self.assertFalse({"gain", "execute", "rank_label", "outcome"} & set(now))
        pd.testing.assert_index_equal(now.index, ref.index)
        fields = ref.columns.intersection(now.columns)
        self.assertTrue(
            {
                "price",
                "combined",
                "state",
                "peer",
                "up20",
                "relative",
                "ep",
                "turn_20",
                "bias",
            }
            <= set(fields)
        )
        pd.testing.assert_frame_equal(
            now[fields], ref[fields], check_dtype=False, atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(now.combined_score, ref.score, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            now.filter(regex="^rel_part_").sum(axis=1),
            now.combined - now.combined.mean(),
            atol=1e-12,
            rtol=0,
        )
        self.assertEqual(
            (self.info["regime"], self.info["strong"], self.info["weak"]),
            ("stress", 40, 15),
        )
        self.assertEqual(self.info["excluded"], ["sh.601238", "sh.601995"])
        self.assertEqual(self.info["last_label"], "2026-12-07")
        self.assertEqual(self.info["value_date"], "2026-11-13")
        self.assertEqual(self.info["index_close"], 398975)
        self.assertFalse(self.info["index_above_ma120"])
        self.assertEqual(self.info["models"]["price"]["width"], 158)
        self.assertEqual(self.info["models"]["combined"]["width"], 181)
        json.dumps(self.info, allow_nan=False)

    def test_defensive_and_liquidity_independent_calculation(self):
        records = self.bars[self.bars.code.isin(self.now.index)].sort_values(
            ["code", "date"]
        )
        returns = records.assign(step=records.close / records.preclose).pivot(
            index="date", columns="code", values="step"
        )
        risk = returns.tail(60).std(ddof=1)
        trend = returns.iloc[-120:-20].prod(axis=0)
        expected = 0.6 * risk.rank(pct=True, ascending=False) + 0.4 * trend.rank(
            pct=True
        )
        np.testing.assert_allclose(
            expected.loc[self.now.index], self.now.defensive, atol=1e-12, rtol=0
        )
        amounts = records.pivot(index="date", columns="code", values="amount")
        adv = amounts.tail(20).mean()
        np.testing.assert_allclose(adv.loc[self.now.index], self.now.adv20, rtol=1e-14)
        self.assertTrue(self.now.adv20.ge(50_000_000).all())
        self.assertTrue(self.now.active60.ge(58).all())

    def test_rolling_prefix_and_valuation_embargo(self):
        # A fresh shorter history must use exactly the old causal anchor. Large
        # revisions within the embargo and irrelevant supplied labels are ignored.
        bars, members, meta = fixture(121)
        bars.loc[
            bars.date > meta["days"][-21], ["peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
        ] = -999
        aug = bars.assign(future_return=50, rank_label=-1, gain=9999).sample(
            frac=1, random_state=3
        )
        latest, _ = score(FIT, aug, members.iloc[::-1], meta)
        pd.testing.assert_frame_equal(
            latest.set_index("code").sort_index(),
            self.now,
            check_dtype=False,
            atol=1e-12,
            rtol=0,
        )
        # The last permissible valuation date still matters.
        code = self.now.index[0]
        bars.loc[bars.date.eq(meta["days"][-21]) & bars.code.eq(code), "peTTM"] = 10
        market = _context(
            *_validate(FIT, bars, members, meta), members, meta["industry_day"]
        )
        scores, _ = _features(market, members.set_index("code").name)
        self.assertAlmostEqual(scores.set_index("code").at[code, "ep"], 0.1)

    def test_missing_day_bad_units_stale_date_and_duplicate_rejected(self):
        bars, names, meta = fixture(121)
        bad = bars.copy()
        bad.loc[bad.index[0], "tradestatus"] = "0"
        for raw, roster, info in (
            (bars.drop(index=53), names, meta),
            (bars.drop(index=bars.index[-1]), names, meta),
            (pd.concat([bars, bars.iloc[:1]]), names, meta),
            (pd.concat([bars, bars.iloc[:1].assign(date="2026-12-14")]), names, meta),
            (bad, names, meta),
            (bars.drop(columns="turn"), names, meta),
            (bars, names.iloc[:-1], meta),
            (bars, names, {**meta, "membership_day": "2026-12-14"}),
            (bars, names, {**meta, "industry_day": FIT}),
            (bars, names, {**meta, "units": {"stock": "yuan"}}),
            (bars, names, {**meta, "adjustment": "1"}),
            (bars, names, {**meta, "short_history": {"sh.600000": 20}}),
            (bars, names, {**meta, "roster_sha256": "wrong"}),
        ):
            with self.assertRaises(ValueError):
                _validate(FIT, raw, roster, info)

    def test_unavailable_valuation_not_substituted(self):
        bars, names, meta = fixture(121)
        bars.loc[bars.date.eq(meta["days"][-21]), "peTTM"] = np.nan
        market = _context(
            *_validate(FIT, bars, names, meta), names, meta["industry_day"]
        )
        with self.assertRaisesRegex(ValueError, "综合模型"):
            _features(market, names.set_index("code").name)

    def test_protected_model_date_and_feature_names(self):
        with self.assertRaises(ValueError):
            _models("2026-12-10")
        with (
            patch("forward.scores.sha", return_value="wrong"),
            self.assertRaises(ValueError),
        ):
            _models(FIT)
        market = _context(
            *_validate(FIT, self.bars, self.names, self.meta),
            self.names,
            self.meta["industry_day"],
        )
        frame, inputs = _features(market, self.names.set_index("code").name)
        inputs["technical"] = inputs["technical"].iloc[:, ::-1]
        with self.assertRaises(ValueError):
            _predict(_models(FIT), frame, inputs)

    def test_real_close_eligibility_restrictions_apply_before_ranking(self):
        bars, names, meta = fixture(121)
        st, halt, small, new = self.now.index[:4]
        bars.loc[bars.date.eq(FIT) & bars.code.eq(st), "isST"] = True
        bars.loc[
            bars.date.eq(FIT) & bars.code.eq(halt), ["tradestatus", "volume", "amount"]
        ] = [False, 0, 0.0]
        bars.loc[bars.code.eq(small), "amount"] = 10
        bars = bars[~(bars.code.eq(new) & bars.date.eq(meta["first"]))]
        market = _context(
            *_validate(FIT, bars, names, meta), names, meta["industry_day"]
        )
        scores, _ = _features(market, names.set_index("code").name)
        self.assertEqual(set(self.now.index) - set(scores.code), {st, halt, small, new})
        self.assertLessEqual(scores.defensive.max(), 1)


@unittest.skipUnless(
    (HOME / "daily/2026-12-25/manifest.json").is_file(), "需调样后的日线"
)
class ForwardClose(unittest.TestCase):
    def test_current_roster_not_retrofitted_or_stale(self):
        from forward.daily import read
        from freshness import plan

        day = "2026-12-25"
        raw, members, meta = read(day)
        changed, _, official = plan()
        now, info = score(day, raw, members, meta)
        self.assertEqual(set(now.code) | set(info["excluded"]), official)
        self.assertFalse(set(now.code) & set(changed.removed))
        self.assertGreater(len(set(now.code) & set(changed.added)), 0)
        self.assertEqual(info["day"], day)
        self.assertLess(info["industry_day"], day)
        self.assertEqual(info["index_close"], 390284)
        self.assertEqual(info["value_date"], meta["days"][-21])
        index = raw.loc[raw.code.eq(INDEX)].sort_values("date")
        self.assertAlmostEqual(info["index_ma120"], index.close.tail(120).mean())
        self.assertEqual(
            info["index_above_ma120"], info["index_close"] >= info["index_ma120"]
        )
        # Independent P0 check from the four most recent five-day blocks.
        window = (
            raw.loc[raw.code.isin(now.code)]
            .sort_values(["code", "date"])
            .groupby("code")
            .tail(20)
            .copy()
        )
        window["signed"] = np.sign(window.close - window.preclose) * window.amount
        window["position"] = (
            (2 * window.close - window.high - window.low) / (window.high - window.low)
        ).fillna(0) * window.amount
        by_code = window.groupby("code")
        current = now.set_index("code").sort_index()
        for field, expected in (
            ("up20", by_code.signed.sum() / by_code.amount.sum()),
            ("close20", by_code.position.sum() / by_code.amount.sum()),
            ("adv20", by_code.amount.mean()),
            ("turn_20", by_code.turn.mean()),
        ):
            np.testing.assert_allclose(
                current[field], expected.loc[current.index], atol=1e-12, rtol=1e-12
            )
        self.assertTrue(now.signal.eq(day).all())
        self.assertTrue(now.fit.eq(FIT).all())
        self.assertTrue(now.close.eq(now.close.astype(int)).all())
        for key in ["price", "combined", "defensive"]:
            self.assertTrue(np.isfinite(now[key]).all())
            self.assertTrue(now[key + "_score"].between(0, 100).all())
