"""Automated verification tests for FoodWise Egypt feature, live API, and monthly pipeline."""
from __future__ import annotations

from pathlib import Path
import json
import sys
import unittest

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import chatbot
from src import features as F
from src import live_api
from src import pipeline_update
from src import train_risk


class TestFoodWisePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.master = pd.read_csv(ROOT_DIR / "data/processed/master_food_dataset.csv", encoding="utf-8-sig")
        cls.master["date"] = pd.to_datetime(cls.master["date"])
        cls.bundle = pipeline_update.load_bundle(ROOT_DIR)

    def test_no_lookahead_truncation(self) -> None:
        """Truncating the master dataset must not alter earlier months' engineered features."""
        full_feats = F.build_features(self.master, is_inference=True, categories=self.bundle["categories"])
        cutoff = pd.Timestamp("2025-12-01")
        trunc_feats = F.build_features(
            self.master[self.master["date"] <= cutoff].copy(),
            is_inference=True,
            categories=self.bundle["categories"],
        )
        a = full_feats[full_feats["date"] == cutoff].sort_values("filter_id").reset_index(drop=True)
        b = trunc_feats[trunc_feats["date"] == cutoff].sort_values("filter_id").reset_index(drop=True)
        num_cols = [c for c in self.bundle["features"] if c != "item_code"]
        pd.testing.assert_frame_equal(a[num_cols], b[num_cols], rtol=1e-6)

    def test_latest_inference_has_no_nans(self) -> None:
        feats = F.build_features(self.master, is_inference=True, categories=self.bundle["categories"])
        latest = F.latest_inference_rows(feats)
        self.assertEqual(len(latest), 57)
        self.assertEqual(int(latest[self.bundle["features"]].isna().sum().sum()), 0)

    def test_monthly_fx_aggregation_uses_prior_close(self) -> None:
        daily = pd.DataFrame(
            {
                "date": ["2026-12-01", "2026-12-15", "2026-12-31"],
                "usd_buy": [54.0, 54.5, 55.0],
                "usd_sell": [54.0, 54.5, 55.0],
            }
        )
        res = pipeline_update.aggregate_monthly_fx(daily, 2026, 12, prev_usd_sell_end=50.0)
        self.assertAlmostEqual(res["usd_sell_end"], 55.0, places=4)
        self.assertAlmostEqual(res["usd_mom_pct"], 10.0, places=4)
        self.assertGreater(res["usd_volatility"], 0.0)

    def test_monthly_weather_aggregation_matches_schema(self) -> None:
        rows = []
        for reg, tmax, tmin, tmean in [
            ("Greater_Cairo", 36.0, 15.0, 25.0),
            ("West_Delta_Beheira", 35.0, 6.0, 20.0),
            ("East_Delta_Sharqia", 30.0, 10.0, 22.0),
            ("Upper_Egypt_Minya", 38.0, 12.0, 24.0),
        ]:
            rows.append(
                {
                    "time": "2026-12-01",
                    "region": reg,
                    "temperature_2m_max": tmax,
                    "temperature_2m_min": tmin,
                    "temperature_2m_mean": tmean,
                    "precipitation_sum": 1.5,
                    "relative_humidity_2m_mean": 55.0,
                }
            )
        w_ml, w_reg = pipeline_update.aggregate_monthly_weather(pd.DataFrame(rows), 2026, 12, {12: 16.0})
        self.assertEqual(len(w_reg), 4)
        self.assertAlmostEqual(w_ml["nat_agro_temp_mean"], (20.0 + 22.0 + 24.0) / 3.0, places=2)
        self.assertAlmostEqual(w_ml["nat_heatwave_days_avg"], 0.75, places=2)  # 3 of 4 regions >= 35
        self.assertAlmostEqual(w_ml["nat_cold_days_avg"], round(1.0 / 3.0, 2), places=2)  # Beheira <= 7
        self.assertAlmostEqual(w_ml["nat_precip_total"], 6.0, places=2)

    def test_daily_upsert_idempotent(self) -> None:
        tmp = ROOT_DIR / "models" / "_tmp_test_usd.csv"
        try:
            live_api.upsert_daily_usd(53.5, obs_date="2026-12-01", path=tmp)
            df = live_api.upsert_daily_usd(54.1, obs_date="2026-12-01", path=tmp)
            self.assertEqual(len(df), 1)
            self.assertAlmostEqual(float(df["usd_sell"].iloc[0]), 54.1, places=4)
        finally:
            if tmp.exists():
                tmp.unlink()

    def test_model_outputs_consistent(self) -> None:
        rs = pd.read_csv(ROOT_DIR / "models/risk_summary.csv")
        lf = pd.read_csv(ROOT_DIR / "models/latest_forecast.csv")
        alerts = pd.read_csv(ROOT_DIR / "models/alerts.csv")
        oof = pd.read_csv(ROOT_DIR / "models/oof_predictions.csv")
        self.assertEqual(len(rs), 57)
        self.assertEqual(len(lf), 57)
        self.assertEqual(int(rs.isna().sum().sum()), 0)
        self.assertEqual(set(alerts["source"].unique()), {"backtest", "live"})
        merged = rs[["filter_en", "pred_mom_pct"]].merge(lf[["filter_en", "pred_mom_pct"]], on="filter_en")
        self.assertTrue((merged["pred_mom_pct_x"] - merged["pred_mom_pct_y"]).abs().max() < 1e-6)

        alert_dates = pd.to_datetime(alerts["date"])
        expected_months = pd.date_range(alert_dates.min(), alert_dates.max(), freq="MS")
        self.assertEqual(sorted(alert_dates.unique().tolist()), expected_months.tolist())
        self.assertEqual(len(alerts), len(expected_months) * 57)
        self.assertEqual(pd.to_datetime(alerts.loc[alerts["source"] == "backtest", "date"]).max(), pd.to_datetime(oof["date"]).max())
        self.assertTrue(alerts.loc[alerts["source"] == "backtest", "actual_next_change"].notna().all())

    def test_december_live_to_january_forecast_dry_run(self) -> None:
        """Verify data/live/ December logs aggregate and predict January 2027 in-memory with zero NaNs."""
        daily_usd = pd.read_csv(ROOT_DIR / "data/live/daily_usd.csv")
        daily_wx = pd.read_csv(ROOT_DIR / "data/live/daily_weather_4regions.csv")
        weather_reg = pd.read_csv(ROOT_DIR / "data/processed/weather_regions_monthly.csv")
        prev_row = self.master[self.master["date"] == self.master["date"].max()].iloc[0]

        fx_vals = pipeline_update.aggregate_monthly_fx(daily_usd, 2026, 12, float(prev_row["usd_sell_end"]))
        norms = pipeline_update.historical_agro_norms(self.master)
        w_ml, w_reg = pipeline_update.aggregate_monthly_weather(daily_wx, 2026, 12, norms)
        macro_vals = {
            **fx_vals,
            "headline_inflation_mom": float(prev_row["headline_inflation_mom"]),
            "core_inflation_mom": float(prev_row["core_inflation_mom"]),
            "regulated_inflation_mom": float(prev_row["regulated_inflation_mom"]),
            "veg_fruit_inflation_mom": float(prev_row["veg_fruit_inflation_mom"]),
            "cbe_deposit_rate": float(prev_row["cbe_deposit_rate"]),
            "cbe_lending_rate": float(prev_row["cbe_lending_rate"]),
        }
        m2, _ = pipeline_update.append_month_to_master(
            self.master, weather_reg, pd.Timestamp("2026-12-01"), macro_vals, w_ml, w_reg, self.bundle
        )
        fc_jan = pipeline_update.forecast_next_month_from_master(m2, self.bundle)
        self.assertEqual(len(fc_jan), 57)
        self.assertEqual(pd.Timestamp(fc_jan["last_data_month"].iloc[0]), pd.Timestamp("2026-12-01"))
        self.assertFalse(fc_jan["pred_price"].isna().any())

        # Rolling into Dec 2026 must preserve all continuous post-OOF months (2026-06..2026-11)
        m2_sorted = m2.copy()
        m2_sorted["date"] = pd.to_datetime(m2_sorted["date"])
        m2_sorted = m2_sorted.sort_values(["filter_id", "date"]).reset_index(drop=True)
        cfg = json.loads((ROOT_DIR / "models/risk_config.json").read_text())
        oof_max = pd.to_datetime(pd.read_csv(ROOT_DIR / "models/oof_predictions.csv")["date"]).max()
        sigs2 = train_risk.compute_signals(m2_sorted)
        post_oof = train_risk.build_post_oof_alerts(m2_sorted, self.bundle, sigs2, cfg, oof_max)
        post_months = sorted(pd.to_datetime(post_oof["date"]).unique().tolist())
        self.assertEqual(post_months, pd.date_range("2026-06-01", "2026-11-01", freq="MS").tolist())

    def test_chatbot_snapshot_and_offline_fallback(self) -> None:
        """Verify chatbot snapshot loads all 57 items and offline fallback answers Arabic queries."""
        snap = chatbot.build_data_snapshot(ROOT_DIR)
        self.assertEqual(snap["n_commodities"], 57)
        prompt = chatbot.format_system_prompt(snap)
        self.assertIn("FoodWise Egypt", prompt)
        self.assertIn("Citrus", prompt)

        ans_item, src_item = chatbot.ask_foodwise_assistant("توقع سعر الطماطم إيه؟", [], snap, api_key=None)
        self.assertIn("Offline", src_item)
        self.assertIn("طماطم", ans_item)

        ans_overview, _ = chatbot.ask_foodwise_assistant("اشرحلي فكرة المشروع", [], snap, api_key=None, lang="AR")
        self.assertIn("FoodWise Egypt", ans_overview)

        ans_en, _ = chatbot.ask_foodwise_assistant("What is the forecast for Tomato?", [], snap, api_key=None, lang="EN")
        self.assertIn("Tomato", ans_en)
        self.assertIn("Current Price", ans_en)


if __name__ == "__main__":
    unittest.main()
