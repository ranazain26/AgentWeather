import unittest
import os
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

from src.agents.nodes import _dispatch_training, _triggered
from src.backfill import create_targets
from src.fetch_and_features import (
    _openweather_hourly, engineer_features, fetch_live_observations,
)


class FeaturePipelineTests(unittest.TestCase):
    def setUp(self):
        self.observations = pd.DataFrame({
            "timestamp_dt": pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC"),
            "aqi": np.arange(30, dtype=float) + 10,
            "temperature": np.arange(30, dtype=float) + 20,
            "precipitation_mm": np.zeros(30),
            "rain_probability": np.zeros(30),
            "humidity": np.full(30, 50.0),
            "uv_index": np.full(30, 3.0),
            "wind_speed": np.full(30, 10.0),
            "wind_direction": np.zeros(30),
        })

    def test_feature_alignment_lags_and_wind_vector(self):
        self.observations.loc[10, "temperature"] = np.nan
        features = engineer_features(self.observations)

        self.assertEqual(features.loc[10, "imputed_flag"], 1)
        self.assertEqual(features.loc[10, "temperature"], 30.0)
        self.assertEqual(features.loc[25, "temperature_lag_24h"], 21.0)
        self.assertAlmostEqual(features.loc[0, "wind_u"], 0.0, places=6)
        self.assertAlmostEqual(features.loc[0, "wind_v"], -10.0, places=6)
        self.assertEqual(features.loc[0, "timestamp_iso"], "2026-01-01T00:00:00Z")

    def test_targets_are_shifted_24_hours_and_keep_tail_unlabeled(self):
        targets = create_targets(engineer_features(self.observations))

        self.assertEqual(targets.loc[0, "target_temperature"], 44.0)
        self.assertEqual(targets.loc[0, "target_wind_v"], -10.0)
        self.assertTrue(targets.tail(24)["target_temperature"].isna().all())

    def test_openweather_data_is_kept_while_meteo_fills_uv_and_aqi(self):
        primary = pd.DataFrame({
            "timestamp_dt": pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC"),
            "temperature": [20.0, 21.0],
            "humidity": [50.0, 51.0],
            "precipitation_mm": [0.0, 0.0],
            "rain_probability": [0.0, 10.0],
            "uv_index": [np.nan, np.nan],
            "wind_speed": [10.0, 11.0],
            "wind_direction": [90.0, 100.0],
            "aqi": [np.nan, np.nan],
        })
        supplement = primary.assign(uv_index=[4.0, 5.0], aqi=[70.0, 80.0])

        with patch("src.fetch_and_features._openweather_hourly", return_value=primary), \
                patch("src.fetch_and_features._aqicn_observation", return_value=None), \
                patch("src.fetch_and_features._open_meteo_hourly", return_value=supplement):
            fetched = fetch_live_observations()

        self.assertEqual(fetched["temperature"].tolist(), [20.0, 21.0])
        self.assertEqual(fetched["uv_index"].tolist(), [4.0, 5.0])
        self.assertEqual(fetched["aqi"].tolist(), [70.0, 80.0])

    def test_openweather_three_hour_rainfall_is_hourly_rate(self):
        current = {
            "dt": 1767226200,
            "main": {"temp": 20, "humidity": 50},
            "wind": {"speed": 2, "deg": 90},
        }
        forecast = {
            "list": [{
                "dt": 1767236400,
                "main": {"temp": 21, "humidity": 51},
                "wind": {"speed": 3, "deg": 100},
                "rain": {"3h": 6},
                "pop": 0.5,
            }],
        }
        with patch("src.fetch_and_features.OPENWEATHER_API_KEY", "configured"), \
                patch("src.fetch_and_features._http_json", side_effect=[current, forecast]):
            observations = _openweather_hourly()

        forecast_hour = observations.loc[
            observations["timestamp_dt"] == pd.Timestamp("2026-01-01T03:00:00Z")
        ].iloc[0]
        self.assertEqual(forecast_hour["precipitation_mm"], 2.0)


class HazardRuleTests(unittest.TestCase):
    def test_strict_and_inclusive_hazard_boundaries(self):
        self.assertIsNone(_triggered("aqi", 150))
        self.assertEqual(_triggered("aqi", 151), "high")
        self.assertEqual(_triggered("temperature", 40), "high")
        self.assertEqual(_triggered("temperature", 4), "low")
        self.assertIsNone(_triggered("humidity", 20))
        self.assertEqual(_triggered("humidity", 19), "low")


class WorkflowDispatchTests(unittest.TestCase):
    @patch.dict(os.environ, {"AGENTWEATHER_DISABLE_WORKFLOW_DISPATCH": "1"})
    def test_dispatch_can_be_disabled_for_safe_local_runs(self):
        with patch("requests.post") as post:
            event = _dispatch_training()

        self.assertEqual(event["action_taken"], "dispatch_disabled")
        post.assert_not_called()

    @patch.dict(os.environ, {}, clear=False)
    def test_github_failure_is_recorded_instead_of_crashing_graph(self):
        with patch.dict(os.environ, {"AGENTWEATHER_DISABLE_WORKFLOW_DISPATCH": ""}), \
                patch("src.config.GH_PAT", "test-token"), \
                patch("src.config.GH_REPO", "owner/repo"), \
                patch("requests.post") as post:
            post.return_value.raise_for_status.side_effect = requests.HTTPError("404 not found")
            event = _dispatch_training()

        self.assertEqual(event["action_taken"], "dispatch_failed")
        self.assertIn("404", event["error"])


if __name__ == "__main__":
    unittest.main()
