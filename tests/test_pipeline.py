import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import requests
from hopsworks.client.exceptions import RestAPIError

from src.agents.nodes import _dispatch_training, _persist_logs, _triggered
from src.backfill import create_targets, ensure_training_data
from src.fetch_and_features import (
    _openweather_hourly, engineer_features, fetch_live_observations,
)
from src.hopsworks_utils import (
    get_feature_group, get_project, read_frame,
)
from src.train import _current_best_rmse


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

    def test_wind_direction_uses_integer_degrees_for_feature_store_schema(self):
        observations = self.observations.assign(wind_direction=33.7)
        features = engineer_features(observations)

        self.assertEqual(str(features["wind_direction"].dtype), "Int64")
        self.assertEqual(features.loc[0, "wind_direction"], 34)
        self.assertAlmostEqual(
            features.loc[0, "wind_u"],
            -10 * np.sin(np.deg2rad(34)),
            places=6,
        )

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


class TrainingDataReadinessTests(unittest.TestCase):
    def setUp(self):
        self.sufficient = pd.DataFrame({
            "timestamp": np.arange(96),
            **{column: np.ones(96) for column in (
                "target_aqi", "target_temperature", "target_precipitation_mm",
                "target_rain_probability", "target_humidity", "target_uv_index",
                "target_wind_u", "target_wind_v",
            )},
        })

    def test_sufficient_remote_data_skips_backfill(self):
        with patch("src.backfill.read_frame", return_value=self.sufficient), \
                patch("src.backfill.backfill") as backfill:
            frame = ensure_training_data()

        self.assertEqual(len(frame), 96)
        backfill.assert_not_called()

    def test_missing_remote_data_runs_backfill(self):
        with TemporaryDirectory() as directory:
            with patch("src.backfill.DATA_DIR", Path(directory)), \
                    patch("src.backfill.read_frame", return_value=None), \
                    patch("src.backfill.backfill", return_value=self.sufficient) as backfill:
                frame = ensure_training_data()

        self.assertEqual(len(frame), 96)
        backfill.assert_called_once()

    def test_missing_feature_group_backfills_even_with_local_history(self):
        with TemporaryDirectory() as directory:
            data_dir = Path(directory)
            self.sufficient.to_csv(data_dir / "training_features.csv", index=False)
            with patch("src.backfill.DATA_DIR", data_dir), \
                    patch("src.backfill.read_frame", return_value=pd.DataFrame()), \
                    patch("src.backfill.backfill", return_value=self.sufficient) as backfill:
                frame = ensure_training_data()

        self.assertEqual(len(frame), 96)
        backfill.assert_called_once()

    def test_offline_mode_uses_sufficient_local_history(self):
        with TemporaryDirectory() as directory:
            data_dir = Path(directory)
            self.sufficient.to_csv(data_dir / "training_features.csv", index=False)
            with patch("src.backfill.DATA_DIR", data_dir), \
                    patch("src.backfill.read_frame", return_value=None), \
                    patch("src.backfill.backfill") as backfill:
                frame = ensure_training_data()

        self.assertEqual(len(frame), 96)
        backfill.assert_not_called()

    def test_insufficient_remote_data_runs_backfill(self):
        with patch("src.backfill.read_frame", return_value=self.sufficient.iloc[:24]), \
                patch("src.backfill.backfill", return_value=self.sufficient) as backfill:
            frame = ensure_training_data()

        self.assertEqual(len(frame), 96)
        backfill.assert_called_once()


class MissingFeatureGroupTests(unittest.TestCase):
    @staticmethod
    def _api_error(status_code):
        response = requests.Response()
        response.status_code = status_code
        response.reason = "Not Found" if status_code == 404 else "Server Error"
        response._content = b'{"errorMsg":"test response"}'
        return RestAPIError("https://example.test/feature-groups", response)

    def test_missing_group_can_be_returned_as_empty_for_backfill_check(self):
        error = self._api_error(404)
        with patch("src.hopsworks_utils.get_feature_group", side_effect=error):
            self.assertTrue(read_frame(missing_as_empty=True).empty)

    def test_missing_group_returned_as_none_can_be_created_for_backfill(self):
        project = MagicMock()
        group = object()
        feature_store = project.get_feature_store.return_value
        feature_store.get_feature_group.return_value = None
        feature_store.create_feature_group.return_value = group

        with patch("src.hopsworks_utils.get_project", return_value=project):
            created = get_feature_group(
                name="weather_features",
                version=1,
                primary_key=["timestamp"],
            )

        self.assertIs(created, group)
        feature_store.create_feature_group.assert_called_once_with(
            name="weather_features",
            version=1,
            primary_key=["timestamp"],
            online_enabled=False,
            description="AgentWeather weather_features records",
        )

    def test_missing_group_returned_as_none_obeys_empty_option(self):
        with patch("src.hopsworks_utils.get_feature_group", return_value=None):
            self.assertTrue(read_frame(missing_as_empty=True).empty)
            self.assertIsNone(read_frame())

    def test_unexpected_feature_group_error_is_not_silenced(self):
        error = self._api_error(500)
        with patch("src.hopsworks_utils.get_feature_group", side_effect=error):
            with self.assertRaises(RestAPIError):
                read_frame(missing_as_empty=True)


class HopsworksLoginTests(unittest.TestCase):
    def test_login_uses_configured_host_and_python_engine(self):
        with patch("src.hopsworks_utils.HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai"), \
                patch("src.hopsworks_utils.HOPSWORKS_API_KEY", "test-key"), \
                patch("src.hopsworks_utils.HOPSWORKS_PROJECT", "test-project"), \
                patch("hopsworks.login", return_value=object()) as login:
            project = get_project()

        self.assertIs(project, login.return_value)
        login.assert_called_once_with(
            host="eu-west.cloud.hopsworks.ai",
            project="test-project",
            api_key_value="test-key",
            engine="python",
        )


class TrainingPromotionTests(unittest.TestCase):
    def test_empty_remote_registry_ignores_stale_local_model(self):
        stale_local = {"validation_rmse": 1.0}
        with patch("src.train._read_registry", return_value=stale_local), \
                patch("src.train.registered_model_status", return_value=(True, None)):
            self.assertIsNone(_current_best_rmse())

    def test_offline_training_uses_local_registry_baseline(self):
        local = {"validation_rmse": 2.5}
        with patch("src.train._read_registry", return_value=local), \
                patch("src.train.registered_model_status", return_value=(False, None)):
            self.assertEqual(_current_best_rmse(), 2.5)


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

    def test_drift_dispatch_error_is_not_added_to_remote_feature_schema(self):
        event = {
            "timestamp": "2026-01-01T00:00:00+00:00",
            "metric": "training_workflow",
            "drift_type": "workflow_dispatch",
            "score": 1.0,
            "threshold": 0.0,
            "action_taken": "dispatch_failed",
            "error": "401 Unauthorized",
        }
        with patch("src.agents.nodes._read_cache", return_value=[]), \
                patch("src.agents.nodes._write_cache") as write_cache, \
                patch("src.agents.nodes.insert_frame") as insert:
            _persist_logs([event], "drift_logs")

        self.assertIn("error", write_cache.call_args.args[1][0])
        remote_frame = insert.call_args.args[0]
        self.assertEqual(
            list(remote_frame.columns),
            ["timestamp", "metric", "drift_type", "score", "threshold", "action_taken"],
        )


if __name__ == "__main__":
    unittest.main()
