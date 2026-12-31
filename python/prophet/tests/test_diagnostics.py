# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import datetime
import concurrent.futures
import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from prophet import Prophet, diagnostics
from prophet.serialize import model_from_json, model_to_json


@pytest.fixture(scope="module")
def ts_short(daily_univariate_ts):
    return daily_univariate_ts.head(100)


class CustomParallelBackend:
    def map(self, func, *iterables):
        results = [func(*args) for args in zip(*iterables)]
        return results


def make_cross_validation_model():
    return SimpleNamespace(
        history=pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=10, freq="D"),
                "y": np.arange(10, dtype=float),
            }
        ),
        extra_regressors={},
        seasonalities={},
        uncertainty_samples=0,
    )


PARALLEL_METHODS = [None, "processes", "threads", CustomParallelBackend()]
try:
    from dask.distributed import Client

    client = Client(processes=False)  # noqa
    PARALLEL_METHODS.append("dask")
except ImportError:
    pass

@diagnostics.register_performance_metric
def mase(df, w):
    """Mean absolute scale error

        Parameters
        ----------
        df: Cross-validation results dataframe.
        w: Aggregation window size.

        Returns
        -------
        Dataframe with columns horizon and mase.
    """
    e = (df['y'] - df['yhat'])
    d = np.abs(np.diff(df['y'])).sum()/(df['y'].shape[0]-1)
    se = np.abs(e/d)
    if w < 0:
        return pd.DataFrame({'horizon': df['horizon'], 'mase': se})
    return diagnostics.rolling_mean_by_h(
        x=se.values, h=df['horizon'].values, w=w, name='mase'
    )

class TestCrossValidation:
    @pytest.mark.parametrize("parallel_method", PARALLEL_METHODS)
    def test_cross_validation(self, ts_short, parallel_method, backend):
        m = Prophet(stan_backend=backend)
        m.fit(ts_short)
        # Calculate the number of cutoff points(k)
        horizon = pd.Timedelta("4 days")
        period = pd.Timedelta("10 days")
        initial = pd.Timedelta("115 days")
        df_cv = diagnostics.cross_validation(
            m, horizon="4 days", period="10 days", initial="115 days", parallel=parallel_method
        )
        assert len(np.unique(df_cv["cutoff"])) == 3
        assert max(df_cv["ds"] - df_cv["cutoff"]) == horizon
        assert min(df_cv["cutoff"]) >= min(ts_short["ds"]) + initial
        dc = df_cv["cutoff"].diff()
        dc = dc[dc > pd.Timedelta(0)].min()
        assert dc >= period
        assert (df_cv["cutoff"] < df_cv["ds"]).all()
        # Each y in df_cv and ts_short with same ds should be equal
        df_merged = pd.merge(df_cv, ts_short, "left", on="ds")
        assert np.sum((df_merged["y_x"] - df_merged["y_y"]) ** 2) == pytest.approx(0.0)
        df_cv = diagnostics.cross_validation(
            m, horizon="4 days", period="10 days", initial="135 days"
        )
        assert len(np.unique(df_cv["cutoff"])) == 1
        with pytest.raises(ValueError):
            diagnostics.cross_validation(m, horizon="10 days", period="10 days", initial="140 days")

    @pytest.mark.parametrize("raises", [False, True])
    @pytest.mark.parametrize(
        ("parallel_method", "executor_name"),
        [("threads", "ThreadPoolExecutor"), ("processes", "ProcessPoolExecutor")],
    )
    def test_cross_validation_internal_executor_lifecycle(
        self, monkeypatch, parallel_method, executor_name, raises
    ):
        m = make_cross_validation_model()
        cutoff = m.history["ds"].iloc[3]
        created = []

        executor_type = concurrent.futures.ThreadPoolExecutor

        class TrackingExecutor(executor_type):
            def __init__(self, *args, **kwargs):
                kwargs.pop("mp_context", None)
                super().__init__(*args, **kwargs)
                self.shutdown_calls = 0
                created.append(self)

            def map(self, func, *iterables):
                if raises:
                    raise RuntimeError("map failed")
                return super().map(func, *iterables)

            def shutdown(self, wait=True, *, cancel_futures=False):
                self.shutdown_calls += 1
                super().shutdown(wait=wait, cancel_futures=cancel_futures)

        monkeypatch.setattr(
            diagnostics.concurrent.futures, executor_name, TrackingExecutor
        )
        prediction = pd.DataFrame(
            {"ds": [cutoff], "yhat": [0.0], "y": [0.0], "cutoff": [cutoff]}
        )
        monkeypatch.setattr(
            diagnostics, "single_cutoff_forecast", lambda *args: prediction.copy()
        )

        if raises:
            with pytest.raises(RuntimeError, match="map failed"):
                diagnostics.cross_validation(
                    m,
                    horizon="1 day",
                    cutoffs=[cutoff],
                    parallel=parallel_method,
                    disable_tqdm=True,
                )
        else:
            for _ in range(3):
                result = diagnostics.cross_validation(
                    m,
                    horizon="1 day",
                    cutoffs=[cutoff],
                    parallel=parallel_method,
                    disable_tqdm=True,
                )
                assert result.loc[0, "yhat"] == 0.0

        expected_calls = 1 if raises else 3
        assert len(created) == expected_calls
        assert [executor.shutdown_calls for executor in created] == [1] * expected_calls

    def test_cross_validation_does_not_shutdown_caller_executor(self, monkeypatch):
        m = make_cross_validation_model()
        cutoff = m.history["ds"].iloc[3]
        prediction = pd.DataFrame(
            {"ds": [cutoff], "yhat": [0.0], "y": [0.0], "cutoff": [cutoff]}
        )

        monkeypatch.setattr(
            diagnostics, "single_cutoff_forecast", lambda *args: prediction.copy()
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            result = diagnostics.cross_validation(
                m,
                horizon="1 day",
                cutoffs=[cutoff],
                parallel=executor,
                disable_tqdm=True,
            )

            assert result.loc[0, "yhat"] == 0.0
            assert executor.submit(lambda: "still usable").result() == "still usable"

    def test_bad_parallel_methods(self, ts_short, backend):
        m = Prophet(stan_backend=backend)
        m.fit(ts_short)
        # invalid alias
        with pytest.raises(ValueError, match="'parallel' should be one"):
            diagnostics.cross_validation(m, horizon="4 days", parallel="bad")
        # no map method
        with pytest.raises(ValueError, match="'parallel' should be one"):
            diagnostics.cross_validation(m, horizon="4 days", parallel=object())

    def test_check_single_cutoff_forecast_func_calls(self, ts_short, monkeypatch, backend):
        m = Prophet(stan_backend=backend)
        m.fit(ts_short)

        def mock_predict(df, model, cutoff, horizon, predict_columns):
            nonlocal n_calls
            n_calls = n_calls + 1
            return pd.DataFrame(
                {
                    "ds": pd.date_range(start="2012-09-17", periods=3),
                    "yhat": np.arange(16, 19),
                    "yhat_lower": np.arange(15, 18),
                    "yhat_upper": np.arange(17, 20),
                    "y": np.arange(16.5, 19.5),
                    "cutoff": [datetime.date(2012, 9, 15)] * 3,
                }
            )

        monkeypatch.setattr(diagnostics, "single_cutoff_forecast", mock_predict)
        # cross validation  with 3 and 7 forecasts
        for args, forecasts in (
            (["4 days", "10 days", "115 days"], 3),
            (["4 days", "4 days", "115 days"], 7),
        ):
            n_calls = 0
            _ = diagnostics.cross_validation(m, *args)
            # check single forecast function called expected number of times
            assert n_calls == forecasts
    
    @pytest.mark.parametrize("extra_output_columns", ["trend", ["trend"]])
    def test_check_extra_output_columns_cross_validation(self, ts_short, backend, extra_output_columns):
        m = Prophet(stan_backend=backend)
        m.fit(ts_short)
        df_cv = diagnostics.cross_validation(
            m,
            horizon="1 days",
            period="1 days",
            initial="140 days",
            extra_output_columns=extra_output_columns
        )
        assert "trend" in df_cv.columns

    @pytest.mark.parametrize("growth", ["logistic", "flat"])
    def test_cross_validation_logistic_or_flat_growth(self, growth, ts_short, backend):
        df = ts_short.copy()
        if growth == "logistic":
            df["cap"] = 40
        m = Prophet(growth=growth, stan_backend=backend).fit(df)
        df_cv = diagnostics.cross_validation(
            m, horizon="1 days", period="1 days", initial="140 days"
        )
        assert len(np.unique(df_cv["cutoff"])) == 2
        assert (df_cv["cutoff"] < df_cv["ds"]).all()
        df_merged = pd.merge(df_cv, ts_short, "left", on="ds")
        assert np.sum((df_merged["y_x"] - df_merged["y_y"]) ** 2) == pytest.approx(0.0)

    def test_cross_validation_extra_regressors(self, ts_short, backend):
        df = ts_short.copy()
        df["extra"] = range(df.shape[0])
        df["is_conditional_week"] = np.arange(df.shape[0]) // 7 % 2
        m = Prophet(stan_backend=backend)
        m.add_seasonality(name="monthly", period=30.5, fourier_order=5)
        m.add_seasonality(
            name="conditional_weekly",
            period=7,
            fourier_order=3,
            prior_scale=2.0,
            condition_name="is_conditional_week",
        )
        m.add_regressor("extra")
        m.fit(df)
        df_cv = diagnostics.cross_validation(
            m, horizon="4 days", period="4 days", initial="135 days"
        )
        assert len(np.unique(df_cv["cutoff"])) == 2
        period = pd.Timedelta("4 days")
        dc = df_cv["cutoff"].diff()
        dc = dc[dc > pd.Timedelta(0)].min()
        assert dc >= period
        assert (df_cv["cutoff"] < df_cv["ds"]).all()
        df_merged = pd.merge(df_cv, ts_short, "left", on="ds")
        assert np.sum((df_merged["y_x"] - df_merged["y_y"]) ** 2) == pytest.approx(0.0)

    @pytest.mark.parametrize("saved", [False, True])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("standardize", ["auto", True, False])
    def test_cross_validation_regressor_scaling(self, standardize, dtype, saved, backend):
        # The regressor is constant, then binary, then non-binary as the window grows.
        i = np.arange(44)
        x = np.zeros(len(i), dtype=dtype)
        x[20], x[40] = 1, 2
        df = pd.DataFrame({
            "ds": pd.date_range("2020-01-01", periods=len(i)),
            "y": 50 + 10 * x + 10 * np.sin(i),
            "x": x,
        })

        def fit_model(history):
            """Fit a fresh model on the original regressor values."""
            model = Prophet(
                growth="flat", weekly_seasonality=False, uncertainty_samples=0, stan_backend=backend
            )
            model.add_regressor("x", standardize=standardize, prior_scale=0.015)
            return model.fit(history, seed=4321)

        m = fit_model(df)
        if saved:
            m = model_from_json(model_to_json(m))
        history = m.history.copy()
        cutoffs = df["ds"].iloc[[19, 39, 40]].tolist()
        cv = diagnostics.cross_validation(
            m, horizon="3 days", cutoffs=cutoffs, extra_output_columns="x", disable_tqdm=True
        )
        pd.testing.assert_frame_equal(m.history, history)
        forecasts = []
        for cutoff in cutoffs:
            train = df["ds"] <= cutoff
            fold = fit_model(df[train])
            forecasts.append(fold.predict(df[~train].head(3)))
        columns = ["yhat", "x"]
        np.testing.assert_allclose(cv[columns], pd.concat(forecasts)[columns], atol=1e-5)

    def test_cross_validation_shared_seasonality_condition(self, ts_short, backend):
        df = ts_short.copy()
        df["is_active"] = np.arange(len(df)) // 7 % 2 == 0
        m = Prophet(stan_backend=backend, uncertainty_samples=0)
        for name, period in [("conditional_weekly", 7), ("conditional_monthly", 30.5)]:
            m.add_seasonality(
                name=name, period=period, fourier_order=3, condition_name="is_active"
            )
        m.fit(df)
        cutoffs = [df["ds"].iloc[-15], df["ds"].iloc[-8]]
        horizon = pd.Timedelta("7 days")
        df_cv = diagnostics.cross_validation(m, horizon=horizon, cutoffs=cutoffs)

        assert set(df_cv["cutoff"]) == set(cutoffs)
        for cutoff in cutoffs:
            # A manual forecast already accepts a condition shared by multiple seasonalities.
            model = diagnostics.prophet_copy(m, cutoff)
            model.fit(df[df["ds"] <= cutoff])
            future = df[(df["ds"] > cutoff) & (df["ds"] <= cutoff + horizon)]
            expected = model.predict(future)
            actual = df_cv[df_cv["cutoff"] == cutoff]
            np.testing.assert_array_equal(actual["ds"], expected["ds"])
            np.testing.assert_allclose(actual["yhat"], expected["yhat"])
            np.testing.assert_array_equal(actual["y"], future["y"])
            model.stan_backend.cleanup()

    def test_cross_validation_metrics_with_regressor_predictor(self, backend):
        rng = np.random.default_rng(2024)
        n = 90
        reg = rng.normal(0, 0.5, n).cumsum()
        y = 0.6 * reg + rng.normal(0, 0.25, n)
        df = pd.DataFrame(
            {"ds": pd.date_range("2020-01-01", periods=n, freq="D"), "y": y, "reg": reg}
        )

        base = Prophet(uncertainty_samples=300, stan_backend=backend)
        base.add_regressor("reg")
        base.fit(df)
        cv_base = diagnostics.cross_validation(
            base, horizon="5 days", period="5 days", initial="40 days", disable_tqdm=True
        )
        metrics_base = diagnostics.performance_metrics(cv_base, metrics=["rmse", "mape"])

        pred = Prophet(uncertainty_samples=300, stan_backend=backend)
        pred.add_regressor("reg", regressor_predictor=True)
        pred.fit(df)
        cv_pred = diagnostics.cross_validation(
            pred, horizon="5 days", period="5 days", initial="40 days", disable_tqdm=True
        )
        metrics_pred = diagnostics.performance_metrics(cv_pred, metrics=["rmse", "mape"])

        assert metrics_pred["rmse"].values[-1] >= metrics_base["rmse"].values[-1] - 1e-8
        assert metrics_pred["mape"].values[-1] >= metrics_base["mape"].values[-1] - 1e-8

    def test_cross_validation_with_regressor_predictor(self, backend, monkeypatch):
        df = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=80, freq="D"),
                "y": np.linspace(0, 20, 80),
                "extra": np.linspace(5, 15, 80),
            }
        )
        m = Prophet(stan_backend=backend)
        m.add_regressor("extra", regressor_predictor=True)
        m.fit(df)

        regressor = df["extra"]
        calls = []
        original_predict = Prophet.predict

        def spy(self, df=None, vectorized=True):
            if getattr(self, "_regressor_name", None):
                calls.append(self._regressor_name)
                np.testing.assert_allclose(self.history["y"], regressor.iloc[:len(self.history)])
            return original_predict(self, df, vectorized)

        monkeypatch.setattr(Prophet, "predict", spy)

        diagnostics.cross_validation(
            m,
            horizon="5 days",
            period="5 days",
            initial="30 days",
            disable_tqdm=True,
        )
        assert any(call == "extra" for call in calls)

    def test_cross_validation_default_value_check(self, ts_short, backend):
        m = Prophet(stan_backend=backend)
        m.fit(ts_short)
        # Default value of initial should be equal to 3 * horizon
        df_cv1 = diagnostics.cross_validation(m, horizon="32 days", period="10 days")
        df_cv2 = diagnostics.cross_validation(
            m, horizon="32 days", period="10 days", initial="96 days"
        )
        assert ((df_cv1["y"] - df_cv2["y"]) ** 2).sum() == pytest.approx(0.0)
        assert ((df_cv1["yhat"] - df_cv2["yhat"]) ** 2).sum() == pytest.approx(0.0)

    @pytest.mark.parametrize("period", ["0 days", "-7 days"])
    def test_cross_validation_nonpositive_period_raises(self, period):
        """A non-positive period must not be accepted.

        Each pass of generate_cutoffs subtracts `period` from the cutoff, so
        anything but a positive value leaves it where it was: the loop makes no
        progress, appends a cutoff every iteration, and never returns.
        """
        m = make_cross_validation_model()

        with pytest.raises(ValueError, match="period must be positive"):
            diagnostics.cross_validation(m, horizon="2 days", period=period)

    def test_cross_validation_custom_cutoffs(self, ts_short, backend):
        m = Prophet(stan_backend=backend)
        m.fit(ts_short)
        # When specify a list of cutoffs
        #  the cutoff dates in df_cv are those specified
        df_cv1 = diagnostics.cross_validation(
            m,
            horizon="32 days",
            period="10 days",
            cutoffs=[pd.Timestamp("2012-07-31"), pd.Timestamp("2012-08-31")],
        )
        assert len(df_cv1["cutoff"].unique()) == 2

    def test_cross_validation_uncertainty_disabled(self, ts_short, backend):
        df = ts_short.copy()
        for uncertainty in [0, False]:
            m = Prophet(uncertainty_samples=uncertainty, stan_backend=backend)
            m.fit(df, algorithm="Newton")
            df_cv = diagnostics.cross_validation(
                m, horizon="4 days", period="4 days", initial="115 days"
            )
            expected_cols = ["ds", "yhat", "y", "cutoff"]
            assert all(col in expected_cols for col in df_cv.columns.tolist())
            df_p = diagnostics.performance_metrics(df_cv)
            assert "coverage" not in df_p.columns


class TestPerformanceMetrics:
    def test_performance_metrics(self, ts_short, backend):
        m = Prophet(stan_backend=backend)
        m.fit(ts_short)
        df_cv = diagnostics.cross_validation(
            m, horizon="4 days", period="10 days", initial="90 days"
        )
        # Aggregation level none
        df_none = diagnostics.performance_metrics(df_cv, rolling_window=-1)
        assert set(df_none.columns) == {
            "horizon",
            "coverage",
            "mae",
            "mape",
            "mdape",
            "mse",
            "rmse",
            "smape",
        }
        assert df_none.shape[0] == 16
        # Aggregation level 0
        df_0 = diagnostics.performance_metrics(df_cv, rolling_window=0)
        assert len(df_0) == 4
        assert len(df_0["horizon"].unique()) == 4
        # Aggregation level 0.2
        df_horizon = diagnostics.performance_metrics(df_cv, rolling_window=0.2)
        assert len(df_horizon) == 4
        assert len(df_horizon["horizon"].unique()) == 4
        # Aggregation level all
        df_all = diagnostics.performance_metrics(df_cv, rolling_window=1)
        assert df_all.shape[0] == 1
        for metric in ["mse", "mape", "mae", "coverage"]:
            assert df_all[metric].values[0] == pytest.approx(df_none[metric].mean())
        assert df_all["mdape"].values[0] == pytest.approx(df_none["mdape"].median())
        # Custom list of metrics
        df_horizon = diagnostics.performance_metrics(
            df_cv,
            metrics=["coverage", "mse", "mase"],
        )
        assert set(df_horizon.columns) == {"coverage", "mse", "mase","horizon"}
        # Skip MAPE
        df_cv.loc[0, "y"] = 0.0
        df_horizon = diagnostics.performance_metrics(
            df_cv,
            metrics=["coverage", "mape"],
        )
        assert set(df_horizon.columns) == {"coverage", "horizon"}
        # Handle zero y and yhat
        df_cv["y"] = 0.0
        df_cv["yhat"] = 0.0
        df_horizon = diagnostics.performance_metrics(
            df_cv,
        )
        assert set(df_horizon.columns) == {"coverage", "horizon", "mae", "mdape", "mse", "rmse", "smape"}
        df_horizon = diagnostics.performance_metrics(
            df_cv,
            metrics=["mape"],
        )
        assert df_horizon is None
        # List of metrics containing non-valid metrics
        with pytest.raises(ValueError):
            diagnostics.performance_metrics(
                df_cv,
                metrics=["mse", "error_metric"],
            )

    def test_performance_metrics_does_not_modify_metrics(self):
        df_cv = pd.DataFrame({
            "ds": pd.date_range("2020-01-02", periods=4),
            "cutoff": pd.Timestamp("2020-01-01"),
            "y": [0.0, 1.0, 2.0, 3.0],
            "yhat": [0.5, 1.5, 2.5, 3.5],
        })
        metrics = ["mae", "mape", "coverage"]
        diagnostics.performance_metrics(df_cv, metrics=metrics)
        assert metrics == ["mae", "mape", "coverage"]

    def test_rolling_mean(self):
        x = np.arange(10)
        h = np.arange(10)
        df = diagnostics.rolling_mean_by_h(x=x, h=h, w=1, name="x")
        assert np.array_equal(x, df["x"].values)
        assert np.array_equal(h, df["horizon"].values)

        df = diagnostics.rolling_mean_by_h(x, h, w=4, name="x")
        assert np.allclose(x[3:] - 1.5, df["x"].values)
        assert np.array_equal(np.arange(3, 10), df["horizon"].values)

        h = np.array([1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0, 7.0, 7.0])
        x_true = np.array([1.0, 5.0, 22.0 / 3])
        h_true = np.array([3.0, 4.0, 7.0])
        df = diagnostics.rolling_mean_by_h(x, h, w=3, name="x")
        assert np.allclose(x_true, df["x"].values)
        assert np.array_equal(h_true, df["horizon"].values)

        df = diagnostics.rolling_mean_by_h(x, h, w=10, name="x")
        assert np.allclose(np.array([7.0]), df["horizon"].values)
        assert np.allclose(np.array([4.5]), df["x"].values)

    def test_rolling_median(self):
        x = np.arange(10)
        h = np.arange(10)
        df = diagnostics.rolling_median_by_h(x=x, h=h, w=1, name="x")
        assert np.array_equal(x, df["x"].values)
        assert np.array_equal(h, df["horizon"].values)

        df = diagnostics.rolling_median_by_h(x, h, w=4, name="x")
        x_true = x[3:] - 1.5
        assert np.allclose(x_true, df["x"].values)
        assert np.array_equal(np.arange(3, 10), df["horizon"].values)

        h = np.array([1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0, 7.0, 7.0])
        x_true = np.array([1.0, 5.0, 8.0])
        h_true = np.array([3.0, 4.0, 7.0])
        df = diagnostics.rolling_median_by_h(x, h, w=3, name="x")
        assert np.allclose(x_true, df["x"].values)
        assert np.array_equal(h_true, df["horizon"].values)

        df = diagnostics.rolling_median_by_h(x, h, w=10, name="x")
        assert np.allclose(np.array([7.0]), df["horizon"].values)
        assert np.allclose(np.array([4.5]), df["x"].values)


class TestProphetCopy:
    @pytest.fixture(scope="class")
    @staticmethod
    def data(daily_univariate_ts):
        df = daily_univariate_ts.copy()
        df["cap"] = 200.0
        df["binary_feature"] = [0] * 255 + [1] * 255
        return df

    def test_prophet_copy(self, data, backend):
        # These values are created except for its default values
        holiday = pd.DataFrame({"ds": pd.to_datetime(["2016-12-25"]), "holiday": ["x"]})
        products = itertools.product(
            ["linear", "logistic"],  # growth
            [None, pd.to_datetime(["2016-12-25"])],  # changepoints
            [3],  # n_changepoints
            [0.9],  # changepoint_range
            [True, False],  # yearly_seasonality
            [True, False],  # weekly_seasonality
            [True, False],  # daily_seasonality
            [None, holiday],  # holidays
            ["additive", "multiplicative"],  # seasonality_mode
            [1.1],  # seasonality_prior_scale
            [1.1],  # holidays_prior_scale
            [0.1],  # changepoint_prior_scale
            [100],  # mcmc_samples
            [0.9],  # interval_width
            [200],  # uncertainty_samples
        )
        # Values should be copied correctly
        for product in products:
            m1 = Prophet(*product, stan_backend=backend)
            m1.country_holidays = "US"
            m1.history = m1.setup_dataframe(data.copy(), initialize_scales=True)
            m1.set_auto_seasonalities()
            m2 = diagnostics.prophet_copy(m1)
            assert m1.growth == m2.growth
            assert m1.n_changepoints == m2.n_changepoints
            assert m1.changepoint_range == m2.changepoint_range
            if m1.changepoints is None:
                assert m1.changepoints == m2.changepoints
            else:
                assert m1.changepoints.equals(m2.changepoints)
            assert False == m2.yearly_seasonality
            assert False == m2.weekly_seasonality
            assert False == m2.daily_seasonality
            assert m1.yearly_seasonality == ("yearly" in m2.seasonalities)
            assert m1.weekly_seasonality == ("weekly" in m2.seasonalities)
            assert m1.daily_seasonality == ("daily" in m2.seasonalities)
            if m1.holidays is None:
                assert m1.holidays == m2.holidays
            else:
                assert (m1.holidays == m2.holidays).values.all()
            assert m1.country_holidays == m2.country_holidays
            assert m1.holidays_mode == m2.holidays_mode
            assert m1.seasonality_mode == m2.seasonality_mode
            assert m1.seasonality_prior_scale == m2.seasonality_prior_scale
            assert m1.changepoint_prior_scale == m2.changepoint_prior_scale
            assert m1.holidays_prior_scale == m2.holidays_prior_scale
            assert m1.mcmc_samples == m2.mcmc_samples
            assert m1.interval_width == m2.interval_width
            assert m1.uncertainty_samples == m2.uncertainty_samples

    def test_prophet_copy_scaling(self, data, backend):
        m1 = Prophet(scaling="minmax", stan_backend=backend)
        m1.history = m1.setup_dataframe(data.copy(), initialize_scales=True)
        m2 = diagnostics.prophet_copy(m1)
        assert m2.scaling == "minmax"

    def test_prophet_copy_fit_kwargs(self, data, backend):
        m1 = Prophet(stan_backend=backend)
        m1.history = m1.setup_dataframe(data.copy(), initialize_scales=True)
        m1.fit_kwargs = {"iter": 500, "algorithm": "Newton"}
        m2 = diagnostics.prophet_copy(m1)
        assert m2.fit_kwargs == {"iter": 500, "algorithm": "Newton"}
        m2.fit_kwargs["iter"] = 1000
        assert m1.fit_kwargs["iter"] == 500

    def test_prophet_copy_custom(self, data, backend):
        changepoints = pd.date_range("2012-06-15", "2012-09-15")
        cutoff = pd.Timestamp("2012-07-25")
        m1 = Prophet(changepoints=changepoints, stan_backend=backend)
        m1.add_seasonality("custom", 10, 5)
        m1.add_regressor("binary_feature")
        m1.fit(data)
        m2 = diagnostics.prophet_copy(m1, cutoff=cutoff)
        changepoints = changepoints[changepoints < cutoff]
        assert (changepoints == m2.changepoints).all()
        assert "custom" in m2.seasonalities
        assert "binary_feature" in m2.extra_regressors
