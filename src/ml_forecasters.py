import time
import numpy as np
import pandas as pd

try:
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


FEATURE_COLS = [
    "t_in_prev_c",
    "t_in_lag2_c",
    "t_out_c",
    "q_hvac_kw",
    "q_int_kw",
    "solar_wm2",
    "sin_hour",
    "cos_hour",
    "is_work_int",
]


class _NumpyRidgeFallback:
    """Minimal NumPy ridge regression fallback when sklearn/xgboost are unavailable."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.coef_ = None
        self.mean_ = None
        self.std_ = None

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.mean_ = x.mean(axis=0)
        self.std_ = np.where(x.std(axis=0) > 1e-8, x.std(axis=0), 1.0)
        xs = (x - self.mean_) / self.std_
        xb = np.hstack([np.ones((len(xs), 1)), xs])
        reg = np.eye(xb.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        self.coef_ = np.linalg.solve(xb.T @ xb + reg, xb.T @ y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        xs = (x - self.mean_) / self.std_
        xb = np.hstack([np.ones((len(xs), 1)), xs])
        return xb @ self.coef_


def add_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time features and a 2-hour indoor temperature lag."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    hour = ts.dt.hour.to_numpy(dtype=float)
    out["sin_hour"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["is_work_int"] = out["is_work_hour"].astype(float)
    out["t_in_lag2_c"] = out["t_in_prev_c"].shift(1).bfill()
    return out


def split_chronological(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological 70% train / 15% validation / 15% test split."""
    n = len(df)
    i1 = int(0.70 * n)
    i2 = int(0.85 * n)
    return (
        df.iloc[:i1].reset_index(drop=True),
        df.iloc[i1:i2].reset_index(drop=True),
        df.iloc[i2:].reset_index(drop=True),
    )


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


class MLTemperatureForecaster:
    """Indoor temperature forecaster supporting XGBoost and MLP (ANN)."""

    def __init__(self, model_type: str = "xgboost") -> None:
        self.model_type = model_type
        self.model = self._build_model(model_type)
        self.train_time_s = 0.0

    @staticmethod
    def _build_model(model_type: str):
        if model_type == "xgboost":
            if HAS_XGB:
                return XGBRegressor(
                    n_estimators=220,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=42,
                    n_jobs=1,
                )
            return _NumpyRidgeFallback(alpha=0.5)
        if model_type == "ann":
            if HAS_SKLEARN:
                return make_pipeline(
                    StandardScaler(),
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        activation="tanh",
                        solver="lbfgs",
                        alpha=0.5,
                        max_iter=1500,
                        random_state=42,
                    ),
                )
            return _NumpyRidgeFallback(alpha=2.0)
        raise ValueError(f"Unknown model type: {model_type}")

    def fit(self, df_train: pd.DataFrame, target_col: str = "t_in_meas_c") -> None:
        x_tr = df_train[FEATURE_COLS].to_numpy(dtype=float)
        # Predict temperature delta (T_{k+1} - T_k) for better multi-step rollout stability
        y_delta = df_train[target_col].to_numpy(dtype=float) - df_train["t_in_prev_c"].to_numpy(dtype=float)
        t0 = time.perf_counter()
        self.model.fit(x_tr, y_delta)
        self.train_time_s = round(time.perf_counter() - t0, 3)

    def predict_one_step(self, df: pd.DataFrame) -> np.ndarray:
        x = df[FEATURE_COLS].to_numpy(dtype=float)
        t_prev = df["t_in_prev_c"].to_numpy(dtype=float)
        return t_prev + np.asarray(self.model.predict(x), dtype=float)

    def predict_rollout_block(self, block: pd.DataFrame) -> np.ndarray:
        """Autoregressive multi-step rollout over a contiguous DataFrame block."""
        n = len(block)
        preds = np.zeros(n, dtype=float)
        t_prev = float(block["t_in_prev_c"].iloc[0])
        t_lag2 = float(block["t_in_lag2_c"].iloc[0])

        t_out = block["t_out_c"].to_numpy(dtype=float)
        q_hvac = block["q_hvac_kw"].to_numpy(dtype=float)
        q_int = block["q_int_kw"].to_numpy(dtype=float)
        solar = block["solar_wm2"].to_numpy(dtype=float)
        sin_h = block["sin_hour"].to_numpy(dtype=float)
        cos_h = block["cos_hour"].to_numpy(dtype=float)
        work_i = block["is_work_int"].to_numpy(dtype=float)

        for k in range(n):
            row_x = np.array(
                [[t_prev, t_lag2, t_out[k], q_hvac[k], q_int[k], solar[k], sin_h[k], cos_h[k], work_i[k]]]
            )
            delta_t = float(np.clip(self.model.predict(row_x)[0], -4.0, 4.0))
            t_next = float(np.clip(t_prev + delta_t, 5.0, 35.0))
            preds[k] = t_next
            t_lag2 = t_prev
            t_prev = t_next
        return preds

    def evaluate(self, df_test: pd.DataFrame, rollout_horizon: int = 24) -> dict:
        y_true = df_test["t_in_true_c"].to_numpy(dtype=float)
        y_pred_1 = self.predict_one_step(df_test)
        m1 = _regression_metrics(y_true, y_pred_1)

        roll_errs = []
        for start in range(0, len(df_test) - rollout_horizon, rollout_horizon):
            block = df_test.iloc[start : start + rollout_horizon]
            preds = self.predict_rollout_block(block)
            roll_errs.append(preds - block["t_in_true_c"].to_numpy(dtype=float))

        if roll_errs:
            all_err = np.concatenate(roll_errs)
            mae_h = round(float(np.mean(np.abs(all_err))), 4)
            rmse_h = round(float(np.sqrt(np.mean(all_err**2))), 4)
        else:
            mae_h, rmse_h = m1["mae"], m1["rmse"]

        return {
            "mae_1h_c": m1["mae"],
            "rmse_1h_c": m1["rmse"],
            "r2_1h": m1["r2"],
            f"mae_{rollout_horizon}h_c": mae_h,
            f"rmse_{rollout_horizon}h_c": rmse_h,
            "train_time_s": self.train_time_s,
        }


class HybridResidualCorrector:
    """Predicts 1R1C model residuals (T_meas - T_1R1C) from exogenous weather and time features."""

    RESIDUAL_COLS = ["t_out_c", "solar_wm2", "q_int_kw", "sin_hour", "cos_hour", "is_work_int"]

    def __init__(self) -> None:
        if HAS_XGB:
            self.model = XGBRegressor(
                n_estimators=120,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.85,
                random_state=42,
                n_jobs=1,
            )
        else:
            self.model = _NumpyRidgeFallback(alpha=5.0)

    def fit(self, df_train: pd.DataFrame, rc_pred_1step: np.ndarray) -> None:
        residuals = df_train["t_in_meas_c"].to_numpy(dtype=float) - rc_pred_1step
        x_tr = df_train[self.RESIDUAL_COLS].to_numpy(dtype=float)
        self.model.fit(x_tr, residuals)

    def predict_residuals(self, df_slice: pd.DataFrame) -> np.ndarray:
        x = df_slice[self.RESIDUAL_COLS].to_numpy(dtype=float)
        return np.clip(np.asarray(self.model.predict(x), dtype=float), -0.6, 0.6)


class OnlineResidualCorrector:
    """
    Strictly causal online residual corrector for the hybrid MPC (closed-loop learning).

    The 1R1C residual r = T_meas - T_1R1C is learned from the controller's OWN operating data:
    - hours 0..warmup_h-1: cold start, no correction (pure 1R1C MPC) while telemetry is collected;
    - from warmup_h, every retrain_every_h hours the model is refitted ONLY on past steps [0..k-1].
    Features: exogenous weather/time inputs plus thermal-memory lags (indoor temperature,
    HVAC heat history, exponentially smoothed residual). All lags are known at time k, so the
    correction does not depend on the decision variables and the MPC problem stays linear.
    Hyperparameters are fixed a priori and shared by all experiments and validation periods.
    """

    FEATURE_NAMES = [
        "t_out_c", "solar_wm2", "q_int_kw", "sin_hour", "cos_hour", "is_work_int",
        "t_in_now_c", "t_in_mean_6h_c", "q_hvac_lag1_kw", "q_hvac_mean_6h_kw", "q_hvac_mean_12h_kw", "resid_ema_c",
    ]

    def __init__(
        self,
        rc_params,
        learner: str = "ridge",
        warmup_h: int = 72,
        retrain_every_h: int = 24,
        ema_alpha: float = 0.35,
        horizon_decay: float = 0.75,
        clip_c: float = 0.6,
    ) -> None:
        self.rc = rc_params
        self.learner = learner
        self.warmup_h = int(warmup_h)
        self.retrain_every_h = int(retrain_every_h)
        self.ema_alpha = float(ema_alpha)
        self.horizon_decay = float(horizon_decay)
        self.clip_c = float(clip_c)
        self.reset(20.0)

    def _new_model(self):
        if self.learner == "xgb" and HAS_XGB:
            return XGBRegressor(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.85,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=1,
            )
        return _NumpyRidgeFallback(alpha=5.0)

    def reset(self, t_init_c: float) -> None:
        self.k = 0
        self.t_hist = [float(t_init_c)] * 12
        self.q_hist = [0.0] * 12
        self.resid_ema = 0.0
        self.train_x: list[list[float]] = []
        self.train_y: list[float] = []
        self.model = None
        self.n_refits = 0
        self._ctx: dict | None = None

    def predict_horizon(
        self,
        t_now_c: float,
        t_out: np.ndarray,
        solar: np.ndarray,
        q_int: np.ndarray,
        sin_h: np.ndarray,
        cos_h: np.ndarray,
        work_i: np.ndarray,
    ) -> np.ndarray | None:
        """Residual correction for the current horizon (None during the cold start)."""
        if self.k >= self.warmup_h and (self.k - self.warmup_h) % self.retrain_every_h == 0 and self.train_x:
            self.model = self._new_model()
            self.model.fit(np.asarray(self.train_x, dtype=float), np.asarray(self.train_y, dtype=float))
            self.n_refits += 1

        lags = [
            float(t_now_c),
            float(np.mean(self.t_hist[-6:])),
            float(self.q_hist[-1]),
            float(np.mean(self.q_hist[-6:])),
            float(np.mean(self.q_hist[-12:])),
        ]
        self._ctx = {
            "t_now": float(t_now_c),
            "t_out": float(t_out[0]),
            "q_int": float(q_int[0]),
            "row": [float(t_out[0]), float(solar[0]), float(q_int[0]), float(sin_h[0]), float(cos_h[0]), float(work_i[0])]
            + lags
            + [self.resid_ema],
        }
        if self.model is None:
            return None

        n = len(t_out)
        x_hor = np.column_stack(
            [t_out, solar, q_int, sin_h, cos_h, work_i]
            + [np.full(n, v) for v in lags]
            + [self.resid_ema * (self.horizon_decay ** np.arange(n))]
        )
        return np.clip(np.asarray(self.model.predict(x_hor), dtype=float), -self.clip_c, self.clip_c)

    def update(self, q_hvac_kw: float, t_meas_next_c: float) -> float:
        """Store the observed outcome of the step just applied; returns the 1R1C residual."""
        if self._ctx is None:
            raise RuntimeError("Call predict_horizon() before update().")
        c = self._ctx
        t_rc = self.rc.a * c["t_now"] + self.rc.b * float(q_hvac_kw) + self.rc.d * c["t_out"] + self.rc.e * c["q_int"]
        resid = float(t_meas_next_c) - t_rc
        self.train_x.append(c["row"])
        self.train_y.append(resid)
        self.resid_ema = self.ema_alpha * resid + (1.0 - self.ema_alpha) * self.resid_ema
        self.t_hist.append(float(t_meas_next_c))
        self.q_hist.append(float(q_hvac_kw))
        self.k += 1
        self._ctx = None
        return resid
