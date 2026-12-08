from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass
class RCModelParams:
    a: float         # Autoregressive indoor temperature coefficient
    b: float         # HVAC thermal power coefficient (K/kW)
    d: float         # Outdoor temperature coefficient (d = 1 - a)
    e: float         # Internal heat gains coefficient (K/kW)
    r_eq_kw: float   # Equivalent thermal resistance R (K/kW)
    c_eq_kwh: float  # Equivalent thermal capacitance C (kWh/K)
    dt_hours: float = 1.0


class RC1R1CForecaster:
    """
    Discrete-time first-order 1R1C thermal model:
        T[k+1] = a * T[k] + b * Q_HVAC[k] + d * T_out[k] + e * Q_int[k]
    subject to steady-state energy balance d = 1 - a.
    """

    def __init__(self, params: RCModelParams | None = None) -> None:
        self.params = params

    def fit(self, df_train: pd.DataFrame) -> RCModelParams:
        """Identify (a, b, e) via bounded nonlinear least squares."""
        t_prev = df_train["t_in_prev_c"].to_numpy(dtype=float)
        t_next = df_train["t_in_meas_c"].to_numpy(dtype=float)
        t_out = df_train["t_out_c"].to_numpy(dtype=float)
        q_hvac = df_train["q_hvac_kw"].to_numpy(dtype=float)
        q_int = df_train["q_int_kw"].to_numpy(dtype=float)

        def residuals(theta: np.ndarray) -> np.ndarray:
            a, b, e = theta
            d = 1.0 - a
            t_pred = a * t_prev + b * q_hvac + d * t_out + e * q_int
            return t_pred - t_next

        res = least_squares(
            residuals,
            x0=np.array([0.90, 0.08, 0.08]),
            bounds=([0.50, 1e-4, 0.0], [0.995, 1.0, 1.0]),
        )
        a, b, e = [float(x) for x in res.x]
        d = 1.0 - a

        dt_h = 1.0
        c_eq_kwh = dt_h / b
        r_eq_kw = dt_h / (d * c_eq_kwh)

        self.params = RCModelParams(
            a=a,
            b=b,
            d=d,
            e=e,
            r_eq_kw=r_eq_kw,
            c_eq_kwh=c_eq_kwh,
            dt_hours=dt_h,
        )
        return self.params

    def predict_one_step(self, df: pd.DataFrame) -> np.ndarray:
        """One-step-ahead indoor temperature prediction."""
        assert self.params is not None, "Call fit() first."
        p = self.params
        return (
            p.a * df["t_in_prev_c"].to_numpy(dtype=float)
            + p.b * df["q_hvac_kw"].to_numpy(dtype=float)
            + p.d * df["t_out_c"].to_numpy(dtype=float)
            + p.e * df["q_int_kw"].to_numpy(dtype=float)
        )

    def predict_rollout(
        self,
        t_init: float,
        q_hvac_seq: np.ndarray,
        t_out_seq: np.ndarray,
        q_int_seq: np.ndarray,
    ) -> np.ndarray:
        """Multi-step open-loop rollout over a given horizon."""
        assert self.params is not None, "Call fit() first."
        p = self.params
        n = len(q_hvac_seq)
        t_pred = np.zeros(n, dtype=float)
        t_curr = float(t_init)
        for k in range(n):
            t_curr = p.a * t_curr + p.b * q_hvac_seq[k] + p.d * t_out_seq[k] + p.e * q_int_seq[k]
            t_pred[k] = t_curr
        return t_pred

    def evaluate(self, df_test: pd.DataFrame, rollout_horizon: int = 24) -> dict:
        """Compute 1-step and multi-step MAE/RMSE on the test set."""
        y_true = df_test["t_in_true_c"].to_numpy(dtype=float)
        y_pred_1 = self.predict_one_step(df_test)

        err_1 = y_pred_1 - y_true
        mae_1 = float(np.mean(np.abs(err_1)))
        rmse_1 = float(np.sqrt(np.mean(err_1**2)))

        t_prev_arr = df_test["t_in_prev_c"].to_numpy(dtype=float)
        q_hvac_arr = df_test["q_hvac_kw"].to_numpy(dtype=float)
        t_out_arr = df_test["t_out_c"].to_numpy(dtype=float)
        q_int_arr = df_test["q_int_kw"].to_numpy(dtype=float)

        roll_errs = []
        for start in range(0, len(df_test) - rollout_horizon, rollout_horizon):
            end = start + rollout_horizon
            preds = self.predict_rollout(
                t_init=t_prev_arr[start],
                q_hvac_seq=q_hvac_arr[start:end],
                t_out_seq=t_out_arr[start:end],
                q_int_seq=q_int_arr[start:end],
            )
            roll_errs.append(preds - y_true[start:end])

        if roll_errs:
            all_roll = np.concatenate(roll_errs)
            mae_h = float(np.mean(np.abs(all_roll)))
            rmse_h = float(np.sqrt(np.mean(all_roll**2)))
        else:
            mae_h, rmse_h = mae_1, rmse_1

        return {
            "mae_1h_c": round(mae_1, 4),
            "rmse_1h_c": round(rmse_1, 4),
            f"mae_{rollout_horizon}h_c": round(mae_h, 4),
            f"rmse_{rollout_horizon}h_c": round(rmse_h, 4),
        }