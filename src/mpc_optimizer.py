import time
import numpy as np
from scipy.optimize import linprog

from src.forecasters import RCModelParams
from src.baseline_ctrl import ThermostatController

try:
    import cvxpy as cp
except ImportError:
    cp = None


class MPCController:
    """
    Receding-horizon economic MPC for HVAC power optimization.

    Minimizes electricity cost plus soft comfort-bound slack penalties subject to:
        T[k+1] = a * T[k] + b * (COP[k] * P[k]) + d * T_out[k] + e * Q_int[k] + r[k]
    where r[k] is an optional ML residual correction (0 for pure 1R1C MPC).
    """

    def __init__(
        self,
        rc_params: RCModelParams,
        horizon: int = 24,
        p_el_max_kw: float = 12.0,
        slack_penalty: float = 500.0,
        comfort_margin_c: float = 0.25,
        backend: str = "auto",
    ) -> None:
        self.rc = rc_params
        self.horizon = int(horizon)
        self.p_el_max_kw = float(p_el_max_kw)
        self.slack_penalty = float(slack_penalty)
        self.comfort_margin_c = float(comfort_margin_c)
        self.fallback = ThermostatController(p_el_max_kw=p_el_max_kw)

        if backend == "auto":
            self.backend = "cvxpy" if cp is not None else "scipy"
        else:
            self.backend = backend

    def _solve_cvxpy(
        self,
        t_init: float,
        prices: np.ndarray,
        t_out: np.ndarray,
        q_int: np.ndarray,
        cop: np.ndarray,
        t_min: np.ndarray,
        t_max: np.ndarray,
        residual: np.ndarray,
    ) -> float:
        n = len(prices)
        p_var = cp.Variable(n, nonneg=True)
        t_var = cp.Variable(n + 1)
        s_low = cp.Variable(n, nonneg=True)
        s_high = cp.Variable(n, nonneg=True)

        constraints = [t_var[0] == t_init]
        for k in range(n):
            q_hvac_k = cop[k] * p_var[k]
            constraints.append(
                t_var[k + 1]
                == self.rc.a * t_var[k]
                + self.rc.b * q_hvac_k
                + self.rc.d * t_out[k]
                + self.rc.e * q_int[k]
                + residual[k]
            )
            constraints.append(t_var[k + 1] >= t_min[k] - s_low[k])
            constraints.append(t_var[k + 1] <= t_max[k] + s_high[k])
            constraints.append(p_var[k] <= self.p_el_max_kw)

        objective = cp.Minimize(
            cp.sum(cp.multiply(prices, p_var)) * self.rc.dt_hours
            + self.slack_penalty * cp.sum(s_low + s_high)
        )
        prob = cp.Problem(objective, constraints)
        prob.solve(warm_start=True)

        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or p_var.value is None:
            raise RuntimeError(f"CVXPY solver failed: {prob.status}")

        return float(np.clip(p_var.value[0], 0.0, self.p_el_max_kw))

    def _solve_scipy(
        self,
        t_init: float,
        prices: np.ndarray,
        t_out: np.ndarray,
        q_int: np.ndarray,
        cop: np.ndarray,
        t_min: np.ndarray,
        t_max: np.ndarray,
        residual: np.ndarray,
    ) -> float:
        """Equivalent LP formulation solved with SciPy HiGHS."""
        n = len(prices)
        c = np.concatenate(
            [
                prices * self.rc.dt_hours,
                np.zeros(n),
                np.full(n, self.slack_penalty),
                np.full(n, self.slack_penalty),
            ]
        )

        a_eq = np.zeros((n, 4 * n))
        b_eq = np.zeros(n)
        for k in range(n):
            a_eq[k, n + k] = 1.0
            a_eq[k, k] = -self.rc.b * cop[k]
            if k > 0:
                a_eq[k, n + k - 1] = -self.rc.a
                b_eq[k] = self.rc.d * t_out[k] + self.rc.e * q_int[k] + residual[k]
            else:
                b_eq[k] = self.rc.a * t_init + self.rc.d * t_out[k] + self.rc.e * q_int[k] + residual[k]

        a_ub = np.zeros((2 * n, 4 * n))
        b_ub = np.zeros(2 * n)
        for k in range(n):
            a_ub[k, n + k] = -1.0
            a_ub[k, 2 * n + k] = -1.0
            b_ub[k] = -t_min[k]

            a_ub[n + k, n + k] = 1.0
            a_ub[n + k, 3 * n + k] = -1.0
            b_ub[n + k] = t_max[k]

        bounds = (
            [(0.0, self.p_el_max_kw)] * n
            + [(None, None)] * n
            + [(0.0, None)] * (2 * n)
        )

        res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            raise RuntimeError(f"HiGHS solver failed: {res.message}")

        return float(np.clip(res.x[0], 0.0, self.p_el_max_kw))

    def compute_action(
        self,
        t_init: float,
        prices: np.ndarray,
        t_out: np.ndarray,
        q_int: np.ndarray,
        cop: np.ndarray,
        t_min: np.ndarray,
        t_max: np.ndarray,
        is_work_hour_now: bool,
        residual_bias: np.ndarray | None = None,
    ) -> tuple[float, float, bool]:
        """Compute the first optimal electrical power command (kW), solve time (ms), and fallback flag."""
        t_min_safe = t_min + self.comfort_margin_c
        t_max_safe = t_max - self.comfort_margin_c
        res_vec = np.zeros(len(prices), dtype=float) if residual_bias is None else residual_bias

        t0 = time.perf_counter()
        try:
            if self.backend == "cvxpy" and cp is not None:
                p_cmd = self._solve_cvxpy(t_init, prices, t_out, q_int, cop, t_min_safe, t_max_safe, res_vec)
            else:
                p_cmd = self._solve_scipy(t_init, prices, t_out, q_int, cop, t_min_safe, t_max_safe, res_vec)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return round(p_cmd, 3), round(dt_ms, 2), False
        except Exception:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            p_fb = self.fallback.compute_power_kw(t_init, is_work_hour_now)
            return round(p_fb, 3), round(dt_ms, 2), True