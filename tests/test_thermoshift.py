
from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.baseline_ctrl import ThermostatController
from src.building_sim import Building2R2C, BuildingParams
from src.data_loader import build_rdn_prices, fetch_kyiv_weather, prepare_dataset
from src.forecasters import RC1R1CForecaster, RCModelParams
from src.ml_forecasters import (
    HybridResidualCorrector,
    OnlineResidualCorrector,
    MLTemperatureForecaster,
    add_ml_features,
    split_chronological,
)
from src.mpc_optimizer import MPCController


# =====================================================================
# ТЕСТОВІ ДУБЛЕРИ (Dummy, Fake, Stub, Spy, Mock)
# =====================================================================

class DummyAuditContext:
    """Dummy-об'єкт: задовольняє сигнатуру виклику без впливу на логіку."""

    def __init__(self, trace_id: str = "dummy-000"):
        self.trace_id = trace_id


class FakeTelemetryStore:
    """Fake-об'єкт: легковагове in-memory сховище замість PostgreSQL/TimescaleDB."""

    def __init__(self):
        self._records: list[dict] = []

    def insert_reading(self, zone_id: str, ts: str, t_in: float, p_kw: float) -> None:
        self._records.append(
            {"zone_id": zone_id, "ts": ts, "t_in": float(t_in), "p_kw": float(p_kw)}
        )

    def get_latest(self, zone_id: str) -> dict | None:
        matched = [r for r in self._records if r["zone_id"] == zone_id]
        return matched[-1] if matched else None

    def count(self) -> int:
        return len(self._records)


class StubRCForecaster:
    """Stub-об'єкт: повертає детермінований прогноз для ізольованого тестування MPC."""

    def __init__(self, fixed_delta_c: float = 0.25):
        self.fixed_delta_c = fixed_delta_c

    def predict_one_step(self, t_in: float, *_args, **_kwargs) -> float:
        return float(t_in + self.fixed_delta_c)


class SpySafetyMonitor:
    """Spy-об'єкт: перехоплює та фіксує усі перевірки безпеки та активації fallback."""

    def __init__(self, p_max_kw: float = 12.0):
        self.p_max_kw = p_max_kw
        self.checks_count = 0
        self.fallback_triggers = 0
        self.events: list[dict] = []

    def validate_command(
        self,
        p_cmd_kw: float,
        solver_ok: bool,
        fallback_power_kw: float,
        audit_ctx: DummyAuditContext | None = None,
    ) -> float:
        self.checks_count += 1
        if (not solver_ok) or np.isnan(p_cmd_kw) or p_cmd_kw < 0.0 or p_cmd_kw > self.p_max_kw:
            self.fallback_triggers += 1
            safe_p = float(np.clip(fallback_power_kw, 0.0, self.p_max_kw))
            self.events.append(
                {"action": "FALLBACK", "requested": p_cmd_kw, "applied": safe_p}
            )
            return safe_p
        self.events.append(
            {"action": "OK", "requested": p_cmd_kw, "applied": float(p_cmd_kw)}
        )
        return float(p_cmd_kw)


def dispatch_control_step(
    zone_id: str,
    ts: str,
    t_in: float,
    p_cmd_kw: float,
    solver_ok: bool,
    fallback_kw: float,
    store: FakeTelemetryStore,
    safety: SpySafetyMonitor,
    bms_actuator,
    audit_ctx: DummyAuditContext,
) -> float:
    """Фасад такту керування для перевірки взаємодії компонентів через дублери."""
    safe_p = safety.validate_command(p_cmd_kw, solver_ok, fallback_kw, audit_ctx)
    bms_actuator.send_power_setpoint(zone_id=zone_id, power_kw=safe_p)
    store.insert_reading(zone_id=zone_id, ts=ts, t_in=t_in, p_kw=safe_p)
    return safe_p


# =====================================================================
# НАБІР МОДУЛЬНИХ ТЕСТІВ
# =====================================================================

class TestBuilding2R2C(unittest.TestCase):
    """Тести фізичного цифрового двійника 2R2C."""

    def test_heating_increases_indoor_temperature(self):
        b = Building2R2C(BuildingParams(noise_std_c=0.0))
        b.reset(t_in_init=19.0, t_wall_init=19.0)
        res = b.step(p_el_kw=10.0, t_out_c=0.0, solar_wm2=0.0, is_work_hour=True)
        self.assertGreater(res["t_in_true_c"], 19.0)
        self.assertEqual(res["p_el_kw"], 10.0)

    def test_power_clamped_to_equipment_bounds(self):
        b = Building2R2C(BuildingParams(p_el_max_kw=12.0, noise_std_c=0.0))
        b.reset()
        res_hi = b.step(p_el_kw=50.0, t_out_c=0.0, solar_wm2=0.0, is_work_hour=False)
        res_lo = b.step(p_el_kw=-5.0, t_out_c=0.0, solar_wm2=0.0, is_work_hour=False)
        self.assertEqual(res_hi["p_el_kw"], 12.0)
        self.assertEqual(res_lo["p_el_kw"], 0.0)

    def test_effective_cop_stays_within_physical_bounds(self):
        b = Building2R2C()
        self.assertGreaterEqual(b.effective_cop(-30.0), 1.6)
        self.assertLessEqual(b.effective_cop(25.0), 4.2)


class TestBaselineThermostat(unittest.TestCase):
    """Тести базового ПІ-термостатного контролера (RBC)."""

    def test_heats_when_below_setpoint(self):
        ctrl = ThermostatController(p_el_max_kw=12.0)
        ctrl.reset()
        p = ctrl.compute_power_kw(t_in_c=18.5, is_work_hour=True)
        self.assertGreater(p, 0.0)
        self.assertLessEqual(p, 12.0)

    def test_turns_off_when_above_setpoint(self):
        ctrl = ThermostatController(p_el_max_kw=12.0)
        ctrl.reset()
        p = ctrl.compute_power_kw(t_in_c=23.0, is_work_hour=True)
        self.assertLessEqual(p, 0.1)

    def test_night_setback_reduces_power(self):
        ctrl_day = ThermostatController(p_el_max_kw=12.0)
        ctrl_night = ThermostatController(p_el_max_kw=12.0)
        p_day = ctrl_day.compute_power_kw(t_in_c=19.5, is_work_hour=True)
        p_night = ctrl_night.compute_power_kw(t_in_c=19.5, is_work_hour=False)
        self.assertGreater(p_day, p_night)


class TestDataLoaderAndTariffs(unittest.TestCase):
    """Тести завантаження погодних рядів і формування тарифів РДН."""

    def test_synthetic_weather_length_and_columns(self):
        df = fetch_kyiv_weather(days=3, use_api=False)
        self.assertEqual(len(df), 72)
        for col in ("timestamp", "t_out_c", "solar_wm2"):
            self.assertIn(col, df.columns)

    def test_rdn_price_includes_network_surcharge(self):
        ts = pd.date_range("2026-01-15", periods=24, freq="h")
        df_net = build_rdn_prices(ts, network_surcharge_uah_kwh=2.40)
        df_raw = build_rdn_prices(ts, network_surcharge_uah_kwh=0.0)
        np.testing.assert_allclose(
            df_net["price_final_uah_kwh"].to_numpy() - df_raw["price_final_uah_kwh"].to_numpy(),
            2.40,
            atol=1e-6,
        )

    def test_prepare_dataset_offline_builds_complete_frame(self):
        df = prepare_dataset(use_api=False)
        self.assertEqual(len(df), 720)
        self.assertIn("price_final_uah_kwh", df.columns)
        self.assertIn("is_work_hour", df.columns)


class TestForecastersAndML(unittest.TestCase):
    """Тести ідентифікації 1R1C, ML-прогнозування та гібридного коректора."""

    @classmethod
    def setUpClass(cls):
        df_w = fetch_kyiv_weather(days=6, use_api=False)
        b = Building2R2C(BuildingParams(noise_std_c=0.02))
        b.reset(19.5, 19.0)
        rows = []
        t_prev = 19.5
        for _, r in df_w.iterrows():
            is_work = 8 <= r["timestamp"].hour < 18
            p_kw = 6.0 if is_work else 2.0
            st = b.step(p_kw, float(r["t_out_c"]), float(r["solar_wm2"]), is_work)
            rows.append(
                {
                    "timestamp": r["timestamp"],
                    "hour": r["timestamp"].hour,
                    "t_out_c": float(r["t_out_c"]),
                    "solar_wm2": float(r["solar_wm2"]),
                    "q_int_kw": st["q_int_kw"],
                    "is_work_hour": int(is_work),
                    "p_el_kw": st["p_el_kw"],
                    "cop": st["cop"],
                    "q_hvac_kw": st["q_hvac_kw"],
                    "t_in_prev_c": t_prev,
                    "t_in_meas_c": st["t_in_meas_c"],
                    "t_in_true_c": st["t_in_true_c"],
                    "t_in_next_c": st["t_in_meas_c"],
                }
            )
            t_prev = st["t_in_meas_c"]
        cls.df_sim = pd.DataFrame(rows)

    def test_rc1r1c_identification_and_evaluation(self):
        rc = RC1R1CForecaster()
        params = rc.fit(self.df_sim.iloc[:96])
        self.assertGreater(params.a, 0.5)
        self.assertLess(params.a, 1.0)
        self.assertGreater(params.r_eq_kw, 0.1)
        metrics = rc.evaluate(self.df_sim.iloc[96:], rollout_horizon=12)
        self.assertLess(metrics["mae_1h_c"], 1.0)

    def test_ml_features_and_chronological_split(self):
        df_feat = add_ml_features(self.df_sim)
        df_tr, df_val, df_te = split_chronological(df_feat)
        self.assertGreater(len(df_tr), 0)
        self.assertGreater(len(df_te), 0)
        self.assertLess(df_tr["timestamp"].max(), df_te["timestamp"].min())

    def test_ml_forecaster_and_hybrid_corrector(self):
        df_feat = add_ml_features(self.df_sim)
        df_tr, _, df_te = split_chronological(df_feat)
        rc = RC1R1CForecaster()
        rc.fit(df_tr)

        ml = MLTemperatureForecaster(model_type="ann")
        ml.fit(df_tr)
        m_ml = ml.evaluate(df_te, rollout_horizon=6)
        self.assertIn("mae_1h_c", m_ml)
        self.assertGreaterEqual(m_ml["mae_1h_c"], 0.0)

        rc_preds = rc.predict_one_step(df_tr)
        hyb = HybridResidualCorrector()
        hyb.fit(df_tr, rc_preds)
        res = hyb.predict_residuals(df_te.iloc[:6])
        self.assertEqual(len(res), 6)


class TestMPCOptimizerAndTestDoubles(unittest.TestCase):
    """Тести оптимізатора MPC та демонстрація 5 типів тестових дублерів."""

    def setUp(self):
        self.rc_params = RCModelParams(
            a=0.9154, b=0.1773, d=0.0846, e=0.0174,
            r_eq_kw=2.096, c_eq_kwh=5.64,
        )
        self.mpc = MPCController(
            rc_params=self.rc_params, horizon=6, p_el_max_kw=12.0,
        )

    def test_mpc_produces_bounded_optimal_power(self):
        n = 6
        p_cmd, solve_ms, fb = self.mpc.compute_action(
            t_init=20.0,
            prices=np.array([4.0, 4.0, 9.5, 9.5, 6.0, 5.0]),
            t_out=np.full(n, -2.0),
            q_int=np.full(n, 2.0),
            cop=np.full(n, 2.8),
            t_min=np.full(n, 20.0),
            t_max=np.full(n, 22.0),
            is_work_hour_now=True,
        )
        self.assertGreaterEqual(p_cmd, 0.0)
        self.assertLessEqual(p_cmd, 12.0)
        self.assertGreaterEqual(solve_ms, 0.0)
        self.assertFalse(fb)

    def test_mpc_shifts_load_before_price_spike(self):
        n = 6
        p_spike, _, _ = self.mpc.compute_action(
            t_init=20.5,
            prices=np.array([2.5, 2.5, 14.0, 14.0, 14.0, 14.0]),
            t_out=np.full(n, -5.0),
            q_int=np.zeros(n),
            cop=np.full(n, 2.6),
            t_min=np.full(n, 20.0),
            t_max=np.full(n, 22.0),
            is_work_hour_now=True,
        )
        p_flat, _, _ = self.mpc.compute_action(
            t_init=20.5,
            prices=np.full(n, 14.0),
            t_out=np.full(n, -5.0),
            q_int=np.zeros(n),
            cop=np.full(n, 2.6),
            t_min=np.full(n, 20.0),
            t_max=np.full(n, 22.0),
            is_work_hour_now=True,
        )
        self.assertGreaterEqual(p_spike, p_flat)

    def test_mpc_fallback_on_invalid_input(self):
        n = 6
        p_cmd, _, fb = self.mpc.compute_action(
            t_init=19.0,
            prices=np.full(n, np.nan),
            t_out=np.full(n, -5.0),
            q_int=np.zeros(n),
            cop=np.full(n, 2.6),
            t_min=np.full(n, 20.0),
            t_max=np.full(n, 22.0),
            is_work_hour_now=True,
        )
        self.assertTrue(fb)
        self.assertGreaterEqual(p_cmd, 0.0)
        self.assertLessEqual(p_cmd, 12.0)

    def test_online_corrector_is_causal_and_bounded(self):
        rc = RCModelParams(a=0.9154, b=0.1773, d=0.0846, e=0.0174, r_eq_kw=2.096, c_eq_kwh=5.64)
        oc = OnlineResidualCorrector(rc, learner="ridge", warmup_h=4, retrain_every_h=2)
        oc.reset(20.0)
        n = 3
        args = (np.full(n, -3.0), np.zeros(n), np.full(n, 2.0), np.zeros(n), np.ones(n), np.ones(n))
        for k in range(4):  # cold start: no correction, only telemetry is collected
            self.assertIsNone(oc.predict_horizon(20.0, *args))
            oc.update(q_hvac_kw=10.0, t_meas_next_c=20.3)
        self.assertEqual(len(oc.train_x), 4)
        res = oc.predict_horizon(20.0, *args)  # first refit uses only the 4 past steps
        self.assertEqual(oc.n_refits, 1)
        self.assertEqual(len(res), n)
        self.assertTrue(np.all(np.abs(res) <= oc.clip_c))

    def test_control_step_with_dummy_fake_stub_spy_and_mock(self):
        dummy_ctx = DummyAuditContext(trace_id="test-001")
        fake_store = FakeTelemetryStore()
        stub_fc = StubRCForecaster(fixed_delta_c=0.3)
        spy_safety = SpySafetyMonitor(p_max_kw=12.0)
        mock_bms = MagicMock()

        t_pred = stub_fc.predict_one_step(20.0)
        self.assertAlmostEqual(t_pred, 20.3)

        p_ok = dispatch_control_step(
            zone_id="Z1", ts="2026-01-15T10:00", t_in=20.0,
            p_cmd_kw=6.5, solver_ok=True, fallback_kw=4.0,
            store=fake_store, safety=spy_safety,
            bms_actuator=mock_bms, audit_ctx=dummy_ctx,
        )
        self.assertEqual(p_ok, 6.5)

        p_fb = dispatch_control_step(
            zone_id="Z1", ts="2026-01-15T11:00", t_in=19.4,
            p_cmd_kw=float("nan"), solver_ok=False, fallback_kw=10.0,
            store=fake_store, safety=spy_safety,
            bms_actuator=mock_bms, audit_ctx=dummy_ctx,
        )
        self.assertEqual(p_fb, 10.0)
        self.assertEqual(spy_safety.checks_count, 2)
        self.assertEqual(spy_safety.fallback_triggers, 1)
        self.assertEqual(fake_store.count(), 2)
        self.assertEqual(fake_store.get_latest("Z1")["p_kw"], 10.0)
        self.assertEqual(mock_bms.send_power_setpoint.call_count, 2)
        mock_bms.send_power_setpoint.assert_called_with(zone_id="Z1", power_kw=10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

