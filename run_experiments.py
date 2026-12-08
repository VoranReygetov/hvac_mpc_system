import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import DATA_DIR
from src.building_sim import Building2R2C
from src.forecasters import RC1R1CForecaster, RCModelParams
from src.ml_forecasters import (
    MLTemperatureForecaster,
    HybridResidualCorrector,
    add_ml_features,
    split_chronological,
)
from src.mpc_optimizer import MPCController

TABLES_DIR = DATA_DIR / "exp_tables"


def simulate_mpc_scenario(
    base_df: pd.DataFrame,
    rc_params: RCModelParams,
    price_col: str,
    horizon: int = 24,
    residual_series: np.ndarray | None = None,
    comfort_margin_c: float = 0.25,
    backend: str = "auto",
) -> pd.DataFrame:
    """Run closed-loop MPC on the 2R2C building model for a given price series and horizon."""
    building = Building2R2C(t_in_init=20.0, t_wall_init=19.0, seed=42)
    mpc = MPCController(
        rc_params=rc_params,
        horizon=horizon,
        p_el_max_kw=building.p.p_el_max_kw,
        comfort_margin_c=comfort_margin_c,
        backend=backend,
    )

    n_total = len(base_df)
    prices_arr = base_df[price_col].to_numpy(dtype=float)
    t_out_arr = base_df["t_out_c"].to_numpy(dtype=float)
    q_int_arr = base_df["q_int_kw"].to_numpy(dtype=float)
    cop_arr = base_df["cop"].to_numpy(dtype=float)
    t_min_arr = base_df["t_min_c"].to_numpy(dtype=float)
    t_max_arr = base_df["t_max_c"].to_numpy(dtype=float)
    work_arr = base_df["is_work_hour"].to_numpy(dtype=bool)
    solar_arr = base_df["solar_wm2"].to_numpy(dtype=float)
    timestamps = base_df["timestamp"]

    records = []
    for k in range(n_total):
        end = min(n_total, k + horizon)
        t_curr = building.t_in
        res_slice = None if residual_series is None else residual_series[k:end]

        p_cmd, solve_ms, fb_used = mpc.compute_action(
            t_init=t_curr,
            prices=prices_arr[k:end],
            t_out=t_out_arr[k:end],
            q_int=q_int_arr[k:end],
            cop=cop_arr[k:end],
            t_min=t_min_arr[k:end],
            t_max=t_max_arr[k:end],
            is_work_hour_now=bool(work_arr[k]),
            residual_bias=res_slice,
        )

        state = building.step(
            p_el_kw=p_cmd,
            t_out_c=float(t_out_arr[k]),
            solar_wm2=float(solar_arr[k]),
            is_work_hour=bool(work_arr[k]),
        )

        cost = state["p_el_kw"] * prices_arr[k]
        viol = (state["t_in_true_c"] < t_min_arr[k] - 0.1) or (state["t_in_true_c"] > t_max_arr[k] + 0.1)
        records.append(
            {
                "timestamp": timestamps.iloc[k],
                "t_min_c": t_min_arr[k],
                "t_max_c": t_max_arr[k],
                "price_uah_kwh": prices_arr[k],
                **state,
                "cost_uah": round(cost, 3),
                "comfort_violation": viol,
                "solve_time_ms": solve_ms,
                "fallback_used": fb_used,
            }
        )
    return pd.DataFrame(records)


def summarize_controller(name: str, df_log: pd.DataFrame, cost_col: str, c_base: float) -> dict:
    cost = float(df_log[cost_col].sum())
    kwh = float(df_log["p_el_kw"].sum())
    savings = (c_base - cost) / c_base * 100.0
    solve_ms = float(df_log["solve_time_ms"].mean()) if "solve_time_ms" in df_log.columns else 0.0
    return {
        "Strategy": name,
        "Energy (kWh)": round(kwh, 1),
        "Cost (UAH)": round(cost, 2),
        "Savings (%)": round(savings, 2),
        "Peak Power (kW)": round(float(df_log["p_el_kw"].max()), 2),
        "Violations (h)": int(df_log["comfort_violation"].sum()),
        "Avg Solve (ms)": round(solve_ms, 2),
    }


def make_fig6_model_validation(
    test_df: pd.DataFrame,
    rc_pred: np.ndarray,
    xgb_pred: np.ndarray,
    ann_pred: np.ndarray,
    exp1_df: pd.DataFrame,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    n_plot = min(72, len(test_df))
    h = np.arange(n_plot)
    axes[0].plot(h, test_df["t_in_true_c"].iloc[:n_plot], color="#0F172A", linewidth=2.0, label="Actual (2R2C)")
    axes[0].plot(h, rc_pred[:n_plot], color="#1D4ED8", linestyle="--", linewidth=1.5, label="1R1C")
    axes[0].plot(h, xgb_pred[:n_plot], color="#047857", linestyle="-.", linewidth=1.5, label="XGBoost")
    axes[0].plot(h, ann_pred[:n_plot], color="#B45309", linestyle=":", linewidth=1.6, label="ANN (MLP)")
    axes[0].set_title("Test-Set Temperature Forecast (72h)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Test hour")
    axes[0].set_ylabel("Indoor temperature (°C)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    models = exp1_df["Model"].tolist()
    x = np.arange(len(models))
    w = 0.34
    b1 = axes[1].bar(x - w / 2, exp1_df["MAE 1h (°C)"], width=w, color="#1D4ED8", label="MAE (1h)")
    b2 = axes[1].bar(x + w / 2, exp1_df["RMSE 1h (°C)"], width=w, color="#047857", label="RMSE (1h)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=9)
    axes[1].set_ylabel("Forecast error (°C)")
    axes[1].set_title("1-Step Forecast Accuracy", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, axis="y", alpha=0.3)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    out = DATA_DIR / "fig6_model_validation.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def make_fig7_mpc_dynamics(base_df: pd.DataFrame, mpc_rc_df: pd.DataFrame, mpc_hyb_df: pd.DataFrame) -> Path:
    sl = slice(96, 168)
    b = base_df.iloc[sl]
    m1 = mpc_rc_df.iloc[sl]
    m2 = mpc_hyb_df.iloc[sl]
    h = np.arange(len(b))

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.8), sharex=True, dpi=300)

    axes[0].step(h, m1["price_uah_kwh"], where="post", color="#B45309", linewidth=1.9, label="Electricity price (DAM + grid)")
    axes[0].set_ylabel("Price (UAH/kWh)")
    axes[0].set_title("MPC (1R1C & Hybrid RC+ML) vs. Baseline Thermostat (72h)", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(h, b["t_in_true_c"], color="#64748B", linestyle="--", linewidth=1.5, label="Thermostat")
    axes[1].plot(h, m1["t_in_true_c"], color="#1D4ED8", linewidth=1.7, label="MPC + 1R1C")
    axes[1].plot(h, m2["t_in_true_c"], color="#047857", linewidth=1.9, label="MPC + Hybrid (RC+XGBoost)")
    axes[1].fill_between(h, m1["t_min_c"], m1["t_max_c"], step="post", color="#10B981", alpha=0.10, label="Comfort band")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].legend(loc="upper right", fontsize=8.5, ncol=2)
    axes[1].grid(True, alpha=0.3)

    axes[2].step(h, b["p_el_kw"], where="post", color="#64748B", linestyle="--", linewidth=1.5, label="Thermostat")
    axes[2].bar(h, m2["p_el_kw"], color="#047857", alpha=0.65, width=0.8, label="MPC + Hybrid (RC+XGBoost)")
    axes[2].set_ylabel("Power (kW)")
    axes[2].set_xlabel("Hours (3 weekdays)")
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out = DATA_DIR / "fig7_mpc_dynamics_72h.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def make_fig8_economics_sensitivity(exp3_df: pd.DataFrame, exp4_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    labels = [s.replace(" (", "\n(") for s in exp3_df["Tariff Scenario"].tolist()]
    vals = exp3_df["Savings (%)"].to_numpy()
    colors = ["#64748B", "#1D4ED8", "#047857"]
    bars = axes[0].bar(range(len(labels)), vals, color=colors[: len(labels)], width=0.55)
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=8.8)
    axes[0].set_ylabel("Cost savings (%)")
    axes[0].set_title("Impact of Tariff Structure on MPC Savings", fontsize=11, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)
    for bar in bars:
        v = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    horizons = exp4_df["Horizon (h)"].to_numpy()
    sav = exp4_df["Savings (%)"].to_numpy()
    ms = exp4_df["Avg Solve (ms)"].to_numpy()

    ax_left = axes[1]
    ax_right = ax_left.twinx()

    l1 = ax_left.plot(horizons, sav, marker="o", linewidth=2.2, color="#1D4ED8", label="Savings (%)")
    l2 = ax_right.plot(horizons, ms, marker="s", linestyle="--", linewidth=1.8, color="#B45309", label="Solve time (ms)")

    ax_left.set_xticks(horizons)
    ax_left.set_xlabel("Prediction horizon N (h)")
    ax_left.set_ylabel("Cost savings (%)", color="#1D4ED8")
    ax_right.set_ylabel("Avg solve time (ms)", color="#B45309")
    ax_left.set_title("Horizon Sensitivity", fontsize=11, fontweight="bold")
    ax_left.grid(True, alpha=0.3)

    lines = l1 + l2
    ax_left.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out = DATA_DIR / "fig8_economics_sensitivity.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def main(backend: str = "auto") -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    base_path = DATA_DIR / "baseline_log.csv"
    prices_path = DATA_DIR / "rdn_prices_ua.csv"
    if not base_path.exists():
        raise FileNotFoundError("Missing `data/baseline_log.csv`. Run `python simulate_baseline.py` first.")

    base_df = pd.read_csv(base_path, parse_dates=["timestamp"])
    if prices_path.exists() and "rdn_uah_kwh" not in base_df.columns:
        pr = pd.read_csv(prices_path, parse_dates=["timestamp"])
        base_df = base_df.merge(pr[["timestamp", "rdn_uah_kwh"]], on="timestamp", how="left")
    else:
        base_df["rdn_uah_kwh"] = np.maximum(1.5, base_df["price_final_uah_kwh"] - 2.40)

    feat_df = add_ml_features(base_df)
    train_df, val_df, test_df = split_chronological(feat_df)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    # Experiment 1: Forecasting model accuracy
    rc_model = RC1R1CForecaster()
    rc_params = rc_model.fit(train_val_df)
    rc_eval = rc_model.evaluate(test_df, rollout_horizon=24)
    rc_pred_test = rc_model.predict_one_step(test_df)
    rc_r2 = 1.0 - np.sum((rc_pred_test - test_df["t_in_true_c"].to_numpy()) ** 2) / np.sum(
        (test_df["t_in_true_c"].to_numpy() - test_df["t_in_true_c"].mean()) ** 2
    )

    xgb_model = MLTemperatureForecaster("xgboost")
    xgb_model.fit(train_val_df)
    xgb_eval = xgb_model.evaluate(test_df, rollout_horizon=24)
    xgb_pred_test = xgb_model.predict_one_step(test_df)

    ann_model = MLTemperatureForecaster("ann")
    ann_model.fit(train_val_df)
    ann_eval = ann_model.evaluate(test_df, rollout_horizon=24)
    ann_pred_test = ann_model.predict_one_step(test_df)

    exp1_df = pd.DataFrame(
        [
            {
                "Model": "1R1C",
                "MAE 1h (°C)": rc_eval["mae_1h_c"],
                "RMSE 1h (°C)": rc_eval["rmse_1h_c"],
                "R² (1h)": round(float(rc_r2), 4),
                "MAE 24h (°C)": rc_eval["mae_24h_c"],
                "RMSE 24h (°C)": rc_eval["rmse_24h_c"],
                "Train Time (s)": 0.01,
            },
            {
                "Model": "XGBoost",
                "MAE 1h (°C)": xgb_eval["mae_1h_c"],
                "RMSE 1h (°C)": xgb_eval["rmse_1h_c"],
                "R² (1h)": xgb_eval["r2_1h"],
                "MAE 24h (°C)": xgb_eval["mae_24h_c"],
                "RMSE 24h (°C)": xgb_eval["rmse_24h_c"],
                "Train Time (s)": xgb_eval["train_time_s"],
            },
            {
                "Model": "ANN (MLP)",
                "MAE 1h (°C)": ann_eval["mae_1h_c"],
                "RMSE 1h (°C)": ann_eval["rmse_1h_c"],
                "R² (1h)": ann_eval["r2_1h"],
                "MAE 24h (°C)": ann_eval["mae_24h_c"],
                "RMSE 24h (°C)": ann_eval["rmse_24h_c"],
                "Train Time (s)": ann_eval["train_time_s"],
            },
        ]
    )
    exp1_df.to_csv(TABLES_DIR / "exp1_models_accuracy.csv", index=False)
    fig6 = make_fig6_model_validation(test_df, rc_pred_test, xgb_pred_test, ann_pred_test, exp1_df)

    # Fit residual corrector for hybrid MPC
    rc_pred_tr = rc_model.predict_one_step(train_val_df)
    res_corr = HybridResidualCorrector()
    res_corr.fit(train_val_df, rc_pred_tr)
    res_all = res_corr.predict_residuals(feat_df)

    # Experiment 2: Control strategies under DAM + grid pricing
    c_base_rdn = float(base_df["cost_rdn_uah"].sum())
    mpc_rc_df = simulate_mpc_scenario(base_df, rc_params, "price_final_uah_kwh", horizon=24, residual_series=None, comfort_margin_c=0.25, backend=backend)
    mpc_hyb_df = simulate_mpc_scenario(base_df, rc_params, "price_final_uah_kwh", horizon=24, residual_series=res_all, comfort_margin_c=0.35, backend=backend)
    mpc_hyb_df.to_csv(DATA_DIR / "mpc_hybrid_log.csv", index=False)

    exp2_df = pd.DataFrame(
        [
            summarize_controller("Thermostat (baseline)", base_df, "cost_rdn_uah", c_base_rdn),
            summarize_controller("MPC + 1R1C (N=24)", mpc_rc_df, "cost_uah", c_base_rdn),
            summarize_controller("MPC + Hybrid RC+ML (N=24)", mpc_hyb_df, "cost_uah", c_base_rdn),
        ]
    )
    exp2_df.to_csv(TABLES_DIR / "exp2_controllers_rdn.csv", index=False)
    fig7 = make_fig7_mpc_dynamics(base_df, mpc_rc_df, mpc_hyb_df)

    # Experiment 3: Tariff scenarios
    c_base_flat = float(base_df["cost_flat_uah"].sum())
    c_base_wholesale = float((base_df["p_el_kw"] * base_df["rdn_uah_kwh"]).sum())

    mpc_flat_df = simulate_mpc_scenario(base_df, rc_params, "price_flat_uah_kwh", horizon=24, residual_series=res_all, comfort_margin_c=0.35, backend=backend)
    mpc_wh_df = simulate_mpc_scenario(base_df, rc_params, "rdn_uah_kwh", horizon=24, residual_series=res_all, comfort_margin_c=0.35, backend=backend)

    exp3_df = pd.DataFrame(
        [
            {
                "Tariff Scenario": "Flat Tariff",
                "Baseline Cost (UAH)": round(c_base_flat, 2),
                "MPC Cost (UAH)": round(float(mpc_flat_df["cost_uah"].sum()), 2),
                "Savings (%)": round((c_base_flat - float(mpc_flat_df["cost_uah"].sum())) / c_base_flat * 100.0, 2),
            },
            {
                "Tariff Scenario": "DAM + Grid (End-user)",
                "Baseline Cost (UAH)": round(c_base_rdn, 2),
                "MPC Cost (UAH)": round(float(mpc_hyb_df["cost_uah"].sum()), 2),
                "Savings (%)": round((c_base_rdn - float(mpc_hyb_df["cost_uah"].sum())) / c_base_rdn * 100.0, 2),
            },
            {
                "Tariff Scenario": "Wholesale DAM (No grid fee)",
                "Baseline Cost (UAH)": round(c_base_wholesale, 2),
                "MPC Cost (UAH)": round(float(mpc_wh_df["cost_uah"].sum()), 2),
                "Savings (%)": round((c_base_wholesale - float(mpc_wh_df["cost_uah"].sum())) / c_base_wholesale * 100.0, 2),
            },
        ]
    )
    exp3_df.to_csv(TABLES_DIR / "exp3_tariff_scenarios.csv", index=False)

    # Experiment 4: Horizon sensitivity (N = 6, 12, 24h)
    h_rows = []
    for n_h in (6, 12, 24):
        df_h = mpc_hyb_df if n_h == 24 else simulate_mpc_scenario(
            base_df, rc_params, "price_final_uah_kwh", horizon=n_h, residual_series=res_all, comfort_margin_c=0.35, backend=backend
        )
        cost_h = float(df_h["cost_uah"].sum())
        h_rows.append(
            {
                "Horizon (h)": n_h,
                "MPC Cost (UAH)": round(cost_h, 2),
                "Savings (%)": round((c_base_rdn - cost_h) / c_base_rdn * 100.0, 2),
                "Violations (h)": int(df_h["comfort_violation"].sum()),
                "Avg Solve (ms)": round(float(df_h["solve_time_ms"].mean()), 2),
            }
        )
    exp4_df = pd.DataFrame(h_rows)
    exp4_df.to_csv(TABLES_DIR / "exp4_horizon_sensitivity.csv", index=False)
    fig8 = make_fig8_economics_sensitivity(exp3_df, exp4_df)

    # Console summary
    print("\n--- Experiment 1: Forecasting Model Accuracy ---")
    print(exp1_df.to_string(index=False))

    print("\n--- Experiment 2: Control Strategies (DAM + Grid, 30d) ---")
    print(exp2_df.to_string(index=False))

    print("\n--- Experiment 3: Tariff Scenarios ---")
    print(exp3_df.to_string(index=False))

    print("\n--- Experiment 4: Horizon Sensitivity ---")
    print(exp4_df.to_string(index=False))

    # Payback estimate (10 zones x 500 m², 8 active HVAC months/year)
    monthly_saving = c_base_rdn - float(mpc_hyb_df["cost_uah"].sum())
    annual_saving_bc = monthly_saving * 10.0 * 8.0
    capex_k = 180_000.0
    t_payback = capex_k / annual_saving_bc if annual_saving_bc > 0 else float("inf")

    print("\n--- Payback Estimate ---")
    print(f"Monthly savings (1 zone, 500 m²):    {monthly_saving:,.2f} UAH/mo")
    print(f"Annual savings (5,000 m², 8 mo/yr):  {annual_saving_bc:,.2f} UAH/yr")
    print(f"Payback period (CAPEX {capex_k:,.0f} UAH): {t_payback:.2f} yr")

    print("\nSaved figures (300 DPI):")
    print(f"  {fig6}")
    print(f"  {fig7}")
    print(f"  {fig8}")
    print(f"Saved CSV tables: {TABLES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all 4 HVAC MPC experiments and generate plots/tables.")
    parser.add_argument("--backend", choices=["auto", "cvxpy", "scipy"], default="auto")
    args = parser.parse_args()
    main(backend=args.backend)