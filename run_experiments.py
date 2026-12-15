import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import DATA_DIR, build_dataset
from src.building_sim import Building2R2C
from src.forecasters import RC1R1CForecaster, RCModelParams
from src.ml_forecasters import (
    MLTemperatureForecaster,
    HybridResidualCorrector,
    OnlineResidualCorrector,
    add_ml_features,
    split_chronological,
)
from src.mpc_optimizer import MPCController
from simulate_baseline import simulate_thermostat

TABLES_DIR = DATA_DIR / "exp_tables"

# Recommended configuration (Experiment 4: savings saturate at N = 4-6 h)
HORIZON_H = 6
MARGIN_C = 0.35
WARMUP_H = 72  # cold start of the online corrector; comfort is also reported after it
MARGINS = (0.15, 0.25, 0.35, 0.45)


def simulate_mpc_scenario(
    base_df: pd.DataFrame,
    rc_params: RCModelParams,
    price_col: str,
    horizon: int = HORIZON_H,
    residual_series: np.ndarray | None = None,
    comfort_margin_c: float = MARGIN_C,
    backend: str = "auto",
    online: OnlineResidualCorrector | None = None,
) -> pd.DataFrame:
    """
    Run closed-loop MPC on the 2R2C building model for a given price series and horizon.
    residual_series: offline ML correction (fixed series); online: closed-loop corrector
    that learns only from this run's past steps. Pass at most one of them.
    """
    if residual_series is not None and online is not None:
        raise ValueError("Use either an offline residual_series or an online corrector, not both.")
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
    hour = pd.to_datetime(timestamps).dt.hour.to_numpy(dtype=float)
    sin_arr = np.sin(2.0 * np.pi * hour / 24.0)
    cos_arr = np.cos(2.0 * np.pi * hour / 24.0)
    work_f = work_arr.astype(float)
    if online is not None:
        online.reset(building.t_in)

    records = []
    for k in range(n_total):
        end = min(n_total, k + horizon)
        t_curr = building.t_in
        if online is not None:
            res_slice = online.predict_horizon(
                t_curr, t_out_arr[k:end], solar_arr[k:end], q_int_arr[k:end],
                sin_arr[k:end], cos_arr[k:end], work_f[k:end],
            )
        else:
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
        if online is not None:
            online.update(q_hvac_kw=state["q_hvac_kw"], t_meas_next_c=state["t_in_meas_c"])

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
                "residual_c": 0.0 if res_slice is None else float(res_slice[0]),
            }
        )
    return pd.DataFrame(records)


def comfort_deviation(df_log: pd.DataFrame) -> np.ndarray:
    """Hourly deviation (°C) of the true indoor temperature outside the comfort band."""
    t_in = df_log["t_in_true_c"].to_numpy(dtype=float)
    below = np.maximum(df_log["t_min_c"].to_numpy(dtype=float) - t_in, 0.0)
    above = np.maximum(t_in - df_log["t_max_c"].to_numpy(dtype=float), 0.0)
    return below + above


def summarize_controller(
    name: str, df_log: pd.DataFrame, cost_col: str, c_base: float, warmup_h: int = WARMUP_H
) -> dict:
    """Cost and comfort KPIs; comfort is also given for hours after the online corrector's cold start."""
    cost = float(df_log[cost_col].sum())
    kwh = float(df_log["p_el_kw"].sum())
    savings = (c_base - cost) / c_base * 100.0
    solve_ms = float(df_log["solve_time_ms"].mean()) if "solve_time_ms" in df_log.columns else 0.0
    dev = comfort_deviation(df_log)  # every degree outside the band counts
    viol = df_log["comfort_violation"].to_numpy(dtype=bool)  # hours more than 0.1 °C outside
    return {
        "Strategy": name,
        "Energy (kWh)": round(kwh, 1),
        "Cost (UAH)": round(cost, 2),
        "Savings (%)": round(savings, 2),
        "Peak Power (kW)": round(float(df_log["p_el_kw"].max()), 2),
        "Violations (h)": int(viol.sum()),
        "Discomfort (°C·h)": round(float(dev.sum()), 2),
        "Mean Deviation (°C)": round(float(dev[viol].mean()), 3) if viol.any() else 0.0,
        "Max Deviation (°C)": round(float(dev.max()), 3),
        f"Violations after {warmup_h}h (h)": int(viol[warmup_h:].sum()),
        f"Discomfort after {warmup_h}h (°C·h)": round(float(dev[warmup_h:].sum()), 2),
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


def make_fig7_mpc_dynamics(base_df: pd.DataFrame, mpc_rc_df: pd.DataFrame, mpc_hyb_df: pd.DataFrame, hyb_label: str = "MPC + Гібрид (онлайн RC+ML)") -> Path:
    sl = slice(96, 168)
    b = base_df.iloc[sl]
    m1 = mpc_rc_df.iloc[sl]
    m2 = mpc_hyb_df.iloc[sl]
    h = np.arange(len(b))

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.8), sharex=True, dpi=300)

    axes[0].step(h, m1["price_uah_kwh"], where="post", color="#B45309", linewidth=1.9, label="Ціна електроенергії (РДН + мережа)")
    axes[0].set_ylabel("Ціна (грн/кВт·год)")
    axes[0].set_title(f"MPC (1R1C та Гібрид RC+ML, N={HORIZON_H}год) проти Базового термостата (72 год)", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(h, b["t_in_true_c"], color="#64748B", linestyle="--", linewidth=1.5, label="Термостат")
    axes[1].plot(h, m1["t_in_true_c"], color="#1D4ED8", linewidth=1.7, label="MPC + 1R1C")
    axes[1].plot(h, m2["t_in_true_c"], color="#047857", linewidth=1.9, label=hyb_label)
    axes[1].fill_between(h, m1["t_min_c"], m1["t_max_c"], step="post", color="#10B981", alpha=0.10, label="Зона комфорту")
    axes[1].set_ylabel("Температура (°C)")
    axes[1].legend(loc="upper right", fontsize=8.5, ncol=2)
    axes[1].grid(True, alpha=0.3)

    axes[2].step(h, b["p_el_kw"], where="post", color="#64748B", linestyle="--", linewidth=1.5, label="Термостат")
    axes[2].bar(h, m2["p_el_kw"], color="#047857", alpha=0.65, width=0.8, label=hyb_label)
    axes[2].set_ylabel("Потужність (кВт)")
    axes[2].set_xlabel("Час моделювання, год (3 робочі дні)")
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


FIG9_STYLES = {
    "MPC + 1R1C": ("#1D4ED8", "o", "--"),
    "MPC + Hybrid (offline XGB)": ("#B45309", "^", ":"),
    "MPC + Hybrid (online Ridge)": ("#047857", "s", "-"),
    "MPC + Hybrid (online XGB)": ("#7C3AED", "D", "-."),
}


def make_fig9_margin_tradeoff(exp5_df: pd.DataFrame, out_name: str = "fig9_margin_tradeoff.png", title_suffix: str = "") -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    for name in [n for n in FIG9_STYLES if n in set(exp5_df["Strategy"])]:
        grp = exp5_df[exp5_df["Strategy"] == name].sort_values("Margin (°C)")
        color, marker, ls = FIG9_STYLES[name]
        axes[0].plot(grp["Discomfort (°C·h)"], grp["Savings (%)"], marker=marker, linestyle=ls, color=color, linewidth=1.8, label=name)
        for _, r in grp.iterrows():
            axes[0].annotate(f"{r['Margin (°C)']:.2f}", (r["Discomfort (°C·h)"], r["Savings (%)"]),
                             textcoords="offset points", xytext=(5, 5), fontsize=7.5, color=color)
        axes[1].plot(grp["Margin (°C)"], grp["Violations (h)"], marker=marker, linestyle=ls, color=color, linewidth=1.8, label=name)
    axes[0].set_xlabel("Discomfort (°C·h, whole period)")
    axes[0].set_ylabel("Cost savings (%)")
    axes[0].set_title(f"Savings vs. Discomfort{title_suffix} (labels: margin, °C)", fontsize=10.5, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Comfort margin (°C)")
    axes[1].set_ylabel("Comfort violations (h)")
    axes[1].set_title(f"Violations vs. Comfort Margin{title_suffix}", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    out = DATA_DIR / out_name
    plt.savefig(out)
    plt.close(fig)
    return out


S_RC = "MPC + 1R1C"
S_OFF = "MPC + Hybrid (offline XGB)"
S_ON = "MPC + Hybrid (online Ridge)"
S_ONX = "MPC + Hybrid (online XGB)"
STRATEGIES = (S_RC, S_OFF, S_ON, S_ONX)


def fit_forecasters(base_df: pd.DataFrame) -> dict:
    """Identify 1R1C and the offline residual corrector on the first 85% of the thermostat log."""
    feat_df = add_ml_features(base_df)
    train_df, val_df, test_df = split_chronological(feat_df)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    rc_model = RC1R1CForecaster()
    rc_params = rc_model.fit(train_val_df)
    res_corr = HybridResidualCorrector()
    res_corr.fit(train_val_df, rc_model.predict_one_step(train_val_df))
    return {
        "feat_df": feat_df,
        "train_val_df": train_val_df,
        "test_df": test_df,
        "rc_model": rc_model,
        "rc_params": rc_params,
        "res_offline": res_corr.predict_residuals(feat_df),
    }


def run_strategy(
    name: str,
    base_df: pd.DataFrame,
    models: dict,
    price_col: str = "price_final_uah_kwh",
    horizon: int = HORIZON_H,
    margin: float = MARGIN_C,
    backend: str = "auto",
) -> pd.DataFrame:
    """One closed-loop run of a named MPC strategy (same hyperparameters everywhere)."""
    kwargs = dict(horizon=horizon, comfort_margin_c=margin, backend=backend)
    if name == S_RC:
        return simulate_mpc_scenario(base_df, models["rc_params"], price_col, **kwargs)
    if name == S_OFF:
        return simulate_mpc_scenario(base_df, models["rc_params"], price_col, residual_series=models["res_offline"], **kwargs)
    if name in (S_ON, S_ONX):
        learner = "ridge" if name == S_ON else "xgb"
        online = OnlineResidualCorrector(models["rc_params"], learner=learner, warmup_h=WARMUP_H)
        return simulate_mpc_scenario(base_df, models["rc_params"], price_col, online=online, **kwargs)
    raise ValueError(f"Unknown strategy: {name}")


def margin_sweep(base_df: pd.DataFrame, models: dict, c_base: float, backend: str, cache: dict | None = None) -> pd.DataFrame:
    """All strategies at every comfort margin (fair comparison: same margin, horizon and data)."""
    cache = cache or {}
    rows = []
    for margin in MARGINS:
        for name in STRATEGIES:
            df_m = cache.get((name, margin))
            if df_m is None:
                df_m = run_strategy(name, base_df, models, margin=margin, backend=backend)
            row = summarize_controller(name, df_m, "cost_uah", c_base)
            row["Margin (°C)"] = margin
            rows.append(row)
    out = pd.DataFrame(rows)
    return out[["Strategy", "Margin (°C)"] + [c for c in out.columns if c not in ("Strategy", "Margin (°C)")]]


def main(backend: str = "auto") -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    base_path = DATA_DIR / "baseline_log.csv"
    prices_path = DATA_DIR / "rdn_prices_ua.csv"
    if not base_path.exists():
        raise FileNotFoundError("Missing `data/baseline_log.csv`. Run `python simulate_baseline.py` first.")

    base_df = pd.read_csv(base_path, parse_dates=["timestamp"])
    if "rdn_uah_kwh" not in base_df.columns:
        if prices_path.exists():
            pr = pd.read_csv(prices_path, parse_dates=["timestamp"])
            base_df = base_df.merge(pr[["timestamp", "rdn_uah_kwh"]], on="timestamp", how="left")
        else:
            base_df["rdn_uah_kwh"] = np.maximum(1.5, base_df["price_final_uah_kwh"] - 2.40)

    models = fit_forecasters(base_df)
    feat_df, train_val_df, test_df = models["feat_df"], models["train_val_df"], models["test_df"]
    rc_model, rc_params = models["rc_model"], models["rc_params"]

    # Experiment 1: Forecasting model accuracy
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

    # Experiment 2: Control strategies under DAM + grid pricing (same N and comfort margin for all)
    c_base_rdn = float(base_df["cost_rdn_uah"].sum())
    runs = {name: run_strategy(name, base_df, models, backend=backend) for name in (S_RC, S_OFF, S_ON)}
    mpc_rc_df, mpc_hyb_df = runs[S_RC], runs[S_ON]
    mpc_hyb_df.to_csv(DATA_DIR / "mpc_hybrid_log.csv", index=False)  # dashboard: recommended hybrid (online)
    mpc_rc_df.to_csv(DATA_DIR / "mpc_1r1c_log.csv", index=False)

    exp2_df = pd.DataFrame(
        [summarize_controller("Thermostat (baseline)", base_df, "cost_rdn_uah", c_base_rdn)]
        + [summarize_controller(f"{name} (N={HORIZON_H})", runs[name], "cost_uah", c_base_rdn) for name in (S_RC, S_OFF, S_ON)]
    )
    exp2_df.to_csv(TABLES_DIR / "exp2_controllers_rdn.csv", index=False)
    fig7 = make_fig7_mpc_dynamics(base_df, mpc_rc_df, mpc_hyb_df)

    # Experiment 3: Tariff scenarios (recommended controller: hybrid with online correction)
    c_base_flat = float(base_df["cost_flat_uah"].sum())
    c_base_wholesale = float((base_df["p_el_kw"] * base_df["rdn_uah_kwh"]).sum())
    mpc_flat_df = run_strategy(S_ON, base_df, models, price_col="price_flat_uah_kwh", backend=backend)
    mpc_wh_df = run_strategy(S_ON, base_df, models, price_col="rdn_uah_kwh", backend=backend)

    def tariff_row(label: str, c_base: float, df_m: pd.DataFrame) -> dict:
        c_mpc = float(df_m["cost_uah"].sum())
        return {
            "Tariff Scenario": label,
            "Baseline Cost (UAH)": round(c_base, 2),
            "MPC Cost (UAH)": round(c_mpc, 2),
            "Savings (%)": round((c_base - c_mpc) / c_base * 100.0, 2),
        }

    exp3_df = pd.DataFrame(
        [
            tariff_row("Flat Tariff", c_base_flat, mpc_flat_df),
            tariff_row("DAM + Grid (End-user)", c_base_rdn, mpc_hyb_df),
            tariff_row("Wholesale DAM (No grid fee)", c_base_wholesale, mpc_wh_df),
        ]
    )
    exp3_df.to_csv(TABLES_DIR / "exp3_tariff_scenarios.csv", index=False)

    # Experiment 4: Horizon sensitivity (recommended controller)
    h_rows = []
    for n_h in (1, 2, 3, 4, 6, 12, 24):
        df_h = mpc_hyb_df if n_h == HORIZON_H else run_strategy(S_ON, base_df, models, horizon=n_h, backend=backend)
        s_h = summarize_controller(f"N={n_h}", df_h, "cost_uah", c_base_rdn)
        h_rows.append(
            {
                "Horizon (h)": n_h,
                "MPC Cost (UAH)": s_h["Cost (UAH)"],
                "Savings (%)": s_h["Savings (%)"],
                "Violations (h)": s_h["Violations (h)"],
                "Discomfort (°C·h)": s_h["Discomfort (°C·h)"],
                f"Violations after {WARMUP_H}h (h)": s_h[f"Violations after {WARMUP_H}h (h)"],
                "Avg Solve (ms)": s_h["Avg Solve (ms)"],
            }
        )
    exp4_df = pd.DataFrame(h_rows)
    exp4_df.to_csv(TABLES_DIR / "exp4_horizon_sensitivity.csv", index=False)
    fig8 = make_fig8_economics_sensitivity(exp3_df, exp4_df)

    # Experiment 5: All strategies at the same comfort margins (fair comparison)
    cache = {(name, MARGIN_C): df for name, df in runs.items()}
    exp5_df = margin_sweep(base_df, models, c_base_rdn, backend, cache)
    exp5_df.to_csv(TABLES_DIR / "exp5_margin_tradeoff.csv", index=False)
    fig9 = make_fig9_margin_tradeoff(exp5_df)

    # Console summary
    pd.set_option("display.width", 250)
    for title, df_t in (
        ("Experiment 1: Forecasting Model Accuracy", exp1_df),
        (f"Experiment 2: Control Strategies (DAM + Grid, 30d, N={HORIZON_H}h, margin {MARGIN_C} °C)", exp2_df),
        ("Experiment 3: Tariff Scenarios (hybrid, online correction)", exp3_df),
        ("Experiment 4: Horizon Sensitivity (hybrid, online correction)", exp4_df),
        ("Experiment 5: Comfort Margin Trade-off (all strategies, same margins)", exp5_df),
    ):
        print(f"\n--- {title} ---")
        print(df_t.to_string(index=False))

    # Payback estimate (10 zones x 500 m², 8 active HVAC months/year), recommended controller
    monthly_saving = c_base_rdn - float(mpc_hyb_df["cost_uah"].sum())
    annual_saving_bc = monthly_saving * 10.0 * 8.0
    capex_k = 180_000.0
    t_payback = capex_k / annual_saving_bc if annual_saving_bc > 0 else float("inf")

    print("\n--- Payback Estimate ---")
    print(f"Monthly savings (1 zone, 500 m²):    {monthly_saving:,.2f} UAH/mo")
    print(f"Annual savings (5,000 m², 8 mo/yr):  {annual_saving_bc:,.2f} UAH/yr")
    print(f"Payback period (CAPEX {capex_k:,.0f} UAH): {t_payback:.2f} yr")

    print("\nSaved figures (300 DPI):")
    for f in (fig6, fig7, fig8, fig9):
        print(f"  {f}")
    print(f"Saved CSV tables: {TABLES_DIR}")


def validate_period(start_date: str, days: int = 30, backend: str = "auto", allow_offline: bool = False) -> pd.DataFrame | None:
    """
    Experiment 6: the same pipeline and the same fixed hyperparameters on another period
    (no tuning). Needs real weather (Open-Meteo) and official prices (rdn_custom.csv) for it.
    Nothing from the main period is reused or overwritten.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ds, sources = build_dataset(start_date=start_date, days=days, use_api=True)
    print(f"\n=== Validation period {start_date} (+{days} d): weather = {sources['weather']}, prices = {sources['prices']} ===")
    if not allow_offline and (sources["weather"] != "open-meteo" or sources["prices"] != "rdn_custom"):
        print("Skipped: validation needs Open-Meteo weather and official prices from rdn_custom.csv for this period.")
        return None

    base_df = simulate_thermostat(ds)
    base_df["rdn_uah_kwh"] = ds["rdn_uah_kwh"].to_numpy()
    c_base = float(base_df["cost_rdn_uah"].sum())
    models = fit_forecasters(base_df)

    rows = [summarize_controller("Thermostat (baseline)", base_df, "cost_rdn_uah", c_base) | {"Margin (°C)": None}]
    sweep = margin_sweep(base_df, models, c_base, backend)
    out = pd.concat([pd.DataFrame(rows)[sweep.columns], sweep], ignore_index=True)
    out.insert(0, "Period", f"{start_date} +{days}d")
    tag = start_date.replace("-", "")
    out.to_csv(TABLES_DIR / f"exp6_validation_{tag}.csv", index=False)
    fig = make_fig9_margin_tradeoff(sweep, out_name=f"fig10_validation_{tag}.png", title_suffix=f" ({start_date})")

    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    print(f"Saved: {TABLES_DIR / f'exp6_validation_{tag}.csv'} and {fig}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the HVAC MPC experiments and generate plots/tables.")
    parser.add_argument("--backend", choices=["auto", "cvxpy", "scipy"], default="auto")
    parser.add_argument(
        "--validate", nargs="+", metavar="YYYY-MM-DD",
        help="Experiment 6 only: rerun the comparison on other 30-day periods, e.g. --validate 2026-11-01",
    )
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--allow-offline", action="store_true", help="Validate even with cached/synthetic weather (debug only)")
    args = parser.parse_args()
    if args.validate:
        for start in args.validate:
            validate_period(start, days=args.days, backend=args.backend, allow_offline=args.allow_offline)
    else:
        main(backend=args.backend)
