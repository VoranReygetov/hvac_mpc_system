import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import DATA_DIR
from src.building_sim import Building2R2C
from src.forecasters import RC1R1CForecaster
from src.mpc_optimizer import MPCController


def run_mpc_simulation(horizon: int = 24, backend: str = "auto") -> tuple[pd.DataFrame, pd.DataFrame]:
    base_path = DATA_DIR / "baseline_log.csv"
    if not base_path.exists():
        raise FileNotFoundError("Missing `data/baseline_log.csv`. Run `python simulate_baseline.py` first.")

    base_df = pd.read_csv(base_path, parse_dates=["timestamp"])

    # Chronological split: first 14 days (336h) for 1R1C identification, remainder for testing
    split_idx = 14 * 24
    train_df = base_df.iloc[:split_idx].reset_index(drop=True)
    test_df = base_df.iloc[split_idx:].reset_index(drop=True)

    forecaster = RC1R1CForecaster()
    rc_params = forecaster.fit(train_df)
    metrics = forecaster.evaluate(test_df, rollout_horizon=24)

    print("\n--- 1R1C Thermal Model Identification ---")
    print(f"a = {rc_params.a:.4f}, b = {rc_params.b:.4f}, d = {rc_params.d:.4f}, e = {rc_params.e:.4f}")
    print(f"Equivalent params: R = {rc_params.r_eq_kw:.3f} K/kW, C = {rc_params.c_eq_kwh:.2f} kWh/K")
    print(f"Test accuracy (1h):  MAE = {metrics['mae_1h_c']:.3f} °C, RMSE = {metrics['rmse_1h_c']:.3f} °C")
    print(f"Test accuracy (24h): MAE = {metrics['mae_24h_c']:.3f} °C, RMSE = {metrics['rmse_24h_c']:.3f} °C")

    # Closed-loop MPC simulation on the 2R2C plant
    building = Building2R2C(t_in_init=20.0, t_wall_init=19.0, seed=42)
    mpc = MPCController(
        rc_params=rc_params,
        horizon=horizon,
        p_el_max_kw=building.p.p_el_max_kw,
        backend=backend,
    )

    n_total = len(base_df)
    prices_arr = base_df["price_final_uah_kwh"].to_numpy(dtype=float)
    t_out_arr = base_df["t_out_c"].to_numpy(dtype=float)
    q_int_arr = base_df["q_int_kw"].to_numpy(dtype=float)
    cop_arr = base_df["cop"].to_numpy(dtype=float)
    t_min_arr = base_df["t_min_c"].to_numpy(dtype=float)
    t_max_arr = base_df["t_max_c"].to_numpy(dtype=float)
    work_arr = base_df["is_work_hour"].to_numpy(dtype=bool)
    solar_arr = base_df["solar_wm2"].to_numpy(dtype=float)
    price_flat_arr = base_df["price_flat_uah_kwh"].to_numpy(dtype=float)
    timestamps = base_df["timestamp"]

    records = []
    for k in range(n_total):
        end = min(n_total, k + horizon)
        t_curr = building.t_in
        p_cmd, solve_ms, fb_used = mpc.compute_action(
            t_init=t_curr,
            prices=prices_arr[k:end],
            t_out=t_out_arr[k:end],
            q_int=q_int_arr[k:end],
            cop=cop_arr[k:end],
            t_min=t_min_arr[k:end],
            t_max=t_max_arr[k:end],
            is_work_hour_now=bool(work_arr[k]),
        )

        state = building.step(
            p_el_kw=p_cmd,
            t_out_c=float(t_out_arr[k]),
            solar_wm2=float(solar_arr[k]),
            is_work_hour=bool(work_arr[k]),
        )

        cost_rdn = state["p_el_kw"] * prices_arr[k]
        cost_flat = state["p_el_kw"] * price_flat_arr[k]
        comfort_violation = (state["t_in_true_c"] < t_min_arr[k] - 0.1) or (
            state["t_in_true_c"] > t_max_arr[k] + 0.1
        )
        records.append(
            {
                "timestamp": timestamps.iloc[k],
                "t_out_c": t_out_arr[k],
                "is_work_hour": bool(work_arr[k]),
                "t_min_c": t_min_arr[k],
                "t_max_c": t_max_arr[k],
                "price_final_uah_kwh": prices_arr[k],
                "price_flat_uah_kwh": price_flat_arr[k],
                "t_in_prev_c": round(t_curr, 3),
                **state,
                "cost_rdn_uah": round(cost_rdn, 3),
                "cost_flat_uah": round(cost_flat, 3),
                "comfort_violation": comfort_violation,
                "solve_time_ms": solve_ms,
                "fallback_used": fb_used,
            }
        )

    mpc_df = pd.DataFrame(records)
    mpc_df.to_csv(DATA_DIR / "mpc_1r1c_log.csv", index=False)

    c_base = base_df["cost_rdn_uah"].sum()
    c_mpc = mpc_df["cost_rdn_uah"].sum()
    savings_pct = (c_base - c_mpc) / c_base * 100.0

    kwh_base = base_df["p_el_kw"].sum()
    kwh_mpc = mpc_df["p_el_kw"].sum()
    kwh_diff_pct = (kwh_base - kwh_mpc) / kwh_base * 100.0

    print(f"\n--- MPC-1R1C ({mpc.backend.upper()}, N={horizon}h) vs. Thermostat ---")
    print(f"Cost (DAM + grid):  Baseline = {c_base:,.2f} UAH | MPC = {c_mpc:,.2f} UAH | Savings = {savings_pct:.2f}%")
    print(f"Energy:             Baseline = {kwh_base:,.1f} kWh | MPC = {kwh_mpc:,.1f} kWh ({kwh_diff_pct:+.2f}%)")
    print(f"Peak power:         Baseline = {base_df['p_el_kw'].max():.2f} kW | MPC = {mpc_df['p_el_kw'].max():.2f} kW")
    print(f"Comfort violations: Baseline = {int(base_df['comfort_violation'].sum())} h | MPC = {int(mpc_df['comfort_violation'].sum())} h")
    print(f"Avg solve time:     {mpc_df['solve_time_ms'].mean():.2f} ms (fallbacks: {int(mpc_df['fallback_used'].sum())})")

    return base_df, mpc_df


def plot_comparison_72h(base_df: pd.DataFrame, mpc_df: pd.DataFrame) -> Path:
    # 3-day weekday window (hours 96..168)
    sl = slice(96, 168)
    b = base_df.iloc[sl]
    m = mpc_df.iloc[sl]
    hours = np.arange(len(b))

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), sharex=True, dpi=200)

    axes[0].step(hours, m["price_final_uah_kwh"], where="post", color="#B45309", linewidth=1.8, label="Electricity price (DAM + grid)")
    axes[0].set_ylabel("Price (UAH/kWh)")
    axes[0].set_title("MPC-1R1C vs. Baseline Thermostat (72h Window)")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hours, b["t_in_true_c"], color="#64748B", linestyle="--", linewidth=1.6, label="Thermostat")
    axes[1].plot(hours, m["t_in_true_c"], color="#1D4ED8", linewidth=2.0, label="MPC-1R1C")
    axes[1].fill_between(hours, m["t_min_c"], m["t_max_c"], step="post", color="#10B981", alpha=0.10, label="Comfort band")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].step(hours, b["p_el_kw"], where="post", color="#64748B", linestyle="--", linewidth=1.5, label="Thermostat")
    axes[2].bar(hours, m["p_el_kw"], color="#1D4ED8", alpha=0.65, width=0.8, label="MPC-1R1C")
    axes[2].set_ylabel("Power (kW)")
    axes[2].set_xlabel("Hours in 72h window")
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = DATA_DIR / "mpc_vs_baseline_72h.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Identify 1R1C model and run closed-loop MPC simulation.")
    parser.add_argument("--horizon", type=int, default=24, help="MPC prediction horizon (hours)")
    parser.add_argument("--backend", choices=["auto", "cvxpy", "scipy"], default="auto")
    args = parser.parse_args()

    base_log, mpc_log = run_mpc_simulation(horizon=args.horizon, backend=args.backend)
    chart_path = plot_comparison_72h(base_log, mpc_log)
    print(f"Saved log:   {DATA_DIR / 'mpc_1r1c_log.csv'}")
    print(f"Saved chart: {chart_path}")