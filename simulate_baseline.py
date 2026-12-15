import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import DATA_DIR, prepare_dataset
from src.building_sim import Building2R2C
from src.baseline_ctrl import ThermostatController


def simulate_thermostat(df: pd.DataFrame) -> pd.DataFrame:
    """Closed-loop baseline: scheduled PI thermostat on the 2R2C building for a prepared dataset."""
    building = Building2R2C(t_in_init=20.0, t_wall_init=19.0, seed=42)
    controller = ThermostatController()

    records = []
    for row in df.itertuples(index=False):
        t_curr = building.t_in
        p_cmd = controller.compute_power_kw(t_curr, bool(row.is_work_hour))
        state = building.step(
            p_el_kw=p_cmd,
            t_out_c=row.t_out_c,
            solar_wm2=row.solar_wm2,
            is_work_hour=bool(row.is_work_hour),
        )
        cost_rdn = state["p_el_kw"] * row.price_final_uah_kwh
        cost_flat = state["p_el_kw"] * row.price_flat_uah_kwh
        comfort_violation = (state["t_in_true_c"] < row.t_min_c - 0.1) or (
            state["t_in_true_c"] > row.t_max_c + 0.1
        )
        records.append(
            {
                "timestamp": row.timestamp,
                "t_out_c": row.t_out_c,
                "solar_wm2": row.solar_wm2,
                "is_work_hour": row.is_work_hour,
                "t_min_c": row.t_min_c,
                "t_max_c": row.t_max_c,
                "price_final_uah_kwh": row.price_final_uah_kwh,
                "price_flat_uah_kwh": row.price_flat_uah_kwh,
                "t_in_prev_c": round(t_curr, 3),
                **state,
                "cost_rdn_uah": round(cost_rdn, 3),
                "cost_flat_uah": round(cost_flat, 3),
                "comfort_violation": comfort_violation,
            }
        )

    return pd.DataFrame(records)


def run_baseline(use_api: bool = True) -> pd.DataFrame:
    log_df = simulate_thermostat(prepare_dataset(use_api=use_api))
    log_path = DATA_DIR / "baseline_log.csv"
    log_df.to_csv(log_path, index=False)
    return log_df


def print_summary(log_df: pd.DataFrame) -> None:
    total_kwh = log_df["p_el_kw"].sum()
    cost_rdn = log_df["cost_rdn_uah"].sum()
    cost_flat = log_df["cost_flat_uah"].sum()
    peak_kw = log_df["p_el_kw"].max()
    viol_hours = int(log_df["comfort_violation"].sum())
    avg_work_t = log_df.loc[log_df["is_work_hour"], "t_in_true_c"].mean()

    print("\n--- Baseline Thermostat Simulation (30d / 720h) ---")
    print(f"Total energy:         {total_kwh:,.1f} kWh")
    print(f"Cost (DAM + grid):    {cost_rdn:,.2f} UAH")
    print(f"Cost (flat tariff):   {cost_flat:,.2f} UAH")
    print(f"Peak HVAC power:      {peak_kw:.2f} kW")
    print(f"Comfort violations:   {viol_hours} / {len(log_df)} h")
    print(f"Avg work-hour temp:   {avg_work_t:.2f} °C")


def plot_first_72h(log_df: pd.DataFrame) -> Path:
    sub = log_df.iloc[:72]
    hours = range(len(sub))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, dpi=150)

    axes[0].plot(hours, sub["t_in_true_c"], color="#1D4ED8", linewidth=2, label="Indoor temp")
    axes[0].step(hours, sub["t_min_c"], where="post", color="#DC2626", linestyle="--", linewidth=1.2, label="T_min")
    axes[0].step(hours, sub["t_max_c"], where="post", color="#047857", linestyle="--", linewidth=1.2, label="T_max")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_title("Baseline Thermostat Control (First 72 Hours)")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(hours, sub["p_el_kw"], color="#0F172A", alpha=0.8, width=0.8, label="HVAC power")
    axes[1].set_ylabel("Power (kW)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].step(hours, sub["price_final_uah_kwh"], where="post", color="#B45309", linewidth=1.8, label="Electricity price (DAM + grid)")
    axes[2].set_ylabel("Price (UAH/kWh)")
    axes[2].set_xlabel("Simulation hour")
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = DATA_DIR / "baseline_72h_check.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 30-day 2R2C building baseline simulation with thermostat control.")
    parser.add_argument("--offline", action="store_true", help="Skip Open-Meteo API request and use local/synthetic data")
    args = parser.parse_args()

    log = run_baseline(use_api=not args.offline)
    print_summary(log)
    chart_path = plot_first_72h(log)
    print(f"Saved log:   {DATA_DIR / 'baseline_log.csv'}")
    print(f"Saved chart: {chart_path}")
