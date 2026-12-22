from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.baseline_ctrl import ThermostatController
from src.building_sim import Building2R2C
from src.forecasters import RC1R1CForecaster, RCModelParams
from src.mpc_optimizer import MPCController
from src.ml_forecasters import OnlineResidualCorrector

DATA_DIR = Path(__file__).resolve().parent / "data"
TABLES_DIR = DATA_DIR / "exp_tables"

st.set_page_config(
    page_title="ThermoShift MPC Dashboard",
    layout="wide",
)

st.title("ThermoShift MPC — HVAC Energy Management")
st.caption("Supervisory Model Predictive Control under hourly Ukrainian DAM electricity pricing")

base_path = DATA_DIR / "baseline_log.csv"
mpc_rc_path = DATA_DIR / "mpc_1r1c_log.csv"
mpc_hyb_path = DATA_DIR / "mpc_hybrid_log.csv"

if not (base_path.exists() and mpc_hyb_path.exists()):
    st.error("Missing log files in `data/`. Run `python simulate_baseline.py` and `python run_experiments.py` first.")
    st.stop()


@st.cache_data
def load_logs():
    base_df = pd.read_csv(base_path, parse_dates=["timestamp"])
    mpc_hyb_df = pd.read_csv(mpc_hyb_path, parse_dates=["timestamp"])
    mpc_rc_df = pd.read_csv(mpc_rc_path, parse_dates=["timestamp"]) if mpc_rc_path.exists() else None
    return base_df, mpc_rc_df, mpc_hyb_df


@st.cache_resource
def fit_rc_params(base_df: pd.DataFrame) -> RCModelParams:
    rc = RC1R1CForecaster()
    return rc.fit(base_df.iloc[: 14 * 24])


def build_shocked_weather(
    t_out_forecast: np.ndarray,
    shock_delta_c: float,
    shock_start_h: int,
    shock_duration_h: int,
    random_noise_std: float,
    seed: int = 7,
) -> np.ndarray:
    """Create actual outdoor temperature diverging from forecast."""
    rng = np.random.default_rng(seed)
    t_actual = t_out_forecast.copy().astype(float)
    if random_noise_std > 0:
        t_actual += rng.normal(0.0, random_noise_std, size=len(t_actual))
    end_h = min(len(t_actual), shock_start_h + shock_duration_h)
    if shock_start_h < len(t_actual):
        t_actual[shock_start_h:end_h] += shock_delta_c
    return t_actual


def step_live_simulation(
    base_df: pd.DataFrame,
    rc_params: RCModelParams,
    start_idx: int,
    sim_hours: int,
    horizon: int,
    shock_delta_c: float,
    shock_start_h: int,
    shock_duration_h: int,
    weather_noise_std: float,
    price_spike_mult: float,
    backend: str = "scipy",
    use_online: bool = False,
    pre_roll_h: int = 96,
):
    """Generator yielding cumulative state after each hourly step of real-time MPC vs Thermostat.

    With use_online=True the hybrid MPC uses the OnlineResidualCorrector. Before the shown
    period both buildings run for up to pre_roll_h hours on real data (not shown, not counted),
    so the corrector passes its 72 h cold start and is already trained at hour 0 of the demo.
    """
    pre = min(pre_roll_h, start_idx) if use_online else 0
    win = base_df.iloc[start_idx - pre : start_idx + sim_hours + horizon].reset_index(drop=True)
    t_out_fc = win["t_out_c"].to_numpy(dtype=float)
    # Збурення й шум застосовуються лише до показаного періоду (після попереднього прогону)
    t_out_actual = t_out_fc.copy()
    t_out_actual[pre:] = build_shocked_weather(
        t_out_fc[pre:], shock_delta_c, shock_start_h, shock_duration_h, weather_noise_std
    )
    prices = win["price_final_uah_kwh"].to_numpy(dtype=float).copy()
    if price_spike_mult != 1.0:
        end_h = min(len(prices), pre + shock_start_h + shock_duration_h)
        prices[pre + shock_start_h:end_h] *= price_spike_mult
    hours = pd.to_datetime(win["timestamp"]).dt.hour.to_numpy(dtype=float)
    sin_h = np.sin(2.0 * np.pi * hours / 24.0)
    cos_h = np.cos(2.0 * np.pi * hours / 24.0)

    q_int = win["q_int_kw"].to_numpy(dtype=float)
    solar = win["solar_wm2"].to_numpy(dtype=float)
    t_min = win["t_min_c"].to_numpy(dtype=float)
    t_max = win["t_max_c"].to_numpy(dtype=float)
    is_work = win["is_work_hour"].to_numpy(dtype=bool)
    work_i = is_work.astype(float)

    b_mpc = Building2R2C(t_in_init=20.0, t_wall_init=19.2, seed=42)
    b_rbc = Building2R2C(t_in_init=20.0, t_wall_init=19.2, seed=42)
    rbc = ThermostatController(p_el_max_kw=b_rbc.p.p_el_max_kw)
    mpc = MPCController(
        rc_params=rc_params,
        horizon=horizon,
        p_el_max_kw=b_mpc.p.p_el_max_kw,
        comfort_margin_c=0.35,
        backend=backend,
    )
    corrector = None
    if use_online:
        corrector = OnlineResidualCorrector(rc_params, learner="ridge")
        corrector.reset(b_mpc.t_in)

    history = []
    cum_cost_rbc = 0.0
    cum_cost_mpc = 0.0

    for k in range(pre + sim_hours):
        # MPC sees the *forecast* weather (with bias/error) and *actual* measured indoor temp!
        end = k + horizon
        cop_fc = np.array([b_mpc.effective_cop(t) for t in t_out_fc[k:end]])

        # ML-поправка r(k) на горизонт; None під час холодного старту коректора
        r_hor = None
        if corrector is not None:
            r_hor = corrector.predict_horizon(
                b_mpc.t_in, t_out_fc[k:end], solar[k:end], q_int[k:end],
                sin_h[k:end], cos_h[k:end], work_i[k:end],
            )

        p_mpc, solve_ms, fb_used = mpc.compute_action(
            t_init=b_mpc.t_in,
            prices=prices[k:end],
            t_out=t_out_fc[k:end],
            q_int=q_int[k:end],
            cop=cop_fc,
            t_min=t_min[k:end],
            t_max=t_max[k:end],
            is_work_hour_now=bool(is_work[k]),
            residual_bias=r_hor,
        )
        p_rbc = rbc.compute_power_kw(b_rbc.t_in, bool(is_work[k]))

        # Both plants evolve under the *actual* (shocked) outdoor weather!
        st_mpc = b_mpc.step(p_mpc, float(t_out_actual[k]), float(solar[k]), bool(is_work[k]))
        st_rbc = b_rbc.step(p_rbc, float(t_out_actual[k]), float(solar[k]), bool(is_work[k]))

        if corrector is not None:
            q_hvac = st_mpc.get("q_hvac_kw", st_mpc["p_el_kw"] * b_mpc.effective_cop(float(t_out_actual[k])))
            t_meas = st_mpc.get("t_in_meas_c", st_mpc["t_in_true_c"])
            corrector.update(float(q_hvac), float(t_meas))

        if k < pre:
            continue  # попередній прогін: не показуємо і не рахуємо
        i = k - pre

        c_mpc = st_mpc["p_el_kw"] * prices[k]
        c_rbc = st_rbc["p_el_kw"] * prices[k]
        cum_cost_mpc += c_mpc
        cum_cost_rbc += c_rbc
        cum_saving_uah = cum_cost_rbc - cum_cost_mpc
        cum_saving_pct = (cum_saving_uah / cum_cost_rbc * 100.0) if cum_cost_rbc > 0 else 0.0

        viol_mpc = (st_mpc["t_in_true_c"] < t_min[k] - 0.1) or (st_mpc["t_in_true_c"] > t_max[k] + 0.1)
        history.append(
            {
                "hour": i,
                "ml_active": r_hor is not None,
                "t_out_fc": t_out_fc[k],
                "t_out_actual": t_out_actual[k],
                "price": prices[k],
                "t_min": t_min[k],
                "t_max": t_max[k],
                "t_in_mpc": st_mpc["t_in_true_c"],
                "t_in_rbc": st_rbc["t_in_true_c"],
                "p_mpc": st_mpc["p_el_kw"],
                "p_rbc": st_rbc["p_el_kw"],
                "cum_cost_rbc": cum_cost_rbc,
                "cum_cost_mpc": cum_cost_mpc,
                "cum_saving_uah": cum_saving_uah,
                "cum_saving_pct": cum_saving_pct,
                "solve_ms": solve_ms,
                "fallback": fb_used,
                "viol_mpc": viol_mpc,
            }
        )
        yield pd.DataFrame(history)


def render_live_figure(df: pd.DataFrame, total_hours: int):
    fig, axes = plt.subplots(4, 1, figsize=(11.5, 9.6), sharex=True, dpi=140)
    h = df["hour"].to_numpy()

    # 1. Weather (Forecast vs Actual) + DAM Price
    ax_w = axes[0]
    ax_p = ax_w.twinx()
    l1 = ax_w.plot(h, df["t_out_fc"], color="#64748B", linestyle="--", linewidth=1.6, label="Forecast T_out (°C)")
    l2 = ax_w.plot(h, df["t_out_actual"], color="#DC2626", linewidth=2.0, label="Actual T_out (°C)")
    ax_w.fill_between(h, df["t_out_fc"], df["t_out_actual"], color="#EF4444", alpha=0.14)
    l3 = ax_p.step(h, df["price"], where="post", color="#B45309", linewidth=1.5, alpha=0.85, label="DAM Price (UAH/kWh)")
    ax_w.set_ylabel("Outdoor T (°C)")
    ax_p.set_ylabel("UAH/kWh", color="#B45309")
    lines = l1 + l2 + l3
    ax_w.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.5, ncol=3)
    ax_w.grid(True, alpha=0.3)

    # 2. Indoor Temperature
    axes[1].plot(h, df["t_in_rbc"], color="#64748B", linestyle="--", linewidth=1.5, label="Thermostat")
    mpc_label = "Hybrid MPC (RC + online ML)" if bool(df["ml_active"].any()) else "Receding-Horizon MPC"
    axes[1].plot(h, df["t_in_mpc"], color="#1D4ED8", linewidth=2.1, label=mpc_label)
    axes[1].fill_between(h, df["t_min"], df["t_max"], step="post", color="#10B981", alpha=0.12, label="Comfort band")
    axes[1].set_ylabel("Indoor T (°C)")
    axes[1].legend(loc="upper right", fontsize=8.5, ncol=3)
    axes[1].grid(True, alpha=0.3)

    # 3. HVAC Power
    axes[2].step(h, df["p_rbc"], where="post", color="#64748B", linestyle="--", linewidth=1.5, label="Thermostat (kW)")
    axes[2].bar(h, df["p_mpc"], color="#1D4ED8", alpha=0.65, width=0.8, label="MPC (kW)")
    axes[2].set_ylabel("Power (kW)")
    axes[2].legend(loc="upper right", fontsize=8.5, ncol=2)
    axes[2].grid(True, alpha=0.3)

    # 4. Cumulative Savings Progress
    axes[3].plot(h, df["cum_saving_uah"], color="#047857", linewidth=2.2, label="Cumulative savings (UAH)")
    axes[3].fill_between(h, 0, df["cum_saving_uah"], where=(df["cum_saving_uah"] >= 0), color="#10B981", alpha=0.18)
    axes[3].fill_between(h, 0, df["cum_saving_uah"], where=(df["cum_saving_uah"] < 0), color="#EF4444", alpha=0.18)
    axes[3].axhline(0, color="#334155", linewidth=0.9)
    axes[3].set_ylabel("Savings (UAH)")
    axes[3].set_xlabel("Simulation hour (real-time receding horizon)")
    axes[3].set_xlim(0, max(total_hours - 1, 1))
    axes[3].legend(loc="upper left", fontsize=8.5)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


base_df, mpc_rc_df, mpc_hyb_df = load_logs()
rc_params = fit_rc_params(base_df)

mode_tab1, mode_tab2 = st.tabs([
    "⚡ Live Real-Time Simulation (Weather Shock & Savings)",
    "📊 30-Day Experiment Results & Payback",
])

# =====================================================================
# TAB 1: LIVE REAL-TIME SIMULATION
# =====================================================================
with mode_tab1:
    st.markdown(
        "Симуляція в реальному часі демонструє **реактивну адаптацію ковзного горизонту MPC**: "
        "контролер планує за *прогнозом* погоди, але щогодини отримує *фактичну* температуру приміщення "
        "від будівлі, яка перебуває під впливом збуреної реальної погоди."
    )

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        ts_all = pd.to_datetime(base_df["timestamp"])
        if getattr(ts_all.dt, "tz", None) is not None:
            ts_all = ts_all.dt.tz_localize(None)
        default_idx = 96
        default_start = ts_all.iloc[default_idx].date()
        default_end = default_start + pd.Timedelta(days=3).to_pytimedelta()
        date_sel = st.date_input(
            "Період симуляції (з — по)",
            value=(default_start, default_end),
            min_value=ts_all.iloc[0].date(),
            max_value=ts_all.iloc[-1].date(),
        )
        live_horizon = st.selectbox("Горизонт MPC N (год)", [6, 12, 24], index=0)
        use_online = st.checkbox("Онлайн-корекція (гібрид RC + ML)", value=True)

    # Перетворюємо вибраний період на індекс початку і кількість годин
    if isinstance(date_sel, (tuple, list)):
        d_from = date_sel[0]
        d_to = date_sel[1] if len(date_sel) > 1 else date_sel[0]
    else:
        d_from = d_to = date_sel
    if d_from == default_start:
        start_idx = default_idx
    else:
        start_idx = int(ts_all.searchsorted(pd.Timestamp(d_from)))
    sim_hours = ((d_to - d_from).days + 1) * 24
    available = len(base_df) - start_idx - live_horizon
    if sim_hours > available:
        sim_hours = max(available, 1)
        st.warning(f"Для вибраного періоду доступно лише {sim_hours} год даних (з урахуванням горизонту прогнозу).")
    with col_cfg1:
        st.caption(f"Тривалість: {sim_hours} год ({sim_hours / 24:.0f} доби)")
    with col_cfg2:
        weather_noise = st.slider("Випадковий шум погоди σ (°C)", 0.0, 2.5, 1.2, step=0.1)
        shock_delta_c = st.slider("Відхилення реальної погоди від прогнозу (°C)", -10.0, 6.0, 0.0, step=0.5)
    with col_cfg3:
        price_mult = st.slider("Множник ціни РДН під час збурення", 1.0, 2.0, 1.0, step=0.1)
        frame_delay = st.slider("Затримка кадру (с/год)", 0.0, 0.35, 0.08, step=0.02)

    # Година початку й тривалість потрібні лише тоді, коли збурення задане
    shock_active = shock_delta_c != 0.0 or price_mult != 1.0
    if shock_active:
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            shock_start = st.slider("Година початку збурення", 4, 36, 12)
        with col_s2:
            shock_dur = st.slider("Тривалість збурення (год)", 4, 36, 14)
    else:
        shock_start, shock_dur = 0, 0

    run_live = st.button("▶ Запустити симуляцію в реальному часі", type="primary")

    progress_bar = st.progress(0.0, text="Натисніть кнопку вище, щоб запустити живий прогін MPC.")
    kpi_placeholder = st.empty()
    chart_placeholder = st.empty()

    if run_live and use_online and start_idx < 72:
        st.info("Перед вибраним періодом менше 72 год даних: коректор увімкнеться не з першої години.")

    if run_live:
        last_df = None
        for step_df in step_live_simulation(
            base_df=base_df,
            rc_params=rc_params,
            start_idx=start_idx,
            sim_hours=sim_hours,
            horizon=live_horizon,
            shock_delta_c=shock_delta_c,
            shock_start_h=shock_start,
            shock_duration_h=shock_dur,
            weather_noise_std=weather_noise,
            price_spike_mult=price_mult,
            backend="scipy",
            use_online=use_online,
        ):
            last_df = step_df
            cur = step_df.iloc[-1]
            cur_h = int(cur["hour"]) + 1
            progress_bar.progress(
                cur_h / sim_hours,
                text=f"Такт {cur_h}/{sim_hours} год | Прогноз: {cur['t_out_fc']:.1f} °C → Факт: {cur['t_out_actual']:.1f} °C | Накопичена економія: {cur['cum_saving_uah']:+.2f} грн ({cur['cum_saving_pct']:+.2f} %)",
            )

            with kpi_placeholder.container():
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Витрати Термостат", f"{cur['cum_cost_rbc']:,.1f} грн")
                k2.metric("Витрати MPC", f"{cur['cum_cost_mpc']:,.1f} грн", delta=f"{-cur['cum_saving_pct']:+.2f}%")
                k3.metric("Економія (прогрес)", f"{cur['cum_saving_uah']:+,.2f} грн")
                k4.metric("Порушень комфорту", f"{int(step_df['viol_mpc'].sum())} / {cur_h} год")
                k5.metric("Час такту / Fallback", f"{cur['solve_ms']:.1f} мс", delta=f"FB: {int(step_df['fallback'].sum())}", delta_color="off")
                if use_online:
                    st.caption("ML-корекція: " + ("активна" if cur["ml_active"] else "холодний старт, ще збирає дані"))

            # Оновлюємо графік кожну годину (або кожні 2 години при швидкому прогоні)
            if frame_delay > 0 or cur_h % 2 == 0 or cur_h == sim_hours:
                fig_live = render_live_figure(step_df, sim_hours)
                chart_placeholder.pyplot(fig_live)
                plt.close(fig_live)
                if frame_delay > 0:
                    time.sleep(frame_delay)

        if last_df is not None:
            st.success(
                f"Симуляцію завершено ({sim_hours} год): підсумкова економія MPC склала "
                f"{last_df.iloc[-1]['cum_saving_uah']:+.2f} грн ({last_df.iloc[-1]['cum_saving_pct']:+.2f} %)"
                + (f" попри відхилення реальної погоди на {shock_delta_c:+.1f} °C." if shock_delta_c != 0.0 else ".")
            )
            st.download_button(
                "⬇ Завантажити результати прогону (CSV)",
                data=last_df.to_csv(index=False).encode("utf-8"),
                file_name=f"live_run_{d_from:%Y%m%d}_{sim_hours}h_N{live_horizon}.csv",
                mime="text/csv",
            )

# =====================================================================
# TAB 2: 30-DAY EXPERIMENT RESULTS & PAYBACK (ORIGINAL VIEW)
# =====================================================================
with mode_tab2:
    strategies = {"Hybrid (RC + online ML)": mpc_hyb_df}
    if mpc_rc_df is not None:
        strategies["1R1C Model"] = mpc_rc_df

    st.sidebar.header("30-Day View Settings")
    strategy_name = st.sidebar.selectbox("MPC Strategy", list(strategies.keys()))
    active_mpc = strategies[strategy_name]

    cost_col = "cost_uah" if "cost_uah" in active_mpc.columns else "cost_rdn_uah"
    price_col = "price_uah_kwh" if "price_uah_kwh" in active_mpc.columns else "price_final_uah_kwh"

    start_day = st.sidebar.slider("Window start day (72h)", 1, 27, 5)

    st.sidebar.divider()
    st.sidebar.subheader("Payback Parameters")
    scale_zones = st.sidebar.number_input("Zones (500 m² each)", min_value=1, max_value=50, value=10)
    active_months = st.sidebar.slider("Active HVAC months / year", 4, 12, 8)
    capex_k = st.sidebar.number_input("CAPEX (UAH)", min_value=20000, max_value=1000000, value=180000, step=10000)

    c_base = float(base_df["cost_rdn_uah"].sum())
    c_mpc = float(active_mpc[cost_col].sum())
    saving_uah = c_base - c_mpc
    saving_pct = saving_uah / c_base * 100.0
    viol_mpc = int(active_mpc["comfort_violation"].sum())
    avg_ms = float(active_mpc["solve_time_ms"].mean())

    annual_saving = saving_uah * scale_zones * active_months
    payback_y = capex_k / annual_saving if annual_saving > 0 else float("inf")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Baseline Cost (30d)", f"{c_base:,.0f} UAH")
    c2.metric("MPC Cost (30d)", f"{c_mpc:,.0f} UAH", delta=f"-{saving_pct:.2f}%")
    c3.metric("Comfort Violations", f"{viol_mpc} h", delta="of 720 h", delta_color="off")
    c4.metric("Avg Solve Time", f"{avg_ms:.1f} ms")
    c5.metric("Payback Period", f"{payback_y:.2f} yr", delta=f"{annual_saving:,.0f} UAH/yr")

    st.subheader(f"Control Dynamics: {strategy_name} vs. Thermostat (Days {start_day}–{start_day + 2})")
    i0 = (start_day - 1) * 24
    i1 = i0 + 72
    b_win = base_df.iloc[i0:i1]
    m_win = active_mpc.iloc[i0:i1]
    h = np.arange(len(b_win))

    fig, axes = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True, dpi=150)

    axes[0].step(h, m_win[price_col], where="post", color="#B45309", linewidth=1.8, label="Electricity price (DAM + grid)")
    axes[0].set_ylabel("UAH/kWh")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(h, b_win["t_in_true_c"], color="#64748B", linestyle="--", linewidth=1.5, label="Thermostat")
    axes[1].plot(h, m_win["t_in_true_c"], color="#1D4ED8", linewidth=2.0, label=strategy_name)
    axes[1].fill_between(h, m_win["t_min_c"], m_win["t_max_c"], step="post", color="#10B981", alpha=0.12, label="Comfort band")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].step(h, b_win["p_el_kw"], where="post", color="#64748B", linestyle="--", linewidth=1.5, label="Thermostat")
    axes[2].bar(h, m_win["p_el_kw"], color="#1D4ED8", alpha=0.65, width=0.8, label=strategy_name)
    axes[2].set_ylabel("Power (kW)")
    axes[2].set_xlabel("Hours in 72h window")
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Experiment Results")
    tabs = st.tabs([
        "1. Model Accuracy",
        "2. Control Strategies",
        "3. Tariff Scenarios",
        "4. Horizon Sensitivity",
    ])
    table_files = [
        "exp1_models_accuracy.csv",
        "exp2_controllers_rdn.csv",
        "exp3_tariff_scenarios.csv",
        "exp4_horizon_sensitivity.csv",
    ]
    for tab, fname in zip(tabs, table_files):
        with tab:
            p = TABLES_DIR / fname
            if p.exists():
                st.dataframe(pd.read_csv(p), width="stretch", hide_index=True)
            else:
                st.info(f"File `{fname}` not found.")