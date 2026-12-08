from pathlib import Path
import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _synthetic_kyiv_weather(start_date: str = "2026-01-15", days: int = 30) -> pd.DataFrame:
    """Deterministic winter weather series for offline runs and unit tests."""
    n_hours = days * 24
    timestamps = pd.date_range(start=start_date, periods=n_hours, freq="h")
    h = np.arange(n_hours, dtype=float)
    rng = np.random.default_rng(42)

    t_out = (
        -3.5
        + 3.2 * np.sin(2.0 * np.pi * (h - 9.0) / 24.0)
        + 2.8 * np.sin(2.0 * np.pi * h / (24.0 * 7.0))
        + rng.normal(0.0, 0.4, size=n_hours)
    )
    hour_of_day = timestamps.hour.to_numpy(dtype=float)
    solar = np.where(
        (hour_of_day >= 8) & (hour_of_day <= 16),
        220.0 * np.sin(np.pi * (hour_of_day - 8.0) / 8.0),
        0.0,
    )
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "t_out_c": np.round(t_out, 2),
            "solar_wm2": np.round(np.clip(solar, 0.0, None), 1),
        }
    )


def fetch_kyiv_weather(
    start_date: str = "2026-01-15",
    days: int = 30,
    use_api: bool = True,
) -> pd.DataFrame:
    """
    Fetch hourly outdoor temperature and solar radiation for Kyiv.
    Uses Open-Meteo Archive API when `use_api=True`, falling back to local
    `data/kyiv_weather_30d.csv` cache or synthetic winter data when offline.
    """
    n_hours = days * 24
    cache_path = DATA_DIR / "kyiv_weather_30d.csv"

    if not use_api:
        if cache_path.exists():
            cached = pd.read_csv(cache_path, parse_dates=["timestamp"])
            if len(cached) >= n_hours:
                return cached.iloc[:n_hours].reset_index(drop=True)
        return _synthetic_kyiv_weather(start_date=start_date, days=days)

    timestamps = pd.date_range(start=start_date, periods=n_hours, freq="h")
    end_date = timestamps[-1].strftime("%Y-%m-%d")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 50.4501,
        "longitude": 30.5234,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,shortwave_radiation",
        "timezone": "Europe/Kyiv",
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        hourly = resp.json()["hourly"]
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(hourly["time"]),
                "t_out_c": hourly["temperature_2m"],
                "solar_wm2": hourly["shortwave_radiation"],
            }
        ).iloc[:n_hours]
        if len(df) == n_hours and not df["t_out_c"].isna().any() and not df["solar_wm2"].isna().any():
            return df.reset_index(drop=True)
    except Exception:
        pass

    if cache_path.exists():
        cached = pd.read_csv(cache_path, parse_dates=["timestamp"])
        if len(cached) >= n_hours:
            return cached.iloc[:n_hours].reset_index(drop=True)
    return _synthetic_kyiv_weather(start_date=start_date, days=days)


def build_rdn_prices(
    timestamps: pd.DatetimeIndex,
    network_surcharge_uah_kwh: float = 2.40,
) -> pd.DataFrame:
    """
    Build hourly Ukrainian DAM (RDN) prices and end-user tariff (DAM + grid surcharge).
    Automatically loads `data/rdn_custom.csv` (column `rdn_uah_kwh`) if present.
    """
    custom_path = DATA_DIR / "rdn_custom.csv"
    if custom_path.exists():
        custom = pd.read_csv(custom_path)
        if "rdn_uah_kwh" in custom.columns and len(custom) >= len(timestamps):
            rdn = custom["rdn_uah_kwh"].to_numpy()[: len(timestamps)]
            final_price = np.round(rdn + network_surcharge_uah_kwh, 3)
            flat_price = np.round(np.full_like(final_price, final_price.mean()), 3)
            return pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "rdn_uah_kwh": np.round(rdn, 3),
                    "price_final_uah_kwh": final_price,
                    "price_flat_uah_kwh": flat_price,
                }
            )

    hourly_template = np.array(
        [
            3.35, 3.10, 2.95, 2.90, 3.05, 3.45,
            4.60, 5.95, 6.65, 6.40, 5.70, 5.10,
            4.75, 4.65, 4.85, 5.45, 6.80, 8.20,
            8.85, 8.60, 7.90, 6.50, 5.10, 3.95,
        ]
    )

    rng = np.random.default_rng(108)
    rdn_values = []
    for ts in timestamps:
        base = hourly_template[ts.hour]
        weekend_mult = 0.88 if ts.dayofweek >= 5 else 1.0
        volatility = rng.normal(1.0, 0.06)
        rdn_values.append(max(2.20, base * weekend_mult * volatility))

    rdn = np.round(np.array(rdn_values), 3)
    final_price = np.round(rdn + network_surcharge_uah_kwh, 3)
    flat_price = np.round(np.full_like(final_price, final_price.mean()), 3)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "rdn_uah_kwh": rdn,
            "price_final_uah_kwh": final_price,
            "price_flat_uah_kwh": flat_price,
        }
    )


def prepare_dataset(use_api: bool = True) -> pd.DataFrame:
    """Save `kyiv_weather_30d.csv` and `rdn_prices_ua.csv`, and return the merged dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    weather = fetch_kyiv_weather(use_api=use_api)
    prices = build_rdn_prices(pd.DatetimeIndex(weather["timestamp"]))

    weather.to_csv(DATA_DIR / "kyiv_weather_30d.csv", index=False)
    prices.to_csv(DATA_DIR / "rdn_prices_ua.csv", index=False)

    df = weather.merge(prices, on="timestamp", how="inner")
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["is_work_hour"] = (df["dayofweek"] < 5) & (df["hour"] >= 8) & (df["hour"] < 18)
    df["t_min_c"] = np.where(df["is_work_hour"], 20.0, 17.0)
    df["t_max_c"] = 23.0
    return df


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Prepared {len(dataset)} hourly records.")
    print(dataset.head(5))
