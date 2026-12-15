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


def _cached_weather(cache_path: Path, start_date: str, n_hours: int) -> pd.DataFrame | None:
    """Use the local cache only when it starts exactly at `start_date` and is long enough."""
    if not cache_path.exists():
        return None
    cached = pd.read_csv(cache_path, parse_dates=["timestamp"])
    if len(cached) >= n_hours and cached["timestamp"].iloc[0] == pd.Timestamp(start_date):
        return cached.iloc[:n_hours].reset_index(drop=True)
    return None


def fetch_kyiv_weather_with_source(
    start_date: str = "2026-01-15",
    days: int = 30,
    use_api: bool = True,
) -> tuple[pd.DataFrame, str]:
    """
    Hourly outdoor temperature and solar radiation for Kyiv, plus where they came from:
    "open-meteo" (Archive API), "cache" (`data/kyiv_weather_30d.csv` for the same dates)
    or "synthetic" (deterministic winter series for offline runs and unit tests).
    """
    n_hours = days * 24
    cache_path = DATA_DIR / "kyiv_weather_30d.csv"

    if use_api:
        timestamps = pd.date_range(start=start_date, periods=n_hours, freq="h")
        params = {
            "latitude": 50.4501,
            "longitude": 30.5234,
            "start_date": start_date,
            "end_date": timestamps[-1].strftime("%Y-%m-%d"),
            "hourly": "temperature_2m,shortwave_radiation",
            "timezone": "Europe/Kyiv",
        }
        try:
            resp = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=15)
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
                return df.reset_index(drop=True), "open-meteo"
        except Exception:
            pass

    cached = _cached_weather(cache_path, start_date, n_hours)
    if cached is not None:
        return cached, "cache"
    return _synthetic_kyiv_weather(start_date=start_date, days=days), "synthetic"


def fetch_kyiv_weather(
    start_date: str = "2026-01-15",
    days: int = 30,
    use_api: bool = True,
) -> pd.DataFrame:
    """
    Fetch hourly outdoor temperature and solar radiation for Kyiv.
    Uses Open-Meteo Archive API when `use_api=True`, falling back to local
    `data/kyiv_weather_30d.csv` cache (same dates only) or synthetic winter data.
    """
    return fetch_kyiv_weather_with_source(start_date=start_date, days=days, use_api=use_api)[0]


def load_custom_rdn(
    path: Path,
    timestamps: pd.DatetimeIndex,
    max_missing_share: float = 0.02,
) -> np.ndarray | None:
    """
    Load official hourly DAM prices from a CSV and align them to `timestamps` by date and hour.

    The file needs a `timestamp` column and either `rdn_uah_kwh` or `rdn_uah_mwh`.
    Duplicated hours (DST change in autumn) keep the first value; isolated gaps of up to
    3 hours (DST change in spring) are interpolated. Returns None when the file does not
    cover the requested period, so the caller can fall back to the model price profile.
    """
    custom = pd.read_csv(path)
    if "timestamp" not in custom.columns:
        print(f"[data_loader] {path.name}: no `timestamp` column, prices cannot be aligned by date.")
        return None
    if "rdn_uah_kwh" in custom.columns:
        price = pd.to_numeric(custom["rdn_uah_kwh"], errors="coerce")
    elif "rdn_uah_mwh" in custom.columns:
        price = pd.to_numeric(custom["rdn_uah_mwh"], errors="coerce") / 1000.0
    else:
        print(f"[data_loader] {path.name}: no `rdn_uah_kwh` / `rdn_uah_mwh` column.")
        return None

    series = pd.Series(price.to_numpy(), index=pd.to_datetime(custom["timestamp"]))
    series = series[~series.index.duplicated(keep="first")].sort_index()

    target = pd.DatetimeIndex(timestamps)
    aligned = series.reindex(target)
    missing_share = float(aligned.isna().mean())
    if missing_share > max_missing_share:
        print(
            f"[data_loader] {path.name} covers only {100 * (1 - missing_share):.1f}% of "
            f"{target[0]} – {target[-1]}; using the model price profile instead."
        )
        return None

    aligned = aligned.interpolate(limit=3, limit_direction="both").ffill().bfill()
    return aligned.to_numpy(dtype=float)


def build_rdn_prices(
    timestamps: pd.DatetimeIndex,
    network_surcharge_uah_kwh: float = 2.40,
    return_source: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, str]:
    """
    Build hourly Ukrainian DAM (RDN) prices and end-user tariff (DAM + grid surcharge).
    Loads official prices from `data/rdn_custom.csv` when it covers the requested period,
    matching each hour by its timestamp; otherwise uses the model price profile.
    """
    custom_path = DATA_DIR / "rdn_custom.csv"
    if custom_path.exists():
        rdn = load_custom_rdn(custom_path, pd.DatetimeIndex(timestamps))
        if rdn is not None:
            final_price = np.round(rdn + network_surcharge_uah_kwh, 3)
            flat_price = np.round(np.full_like(final_price, final_price.mean()), 3)
            out = pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "rdn_uah_kwh": np.round(rdn, 3),
                    "price_final_uah_kwh": final_price,
                    "price_flat_uah_kwh": flat_price,
                }
            )
            return (out, "rdn_custom") if return_source else out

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

    out = pd.DataFrame(
        {
            "timestamp": timestamps,
            "rdn_uah_kwh": rdn,
            "price_final_uah_kwh": final_price,
            "price_flat_uah_kwh": flat_price,
        }
    )
    return (out, "model") if return_source else out


def build_dataset(
    start_date: str = "2026-01-15",
    days: int = 30,
    use_api: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Merged hourly weather + prices + comfort schedule for any period, WITHOUT touching
    the cached CSV files. Returns the frame and its data sources {"weather": …, "prices": …}.
    """
    weather, w_src = fetch_kyiv_weather_with_source(start_date=start_date, days=days, use_api=use_api)
    prices, p_src = build_rdn_prices(pd.DatetimeIndex(weather["timestamp"]), return_source=True)

    df = weather.merge(prices, on="timestamp", how="inner")
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["is_work_hour"] = (df["dayofweek"] < 5) & (df["hour"] >= 8) & (df["hour"] < 18)
    df["t_min_c"] = np.where(df["is_work_hour"], 20.0, 17.0)
    df["t_max_c"] = 23.0
    return df, {"weather": w_src, "prices": p_src}


def prepare_dataset(use_api: bool = True) -> pd.DataFrame:
    """Main 30-day period: save `kyiv_weather_30d.csv` and `rdn_prices_ua.csv`, return the merged dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df, sources = build_dataset(use_api=use_api)
    print(f"[data_loader] weather: {sources['weather']}, prices: {sources['prices']}")
    df[["timestamp", "t_out_c", "solar_wm2"]].to_csv(DATA_DIR / "kyiv_weather_30d.csv", index=False)
    df[["timestamp", "rdn_uah_kwh", "price_final_uah_kwh", "price_flat_uah_kwh"]].to_csv(DATA_DIR / "rdn_prices_ua.csv", index=False)
    return df


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Prepared {len(dataset)} hourly records.")
    print(dataset.head(5))

