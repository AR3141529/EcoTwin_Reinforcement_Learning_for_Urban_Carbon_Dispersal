"""Hourly Delhi weather: loading, wind conversion and chronological data splits."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

WEATHER_FILE = Path(__file__).resolve().parents[1] / "datasets" / "weather_dataset_delhi_2020_2026.csv"
SPLITS = {"train": (2020, 2024), "val": (2025, 2025), "test": (2026, 2026)}


@lru_cache(maxsize=1)
def load_weather():
    df = pd.read_csv(WEATHER_FILE, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    if not (df.time.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Weather file must be continuous hourly data.")
    # wind_direction is where the wind comes FROM (degrees clockwise from north); speed is km/h
    ms = df.wind_speed / 3.6
    rad = np.deg2rad(df.wind_direction)
    df["east_ms"] = -ms * np.sin(rad)
    df["south_ms"] = ms * np.cos(rad)
    return df


def start_indices(split):
    """Rows usable as an episode start (06:00-21:00) inside one split."""
    df = load_weather()
    first, last = SPLITS[split]
    ok = df.time.dt.year.between(first, last) & df.time.dt.hour.between(6, 21)
    ok.iloc[-2:] = False
    return np.flatnonzero(ok.to_numpy())
