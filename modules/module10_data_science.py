"""Module 10: Data Science Integration — Preprocessing, EDA, Peak Hours & Model Benchmarking."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from statistics import mean
import pandas as pd


def analyze_traffic_csv(csv_path):
    counts = Counter()
    speeds = defaultdict(list)
    total = 0
    with open(csv_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            total += 1
            counts[row.get("traffic_level", "Unknown")] += 1
            try:
                speeds[row.get("weather", "Unknown")].append(float(row["average_speed_kmh"]))
            except (ValueError, TypeError, KeyError):
                pass
    average_speed = {weather: round(mean(values), 2) for weather, values in speeds.items() if values}
    return {
        "records": total,
        "traffic_level_counts": dict(counts),
        "average_speed_by_weather": average_speed,
    }


def compute_comprehensive_analytics(df: pd.DataFrame) -> dict:
    """Compute complete Data Science KPIs for Smart City analytics dashboard."""
    total_records = int(len(df))
    total_vehicles = int(df["vehicle_count"].sum())
    avg_density = round(float(df["density"].mean()), 2)
    avg_speed = round(float(df["average_speed_kmh"].mean(skipna=True)), 2)
    avg_occupancy = round(float(df["road_occupancy"].mean(skipna=True)) * 100, 1)

    hourly = df.groupby("hour")["vehicle_count"].mean().round(2)
    peak_hours = hourly.sort_values(ascending=False).head(3).index.tolist()

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_day = (
        df.groupby("day_of_week")[["vehicle_count", "density", "average_speed_kmh"]]
        .mean()
        .reindex([d for d in day_order if d in df["day_of_week"].unique()])
        .round(2)
    )

    missing_summary = df.isna().sum()
    missing_counts = {col: int(cnt) for col, cnt in missing_summary.items() if cnt > 0}

    return {
        "total_records": total_records,
        "total_vehicles": total_vehicles,
        "avg_density": avg_density,
        "avg_speed": avg_speed,
        "avg_occupancy_pct": avg_occupancy,
        "peak_hours": peak_hours,
        "hourly_vehicles": hourly,
        "daily_summary": by_day,
        "missing_counts": missing_counts,
        "traffic_level_counts": df["traffic_level"].value_counts().to_dict(),
    }


def demo(csv_path="data/traffic_data.csv"):
    try:
        return analyze_traffic_csv(csv_path)
    except FileNotFoundError:
        return {"note": f"Dataset not found at {csv_path}. Run this from the project root."}
