"""Create a reproducible synthetic traffic dataset using only Python's standard library."""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "traffic_data.csv"

FIELDNAMES = [
    "record_id",
    "timestamp",
    "hour",
    "day_of_week",
    "weather",
    "junction",
    "vehicle_count",
    "average_speed_kmh",
    "road_occupancy",
    "density",
    "waiting_time_seconds",
    "traffic_level",
]

def classify_traffic(vehicle_count, average_speed, occupancy):
    """Assign a simple label from the simulated traffic measurements."""
    if vehicle_count >= 75 or average_speed <= 18 or occupancy >= 0.78:
        return "High"
    if vehicle_count >= 45 or average_speed <= 32 or occupancy >= 0.48:
        return "Medium"
    return "Low"

def generate_dataset(
    output_path=DEFAULT_OUTPUT,
    number_of_records=5000,
    seed=42,
    start_time=None,
):
    """Generate traffic observations and save them to a CSV file."""
    if number_of_records <= 0:
        raise ValueError("number_of_records must be greater than zero")

    rng = random.Random(seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if start_time is None:
        start_time = datetime(2026, 1, 1, 0, 0, 0)

    weather_options = ["Clear", "Cloudy", "Rainy", "Foggy"]
    lahore_junctions = [
        "Kalma Chowk",
        "Liberty Main Blvd",
        "Canal Road (PU Bridge)",
        "Mall Road (GPO Chowk)",
        "Model Town (Ferozepur Rd)",
        "Thokar Niaz Baig",
        "Johar Town (Bahria Campus)",
        "DHA Phase 3 / Ghazi Rd",
    ]
    rows = []

    for index in range(number_of_records):
        timestamp = start_time + timedelta(minutes=5 * index)
        hour = timestamp.hour
        weekday = timestamp.strftime("%A")
        junction_name = lahore_junctions[index % len(lahore_junctions)]
        junction_boost = 10 if junction_name in ("Kalma Chowk", "Thokar Niaz Baig", "Liberty Main Blvd") else 0

        # Morning and evening rush hours in Lahore have more vehicles.
        rush_hour = 1.0 if hour in (7, 8, 9, 17, 18, 19, 20) else 0.0
        night_factor = -12 if hour <= 5 or hour >= 23 else 0
        weekend_factor = -8 if timestamp.weekday() >= 5 else 0

        weather = rng.choices(
            weather_options, weights=[55, 25, 12, 8], k=1
        )[0]

        vehicle_count = int(
            max(5, min(120, rng.gauss(34 + junction_boost + 26 * rush_hour + night_factor + weekend_factor, 13)))
        )

        weather_speed_penalty = {"Clear": 0, "Cloudy": 2, "Rainy": 9, "Foggy": 12}[weather]
        average_speed = max(
            5.0,
            min(65.0, 58 - vehicle_count * 0.38 - weather_speed_penalty + rng.gauss(0, 5)),
        )
        occupancy = max(
            0.05,
            min(0.98, 0.10 + vehicle_count / 115 + rng.gauss(0, 0.07)),
        )
        density = round(vehicle_count / 4.0, 2)  # vehicles per simulated lane-kilometre unit
        waiting_time = max(
            0,
            int(8 + vehicle_count * 1.15 - average_speed * 0.55 + rng.gauss(0, 12)),
        )
        traffic_level = classify_traffic(vehicle_count, average_speed, occupancy)

        # Split total vehicles into types; the values add up to vehicle_count.
        car_count = int(vehicle_count * rng.uniform(0.35, 0.55))
        bus_count = int(vehicle_count * rng.uniform(0.03, 0.10))
        motorcycle_count = int(vehicle_count * rng.uniform(0.25, 0.45))
        truck_count = max(0, vehicle_count - car_count - bus_count - motorcycle_count)

        # A few measurement values are deliberately missing (blank in CSV).
        row = {
            "record_id": index + 1,
            "timestamp": timestamp.isoformat(sep=" "),
            "hour": hour,
            "day_of_week": weekday,
            "weather": weather,
            "junction": junction_name,
            "vehicle_count": vehicle_count,
            "average_speed_kmh": round(average_speed, 2),
            "road_occupancy": round(occupancy, 3),
            "density": density,
            "waiting_time_seconds": waiting_time,
            "traffic_level": traffic_level,
        }

        if rng.random() < 0.012:
            row["average_speed_kmh"] = ""
        if rng.random() < 0.012:
            row["road_occupancy"] = ""
        if rng.random() < 0.008:
            row["waiting_time_seconds"] = ""

        rows.append(row)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return output_path

if __name__ == "__main__":
    path = generate_dataset()
    print(f"Dataset created: {path}")
    print(f"Records generated: {5000}")
    print(f"Random seed: 42")
