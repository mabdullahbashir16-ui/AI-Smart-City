"""Run the Phase 2 foundation setup from this file."""

from generate_dataset import generate_dataset
from database.db import (
    DEFAULT_DB_PATH,
    count_traffic_records,
    initialize_database,
    insert_traffic_records,
    get_table_names,
)

PROJECT_DIR = __import__("pathlib").Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "data" / "traffic_data.csv"

def main():
    print("Step 1/3: Generating synthetic traffic dataset...")
    generate_dataset(CSV_PATH, number_of_records=5000, seed=42)

    print("Step 2/3: Creating SQLite database...")
    initialize_database(DEFAULT_DB_PATH)

    print("Step 3/3: Importing dataset into database...")
    inserted = insert_traffic_records(CSV_PATH, DEFAULT_DB_PATH)

    print("\nSetup completed.")
    print(f"CSV file: {CSV_PATH}")
    print(f"Database: {DEFAULT_DB_PATH}")
    print(f"Rows imported in this run: {inserted}")
    print(f"Traffic records currently stored: {count_traffic_records(DEFAULT_DB_PATH)}")
    print("Database tables:")
    for table in get_table_names(DEFAULT_DB_PATH):
        print(f"- {table}")

if __name__ == "__main__":
    main()
