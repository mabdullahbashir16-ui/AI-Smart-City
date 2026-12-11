"""Run this script to create the SQLite database tables."""

from database.db import DEFAULT_DB_PATH, initialize_database, get_table_names

if __name__ == "__main__":
    initialize_database()
    print(f"Database initialized: {DEFAULT_DB_PATH}")
    print("Tables:")
    for table in get_table_names():
        print(f"- {table}")
