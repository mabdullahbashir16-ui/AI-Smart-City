"""SQLite helper functions for the AI Smart City Management System."""

import csv
import hashlib
import hmac
import secrets
import sqlite3

from contextlib import closing
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_DIR / "database" / "smart_city.db"
SCHEMA_PATH = PROJECT_DIR / "database" / "schema.sql"

DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "Admin@123"
DEFAULT_OFFICER_USERNAME = "officer"
DEFAULT_OFFICER_PASSWORD = "Officer@123"

PASSWORD_ITERATIONS = 260000


# =====================================================
# 1. DATABASE CONNECTION
# =====================================================

def get_connection(db_path=DEFAULT_DB_PATH):
    """Open a database connection and enable foreign keys."""
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _columns_exist(connection, table_name):
    """Return existing column names for a database table."""
    # table_name is always supplied internally from a fixed allowlist.
    rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _execute_schema_safely(connection, schema):
    """
    Execute schema statements one by one.

    Indexes involving columns added by migrations are deferred until after
    those columns have been created. This lets the same schema initialize
    both a fresh database and an older project database.
    """
    statement = ""
    for line in schema.splitlines():
        statement += line + "\n"
        if sqlite3.complete_statement(statement):
            sql = statement.strip()
            statement = ""
            normalized = " ".join(sql.lower().split())

            is_index = normalized.startswith("create index") or normalized.startswith(
                "create unique index"
            )
            migration_columns = (
                "submitted_by" in normalized
                or "user_id" in normalized
            )
            if is_index and migration_columns:
                continue

            if sql:
                connection.execute(sql)

    if statement.strip():
        connection.execute(statement)


# =====================================================
# 2. PASSWORD SECURITY
# =====================================================

def hash_password(password):
    """Hash a password using PBKDF2 and a random salt."""
    salt = secrets.token_hex(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PASSWORD_ITERATIONS,
    ).hex()
    return f"{salt}${password_hash}"


def verify_password(password, stored_hash):
    """Verify a password against its stored hash."""
    try:
        salt, expected_hash = stored_hash.split("$", 1)
        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt),
            PASSWORD_ITERATIONS,
        ).hex()
        return hmac.compare_digest(actual_hash, expected_hash)
    except (ValueError, TypeError, AttributeError):
        return False


# =====================================================
# 3. DATABASE INITIALIZATION AND MIGRATION
# =====================================================

def _create_account_tables(connection):
    """Create authentication tables if they are not already present."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS application_users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL
                CHECK(role IN ('Admin', 'Traffic Officer')),
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            created_by INTEGER,
            FOREIGN KEY(created_by) REFERENCES application_users(user_id)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS user_activity (
            activity_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            activity_type TEXT NOT NULL,
            activity_details TEXT,
            activity_time TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES application_users(user_id)
        )
    """)


def _add_column_if_missing(connection, table_name, column_name, definition):
    """Add a migration column only when it is not already present."""
    if column_name not in _columns_exist(connection, table_name):
        connection.execute(
            f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}"
        )


def initialize_database(db_path=DEFAULT_DB_PATH):
    """
    Create missing tables and safely migrate an existing project database.
    Existing traffic records and history are preserved.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(get_connection(db_path)) as connection:
        # Account tables must exist before adding foreign-key columns.
        with connection:
            _create_account_tables(connection)

            if SCHEMA_PATH.exists():
                schema = SCHEMA_PATH.read_text(encoding="utf-8")
                _execute_schema_safely(connection, schema)

            # Add user ownership fields to existing tables.
            _add_column_if_missing(
                connection,
                "traffic_records",
                "submitted_by",
                "INTEGER REFERENCES application_users(user_id)",
            )

            for table_name in (
                "predictions",
                "signal_decisions",
                "emergency_events",
                "analytics_history",
            ):
                _add_column_if_missing(
                    connection,
                    table_name,
                    "user_id",
                    "INTEGER REFERENCES application_users(user_id)",
                )

            # Create indexes only after their columns are guaranteed to exist.
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_traffic_submitted_by
                ON traffic_records(submitted_by)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_predictions_user
                ON predictions(user_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_signals_user
                ON signal_decisions(user_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_emergency_user
                ON emergency_events(user_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_analytics_user
                ON analytics_history(user_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_activity_user
                ON user_activity(user_id)
            """)
            connection.execute("""
    CREATE INDEX IF NOT EXISTS idx_activity_time
    ON user_activity(activity_time)
""")

    create_default_accounts(db_path)


def create_default_accounts(db_path=DEFAULT_DB_PATH):
    """Create the initial demo administrator and officer once each."""
    created = []
    defaults = (
        (
            DEFAULT_ADMIN_USERNAME,
            DEFAULT_ADMIN_PASSWORD,
            "System Administrator",
            "Admin",
        ),
        (
            DEFAULT_OFFICER_USERNAME,
            DEFAULT_OFFICER_PASSWORD,
            "Demo Traffic Officer",
            "Traffic Officer",
        ),
    )

    with closing(get_connection(db_path)) as connection:
        with connection:
            for username, password, full_name, role in defaults:
                existing = connection.execute(
                    "SELECT user_id FROM application_users WHERE username = ?",
                    (username,),
                ).fetchone()

                if existing:
                    continue

                connection.execute(
                    """
                    INSERT INTO application_users (
                        username, password_hash, full_name, role,
                        is_active, created_at, created_by
                    )
                    VALUES (?, ?, ?, ?, 1, ?, NULL)
                    """,
                    (
                        username,
                        hash_password(password),
                        full_name,
                        role,
                        datetime.now().isoformat(timespec="seconds"),
                    ),
                )
                created.append(username)

    return created


def create_default_admin(db_path=DEFAULT_DB_PATH):
    """Backward-compatible helper: ensure the initial admin exists."""
    return DEFAULT_ADMIN_USERNAME in create_default_accounts(db_path)


# =====================================================
# 4. USER ACCOUNT MANAGEMENT
# =====================================================

def create_user(
    username,
    password,
    full_name,
    role="Traffic Officer",
    created_by=None,
    db_path=DEFAULT_DB_PATH,
):
    """Create a new Admin or Traffic Officer account."""
    username = username.strip()
    full_name = full_name.strip()

    if not username or not full_name:
        raise ValueError("Username and full name are required.")
    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")
    if role not in ("Admin", "Traffic Officer"):
        raise ValueError("Invalid user role.")

    try:
        with closing(get_connection(db_path)) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO application_users (
                        username, password_hash, full_name, role,
                        is_active, created_at, created_by
                    )
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        username,
                        hash_password(password),
                        full_name,
                        role,
                        datetime.now().isoformat(timespec="seconds"),
                        created_by,
                    ),
                )
                return cursor.lastrowid
    except sqlite3.IntegrityError as error:
        if "username" in str(error).lower():
            raise ValueError("This username already exists.") from error
        raise ValueError("Unable to create this account.") from error


def authenticate_user(username, password, db_path=DEFAULT_DB_PATH):
    """Authenticate an active user and return public account details."""
    with closing(get_connection(db_path)) as connection:
        user = connection.execute(
            """
            SELECT *
            FROM application_users
            WHERE username = ? AND is_active = 1
            """,
            (username.strip(),),
        ).fetchone()

    if user is None or not verify_password(password, user["password_hash"]):
        return None

    result = dict(user)
    result.pop("password_hash", None)
    return result


def get_user_by_id(user_id, db_path=DEFAULT_DB_PATH):
    """Get a user's public account information."""
    with closing(get_connection(db_path)) as connection:
        user = connection.execute(
            """
            SELECT user_id, username, full_name, role,
                   is_active, created_at, created_by
            FROM application_users
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    return dict(user) if user else None


def get_all_users(db_path=DEFAULT_DB_PATH):
    """Return all user accounts without password hashes."""
    with closing(get_connection(db_path)) as connection:
        users = connection.execute(
            """
            SELECT user_id, username, full_name, role,
                   is_active, created_at, created_by
            FROM application_users
            ORDER BY user_id
            """
        ).fetchall()
    return [dict(user) for user in users]


def set_user_active(user_id, active, db_path=DEFAULT_DB_PATH):
    """Activate or deactivate an account."""
    with closing(get_connection(db_path)) as connection:
        with connection:
            connection.execute(
                """
                UPDATE application_users
                SET is_active = ?
                WHERE user_id = ?
                """,
                (1 if active else 0, user_id),
            )


# =====================================================
# 5. USER ACTIVITY
# =====================================================

def log_activity(
    user_id,
    activity_type,
    activity_details="",
    db_path=DEFAULT_DB_PATH,
):
    """Save an activity performed by a user."""
    with closing(get_connection(db_path)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO user_activity (
                    user_id, activity_type, activity_details, activity_time
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    user_id,
                    activity_type,
                    activity_details,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )


def get_user_activity(user_id=None, limit=100, db_path=DEFAULT_DB_PATH):
    """Get activity for one user or all users."""
    with closing(get_connection(db_path)) as connection:
        if user_id is None:
            rows = connection.execute(
                """
                SELECT a.*, u.username, u.full_name
                FROM user_activity AS a
                JOIN application_users AS u ON a.user_id = u.user_id
                ORDER BY a.activity_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT *
                FROM user_activity
                WHERE user_id = ?
                ORDER BY activity_id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
    return [dict(row) for row in rows]


# =====================================================
# 6. TRAFFIC DATA IMPORT
# =====================================================

def insert_traffic_records(csv_path, db_path=DEFAULT_DB_PATH):
    """Import CSV rows into traffic_records and vehicle_counts."""
    inserted = 0
    with Path(csv_path).open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        with closing(get_connection(db_path)) as connection:
            with connection:
                for row in reader:
                    record_id = int(row["record_id"])
                    vehicle_count = int(row["vehicle_count"])

                    car_count = round(vehicle_count * 0.45)
                    bus_count = round(vehicle_count * 0.07)
                    motorcycle_count = round(vehicle_count * 0.35)
                    truck_count = (
                        vehicle_count - car_count - bus_count - motorcycle_count
                    )

                    connection.execute(
                        """
                        INSERT OR REPLACE INTO traffic_records (
                            record_id, timestamp, hour, day_of_week,
                            weather, junction, vehicle_count,
                            average_speed_kmh, road_occupancy, density,
                            waiting_time_seconds, traffic_level
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record_id,
                            row["timestamp"],
                            int(row["hour"]),
                            row["day_of_week"],
                            row["weather"],
                            row["junction"],
                            vehicle_count,
                            float(row["average_speed_kmh"])
                            if row["average_speed_kmh"] else None,
                            float(row["road_occupancy"])
                            if row["road_occupancy"] else None,
                            float(row["density"]),
                            int(row["waiting_time_seconds"])
                            if row["waiting_time_seconds"] else None,
                            row["traffic_level"],
                        ),
                    )

                    connection.execute(
                        """
                        INSERT OR REPLACE INTO vehicle_counts (
                            record_id, car_count, bus_count,
                            motorcycle_count, truck_count
                        )
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            record_id,
                            car_count,
                            bus_count,
                            motorcycle_count,
                            truck_count,
                        ),
                    )
                    inserted += 1
    return inserted


# =====================================================
# 7. TRAFFIC DATA RETRIEVAL
# =====================================================

def get_recent_traffic_records(limit=10, db_path=DEFAULT_DB_PATH):
    """Return the newest traffic observations."""
    with closing(get_connection(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM traffic_records
            ORDER BY record_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def count_traffic_records(db_path=DEFAULT_DB_PATH):
    """Return the total number of traffic observations."""
    with closing(get_connection(db_path)) as connection:
        result = connection.execute(
            "SELECT COUNT(*) AS total FROM traffic_records"
        ).fetchone()
    return result["total"]


def get_table_names(db_path=DEFAULT_DB_PATH):
    """Return user-created database table names."""
    with closing(get_connection(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
    return [row["name"] for row in rows]
