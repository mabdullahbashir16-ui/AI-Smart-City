
-- =====================================================
-- AI SMART CITY MANAGEMENT SYSTEM
-- DATABASE SCHEMA
-- =====================================================

-- 1. APPLICATION USERS
CREATE TABLE IF NOT EXISTS application_users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('Admin', 'Traffic Officer')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    created_by INTEGER,
    FOREIGN KEY (created_by)
        REFERENCES application_users(user_id)
);

-- 2. TRAFFIC RECORDS
CREATE TABLE IF NOT EXISTS traffic_records (
    record_id INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL,
    hour INTEGER NOT NULL,
    day_of_week TEXT NOT NULL,
    weather TEXT NOT NULL,
    junction TEXT NOT NULL,
    vehicle_count INTEGER NOT NULL,
    average_speed_kmh REAL,
    road_occupancy REAL,
    density REAL NOT NULL,
    waiting_time_seconds INTEGER,
    traffic_level TEXT NOT NULL,
    submitted_by INTEGER,
    FOREIGN KEY (submitted_by)
        REFERENCES application_users(user_id)
);

-- 3. VEHICLE COUNTS
CREATE TABLE IF NOT EXISTS vehicle_counts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id INTEGER NOT NULL UNIQUE,
    car_count INTEGER NOT NULL,
    bus_count INTEGER NOT NULL,
    motorcycle_count INTEGER NOT NULL,
    truck_count INTEGER NOT NULL,
    FOREIGN KEY (record_id)
        REFERENCES traffic_records(record_id)
);

-- 4. PREDICTIONS
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id INTEGER,
    predicted_traffic_level TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prediction_time TEXT NOT NULL,
    user_id INTEGER,
    FOREIGN KEY (record_id)
        REFERENCES traffic_records(record_id),
    FOREIGN KEY (user_id)
        REFERENCES application_users(user_id)
);

-- 5. SIGNAL DECISIONS
CREATE TABLE IF NOT EXISTS signal_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id INTEGER,
    junction TEXT NOT NULL,
    green_seconds INTEGER NOT NULL,
    decision_reason TEXT NOT NULL,
    decision_time TEXT NOT NULL,
    user_id INTEGER,
    FOREIGN KEY (record_id)
        REFERENCES traffic_records(record_id),
    FOREIGN KEY (user_id)
        REFERENCES application_users(user_id)
);

-- 6. EMERGENCY EVENTS
CREATE TABLE IF NOT EXISTS emergency_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id INTEGER,
    vehicle_type TEXT NOT NULL,
    route_status TEXT NOT NULL,
    event_time TEXT NOT NULL,
    notes TEXT,
    user_id INTEGER,
    FOREIGN KEY (record_id)
        REFERENCES traffic_records(record_id),
    FOREIGN KEY (user_id)
        REFERENCES application_users(user_id)
);

-- 7. ANALYTICS HISTORY
CREATE TABLE IF NOT EXISTS analytics_history (
    analytics_id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_name TEXT NOT NULL,
    result_summary TEXT NOT NULL,
    records_analyzed INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    user_id INTEGER,
    FOREIGN KEY (user_id)
        REFERENCES application_users(user_id)
);

-- 8. USER ACTIVITY
CREATE TABLE IF NOT EXISTS user_activity (
    activity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    activity_type TEXT NOT NULL,
    activity_details TEXT,
    activity_time TEXT NOT NULL,
    FOREIGN KEY (user_id)
        REFERENCES application_users(user_id)
);

-- 9. USEFUL INDEXES
CREATE INDEX IF NOT EXISTS idx_activity_user
ON user_activity(user_id);

CREATE INDEX IF NOT EXISTS idx_activity_time
ON user_activity(activity_time);



