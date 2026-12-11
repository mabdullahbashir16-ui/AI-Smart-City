
import random
import sqlite3
import subprocess
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from database.db import (
    initialize_database,
    count_traffic_records,
    insert_traffic_records,
    authenticate_user,
    create_user,
    get_all_users,
    set_user_active,
    log_activity,
    get_user_activity,
)

from modules.lahore_map import (
    LAHORE_JUNCTIONS,
    build_lahore_geo_map,
    build_lahore_pydeck,
    get_lahore_network,
)
from modules.module2_search import SMART_CITY_COORDS, SMART_CITY_WEIGHTED
from modules.module4_optimization import astar, astar_with_stats
from modules.module5_expert_fuzzy import (
    fuzzy_green_time,
    mamdani_fuzzy_details,
    traffic_expert,
)
from modules.module6_machine_learning import train_city_svm_and_kmeans
from modules.module7_neural_network import train_city_ann
from modules.module8_reinforcement_learning import train_smart_signal_rl
from modules.ai_studio_ui import render_ai_studio
from modules.visuals_3d import (
    build_3d_city_network_fig,
    build_3d_fuzzy_surface_fig,
    build_3d_ml_cluster_fig,
    build_3d_robot_grid_fig,
)
import plotly.graph_objects as go


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "traffic_data.csv"
DB_FILE = BASE_DIR / "database" / "smart_city.db"

st.set_page_config(
    page_title="AI Smart City Management",
    page_icon="🚦",
    layout="wide",
)


# ==================================================
# 1A. PROFESSIONAL SMART CITY THEME
# ==================================================

st.markdown(
    """
    <style>
    :root {
        --sc-bg: #050a14;
        --sc-panel: rgba(15, 25, 45, 0.78);
        --sc-panel-soft: rgba(22, 36, 62, 0.82);
        --sc-border: rgba(56, 189, 248, 0.22);
        --sc-text: #eaf2ff;
        --sc-muted: #94a3b8;
        --sc-blue: #38bdf8;
        --sc-cyan: #22d3ee;
        --sc-violet: #818cf8;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(34, 211, 238, 0.14) 0%, transparent 38%),
            radial-gradient(circle at 88% 12%, rgba(129, 140, 248, 0.14) 0%, transparent 40%),
            linear-gradient(160deg, #070d1a 0%, #0b1324 52%, #050912 100%);
        color: var(--sc-text);
    }
    [data-testid="stHeader"] {
        background: rgba(5, 10, 20, 0.75);
        backdrop-filter: blur(12px);
        border-bottom: 1px solid var(--sc-border);
    }
    [data-testid="stToolbar"] { right: 1rem; }
    .main .block-container {
        max-width: 1520px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(13, 24, 43, 0.96) 0%, rgba(7, 12, 24, 0.98) 100%);
        border-right: 1px solid var(--sc-border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--sc-muted);
    }
    h1, h2, h3 {
        color: #f8fafc !important;
        letter-spacing: -0.025em;
    }
    h1 {
        font-weight: 800 !important;
        background: linear-gradient(90deg, #f8fafc 0%, #38bdf8 55%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    h2, h3 { font-weight: 700 !important; }
    p, label, .stCaption, [data-testid="stMarkdownContainer"] {
        color: var(--sc-text);
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(18, 33, 58, 0.88), rgba(11, 20, 38, 0.92));
        backdrop-filter: blur(10px);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(34, 211, 238, 0.55);
    }
    [data-testid="stMetricLabel"] { color: #9ec5e6 !important; font-size: 0.86rem !important; }
    [data-testid="stMetricValue"] { color: #f8fafc !important; font-weight: 780; }
    [data-testid="stMetricDelta"] { font-weight: 600; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--sc-panel);
        backdrop-filter: blur(10px);
        border: 1px solid var(--sc-border);
        border-radius: 16px;
    }
    [data-testid="stForm"] {
        background: var(--sc-panel);
        backdrop-filter: blur(10px);
        border: 1px solid var(--sc-border);
        border-radius: 16px;
        padding: 1.2rem;
    }
    .stButton > button, .stFormSubmitButton > button {
        border: 1px solid rgba(34, 211, 238, 0.48);
        border-radius: 10px;
        background: linear-gradient(105deg, #0284c7 0%, #0891b2 55%, #4f46e5 100%);
        color: white;
        font-weight: 650;
        transition: all 0.2s ease;
        box-shadow: 0 4px 14px rgba(8, 145, 178, 0.25);
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        border-color: #67e8f9;
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(34, 211, 238, 0.35);
    }
    [data-testid="stTabs"] button[role="tab"] {
        background: rgba(15, 25, 45, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px 10px 0 0;
        color: #cbd5e1;
        padding: 0.45rem 0.85rem;
        font-weight: 600;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        background: linear-gradient(135deg, rgba(34, 211, 238, 0.2), rgba(79, 70, 229, 0.22));
        border-color: rgba(34, 211, 238, 0.55);
        color: #f8fafc !important;
    }
    [data-testid="stRadio"] label, [data-testid="stSelectbox"] label,
    [data-testid="stTextInput"] label, [data-testid="stNumberInput"] label,
    [data-testid="stSlider"] label { color: #cbd5e1 !important; }
    input, textarea, [data-baseweb="select"] > div {
        background-color: #0e192d !important;
        color: #edf5ff !important;
        border-color: rgba(56, 189, 248, 0.28) !important;
        border-radius: 9px !important;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--sc-border);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    hr { border-color: var(--sc-border) !important; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255,255,255,0.03);
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 0.4rem 0.6rem;
        margin: 0.14rem 0;
        transition: all 0.15s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(34, 211, 238, 0.12);
        border-color: rgba(34, 211, 238, 0.28);
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        background: rgba(30, 64, 91, 0.72);
    }
    .sc-hero {
        background: linear-gradient(125deg, rgba(14, 116, 144, 0.25), rgba(79, 70, 229, 0.22));
        border: 1px solid rgba(34, 211, 238, 0.35);
        border-radius: 16px;
        padding: 1rem 1.35rem;
        margin-bottom: 1.1rem;
    }
    .sc-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        background: rgba(34, 211, 238, 0.16);
        color: #67e8f9;
        border: 1px solid rgba(34, 211, 238, 0.35);
        margin-right: 0.4rem;
    }
    .stProgress > div > div > div > div { background-color: var(--sc-cyan); }
    @media (max-width: 768px) {
        .main .block-container { padding: 1rem 1rem 2rem; }
        [data-testid="stMetric"] { padding: 13px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize/migrate database and auto-seed if running on fresh cloud container.
initialize_database()
if count_traffic_records(DB_FILE) == 0 and DATA_FILE.exists():
    insert_traffic_records(DATA_FILE, DB_FILE)


# ==================================================
# 2. DATABASE FUNCTIONS
# ==================================================

def get_connection():
    connection = sqlite3.connect(str(DB_FILE))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def save_prediction(record_id, prediction, model_name, user_id):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions
            (record_id, predicted_traffic_level, model_name,
             prediction_time, user_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                record_id,
                str(prediction),
                model_name,
                datetime.now().isoformat(timespec="seconds"),
                user_id,
            ),
        )


def save_signal_decision(record_id, junction, seconds, reason, user_id):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO signal_decisions
            (record_id, junction, green_seconds, decision_reason,
             decision_time, user_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                junction,
                int(round(seconds)),
                reason,
                datetime.now().isoformat(timespec="seconds"),
                user_id,
            ),
        )


def save_emergency_event(record_id, vehicle_type, status, notes, user_id):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO emergency_events
            (record_id, vehicle_type, route_status, event_time, notes, user_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                vehicle_type,
                status,
                datetime.now().isoformat(timespec="seconds"),
                notes,
                user_id,
            ),
        )


def save_analytics(name, summary, records, user_id):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO analytics_history
            (analysis_name, result_summary, records_analyzed,
             created_at, user_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                name,
                summary,
                int(records),
                datetime.now().isoformat(timespec="seconds"),
                user_id,
            ),
        )


def save_manual_observation(
    user_id,
    junction,
    weather,
    vehicle_count,
    speed,
    occupancy,
    waiting,
    traffic_level,
):
    """Save an officer's manual traffic observation."""

    now = datetime.now()
    density = round(vehicle_count / 10, 2)

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO traffic_records (
                timestamp, hour, day_of_week, weather, junction,
                vehicle_count, average_speed_kmh, road_occupancy,
                density, waiting_time_seconds, traffic_level,
                submitted_by
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now.isoformat(timespec="seconds"),
                now.hour,
                now.strftime("%A"),
                weather,
                junction,
                vehicle_count,
                speed,
                occupancy,
                density,
                waiting,
                str(traffic_level),
                user_id,
            ),
        )

        record_id = cursor.lastrowid

        # Store a simple estimated vehicle breakdown.
        cars = round(vehicle_count * 0.45)
        buses = round(vehicle_count * 0.07)
        motorcycles = round(vehicle_count * 0.35)
        trucks = vehicle_count - cars - buses - motorcycles

        connection.execute(
            """
            INSERT INTO vehicle_counts (
                record_id, car_count, bus_count,
                motorcycle_count, truck_count
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (record_id, cars, buses, motorcycles, trucks),
        )

    return record_id


def latest_user_record_id(user_id):
    with get_connection() as connection:
        result = connection.execute(
            """
            SELECT record_id
            FROM traffic_records
            WHERE submitted_by = ?
            ORDER BY record_id DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()

    return result["record_id"] if result else None


def load_user_records(user_id):
    with get_connection() as connection:
        records = pd.read_sql_query(
            """
            SELECT *
            FROM traffic_records
            WHERE submitted_by = ?
            ORDER BY record_id DESC
            """,
            connection,
            params=(user_id,),
        )
    return records


def load_all_records():
    with get_connection() as connection:
        return pd.read_sql_query(
            "SELECT * FROM traffic_records ORDER BY record_id",
            connection,
        )


# ==================================================
# 3. LOGIN SYSTEM
# ==================================================

def login_screen():
    st.title("🚦 AI Smart City Management System")
    st.subheader("User Login")

    st.write(
        "Sign in using an account created by the system administrator."
    )

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", use_container_width=True)

    if submitted:
        user = authenticate_user(username, password)

        if user:
            st.session_state["user"] = user
            log_activity(user["user_id"], "Login", "User logged in")
            st.rerun()
        else:
            st.error("Invalid username or password, or account is inactive.")

    st.info(
        "Initial demo accounts — Admin: admin / Admin@123 | "
        "Traffic Officer: officer / Officer@123. "
        "The administrator can create additional officer accounts."
    )
    st.caption("Access is restricted to authorized system users.")


if "user" not in st.session_state:
    login_screen()
    st.stop()


user = st.session_state["user"]
USER_ID = user["user_id"]
IS_ADMIN = user["role"] == "Admin"


# Recheck account status on every application run.
with get_connection() as connection:
    active_check = connection.execute(
        """
        SELECT is_active
        FROM application_users
        WHERE user_id = ?
        """,
        (USER_ID,),
    ).fetchone()

if not active_check or not active_check["is_active"]:
    st.session_state.pop("user", None)
    st.error("Your account is inactive. Contact the administrator.")
    st.stop()


# ==================================================
# 4. DATASET AND MACHINE LEARNING
# ==================================================

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(DATA_FILE)


df = load_data()

if df.empty:
    st.error("Dataset not found. Check data/traffic_data.csv.")
    st.stop()


FEATURES = [
    "vehicle_count",
    "hour",
    "average_speed_kmh",
    "road_occupancy",
]


@st.cache_resource
def train_traffic_model(data):
    required = FEATURES + ["traffic_level"]
    clean = data[required].dropna().copy()

    if len(clean) < 10 or clean["traffic_level"].nunique() < 2:
        return None, None, None

    X = clean[FEATURES].copy()
    y = clean["traffic_level"].astype(object)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
    except ValueError:
        return None, None, None

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    baseline_prediction = y_train.mode()[0]
    baseline_accuracy = accuracy_score(
        y_test,
        [baseline_prediction] * len(y_test),
    )

    return model, accuracy, baseline_accuracy


model, model_accuracy, baseline_accuracy = train_traffic_model(df)


# ==================================================
# 5. SIDEBAR AND NAVIGATION
# ==================================================

st.sidebar.title("🚦 Smart City System")

st.sidebar.success(f"Logged in: {user['full_name']}")
st.sidebar.caption(f"Role: {user['role']}")

if st.sidebar.button("Logout", use_container_width=True):
    log_activity(USER_ID, "Logout", "User logged out")
    st.session_state.pop("user", None)
    st.rerun()


if IS_ADMIN:
    pages = [
        "Admin Dashboard",
        "Lahore Live Map & 3D Twin",
        "Main Dashboard",
        "Traffic Prediction",
        "Traffic Signal Control",
        "Emergency Vehicle Mode",
        "AI Module Demonstrations",
        "Traffic Analytics",
        "User Management",
        "Database History",
        "Performance Evaluation",
        "My Activity",
    ]
else:
    pages = [
        "Officer Dashboard",
        "Lahore Live Map & 3D Twin",
        "Traffic Prediction",
        "Traffic Signal Control",
        "Emergency Vehicle Mode",
        "AI Module Demonstrations",
        "Traffic Analytics",
        "My Observations",
        "My Activity",
    ]


page = st.sidebar.radio("Navigation", pages)

st.markdown(
    """
    <div class="sc-hero">
        <span class="sc-badge">LAHORE, PAKISTAN</span>
        <span class="sc-badge">LIVE TRAFFIC + 3D GEO MAP</span>
        <span class="sc-badge">10 AI MODULES + OPENCV + RL</span>
        <h1 style="margin:0.35rem 0 0.15rem 0;">Lahore AI Smart City Management System</h1>
        <p style="margin:0;color:#cbd5e1;">
            Real-time Lahore Junction Monitoring, 3D GIS Digital Twin, Rescue 1122 A* Dispatch,
            Fuzzy &amp; RL Signal Control, ML/ANN Prediction, and OpenCV Detection.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 6. ADMIN DASHBOARD
# ==================================================

if page == "Admin Dashboard":

    st.header("Administrator Dashboard")

    users = get_all_users()

    total_users = len(users)
    officers = sum(
        1 for account in users
        if account["role"] == "Traffic Officer"
    )
    active_users = sum(
        account["is_active"] for account in users
    )

    with get_connection() as connection:
        total_observations = connection.execute(
            "SELECT COUNT(*) FROM traffic_records"
        ).fetchone()[0]

        total_predictions = connection.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

        total_activities = connection.execute(
            "SELECT COUNT(*) FROM user_activity"
        ).fetchone()[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Accounts", total_users)
    c2.metric("Traffic Officers", officers)
    c3.metric("Traffic Observations", total_observations)
    c4.metric("AI Predictions", total_predictions)

    st.subheader("Account Overview")
    st.write(f"Active accounts: {active_users}")
    st.write(f"Recorded user activities: {total_activities}")

    st.subheader("Recent User Activity")
    activity = pd.DataFrame(get_user_activity(limit=20))

    if not activity.empty:
        st.dataframe(activity, use_container_width=True)
    else:
        st.info("No user activity recorded yet.")

    st.subheader("Registered Users")
    st.dataframe(
        pd.DataFrame(users).drop(
            columns=["created_by"],
            errors="ignore",
        ),
        use_container_width=True,
    )


# ==================================================
# 7. USER MANAGEMENT
# ==================================================

elif page == "User Management" and IS_ADMIN:

    st.header("User and Account Management")

    st.subheader("Create a New Account")

    with st.form("create_user_form"):
        full_name = st.text_input("Full Name")
        username = st.text_input("Username")
        password = st.text_input("Temporary Password", type="password")

        role = st.selectbox(
            "Account Role",
            ["Traffic Officer", "Admin"],
        )

        create_button = st.form_submit_button("Create Account")

    if create_button:
        try:
            new_user_id = create_user(
                username=username,
                password=password,
                full_name=full_name,
                role=role,
                created_by=USER_ID,
            )

            log_activity(
                USER_ID,
                "Account Created",
                f"Created {role} account: {username}",
            )

            st.success(
                f"Account created successfully. User ID: {new_user_id}"
            )
            st.rerun()

        except ValueError as error:
            st.error(str(error))

    st.divider()
    st.subheader("Manage Existing Accounts")

    users = get_all_users()

    for account in users:
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 2])

            c1.write(f"**{account['full_name']}**")
            c1.caption(
                f"Username: {account['username']} | "
                f"Role: {account['role']}"
            )

            if account["is_active"]:
                c2.success("Active")
            else:
                c2.warning("Inactive")

            if account["user_id"] != USER_ID:
                if account["is_active"]:
                    if c3.button(
                        "Deactivate",
                        key=f"deactivate_{account['user_id']}",
                    ):
                        set_user_active(account["user_id"], False)
                        log_activity(
                            USER_ID,
                            "Account Deactivated",
                            account["username"],
                        )
                        st.rerun()
                else:
                    if c3.button(
                        "Activate",
                        key=f"activate_{account['user_id']}",
                    ):
                        set_user_active(account["user_id"], True)
                        log_activity(
                            USER_ID,
                            "Account Activated",
                            account["username"],
                        )
                        st.rerun()
            else:
                c3.caption("Current account")


elif page == "Lahore Live Map & 3D Twin":

    st.header("Lahore Live Traffic Map & 3D Digital Twin")
    st.caption(
        "Real GPS coordinates across Lahore (Kalma Chowk, Canal Road, Gulberg, Model Town, "
        "Johar Town, Thokar, Mall Road, Airport). Toggle Live Stream for real-time simulated updates."
    )

    zones = list(LAHORE_JUNCTIONS.keys())
    c1, c2, c3, c4 = st.columns(4)
    origin = c1.selectbox("Origin Junction", zones, index=zones.index("Thokar Niaz Baig"))
    dest = c2.selectbox("Destination Junction", zones, index=zones.index("Services Hospital"))
    congested_hub = c3.selectbox("Peak Congestion Hub", zones, index=zones.index("Kalma Chowk"))
    congestion = c4.slider("Hub Congestion Penalty", 1.0, 2.5, 1.4, 0.1)

    m_col1, m_col2, m_col3 = st.columns([2, 1, 1])
    map_mode = m_col1.radio(
        "Map View Mode",
        [
            "Real Lahore 3D Map (PyDeck)",
            "Real Lahore Street Map (OpenStreetMap)",
            "Offline 3D Wireframe Twin",
        ],
        horizontal=True,
    )
    live_auto = m_col2.toggle("Live Stream (3s)", value=False)
    if m_col3.button("Simulate Next Tick", use_container_width=True):
        st.session_state["live_tick"] = st.session_state.get("live_tick", 0) + 1

    _, dyn_graph, dyn_coords = get_lahore_network(congestion_factor=congestion, congested_hub=congested_hub)

    def h_lahore(node):
        x1, y1, _ = dyn_coords[node]
        x2, y2, _ = dyn_coords[dest]
        return round(float(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5), 2)

    path, cost, explored, _ = astar_with_stats(dyn_graph, h_lahore, origin, dest)

    def _render_live_lahore_view():
        tick = st.session_state.get("live_tick", 0)
        if live_auto:
            tick += 1
            st.session_state["live_tick"] = tick
        rng_live = random.Random(1000 + tick)
        live_loads = {
            name: max(18, min(115, info["base_load"] + rng_live.randint(-16, 18) + (15 if name == congested_hub else 0)))
            for name, info in LAHORE_JUNCTIONS.items()
        }
        busiest_now = max(live_loads, key=live_loads.get)
        avg_load = round(sum(live_loads.values()) / len(live_loads), 1)

        # Move simulated Rescue 1122 ambulance along the A* path
        veh_pos = None
        active_hub = origin
        if path:
            step_idx = tick % len(path)
            active_hub = path[step_idx]
            veh_pos = (LAHORE_JUNCTIONS[active_hub]["lat"], LAHORE_JUNCTIONS[active_hub]["lon"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("A* Route Distance", f"{cost} km")
        k2.metric("Busiest Lahore Hub", busiest_now, f"{live_loads[busiest_now]} veh/min")
        k3.metric("Citywide Avg Flow", f"{avg_load} veh/min")
        k4.metric("Live Ambulance Position", active_hub, f"Tick #{tick}")

        if path:
            st.success(f"Optimal Lahore Route: **{' → '.join(path)}** ({explored} nodes explored)")

        if map_mode == "Real Lahore 3D Map (PyDeck)":
            st.pydeck_chart(build_lahore_pydeck(path, live_loads), use_container_width=True)
        elif map_mode == "Real Lahore Street Map (OpenStreetMap)":
            st.plotly_chart(build_lahore_geo_map(path, live_loads, veh_pos), use_container_width=True)
        else:
            st.plotly_chart(
                build_3d_city_network_fig(path, dyn_coords, dyn_graph, "Offline 3D Lahore Network Twin"),
                use_container_width=True,
            )

        live_table = pd.DataFrame([
            {
                "Lahore Junction": n,
                "Area": LAHORE_JUNCTIONS[n]["zone"],
                "Live Flow (veh/min)": live_loads[n],
                "Status": "HIGH" if live_loads[n] >= 80 else "MEDIUM" if live_loads[n] >= 55 else "LOW",
                "Recommended Green": f"{fuzzy_green_time(live_loads[n], 45)}s",
            }
            for n in zones
        ])
        st.dataframe(live_table, use_container_width=True, hide_index=True)

    if live_auto:
        @st.fragment(run_every=3)
        def _live_fragment():
            _render_live_lahore_view()
        _live_fragment()
    else:
        _render_live_lahore_view()


# ==================================================
# 8. MAIN DASHBOARD
# ==================================================

elif page == "Main Dashboard":

    st.header("City Traffic Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", f"{len(df):,}")
    c2.metric("Average Vehicles", f"{df['vehicle_count'].mean():.1f}")
    c3.metric(
        "Average Speed",
        f"{df['average_speed_kmh'].mean():.1f} km/h",
    )

    high_count = (
        df["traffic_level"].astype(str).str.lower() == "high"
    ).sum()

    c4.metric("High Traffic Records", f"{high_count:,}")

    st.subheader("Traffic Level Distribution")

    fig, ax = plt.subplots()
    df["traffic_level"].value_counts().plot(kind="bar", ax=ax)
    ax.set_xlabel("Traffic Level")
    ax.set_ylabel("Number of Records")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Recent Traffic Records")
    st.dataframe(df.tail(10), use_container_width=True)


# ==================================================
# 9. TRAFFIC PREDICTION AND MANUAL OBSERVATION
# ==================================================

elif page in ["Traffic Prediction", "Officer Dashboard"]:

    st.header("AI Traffic Prediction and Manual Reporting")

    if page == "Officer Dashboard":
        st.info(
            "Submit a traffic observation below, then use the AI "
            "prediction and other traffic management tools."
        )

    if model is None:
        st.error("Unable to train the model with the available data.")
    else:
        st.success(
            f"Random Forest model accuracy: {model_accuracy:.2%}"
        )

        st.subheader("Enter Traffic Observation")

        with st.form("traffic_observation_form"):

            c1, c2 = st.columns(2)

            with c1:
                junction = st.selectbox(
                    "Lahore Junction",
                    [
                        "Kalma Chowk",
                        "Liberty Main Blvd",
                        "Canal Road (PU Bridge)",
                        "Mall Road (GPO Chowk)",
                        "Model Town (Ferozepur Rd)",
                        "Thokar Niaz Baig",
                        "Johar Town (Bahria Campus)",
                        "DHA Phase 3 / Ghazi Rd",
                    ],
                )

                vehicle_count = st.number_input(
                    "Number of Vehicles",
                    min_value=0,
                    max_value=150,
                    value=45,
                )

                speed = st.number_input(
                    "Average Speed (km/h)",
                    min_value=0.0,
                    max_value=100.0,
                    value=35.0,
                )

            with c2:
                weather = st.selectbox(
                    "Weather",
                    ["Clear", "Cloudy", "Rainy", "Foggy"],
                )

                occupancy = st.slider(
                    "Road Occupancy (%)",
                    0,
                    100,
                    65,
                )

                waiting = st.slider(
                    "Waiting Time (seconds)",
                    0,
                    180,
                    45,
                )

            submit_observation = st.form_submit_button(
                "Submit Observation and Predict",
                use_container_width=True,
            )

        if submit_observation:
            occupancy_frac = round(occupancy / 100.0, 3)

            sample = pd.DataFrame([{
                "vehicle_count": vehicle_count,
                "hour": datetime.now().hour,
                "average_speed_kmh": speed,
                "road_occupancy": occupancy_frac,
            }])

            prediction = model.predict(sample)[0]

            record_id = save_manual_observation(
                USER_ID,
                junction,
                weather,
                vehicle_count,
                speed,
                occupancy_frac,
                waiting,
                prediction,
            )

            save_prediction(
                record_id,
                prediction,
                "Random Forest",
                USER_ID,
            )

            log_activity(
                USER_ID,
                "Traffic Observation",
                f"Junction: {junction}; "
                f"Vehicles: {vehicle_count}; "
                f"Prediction: {prediction}",
            )

            st.session_state["last_prediction"] = str(prediction)
            st.session_state["last_record_id"] = record_id
            st.rerun()

        if "last_prediction" in st.session_state:
            st.success(
                f"Latest predicted traffic level: "
                f"{st.session_state['last_prediction']}"
            )
            st.caption(
                f"Observation ID: {st.session_state['last_record_id']}"
            )

        st.subheader("Prediction Using Custom Values")

        vehicle_count = st.slider(
            "Vehicles for prediction",
            0, 150, 45,
            key="custom_vehicle",
        )
        hour = st.slider(
            "Hour of Day",
            0, 23, 17,
            key="custom_hour",
        )
        speed = st.slider(
            "Average Speed",
            0, 100, 35,
            key="custom_speed",
        )
        occupancy = st.slider(
            "Road Occupancy",
            0, 100, 65,
            key="custom_occupancy",
        )

        if st.button("Predict Custom Traffic Level"):
            occupancy_frac = round(occupancy / 100.0, 3)
            sample = pd.DataFrame([{
                "vehicle_count": vehicle_count,
                "hour": hour,
                "average_speed_kmh": speed,
                "road_occupancy": occupancy_frac,
            }])

            prediction = model.predict(sample)[0]
            probabilities = model.predict_proba(sample)[0]

            st.subheader(f"Predicted Traffic: {prediction}")

            probability_data = pd.DataFrame({
                "Traffic Level": model.classes_,
                "Probability": probabilities,
            })

            st.bar_chart(
                probability_data.set_index("Traffic Level")
            )

            record_id = latest_user_record_id(USER_ID)

            save_prediction(
                record_id,
                prediction,
                "Random Forest",
                USER_ID,
            )

            log_activity(
                USER_ID,
                "Custom Traffic Prediction",
                f"Predicted traffic: {prediction}",
            )

            st.success("Prediction saved.")


# ==================================================
# 10. FUZZY TRAFFIC SIGNAL CONTROL
# ==================================================

elif page == "Traffic Signal Control":

    st.header("Intelligent Traffic Signal Optimization")

    st.write(
        "Enter the number of vehicles waiting on each road."
    )

    roads = ["North", "South", "East", "West"]
    counts = {}
    columns = st.columns(4)

    for i, road in enumerate(roads):
        with columns[i]:
            counts[road] = st.number_input(
                f"{road} Road Vehicles",
                min_value=0,
                max_value=200,
                value=20,
                key=f"fuzzy_{road}",
            )

    waiting = st.slider(
        "Estimated waiting time (seconds)",
        0, 180, 45,
    )
    emergency_present = st.checkbox("Emergency vehicle detected on approach")

    if st.button("Optimize Traffic Signals"):

        busiest_road = max(counts, key=counts.get)
        busiest_count = counts[busiest_road]

        if sum(counts.values()) == 0:
            st.warning("No vehicles detected.")
        else:
            fuzzy_res = mamdani_fuzzy_details(
                busiest_count,
                round(busiest_count / 4.0, 2),
                waiting,
                emergency_present,
            )
            green_time = fuzzy_res["green_seconds"]
            expert_decision = fuzzy_res["expert_advice"]

            st.success(f"Priority Road: {busiest_road} ({fuzzy_res['engine']})")
            st.metric(
                "Recommended Green Time",
                f"{green_time} seconds",
            )
            st.info(f"Expert System: {expert_decision}")
            st.bar_chart(pd.Series(counts, name="Vehicles"))
            st.plotly_chart(
                build_3d_fuzzy_surface_fig(busiest_count, waiting, green_time),
                use_container_width=True,
            )

            record_id = latest_user_record_id(USER_ID)

            save_signal_decision(
                record_id,
                "Four-Way Junction",
                green_time,
                f"{busiest_road} priority. {expert_decision}",
                USER_ID,
            )

            log_activity(
                USER_ID,
                "Signal Optimization",
                f"Priority: {busiest_road}; Green time: {green_time}",
            )

            st.success("Signal decision saved.")


# ==================================================
# 11. EMERGENCY VEHICLE AND A* ROUTING
# ==================================================

elif page == "Emergency Vehicle Mode":

    st.header("Lahore Emergency Vehicle & Rescue 1122 Route Planning")
    st.write("A* search plans optimal corridors across both the Lahore road map and an obstacle grid.")

    ec1, ec2, ec3 = st.columns(3)
    emergency_type = ec1.selectbox(
        "Emergency Unit",
        ["Rescue 1122 Ambulance", "Fire Brigade", "Punjab Police"],
    )
    lhr_zones = list(LAHORE_JUNCTIONS.keys())
    em_origin = ec2.selectbox("Dispatch From", lhr_zones, index=lhr_zones.index("Johar Town (Bahria Campus)"))
    em_goal = ec3.selectbox("Target Hospital / Site", lhr_zones, index=lhr_zones.index("Jinnah Hospital"))

    _, lhr_w, lhr_c = get_lahore_network()

    def _h_em(n):
        x1, y1, _ = lhr_c[n]
        x2, y2, _ = lhr_c[em_goal]
        return round(float(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5), 2)

    lhr_path, lhr_cost, _, _ = astar_with_stats(lhr_w, _h_em, em_origin, em_goal)
    if lhr_path:
        st.success(f"Lahore {emergency_type} Corridor ({lhr_cost} km): **{' → '.join(lhr_path)}**")
        st.plotly_chart(
            build_lahore_geo_map(lhr_path, title=f"Lahore {emergency_type} Dispatch Corridor"),
            use_container_width=True,
        )

    st.info("Simulation road grid: 5 × 5")

    grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]

    start = (0, 0)
    goal = (4, 4)

    def get_neighbors(position):
        row, col = position

        possible = [
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ]

        return [
            ((r, c), 1)
            for r, c in possible
            if 0 <= r < 5
            and 0 <= c < 5
            and grid[r][c] == 0
        ]

    graph = {}

    for row in range(5):
        for col in range(5):
            if grid[row][col] == 0:
                position = (row, col)
                graph[position] = get_neighbors(position)

    def heuristic(position):
        return (
            abs(position[0] - goal[0])
            + abs(position[1] - goal[1])
        )

    if st.button("Find Emergency Route"):

        path, cost = astar(graph, heuristic, start, goal)

        if path is None:
            st.error("No available route found.")
            status = "No route found"
            notes = "A* could not find a path."
        else:
            st.success(f"Route found for {emergency_type}!")
            st.metric("Route Distance", f"{cost} grid steps")

            display_grid = []

            for row in range(5):
                line = []

                for col in range(5):
                    position = (row, col)

                    if position == start:
                        symbol = "S"
                    elif position == goal:
                        symbol = "E"
                    elif position in path:
                        symbol = "P"
                    elif grid[row][col] == 1:
                        symbol = "#"
                    else:
                        symbol = "."

                    line.append(symbol)

                display_grid.append(line)

            st.write(
                "**S** = Start | **E** = Destination | "
                "**P** = Route | **#** = Blocked road"
            )

            st.dataframe(
                pd.DataFrame(display_grid),
                use_container_width=True,
                hide_index=True,
            )

            st.write("Route coordinates:")
            st.code(str(path))
            st.plotly_chart(
                build_3d_robot_grid_fig(grid, path, start, goal, f"3D Emergency Route — {emergency_type}"),
                use_container_width=True,
            )

            status = "Route found"
            notes = f"A* route: {path}; distance: {cost}"

        save_emergency_event(
            latest_user_record_id(USER_ID),
            emergency_type,
            status,
            notes,
            USER_ID,
        )

        log_activity(
            USER_ID,
            "Emergency Route Planning",
            f"{emergency_type}: {status}",
        )

        st.success("Emergency event saved.")


# ==================================================
# 12. AI MODULE DEMONSTRATIONS
# ==================================================

elif page == "AI Module Demonstrations":

    render_ai_studio(df)

    st.divider()
    with st.expander("CLI Batch Runner (run_demos.py — Standard Output Verification)"):
        if st.button("Run All CLI AI Demonstrations"):
            runner = BASE_DIR / "run_demos.py"
            if runner.exists():
                with st.spinner("Running demonstrations..."):
                    result = subprocess.run(
                        [sys.executable, str(runner)],
                        cwd=str(BASE_DIR),
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                if result.returncode == 0:
                    st.success("AI demonstrations completed.")
                    st.code(result.stdout)
                    log_activity(
                        USER_ID,
                        "AI Demonstrations",
                        "Ran all ten AI module demonstrations",
                    )
                else:
                    st.error("A module encountered an error.")
                    st.code(result.stderr)
            else:
                st.error("run_demos.py not found.")


# ==================================================
# 13. TRAFFIC ANALYTICS
# ==================================================

elif page == "Traffic Analytics":

    st.header("Traffic Data Analytics")

    st.subheader("Average Speed by Weather")

    weather_speed = (
        df.groupby("weather")["average_speed_kmh"]
        .mean()
        .sort_values()
    )

    st.bar_chart(weather_speed)

    st.subheader("Average Vehicles by Hour")

    hourly = (
        df.groupby("hour")["vehicle_count"]
        .mean()
        .sort_index()
    )

    st.line_chart(hourly)

    st.subheader("Traffic Level Summary")

    summary = df.groupby("traffic_level").agg(
        Total_Records=("record_id", "count"),
        Average_Vehicles=("vehicle_count", "mean"),
        Average_Speed=("average_speed_kmh", "mean"),
    ).round(2)

    st.dataframe(summary, use_container_width=True)

    if st.button("Save Analytics Report"):
        save_analytics(
            "Traffic Summary",
            summary.to_json(),
            len(df),
            USER_ID,
        )

        log_activity(
            USER_ID,
            "Analytics Report",
            "Saved traffic analytics report",
        )

        st.success("Analytics report saved.")

    st.download_button(
        "Download Traffic Dataset",
        data=df.to_csv(index=False),
        file_name="traffic_data.csv",
        mime="text/csv",
    )


# ==================================================
# 14. DATABASE HISTORY - ADMIN ONLY
# ==================================================

elif page == "Database History" and IS_ADMIN:

    st.header("Database Management and History")

    tables = [
        "traffic_records",
        "vehicle_counts",
        "predictions",
        "signal_decisions",
        "emergency_events",
        "analytics_history",
    ]

    for table in tables:
        st.subheader(table.replace("_", " ").title())

        with get_connection() as connection:
            history = pd.read_sql_query(
                f"SELECT * FROM {table} ORDER BY 1 DESC LIMIT 50",
                connection,
            )

        if history.empty:
            st.info("No records available yet.")
        else:
            st.dataframe(history, use_container_width=True)


# ==================================================
# 15. PERFORMANCE EVALUATION - ADMIN ONLY
# ==================================================

elif page == "Performance Evaluation" and IS_ADMIN:

    st.header("AI System Performance Evaluation")

    if model is None:
        st.error("Model evaluation is unavailable.")
    else:
        svm_eval = train_city_svm_and_kmeans(df, kernel="rbf")
        ann_eval = train_city_ann(df, epochs=100, lr=0.09)
        rl_eval = train_smart_signal_rl(episodes=400)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Random Forest Accuracy", f"{model_accuracy:.2%}")
        c2.metric("SVM (RBF) Accuracy", f"{svm_eval['accuracy']:.2%}")
        c3.metric("Backprop ANN Accuracy", f"{ann_eval['accuracy']:.2%}")
        c4.metric("Majority Baseline", f"{baseline_accuracy:.2%}")

        comparison = pd.DataFrame({
            "Method": [
                "Random Forest",
                "SVM (RBF)",
                "Backprop ANN (NumPy MLP)",
                "Majority-Class Baseline",
            ],
            "Accuracy": [
                model_accuracy,
                svm_eval["accuracy"],
                ann_eval["accuracy"],
                baseline_accuracy,
            ],
        })

        st.subheader("Multi-Model Traffic Prediction Comparison")
        fig_cmp = go.Figure(
            data=[go.Bar(x=comparison["Method"], y=comparison["Accuracy"], marker_color=["#22d3ee", "#818cf8", "#10b981", "#64748b"])]
        )
        fig_cmp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.65)",
            font=dict(color="#e2e8f0"),
            yaxis_title="Test Accuracy",
            height=340,
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        st.subheader("Signal Timing: Fixed-Time vs Fuzzy vs Q-Learning RL")
        r1, r2, r3 = st.columns(3)
        r1.metric("Fixed-Time Avg Wait", f"{rl_eval['avg_fixed_wait']} s")
        r2.metric("Q-Learning Avg Wait", f"{rl_eval['avg_rl_wait']} s")
        r3.metric("RL Wait Reduction", f"{rl_eval['wait_reduction_pct']}%")

        traffic_groups = df.groupby("traffic_level")["vehicle_count"].mean()

        signal_comparison = []

        for level, vehicles in traffic_groups.items():
            ai_seconds = fuzzy_green_time(float(vehicles))

            signal_comparison.append({
                "Traffic Level": level,
                "Traditional Green Seconds": 30,
                "AI Fuzzy Green Seconds": ai_seconds,
            })

        signal_df = pd.DataFrame(signal_comparison)

        st.subheader("Traditional vs AI Signal Timing")
        st.dataframe(signal_df, use_container_width=True)
        st.bar_chart(signal_df.set_index("Traffic Level"))

        st.caption(
            "This is a simulation-based comparison, not a measurement "
            "of real-world congestion reduction."
        )

        if st.button("Save Performance Evaluation"):
            save_analytics(
                "AI Performance Evaluation",
                (
                    f"Random Forest accuracy: {model_accuracy:.4f}; "
                    f"Baseline accuracy: {baseline_accuracy:.4f}; "
                    f"Signal comparison: {signal_df.to_dict('records')}"
                ),
                len(df),
                USER_ID,
            )

            log_activity(
                USER_ID,
                "Performance Evaluation",
                "Saved AI performance evaluation",
            )

            st.success("Performance evaluation saved.")


# ==================================================
# 16. OFFICER OBSERVATIONS
# ==================================================

elif page == "My Observations":

    st.header("My Submitted Traffic Observations")

    observations = load_user_records(USER_ID)

    if observations.empty:
        st.info("You have not submitted any observations yet.")
    else:
        st.metric("My Submitted Observations", len(observations))

        st.dataframe(
            observations,
            use_container_width=True,
        )

        st.download_button(
            "Download My Observations",
            data=observations.to_csv(index=False),
            file_name="my_traffic_observations.csv",
            mime="text/csv",
        )


# ==================================================
# 17. USER ACTIVITY
# ==================================================

elif page == "My Activity":

    st.header("My Account Activity")

    activity = pd.DataFrame(
        get_user_activity(USER_ID, limit=200)
    )

    if activity.empty:
        st.info("No activity recorded yet.")
    else:
        st.dataframe(
            activity,
            use_container_width=True,
        )

        st.download_button(
            "Download My Activity",
            data=activity.to_csv(index=False),
            file_name="my_activity.csv",
            mime="text/csv",
        )


# ==================================================
# 18. SIDEBAR FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption("AI-Based Smart City Management System")
st.sidebar.caption("Academic Project Demonstration")
st.sidebar.caption(f"Dataset: {len(df):,} synthetic records")
