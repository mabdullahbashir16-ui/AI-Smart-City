
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "traffic_data.csv"
DB_FILE = BASE_DIR / "database" / "smart_city.db"

st.set_page_config(
    page_title="AI Smart City Management",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 AI-Based Smart City Management System")
st.caption("Intelligent traffic monitoring, prediction and signal management")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        return pd.DataFrame()

    return pd.read_csv(DATA_FILE)


df = load_data()

if df.empty:
    st.error("Traffic dataset not found. Check data/traffic_data.csv.")
    st.stop()

# --------------------------------------------------
# DATABASE SETUP
# --------------------------------------------------

def setup_database():
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_FILE) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS dashboard_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_event(event_type, description):
    with sqlite3.connect(DB_FILE) as connection:
        connection.execute(
            """
            INSERT INTO dashboard_events (event_type, description)
            VALUES (?, ?)
            """,
            (event_type, description)
        )


def get_events():
    with sqlite3.connect(DB_FILE) as connection:
        return pd.read_sql_query(
            "SELECT * FROM dashboard_events ORDER BY id DESC LIMIT 100",
            connection
        )


setup_database()

# --------------------------------------------------
# TRAIN TRAFFIC PREDICTION MODEL
# --------------------------------------------------

FEATURES = [
    "vehicle_count",
    "hour",
    "average_speed_kmh",
    "road_occupancy"
]

@st.cache_resource
def train_model(data):
    required = FEATURES + ["traffic_level"]

    clean = data[required].dropna().copy()

    X = clean[FEATURES]
    y = clean["traffic_level"]

    if len(clean) < 10 or y.nunique() < 2:
        return None, None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, list(model.classes_)


model, accuracy, classes = train_model(df)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Main Dashboard",
        "Traffic Prediction",
        "Traffic Signal Control",
        "Emergency Vehicle Mode",
        "AI Module Demonstrations",
        "Traffic Analytics",
        "Database History"
    ]
)

# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

if page == "Main Dashboard":

    st.header("City Traffic Overview")

    total_records = len(df)
    average_vehicles = df["vehicle_count"].mean()
    average_speed = df["average_speed_kmh"].mean()

    high_traffic = (
        df["traffic_level"].astype(str).str.lower() == "high"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", f"{total_records:,}")
    c2.metric("Average Vehicles", f"{average_vehicles:.1f}")
    c3.metric("Average Speed", f"{average_speed:.1f} km/h")
    c4.metric("High Traffic Records", f"{high_traffic:,}")

    st.subheader("Traffic Level Distribution")

    traffic_counts = df["traffic_level"].value_counts()

    fig, ax = plt.subplots()
    traffic_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Traffic Level")
    ax.set_ylabel("Number of Records")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Recent Traffic Records")
    st.dataframe(df.tail(10), use_container_width=True)

# --------------------------------------------------
# TRAFFIC PREDICTION
# --------------------------------------------------

elif page == "Traffic Prediction":

    st.header("AI Traffic Congestion Prediction")

    if model is None:
        st.error("Not enough valid data to train the prediction model.")
    else:
        st.success(f"Model trained. Test accuracy: {accuracy:.2%}")

        vehicle_count = st.slider(
            "Number of Vehicles",
            0, 150, 45
        )

        hour = st.slider("Hour of Day", 0, 23, 17)

        speed = st.slider(
            "Average Speed (km/h)",
            0, 100, 35
        )

        occupancy = st.slider(
            "Road Occupancy (%)",
            0, 100, 65
        )

        if st.button("Predict Traffic Level"):
            sample = pd.DataFrame([{
                "vehicle_count": vehicle_count,
                "hour": hour,
                "average_speed_kmh": speed,
                "road_occupancy": occupancy
            }])

            result = model.predict(sample)[0]

            st.subheader(f"Predicted Traffic: {result}")

            probabilities = model.predict_proba(sample)[0]

            probability_data = pd.DataFrame({
                "Traffic Level": model.classes_,
                "Probability": probabilities
            })

            st.bar_chart(
                probability_data.set_index("Traffic Level")
            )

            save_event(
                "Traffic Prediction",
                f"Predicted {result}; vehicles={vehicle_count}"
            )

# --------------------------------------------------
# TRAFFIC SIGNAL CONTROL
# --------------------------------------------------

elif page == "Traffic Signal Control":

    st.header("Intelligent Traffic Signal Management")

    st.write("Enter the vehicle count for each road.")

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
                key=f"signal_{road}"
            )

    if st.button("Calculate Signal Timing"):
        busiest_road = max(counts, key=counts.get)
        total = sum(counts.values())

        if total == 0:
            st.warning("No vehicles detected.")
        else:
            green_time = 20 + (
                counts[busiest_road] / total
            ) * 40

            green_time = min(60, max(20, green_time))

            st.success(
                f"Priority Road: {busiest_road}"
            )

            st.metric(
                "Recommended Green Time",
                f"{green_time:.0f} seconds"
            )

            st.bar_chart(
                pd.Series(counts, name="Vehicles")
            )

            save_event(
                "Signal Decision",
                f"{busiest_road} priority, {green_time:.0f} seconds"
            )

# --------------------------------------------------
# EMERGENCY VEHICLE MODE
# --------------------------------------------------

elif page == "Emergency Vehicle Mode":

    st.header("Emergency Vehicle Priority")

    st.info(
        "This simulation demonstrates how the system "
        "can prioritize an emergency vehicle."
    )

    emergency_type = st.selectbox(
        "Emergency Vehicle",
        ["Ambulance", "Fire Truck", "Police Vehicle"]
    )

    road = st.selectbox(
        "Emergency Vehicle Road",
        ["North", "South", "East", "West"]
    )

    if st.button("Activate Emergency Priority"):
        st.success(
            f"{emergency_type} detected on {road} Road."
        )

        st.warning(
            f"Simulation: Give {road} Road priority "
            "and temporarily hold conflicting traffic."
        )

        save_event(
            "Emergency Event",
            f"{emergency_type} on {road} Road"
        )

# --------------------------------------------------
# AI MODULE DEMONSTRATIONS
# --------------------------------------------------

elif page == "AI Module Demonstrations":

    st.header("AI Laboratory")

    st.write(
        "Run the existing Python demonstrations "
        "for the ten AI project modules."
    )

    module_names = [
        "AI Foundations and Intelligent Agents",
        "BFS, DFS, UCS and Vacuum World",
        "Minimax and Alpha-Beta / Tic-Tac-Toe",
        "A*, Greedy, TSP, 8 Queens and 8 Puzzle",
        "Expert Systems and Fuzzy Logic",
        "SVM and K-Means",
        "Artificial Neural Network",
        "Q-Learning",
        "Computer Vision and Emergency Robot",
        "Data Science and Traffic Analytics"
    ]

    for i, name in enumerate(module_names, start=1):
        st.write(f"**Module {i}:** {name}")

    if st.button("Run All Module Demonstrations"):
        runner = BASE_DIR / "run_demos.py"

        if not runner.exists():
            st.error("run_demos.py was not found.")
        else:
            with st.spinner("Running AI demonstrations..."):
                result = subprocess.run(
                    [sys.executable, str(runner)],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    timeout=120
                )

            if result.returncode == 0:
                st.success("All demonstrations finished.")
                st.code(result.stdout)
            else:
                st.error("A demonstration encountered an error.")
                st.code(result.stderr)

# --------------------------------------------------
# TRAFFIC ANALYTICS
# --------------------------------------------------

elif page == "Traffic Analytics":

    st.header("Traffic Data Analytics")

    st.subheader("Average Speed by Weather")

    weather_speed = (
        df.groupby("weather")["average_speed_kmh"]
        .mean()
        .sort_values()
    )

    st.bar_chart(weather_speed)

    st.subheader("Average Vehicle Count by Hour")

    hourly = (
        df.groupby("hour")["vehicle_count"]
        .mean()
        .sort_index()
    )

    st.line_chart(hourly)

    st.subheader("Traffic Level Summary")

    st.dataframe(
        df.groupby("traffic_level")
        .agg(
            Total_Records=("record_id", "count"),
            Average_Vehicles=("vehicle_count", "mean"),
            Average_Speed=("average_speed_kmh", "mean")
        ).round(2),
        use_container_width=True
    )

    st.download_button(
        "Download Traffic Dataset",
        data=df.to_csv(index=False),
        file_name="traffic_data.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# DATABASE HISTORY
# --------------------------------------------------

elif page == "Database History":

    st.header("System Event History")

    events = get_events()

    if events.empty:
        st.info("No dashboard events have been recorded yet.")
    else:
        st.dataframe(events, use_container_width=True)

        st.download_button(
            "Download Event History",
            data=events.to_csv(index=False),
            file_name="smart_city_event_history.csv",
            mime="text/csv"
        )

st.sidebar.divider()
st.sidebar.caption("AI-Based Smart City Management System")
st.sidebar.caption("Academic Project Demonstration")
