"""Lahore, Pakistan real-GPS road network and interactive 2D/3D geographic maps."""

from __future__ import annotations

import math
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk

# Real GPS coordinates (lat, lon) and baseline congestion height for key Lahore hubs
LAHORE_JUNCTIONS: dict[str, dict] = {
    "Minar-e-Pakistan": {"lat": 31.5925, "lon": 74.3095, "zone": "Walled City", "base_load": 72},
    "Mall Road (GPO Chowk)": {"lat": 31.5644, "lon": 74.3247, "zone": "Central Lahore", "base_load": 80},
    "Services Hospital": {"lat": 31.5468, "lon": 74.3318, "zone": "Jail Road", "base_load": 68},
    "Liberty Main Blvd": {"lat": 31.5112, "lon": 74.3422, "zone": "Gulberg III", "base_load": 86},
    "Gaddafi Stadium": {"lat": 31.5137, "lon": 74.3333, "zone": "Gulberg", "base_load": 64},
    "Kalma Chowk": {"lat": 31.5034, "lon": 74.3311, "zone": "Ferozepur / Canal", "base_load": 92},
    "Canal Road (PU Bridge)": {"lat": 31.5008, "lon": 74.3055, "zone": "New Campus", "base_load": 76},
    "Model Town (Ferozepur Rd)": {"lat": 31.4835, "lon": 74.3264, "zone": "Model Town", "base_load": 78},
    "Jinnah Hospital": {"lat": 31.4848, "lon": 74.2974, "zone": "Allama Iqbal Town", "base_load": 74},
    "Johar Town (Bahria Campus)": {"lat": 31.4697, "lon": 74.2728, "zone": "Johar Town", "base_load": 70},
    "Thokar Niaz Baig": {"lat": 31.4718, "lon": 74.2422, "zone": "Motorway M-2 Entry", "base_load": 88},
    "DHA Phase 3 / Ghazi Rd": {"lat": 31.4748, "lon": 74.3765, "zone": "DHA Lahore", "base_load": 66},
    "Allama Iqbal Airport": {"lat": 31.5216, "lon": 74.4036, "zone": "Cantt / Ring Rd", "base_load": 62},
}

LAHORE_ROADS: list[tuple[str, str]] = [
    ("Minar-e-Pakistan", "Mall Road (GPO Chowk)"),
    ("Minar-e-Pakistan", "Thokar Niaz Baig"),
    ("Mall Road (GPO Chowk)", "Services Hospital"),
    ("Mall Road (GPO Chowk)", "Canal Road (PU Bridge)"),
    ("Services Hospital", "Gaddafi Stadium"),
    ("Services Hospital", "Liberty Main Blvd"),
    ("Services Hospital", "Allama Iqbal Airport"),
    ("Liberty Main Blvd", "Gaddafi Stadium"),
    ("Liberty Main Blvd", "Kalma Chowk"),
    ("Liberty Main Blvd", "Allama Iqbal Airport"),
    ("Gaddafi Stadium", "Kalma Chowk"),
    ("Kalma Chowk", "Canal Road (PU Bridge)"),
    ("Kalma Chowk", "Model Town (Ferozepur Rd)"),
    ("Kalma Chowk", "DHA Phase 3 / Ghazi Rd"),
    ("Canal Road (PU Bridge)", "Jinnah Hospital"),
    ("Canal Road (PU Bridge)", "Thokar Niaz Baig"),
    ("Model Town (Ferozepur Rd)", "Jinnah Hospital"),
    ("Model Town (Ferozepur Rd)", "DHA Phase 3 / Ghazi Rd"),
    ("Jinnah Hospital", "Johar Town (Bahria Campus)"),
    ("Johar Town (Bahria Campus)", "Thokar Niaz Baig"),
    ("Johar Town (Bahria Campus)", "Model Town (Ferozepur Rd)"),
    ("DHA Phase 3 / Ghazi Rd", "Allama Iqbal Airport"),
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def get_lahore_network(congestion_factor: float = 1.0, congested_hub: str = "Kalma Chowk") -> tuple[dict, dict, dict]:
    """Return (unweighted_graph, weighted_graph_km, relative_3d_coords) for Lahore."""
    weighted: dict[str, list[tuple[str, float]]] = {k: [] for k in LAHORE_JUNCTIONS}
    for u, v in LAHORE_ROADS:
        a, b = LAHORE_JUNCTIONS[u], LAHORE_JUNCTIONS[v]
        dist = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
        mult = congestion_factor if congested_hub in (u, v) else 1.0
        cost = round(dist * mult, 2)
        weighted[u].append((v, cost))
        weighted[v].append((u, cost))

    unweighted = {k: [nbr for nbr, _ in nbrs] for k, nbrs in weighted.items()}

    # Convert lat/lon to local km coords centered around (31.46, 74.23) for offline 3D plots
    coords_3d: dict[str, tuple[float, float, float]] = {}
    for name, info in LAHORE_JUNCTIONS.items():
        x_km = round((info["lon"] - 74.23) * 95.0, 2)
        y_km = round((info["lat"] - 31.46) * 111.0, 2)
        z_load = round(info["base_load"] / 20.0, 2)
        coords_3d[name] = (x_km, y_km, z_load)

    return unweighted, weighted, coords_3d


def build_lahore_geo_map(
    highlight_path: list[str] | None = None,
    live_loads: dict[str, int] | None = None,
    active_vehicle_pos: tuple[float, float] | None = None,
    title: str = "Lahore Smart City Traffic & Routing Map (OpenStreetMap)",
) -> go.Figure:
    """Interactive dark OpenStreetMap of Lahore with live congestion bubbles and highlighted AI route."""
    fig = go.Figure()

    # Road network links
    edge_lats, edge_lons = [], []
    for u, v in LAHORE_ROADS:
        edge_lats.extend([LAHORE_JUNCTIONS[u]["lat"], LAHORE_JUNCTIONS[v]["lat"], None])
        edge_lons.extend([LAHORE_JUNCTIONS[u]["lon"], LAHORE_JUNCTIONS[v]["lon"], None])

    fig.add_trace(
        go.Scattermap(
            lat=edge_lats,
            lon=edge_lons,
            mode="lines",
            line=dict(width=2.5, color="rgba(56, 189, 248, 0.45)"),
            name="Lahore Arterial Roads",
            hoverinfo="skip",
        )
    )

    # Highlighted AI route
    if highlight_path and len(highlight_path) >= 2:
        fig.add_trace(
            go.Scattermap(
                lat=[LAHORE_JUNCTIONS[n]["lat"] for n in highlight_path],
                lon=[LAHORE_JUNCTIONS[n]["lon"] for n in highlight_path],
                mode="lines+markers",
                line=dict(width=5.5, color="#facc15"),
                marker=dict(size=10, color="#facc15"),
                name="AI Optimal Route",
            )
        )

    # Lahore Junction markers colored by traffic load
    names = list(LAHORE_JUNCTIONS.keys())
    lats = [LAHORE_JUNCTIONS[n]["lat"] for n in names]
    lons = [LAHORE_JUNCTIONS[n]["lon"] for n in names]
    loads = [
        (live_loads[n] if live_loads and n in live_loads else LAHORE_JUNCTIONS[n]["base_load"])
        for n in names
    ]
    colors = [
        "#10b981" if (highlight_path and n == highlight_path[0])
        else "#f43f5e" if (highlight_path and n == highlight_path[-1])
        else ("#ef4444" if ld >= 80 else "#f59e0b" if ld >= 55 else "#22d3ee")
        for n, ld in zip(names, loads)
    ]
    hover_text = [
        f"<b>{n}</b><br>Area: {LAHORE_JUNCTIONS[n]['zone']}<br>Traffic Load: {ld} vehicles/min"
        for n, ld in zip(names, loads)
    ]

    fig.add_trace(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="markers+text",
            text=names,
            textposition="top right",
            textfont=dict(size=11, color="#f8fafc"),
            marker=dict(size=[max(12, min(26, ld // 4)) for ld in loads], color=colors),
            hovertext=hover_text,
            hoverinfo="text",
            name="Lahore Junctions",
        )
    )

    if active_vehicle_pos is not None:
        fig.add_trace(
            go.Scattermap(
                lat=[active_vehicle_pos[0]],
                lon=[active_vehicle_pos[1]],
                mode="markers+text",
                text=["AMBULANCE LIVE"],
                textposition="bottom center",
                textfont=dict(size=12, color="#fef08a"),
                marker=dict(size=18, color="#ef4444"),
                name="Live Emergency Vehicle",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(color="#f1f5f9", size=16)),
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=31.515, lon=74.322),
            zoom=11.1,
        ),
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        font=dict(color="#e2e8f0"),
        height=540,
        margin=dict(l=0, r=0, t=42, b=0),
        legend=dict(bgcolor="rgba(15, 23, 42, 0.8)", bordercolor="rgba(148,163,184,0.25)", borderwidth=1),
    )
    return fig


def build_lahore_pydeck(
    highlight_path: list[str] | None = None,
    live_loads: dict[str, int] | None = None,
) -> pdk.Deck:
    """Build a 3D PyDeck extruded tower map over real Lahore streets."""
    rows = []
    for name, info in LAHORE_JUNCTIONS.items():
        load = live_loads[name] if live_loads and name in live_loads else info["base_load"]
        color = [244, 63, 94, 220] if load >= 80 else [245, 158, 11, 220] if load >= 55 else [34, 211, 238, 220]
        rows.append({
            "name": name,
            "zone": info["zone"],
            "lat": info["lat"],
            "lon": info["lon"],
            "load": load,
            "elevation": load * 28,
            "color": color,
        })
    df_pts = pd.DataFrame(rows)

    road_paths = [
        {
            "name": f"{u} - {v}",
            "path": [
                [LAHORE_JUNCTIONS[u]["lon"], LAHORE_JUNCTIONS[u]["lat"]],
                [LAHORE_JUNCTIONS[v]["lon"], LAHORE_JUNCTIONS[v]["lat"]],
            ],
            "color": [56, 189, 248, 120],
        }
        for u, v in LAHORE_ROADS
    ]

    layers = [
        pdk.Layer(
            "PathLayer",
            data=road_paths,
            get_path="path",
            get_color="color",
            width_min_pixels=2,
            get_width=40,
        ),
        pdk.Layer(
            "ColumnLayer",
            data=df_pts,
            get_position=["lon", "lat"],
            get_elevation="elevation",
            elevation_scale=1,
            radius=280,
            get_fill_color="color",
            pickable=True,
            auto_highlight=True,
        ),
    ]

    if highlight_path and len(highlight_path) >= 2:
        route_data = [{
            "name": "AI Optimal Route",
            "path": [[LAHORE_JUNCTIONS[n]["lon"], LAHORE_JUNCTIONS[n]["lat"]] for n in highlight_path],
        }]
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=route_data,
                get_path="path",
                get_color=[250, 204, 21, 255],
                width_min_pixels=5,
                get_width=110,
            )
        )

    view_state = pdk.ViewState(
        latitude=31.515,
        longitude=74.322,
        zoom=11.2,
        pitch=52,
        bearing=-18,
    )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={"text": "{name} ({zone})\nTraffic Load: {load} vehicles/min"},
    )
