"""Interactive 3D Plotly visualizations for the AI Smart City Management System."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from modules.module2_search import SMART_CITY_COORDS, SMART_CITY_WEIGHTED
from modules.module5_expert_fuzzy import fuzzy_surface_grid


_DARK_SCENE_BASE = dict(
    bgcolor="rgba(8, 14, 28, 0.96)",
    xaxis=dict(
        backgroundcolor="rgba(13, 23, 42, 0.9)",
        gridcolor="rgba(56, 189, 248, 0.14)",
        showbackground=True,
        zerolinecolor="rgba(56, 189, 248, 0.25)",
        color="#94a3b8",
    ),
    yaxis=dict(
        backgroundcolor="rgba(13, 23, 42, 0.9)",
        gridcolor="rgba(56, 189, 248, 0.14)",
        showbackground=True,
        zerolinecolor="rgba(56, 189, 248, 0.25)",
        color="#94a3b8",
    ),
    zaxis=dict(
        backgroundcolor="rgba(10, 19, 36, 0.95)",
        gridcolor="rgba(56, 189, 248, 0.14)",
        showbackground=True,
        zerolinecolor="rgba(56, 189, 248, 0.25)",
        color="#94a3b8",
    ),
)


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 500, scene_titles: tuple[str, str, str] | None = None) -> go.Figure:
    scene = dict(_DARK_SCENE_BASE)
    if scene_titles:
        scene["xaxis"] = {**scene["xaxis"], "title": scene_titles[0]}
        scene["yaxis"] = {**scene["yaxis"], "title": scene_titles[1]}
        scene["zaxis"] = {**scene["zaxis"], "title": scene_titles[2]}
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#f1f5f9")),
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="rgba(11, 18, 32, 0.0)",
        font=dict(color="#e2e8f0"),
        height=height,
        margin=dict(l=10, r=10, t=46, b=10),
        scene=scene,
        legend=dict(bgcolor="rgba(15, 23, 42, 0.72)", bordercolor="rgba(148, 163, 184, 0.25)", borderwidth=1),
    )
    return fig


def build_3d_city_network_fig(
    highlight_path: list[str] | None = None,
    coords: dict[str, tuple[float, float, float]] = SMART_CITY_COORDS,
    weighted_graph: dict[str, list[tuple[str, float]]] = SMART_CITY_WEIGHTED,
    title: str = "3D Smart City Digital Twin & Route Network",
) -> go.Figure:
    """Render an interactive 3D smart city road map with zone towers and highlighted route."""
    fig = go.Figure()

    # Road network links at street level (z=0.15)
    edge_x, edge_y, edge_z = [], [], []
    seen = set()
    for u, nbrs in weighted_graph.items():
        x1, y1, _ = coords[u]
        for v, _ in nbrs:
            pair = tuple(sorted((u, v)))
            if pair in seen:
                continue
            seen.add(pair)
            x2, y2, _ = coords[v]
            edge_x.extend([x1, x2, None])
            edge_y.extend([y1, y2, None])
            edge_z.extend([0.15, 0.15, None])

    fig.add_trace(
        go.Scatter3d(
            x=edge_x,
            y=edge_y,
            z=edge_z,
            mode="lines",
            line=dict(color="rgba(56, 189, 248, 0.38)", width=4),
            name="City Roads",
            hoverinfo="skip",
        )
    )

    # Zone buildings / vertical congestion pillars
    for zone, (zx, zy, zh) in coords.items():
        in_path = highlight_path and zone in highlight_path
        pillar_color = "#22d3ee" if in_path else "#6366f1"
        fig.add_trace(
            go.Scatter3d(
                x=[zx, zx],
                y=[zy, zy],
                z=[0.0, zh],
                mode="lines",
                line=dict(color=pillar_color, width=10 if in_path else 7),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Zone rooftop markers
    names = list(coords.keys())
    xs = [coords[n][0] for n in names]
    ys = [coords[n][1] for n in names]
    zs = [coords[n][2] for n in names]
    colors = [
        "#10b981" if (highlight_path and n == highlight_path[0])
        else "#f43f5e" if (highlight_path and n == highlight_path[-1])
        else "#22d3ee" if (highlight_path and n in highlight_path)
        else "#93c5fd"
        for n in names
    ]

    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="markers+text",
            text=names,
            textposition="top center",
            textfont=dict(size=10, color="#f8fafc"),
            marker=dict(size=9, color=colors, line=dict(color="#0f172a", width=1.5)),
            name="City Zones",
            hovertemplate="<b>%{text}</b><br>X: %{x:.1f} | Y: %{y:.1f}<br>Traffic Load Index: %{z:.1f}<extra></extra>",
        )
    )

    # Highlighted optimal route
    if highlight_path and len(highlight_path) >= 2:
        px = [coords[n][0] for n in highlight_path]
        py = [coords[n][1] for n in highlight_path]
        pz = [0.45 for _ in highlight_path]
        fig.add_trace(
            go.Scatter3d(
                x=px,
                y=py,
                z=pz,
                mode="lines+markers",
                line=dict(color="#facc15", width=8),
                marker=dict(size=6, color="#facc15"),
                name="Selected Route",
            )
        )

    return _apply_dark_layout(fig, title, height=520, scene_titles=("East-West (km)", "North-South (km)", "Congestion Tower"))


def _cube_mesh(cx: float, cy: float, cz: float, sx: float = 0.8, sy: float = 0.8, sz: float = 1.0, color: str = "#ef4444", name: str = "Block"):
    x0, x1 = cx - sx / 2, cx + sx / 2
    y0, y1 = cy - sy / 2, cy + sy / 2
    z0, z1 = 0.0, sz
    vx = [x0, x1, x1, x0, x0, x1, x1, x0]
    vy = [y0, y0, y1, y1, y0, y0, y1, y1]
    vz = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
    j = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
    k = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]
    return go.Mesh3d(x=vx, y=vy, z=vz, i=i, j=j, k=k, color=color, opacity=0.88, name=name, flatshading=True, showlegend=False)


def build_3d_robot_grid_fig(
    grid: list[list[int]],
    path: list[tuple[int, int]] | None,
    start: tuple[int, int],
    goal: tuple[int, int],
    title: str = "3D Emergency Corridor & Obstacle Grid",
) -> go.Figure:
    """Render 3D city obstacle blocks and the A* emergency vehicle / robot route."""
    fig = go.Figure()
    rows, cols = len(grid), len(grid[0])

    # Ground plane grid
    gx, gy, gz = [], [], []
    for r in range(rows):
        for c in range(cols):
            gx.append(c)
            gy.append(r)
            gz.append(0.0)
    fig.add_trace(
        go.Scatter3d(
            x=gx,
            y=gy,
            z=gz,
            mode="markers",
            marker=dict(size=4, color="rgba(148,163,184,0.35)"),
            name="Road Cells",
        )
    )

    # 3D extruded obstacle blocks
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1:
                fig.add_trace(_cube_mesh(c, r, 0.0, sx=0.78, sy=0.78, sz=1.35, color="#f43f5e", name="Blocked Road"))

    # Start & Goal markers
    fig.add_trace(
        go.Scatter3d(
            x=[start[1]],
            y=[start[0]],
            z=[0.45],
            mode="markers+text",
            text=["START"],
            textposition="top center",
            marker=dict(size=11, color="#10b981", symbol="diamond"),
            name="Start",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[goal[1]],
            y=[goal[0]],
            z=[0.45],
            mode="markers+text",
            text=["GOAL"],
            textposition="top center",
            marker=dict(size=11, color="#facc15", symbol="diamond"),
            name="Destination",
        )
    )

    if path:
        px = [p[1] for p in path]
        py = [p[0] for p in path]
        pz = [0.35 for _ in path]
        fig.add_trace(
            go.Scatter3d(
                x=px,
                y=py,
                z=pz,
                mode="lines+markers",
                line=dict(color="#22d3ee", width=8),
                marker=dict(size=6, color="#22d3ee"),
                name="A* Optimal Path",
            )
        )

    return _apply_dark_layout(fig, title, height=470, scene_titles=("Grid Column", "Grid Row", "Elevation"))


def build_3d_fuzzy_surface_fig(current_vehicles: float = 45, current_wait: float = 45, current_green: float = 40) -> go.Figure:
    """Interactive 3D Fuzzy Control Surface (Vehicles x Waiting Time -> Green Seconds)."""
    v_vals, w_vals, z = fuzzy_surface_grid()
    fig = go.Figure(
        data=[
            go.Surface(
                x=v_vals,
                y=w_vals,
                z=z,
                colorscale="Turbo",
                opacity=0.88,
                colorbar=dict(title="Green (s)", tickfont=dict(color="#e2e8f0")),
                name="Fuzzy Surface",
            ),
            go.Scatter3d(
                x=[current_vehicles],
                y=[current_wait],
                z=[current_green],
                mode="markers+text",
                text=[f"Active ({current_green}s)"],
                textposition="top center",
                marker=dict(size=10, color="#22d3ee", line=dict(color="#ffffff", width=2)),
                name="Current Signal State",
            ),
        ]
    )
    return _apply_dark_layout(
        fig,
        "3D Fuzzy Inference Control Surface",
        height=480,
        scene_titles=("Vehicles", "Waiting Time (s)", "Green Duration (s)"),
    )


def build_3d_ml_cluster_fig(sample_df, title: str = "3D Traffic Feature Space (Vehicles × Speed × Occupancy)") -> go.Figure:
    """Interactive 3D scatter plot of traffic congestion classes / clusters."""
    color_map = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#f43f5e"}
    fig = go.Figure()
    for level in ["Low", "Medium", "High"]:
        sub = sample_df[sample_df["traffic_level"] == level]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter3d(
                x=sub["vehicle_count"],
                y=sub["average_speed_kmh"],
                z=sub["road_occupancy"] * 100.0,
                mode="markers",
                name=f"{level} Traffic",
                marker=dict(size=4.5, color=color_map[level], opacity=0.82),
                hovertemplate="Vehicles: %{x}<br>Speed: %{y:.1f} km/h<br>Occupancy: %{z:.1f}%<extra></extra>",
            )
        )
    return _apply_dark_layout(
        fig,
        title,
        height=490,
        scene_titles=("Vehicle Count", "Avg Speed (km/h)", "Road Occupancy (%)"),
    )


def build_3d_rl_q_surface_fig(q_table: list[list[float]], state_labels: list[str], action_labels: list[str]) -> go.Figure:
    """Interactive 3D Q-Value landscape across States and Actions."""
    z_mat = np.array(q_table)
    fig = go.Figure(
        data=[
            go.Surface(
                z=z_mat,
                x=list(range(len(action_labels))),
                y=list(range(len(state_labels))),
                colorscale="Viridis",
                colorbar=dict(title="Q-Value", tickfont=dict(color="#e2e8f0")),
            )
        ]
    )
    fig = _apply_dark_layout(
        fig,
        "3D Q-Learning Value Terrain (State × Action → Q)",
        height=460,
        scene_titles=("Action Index (0-3)", "State Index (0-5)", "Q-Value"),
    )
    return fig
