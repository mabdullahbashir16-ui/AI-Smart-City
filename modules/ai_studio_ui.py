"""Interactive 10-Module AI Studio UI rendered inside the Streamlit dashboard."""

from __future__ import annotations

import time
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.module1_foundations import (
    GoalBasedTrafficAgent,
    ModelBasedTrafficAgent,
    TrafficAgent,
    TrafficKnowledgeBase,
    UtilityBasedTrafficAgent,
)
from modules.module2_search import (
    EXAMPLE_CITY_COORDS,
    EXAMPLE_CITY_GRAPH,
    EXAMPLE_CITY_WEIGHTED,
    SMART_CITY_COORDS,
    SMART_CITY_GRAPH,
    SMART_CITY_WEIGHTED,
    bfs_with_stats,
    dfs_with_stats,
    ucs_with_stats,
    vacuum_world,
)
from modules.module3_adversarial import (
    compare_minimax_vs_alpha_beta,
    traffic_competition_simulation,
    winner,
)
from modules.module4_optimization import (
    astar_with_stats,
    compare_search_algorithms,
    greedy_with_stats,
    hill_climb_route,
    solve_8_puzzle,
    solve_8_queens_hill_climbing,
    tsp_astar,
    tsp_greedy,
)
from modules.module5_expert_fuzzy import mamdani_fuzzy_details
from modules.module6_machine_learning import train_city_svm_and_kmeans
from modules.module7_neural_network import train_city_ann
from modules.module8_reinforcement_learning import train_smart_signal_rl
from modules.module9_vision_robotics import (
    create_sample_traffic_scene,
    detect_vehicles_opencv,
    simulate_emergency_robot,
)
from modules.module10_data_science import compute_comprehensive_analytics
from modules.lahore_map import build_lahore_geo_map
from modules.visuals_3d import (
    build_3d_city_network_fig,
    build_3d_fuzzy_surface_fig,
    build_3d_ml_cluster_fig,
    build_3d_rl_q_surface_fig,
    build_3d_robot_grid_fig,
)


def _plotly_dark_2d(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.65)",
        font=dict(color="#e2e8f0"),
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def render_ai_studio(df: pd.DataFrame) -> None:
    """Render the interactive 10-module AI Laboratory."""
    st.header("AI Laboratory — All 10 Interactive Modules")
    st.caption(
        "Interactive implementations of every syllabus module with 3D visualizations, "
        "algorithm comparisons, and real dataset experiments."
    )

    tabs = st.tabs([
        "M1: Agents",
        "M2: Uninformed",
        "M3: Adversarial",
        "M4: Informed & TSP",
        "M5: Fuzzy & Expert",
        "M6: SVM & K-Means",
        "M7: Neural Net",
        "M8: Q-Learning RL",
        "M9: CV & Robotics",
        "M10: Data Science",
    ])

    # --------------------------------------------------
    # MODULE 1: INTELLIGENT AGENTS
    # --------------------------------------------------
    with tabs[0]:
        st.subheader("Module 1: Intelligent Traffic Agents & Knowledge Base")
        c1, c2, c3, c4, c5 = st.columns(5)
        n_cnt = c1.slider("North Vehicles", 0, 80, 30, key="m1_n")
        s_cnt = c2.slider("South Vehicles", 0, 80, 14, key="m1_s")
        e_cnt = c3.slider("East Vehicles", 0, 80, 52, key="m1_e")
        w_cnt = c4.slider("West Vehicles", 0, 80, 18, key="m1_w")
        emerg = c5.selectbox("Emergency Road", ["None", "North", "South", "East", "West"], key="m1_em")
        emerg_road = None if emerg == "None" else emerg

        counts = {"North": n_cnt, "South": s_cnt, "East": e_cnt, "West": w_cnt}
        kb = TrafficKnowledgeBase(counts)
        reflex = TrafficAgent(kb).make_decision(emergency_road=emerg_road)
        model_based = ModelBasedTrafficAgent().perceive_and_decide(counts, emergency_road=emerg_road)
        goal_based = GoalBasedTrafficAgent(15).make_decision(counts)
        utility_based = UtilityBasedTrafficAgent().make_decision(
            counts,
            waits={"North": 35, "South": 20, "East": 55, "West": 15},
            emergency_road=emerg_road,
        )

        st.dataframe(
            pd.DataFrame([
                {"Agent Architecture": "Simple Reflex", "Chosen Road": reflex["road"], "Green (s)": reflex["green_seconds"], "Decision": reflex["action"]},
                {"Agent Architecture": "Model-Based Reflex", "Chosen Road": model_based["road"], "Green (s)": model_based["green_seconds"], "Decision": model_based["action"]},
                {"Agent Architecture": "Goal-Based (<=15 queue)", "Chosen Road": goal_based["road"], "Green (s)": goal_based["green_seconds"], "Decision": goal_based["action"]},
                {"Agent Architecture": "Utility-Based", "Chosen Road": utility_based["road"], "Green (s)": utility_based["green_seconds"], "Decision": utility_based["action"]},
            ]),
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------------------
    # MODULE 2: UNINFORMED SEARCH + VACUUM WORLD
    # --------------------------------------------------
    with tabs[1]:
        st.subheader("Module 2: Uninformed Search (BFS, DFS, UCS) & Vacuum World")
        map_choice = st.radio(
            "City Map",
            ["Lahore Road Network (13 Hubs)", "Example City Map (A-G from Spec)"],
            horizontal=True,
            key="m2_map",
        )
        if map_choice.startswith("Lahore"):
            graph, w_graph, coords = SMART_CITY_GRAPH, SMART_CITY_WEIGHTED, SMART_CITY_COORDS
            default_start, default_goal = "Thokar Niaz Baig", "Services Hospital"
        else:
            graph, w_graph, coords = EXAMPLE_CITY_GRAPH, EXAMPLE_CITY_WEIGHTED, EXAMPLE_CITY_COORDS
            default_start, default_goal = "A", "G"

        nodes = list(coords.keys())
        c1, c2, c3 = st.columns(3)
        start_n = c1.selectbox("Start Location", nodes, index=nodes.index(default_start), key="m2_s")
        goal_n = c2.selectbox("Destination", nodes, index=nodes.index(default_goal), key="m2_g")
        algo_m2 = c3.selectbox("Algorithm", ["BFS (Fewest Edges)", "DFS (Explore Paths)", "UCS (Least Cost)"], key="m2_alg")

        w_lookup = {u: dict(nbrs) for u, nbrs in w_graph.items()}

        def _path_cost(p):
            return round(sum(w_lookup[a][b] for a, b in zip(p, p[1:])), 2) if p and len(p) > 1 else 0.0

        bfs_p, bfs_exp, _ = bfs_with_stats(graph, start_n, goal_n)
        dfs_p, dfs_exp, _ = dfs_with_stats(graph, start_n, goal_n)
        ucs_p, ucs_c, ucs_exp, _ = ucs_with_stats(w_graph, start_n, goal_n)

        selected_p = bfs_p if algo_m2.startswith("BFS") else dfs_p if algo_m2.startswith("DFS") else ucs_p
        st.dataframe(
            pd.DataFrame([
                {"Algorithm": "BFS", "Route": " -> ".join(bfs_p or []), "Edges": max(0, len(bfs_p or []) - 1), "Total Cost": _path_cost(bfs_p), "Nodes Explored": bfs_exp},
                {"Algorithm": "DFS", "Route": " -> ".join(dfs_p or []), "Edges": max(0, len(dfs_p or []) - 1), "Total Cost": _path_cost(dfs_p), "Nodes Explored": dfs_exp},
                {"Algorithm": "UCS", "Route": " -> ".join(ucs_p or []), "Edges": max(0, len(ucs_p or []) - 1), "Total Cost": ucs_c, "Nodes Explored": ucs_exp},
            ]),
            use_container_width=True,
            hide_index=True,
        )

        if map_choice.startswith("Lahore"):
            m_left, m_right = st.columns(2)
            with m_left:
                st.plotly_chart(
                    build_lahore_geo_map(selected_p, title=f"Lahore Map — {algo_m2}"),
                    use_container_width=True,
                )
            with m_right:
                st.plotly_chart(
                    build_3d_city_network_fig(selected_p, coords=coords, weighted_graph=w_graph, title=f"3D Lahore Network — {algo_m2}"),
                    use_container_width=True,
                )
        else:
            st.plotly_chart(
                build_3d_city_network_fig(selected_p, coords=coords, weighted_graph=w_graph, title=f"3D Route Visualization — {algo_m2}"),
                use_container_width=True,
            )

        with st.expander("Additional Practical: Vacuum World Problem Demonstration"):
            va, vb = st.columns(2)
            state_a = va.selectbox("Room A State", ["Dirty", "Clean"], key="vac_a")
            state_b = vb.selectbox("Room B State", ["Clean", "Dirty"], key="vac_b")
            actions, final_state = vacuum_world({"A": state_a, "B": state_b})
            st.write("**Agent Actions:**", actions)
            st.write("**Goal State Reached:**", final_state)

    # --------------------------------------------------
    # MODULE 3: ADVERSARIAL SEARCH
    # --------------------------------------------------
    with tabs[2]:
        st.subheader("Module 3: Adversarial Search (Minimax vs Alpha-Beta Pruning)")
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### Smart City Signal Competition (MAX vs MIN)")
            ns_q = st.slider("North-South Queue (MAX Agent)", 5, 60, 35, key="m3_ns")
            ew_q = st.slider("East-West Queue (MIN Agent)", 5, 60, 20, key="m3_ew")
            depth = st.slider("Lookahead Depth", 2, 5, 4, key="m3_d")
            comp = traffic_competition_simulation(ns_q, ew_q, depth=depth)
            st.success(f"Selected Optimal Signal: **{comp['selected_action']}** (Utility: {comp['utility_score']})")
            m1, m2, m3 = st.columns(3)
            m1.metric("Minimax Nodes", comp["minimax_nodes"])
            m2.metric("Alpha-Beta Nodes", comp["alphabeta_nodes"])
            m3.metric("Pruning Savings", f"{comp['pruning_savings_pct']}%")

        with col_right:
            st.markdown("#### Tic-Tac-Toe Minimax vs Alpha-Beta")
            preset = st.selectbox(
                "Board State Preset",
                ["Mid-Game (4 empty)", "Early-Game (6 empty)", "End-Game (3 empty)"],
                key="m3_ttt",
            )
            boards = {
                "Mid-Game (4 empty)": ["X", "O", "X", "O", "X", " ", " ", " ", "O"],
                "Early-Game (6 empty)": ["X", " ", "O", " ", "X", " ", " ", " ", " "],
                "End-Game (3 empty)": ["X", "O", "X", " ", "O", " ", "X", " ", "O"],
            }
            b = boards[preset]
            ttt = compare_minimax_vs_alpha_beta(b)
            st.write("Current Board:")
            st.code(f"{b[0]} | {b[1]} | {b[2]}\n---------\n{b[3]} | {b[4]} | {b[5]}\n---------\n{b[6]} | {b[7]} | {b[8]}")
            st.info(
                f"Best Move for X: **Cell {ttt['alphabeta_move']}** (Score: {ttt['alphabeta_score']}) | "
                f"Minimax visited **{ttt['minimax_nodes']}** nodes vs Alpha-Beta **{ttt['alphabeta_nodes']}** nodes "
                f"(**{ttt['pruning_savings_pct']}% pruned**)"
            )

        # Node comparison chart
        fig_m3 = go.Figure(
            data=[
                go.Bar(name="Traffic Competition", x=["Minimax", "Alpha-Beta"], y=[comp["minimax_nodes"], comp["alphabeta_nodes"]], marker_color=["#f43f5e", "#22d3ee"]),
                go.Bar(name="Tic-Tac-Toe", x=["Minimax", "Alpha-Beta"], y=[ttt["minimax_nodes"], ttt["alphabeta_nodes"]], marker_color=["#fb923c", "#10b981"]),
            ]
        )
        st.plotly_chart(_plotly_dark_2d(fig_m3, "Explored Nodes Comparison: Minimax vs Alpha-Beta Pruning", height=310), use_container_width=True)

    # --------------------------------------------------
    # MODULE 4: INFORMED SEARCH, TSP, 8-QUEENS, 8-PUZZLE
    # --------------------------------------------------
    with tabs[3]:
        st.subheader("Module 4: Informed Search, TSP, 8-Queens (Hill Climbing) & 8-Puzzle (A*)")
        c1, c2 = st.columns(2)
        zones = list(SMART_CITY_COORDS.keys())
        s4 = c1.selectbox("Origin (Lahore)", zones, index=zones.index("Thokar Niaz Baig"), key="m4_s")
        g4 = c2.selectbox("Destination (Lahore)", zones, index=zones.index("Services Hospital"), key="m4_g")

        def h_euclid(node):
            x1, y1, _ = SMART_CITY_COORDS[node]
            x2, y2, _ = SMART_CITY_COORDS[g4]
            return round(float(np.hypot(x2 - x1, y2 - y1)), 2)

        t0 = time.perf_counter()
        astar_p, astar_c, astar_e, _ = astar_with_stats(SMART_CITY_WEIGHTED, h_euclid, s4, g4)
        t_astar = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        gr_p, gr_e, _ = greedy_with_stats(SMART_CITY_WEIGHTED, h_euclid, s4, g4)
        t_gr = (time.perf_counter() - t0) * 1000

        w_lookup = {u: dict(nbrs) for u, nbrs in SMART_CITY_WEIGHTED.items()}
        gr_c = round(sum(w_lookup[a][b] for a, b in zip(gr_p, gr_p[1:])), 2) if gr_p and len(gr_p) > 1 else 0.0
        hc_p, hc_c = hill_climb_route(SMART_CITY_WEIGHTED, s4, g4)

        st.dataframe(
            pd.DataFrame([
                {"Algorithm": "A* Search", "Route": " -> ".join(astar_p or []), "Total Cost": astar_c, "Explored": astar_e, "Time (ms)": round(t_astar, 3)},
                {"Algorithm": "Greedy Best-First", "Route": " -> ".join(gr_p or []), "Total Cost": gr_c, "Explored": gr_e, "Time (ms)": round(t_gr, 3)},
                {"Algorithm": "Hill Climbing Route", "Route": " -> ".join(hc_p or []), "Total Cost": hc_c, "Explored": "-", "Time (ms)": "-"},
            ]),
            use_container_width=True,
            hide_index=True,
        )

        m4_l, m4_r = st.columns(2)
        with m4_l:
            st.plotly_chart(
                build_lahore_geo_map(astar_p, title="Lahore Real Map — A* Optimal Route"),
                use_container_width=True,
            )
        with m4_r:
            st.plotly_chart(
                build_3d_city_network_fig(astar_p, SMART_CITY_COORDS, SMART_CITY_WEIGHTED, "3D Lahore A* Corridor"),
                use_container_width=True,
            )

        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown("##### TSP: Greedy vs Optimal A* (Lahore Patrol)")
            tsp_zones = [
                "Kalma Chowk",
                "Liberty Main Blvd",
                "Model Town (Ferozepur Rd)",
                "Jinnah Hospital",
                "Johar Town (Bahria Campus)",
            ]
            dist_mat = []
            for a in tsp_zones:
                row = []
                for b in tsp_zones:
                    if a == b:
                        row.append(0.0)
                    else:
                        x1, y1, _ = SMART_CITY_COORDS[a]
                        x2, y2, _ = SMART_CITY_COORDS[b]
                        row.append(round(float(np.hypot(x2 - x1, y2 - y1)), 2))
                dist_mat.append(row)
            g_route, g_cost = tsp_greedy(dist_mat)
            a_route, a_cost, a_exp = tsp_astar(dist_mat)
            st.write("**Greedy TSP:**", " → ".join(tsp_zones[i] for i in g_route), f"({g_cost} km)")
            st.write("**A* Optimal TSP:**", " → ".join(tsp_zones[i] for i in a_route), f"({a_cost} km, {a_exp} states)")

        with p2:
            st.markdown("##### 8-Queens (Hill Climbing)")
            q_res = solve_8_queens_hill_climbing(seed=42)
            st.caption(f"Conflicts: {q_res['conflicts']} | Restarts: {q_res['restarts']} | Steps: {q_res['steps']}")
            board_str = "\n".join(
                " ".join("Q" if q_res["board"][c] == r else "." for c in range(8))
                for r in range(8)
            )
            st.code(board_str)

        with p3:
            st.markdown("##### 8-Puzzle (A* Manhattan)")
            puzzle_path = solve_8_puzzle([1, 2, 3, 4, 0, 6, 7, 5, 8])
            st.caption(f"Optimal Moves: {len(puzzle_path) - 1}")
            st.code(f"Start: {puzzle_path[0]}\nGoal:  {puzzle_path[-1]}")

        with st.expander("Search Algorithm Complexity & Optimality Comparison Table"):
            st.dataframe(pd.DataFrame(compare_search_algorithms()), use_container_width=True, hide_index=True)

    # --------------------------------------------------
    # MODULE 5: FUZZY LOGIC & EXPERT SYSTEM
    # --------------------------------------------------
    with tabs[4]:
        st.subheader("Module 5: Expert System & Mamdani Fuzzy Signal Controller (with 3D Surface)")
        c1, c2, c3, c4 = st.columns(4)
        fv = c1.slider("Vehicles", 0, 100, 48, key="m5_v")
        fw = c2.slider("Waiting Time (s)", 0, 180, 75, key="m5_w")
        fd = c3.slider("Traffic Density", 1.0, 30.0, 12.0, key="m5_d")
        fe = c4.checkbox("Emergency Vehicle Present", value=False, key="m5_e")

        f_res = mamdani_fuzzy_details(fv, fd, fw, fe)
        k1, k2, k3 = st.columns(3)
        k1.metric("Crisp Green Time", f"{f_res['green_seconds']} s")
        k2.metric("Inference Engine", f_res["engine"])
        k3.metric("Dominant Membership", max(f_res["memberships"], key=f_res["memberships"].get))
        st.info(f"**Expert System Rule Base:** {f_res['expert_advice']}")
        st.plotly_chart(build_3d_fuzzy_surface_fig(fv, fw, f_res["green_seconds"]), use_container_width=True)

    # --------------------------------------------------
    # MODULE 6: SVM & K-MEANS ON REAL CSV DATASET
    # --------------------------------------------------
    with tabs[5]:
        st.subheader("Module 6: Support Vector Machine (SVM) & K-Means Clustering on Traffic Data")
        kernel = st.selectbox("SVM Kernel", ["rbf", "linear", "poly"], key="m6_k")

        @st.cache_resource
        def _cached_ml(k: str):
            return train_city_svm_and_kmeans(df, kernel=k)

        ml_res = _cached_ml(kernel)
        c1, c2 = st.columns(2)
        c1.metric("SVM Test Accuracy", f"{ml_res['accuracy']:.2%}")
        c2.metric("Support Vectors Learned", ml_res["support_vectors_count"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("##### K-Means Traffic Pattern Clusters (k=3)")
            st.dataframe(ml_res["kmeans_summary"], use_container_width=True, hide_index=True)
        with col_b:
            st.markdown("##### SVM Confusion Matrix")
            cm_df = pd.DataFrame(ml_res["confusion_matrix"], index=ml_res["labels_order"], columns=ml_res["labels_order"])
            st.dataframe(cm_df, use_container_width=True)

        st.plotly_chart(build_3d_ml_cluster_fig(ml_res["sample_df"]), use_container_width=True)

    # --------------------------------------------------
    # MODULE 7: ARTIFICIAL NEURAL NETWORK
    # --------------------------------------------------
    with tabs[6]:
        st.subheader("Module 7: Backpropagation Artificial Neural Network (NumPy MLP)")
        epochs = st.slider("Training Epochs", 40, 220, 120, step=20, key="m7_ep")

        @st.cache_resource
        def _cached_ann(ep: int):
            return train_city_ann(df, epochs=ep, lr=0.09)

        ann_res = _cached_ann(epochs)
        m1, m2, m3 = st.columns(3)
        m1.metric("ANN Test Accuracy", f"{ann_res['accuracy']:.2%}")
        m2.metric("Final Training Loss", f"{ann_res['loss_history'][-1]:.4f}")
        m3.metric("Architecture", "4 → 16 → 10 → 3")
        st.caption(f"Layer Weight L2 Norms after Backprop: {ann_res['weight_norms']}")

        fig_ann = go.Figure()
        fig_ann.add_trace(go.Scatter(y=ann_res["loss_history"], mode="lines", name="Cross-Entropy Loss", line=dict(color="#f43f5e", width=3)))
        fig_ann.add_trace(go.Scatter(y=ann_res["acc_history"], mode="lines", name="Training Accuracy", line=dict(color="#22d3ee", width=3)))
        st.plotly_chart(_plotly_dark_2d(fig_ann, "Forward + Backpropagation Training Curve"), use_container_width=True)

    # --------------------------------------------------
    # MODULE 8: REINFORCEMENT LEARNING (Q-LEARNING)
    # --------------------------------------------------
    with tabs[7]:
        st.subheader("Module 8: Q-Learning Adaptive Signal Agent vs Fixed-Time Control")
        rl_eps = st.slider("Training Episodes", 200, 1000, 600, step=100, key="m8_ep")

        @st.cache_resource
        def _cached_rl(ep: int):
            return train_smart_signal_rl(episodes=ep)

        rl_res = _cached_rl(rl_eps)
        k1, k2, k3 = st.columns(3)
        k1.metric("Learned Avg Wait Time", f"{rl_res['avg_rl_wait']} s", delta=f"-{rl_res['wait_reduction_pct']}% vs Fixed")
        k2.metric("Fixed-Time Baseline Wait", f"{rl_res['avg_fixed_wait']} s")
        k3.metric("Avg RL Step Reward", f"+{rl_res['avg_rl_reward']}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Learned Q-Learning Signal Policy")
            st.dataframe(pd.DataFrame(rl_res["learned_policy"]), use_container_width=True, hide_index=True)
        with c_right:
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatter(y=rl_res["episode_rewards"], mode="lines", name="Episode Reward", line=dict(color="#10b981", width=2)))
            st.plotly_chart(_plotly_dark_2d(fig_r, "Q-Learning Episode Reward Progression", height=300), use_container_width=True)

        st.plotly_chart(
            build_3d_rl_q_surface_fig(rl_res["q_table"], rl_res["state_labels"], rl_res["action_labels"]),
            use_container_width=True,
        )

    # --------------------------------------------------
    # MODULE 9: COMPUTER VISION (OPENCV) & ROBOTICS
    # --------------------------------------------------
    with tabs[8]:
        st.subheader("Module 9: OpenCV Vehicle Detection & 3D Autonomous Emergency Robot")
        cv_col, rob_col = st.columns(2)

        with cv_col:
            st.markdown("#### OpenCV Vehicle Detection (Car, Bus, Motorcycle, Truck)")
            src_opt = st.radio(
                "Traffic Camera Source",
                ["Sample City Camera 1", "Sample City Camera 2", "Upload Traffic Image"],
                key="m9_src",
            )
            bgr_img = None
            if src_opt == "Sample City Camera 1":
                bgr_img = create_sample_traffic_scene(1)
            elif src_opt == "Sample City Camera 2":
                bgr_img = create_sample_traffic_scene(2)
            else:
                up = st.file_uploader("Upload JPG/PNG road image", type=["jpg", "jpeg", "png"], key="m9_up")
                if up is not None:
                    file_bytes = np.asarray(bytearray(up.read()), dtype=np.uint8)
                    bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if bgr_img is not None:
                annotated_rgb, counts, _ = detect_vehicles_opencv(bgr_img)
                st.image(annotated_rgb, caption="OpenCV Bounding-Box Vehicle Detection", use_container_width=True)
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Cars", counts["Car"])
                mc2.metric("Buses", counts["Bus"])
                mc3.metric("Motorcycles", counts["Motorcycle"])
                mc4.metric("Trucks", counts["Truck"])

        with rob_col:
            st.markdown("#### Autonomous Emergency Robot (3D Obstacle Avoidance)")
            grid = [
                [0, 0, 0, 0, 0, 0],
                [0, 1, 1, 0, 1, 0],
                [0, 0, 0, 0, 1, 0],
                [1, 1, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1],
                [0, 1, 0, 0, 0, 0],
            ]
            rob_res = simulate_emergency_robot(grid, (0, 0), (5, 5))
            st.success(f"Robot Reached Destination in **{rob_res['steps']} steps** (Explored: {rob_res['nodes_explored']} cells, Adjacent Obstacles Avoided: {rob_res['obstacles_avoided']})")
            st.plotly_chart(
                build_3d_robot_grid_fig(grid, rob_res["path"], (0, 0), (5, 5), "3D Autonomous Robot Navigation"),
                use_container_width=True,
            )

    # --------------------------------------------------
    # MODULE 10: DATA SCIENCE INTEGRATION
    # --------------------------------------------------
    with tabs[9]:
        st.subheader("Module 10: Smart City Data Science & Model Performance Integration")
        ds = compute_comprehensive_analytics(df)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Vehicles Logged", f"{ds['total_vehicles']:,}")
        k2.metric("Avg Traffic Density", f"{ds['avg_density']}")
        k3.metric("Avg Speed", f"{ds['avg_speed']} km/h")
        k4.metric("Peak Hours", ", ".join(f"{h}:00" for h in ds["peak_hours"]))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Average Traffic by Day of Week")
            st.dataframe(ds["daily_summary"], use_container_width=True)
        with c2:
            st.markdown("##### Data Cleaning Audit (Intentional Missing Values)")
            st.json(ds["missing_counts"])
            st.markdown("##### Hourly Vehicle Pattern")
            st.line_chart(ds["hourly_vehicles"])
