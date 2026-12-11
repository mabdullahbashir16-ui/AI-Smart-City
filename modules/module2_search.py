"""Module 2: Uninformed search algorithms (BFS, DFS, UCS) and Vacuum World."""

from __future__ import annotations

from collections import deque
import heapq

from modules.lahore_map import get_lahore_network

# Classic A-G city map from the project specification
EXAMPLE_CITY_GRAPH = {
    "A": ["B", "C"],
    "B": ["A", "D"],
    "C": ["A", "E"],
    "D": ["B", "E", "F"],
    "E": ["C", "D", "F"],
    "F": ["D", "E", "G"],
    "G": ["F"],
}

EXAMPLE_CITY_WEIGHTED = {
    "A": [("B", 4), ("C", 3)],
    "B": [("A", 4), ("D", 5)],
    "C": [("A", 3), ("E", 4)],
    "D": [("B", 5), ("E", 3), ("F", 4)],
    "E": [("C", 4), ("D", 3), ("F", 2)],
    "F": [("D", 4), ("E", 2), ("G", 3)],
    "G": [("F", 3)],
}

EXAMPLE_CITY_COORDS = {
    "A": (5.0, 9.0, 1.0),
    "B": (2.0, 6.5, 1.5),
    "C": (8.0, 6.5, 1.2),
    "D": (2.0, 4.0, 2.0),
    "E": (8.0, 4.0, 1.8),
    "F": (5.0, 2.0, 2.5),
    "G": (5.0, 0.0, 1.0),
}

# 13-zone Lahore, Pakistan Road Network with real GPS-derived km coords & travel distances
SMART_CITY_GRAPH, SMART_CITY_WEIGHTED, SMART_CITY_COORDS = get_lahore_network()


def bfs(graph, start, goal):
    queue = deque([(start, [start])])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        if node == goal:
            return path
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None


def bfs_with_stats(graph, start, goal):
    queue = deque([(start, [start])])
    visited = {start}
    explored_order = []
    while queue:
        node, path = queue.popleft()
        explored_order.append(node)
        if node == goal:
            return path, len(explored_order), explored_order
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None, len(explored_order), explored_order


def dfs(graph, start, goal):
    stack = [(start, [start])]
    visited = set()
    while stack:
        node, path = stack.pop()
        if node == goal:
            return path
        if node not in visited:
            visited.add(node)
            for neighbor in reversed(graph.get(node, [])):
                if neighbor not in visited:
                    stack.append((neighbor, path + [neighbor]))
    return None


def dfs_with_stats(graph, start, goal):
    stack = [(start, [start])]
    visited = set()
    explored_order = []
    while stack:
        node, path = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        explored_order.append(node)
        if node == goal:
            return path, len(explored_order), explored_order
        for neighbor in reversed(graph.get(node, [])):
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor]))
    return None, len(explored_order), explored_order


def ucs(weighted_graph, start, goal):
    """Uniform Cost Search. Graph format: {node: [(neighbor, cost), ...]}"""
    frontier = [(0, start, [start])]
    best_cost = {start: 0}
    while frontier:
        cost, node, path = heapq.heappop(frontier)
        if cost != best_cost.get(node):
            continue
        if node == goal:
            return path, cost
        for neighbor, edge_cost in weighted_graph.get(node, []):
            new_cost = cost + edge_cost
            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                heapq.heappush(frontier, (new_cost, neighbor, path + [neighbor]))
    return None, float("inf")


def ucs_with_stats(weighted_graph, start, goal):
    frontier = [(0, start, [start])]
    best_cost = {start: 0}
    explored_order = []
    while frontier:
        cost, node, path = heapq.heappop(frontier)
        if cost != best_cost.get(node):
            continue
        explored_order.append(node)
        if node == goal:
            return path, round(cost, 2), len(explored_order), explored_order
        for neighbor, edge_cost in weighted_graph.get(node, []):
            new_cost = cost + edge_cost
            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                heapq.heappush(frontier, (new_cost, neighbor, path + [neighbor]))
    return None, float("inf"), len(explored_order), explored_order


def vacuum_world(room_states):
    """Simple two-room vacuum agent. Input example: {'A':'Dirty','B':'Clean'}."""
    room_states = dict(room_states)
    actions = []
    for room in room_states:
        if room_states[room].lower() == "dirty":
            actions.append(f"Clean {room}")
            room_states[room] = "Clean"
        else:
            actions.append(f"Move through {room}")
    return actions, room_states


def demo():
    bfs_path, bfs_exp, _ = bfs_with_stats(EXAMPLE_CITY_GRAPH, "A", "G")
    dfs_path, dfs_exp, _ = dfs_with_stats(EXAMPLE_CITY_GRAPH, "A", "G")
    ucs_path, ucs_cost, ucs_exp, _ = ucs_with_stats(EXAMPLE_CITY_WEIGHTED, "A", "G")
    return {
        "BFS (A->G)": {"path": bfs_path, "explored": bfs_exp},
        "DFS (A->G)": {"path": dfs_path, "explored": dfs_exp},
        "UCS (A->G)": {"path": ucs_path, "cost": ucs_cost, "explored": ucs_exp},
        "Vacuum World": vacuum_world({"A": "Dirty", "B": "Clean"}),
    }
