"""Module 4: Informed search & optimization — A*, Greedy, Hill Climbing, TSP (Greedy & A*), 8-Queens (Hill Climbing), 8-Puzzle."""

from __future__ import annotations

import heapq
import random
from itertools import permutations


def astar(graph, heuristic, start, goal):
    frontier = [(heuristic(start), 0, start, [start])]
    best = {start: 0}
    while frontier:
        _, cost, node, path = heapq.heappop(frontier)
        if node == goal:
            return path, cost
        if cost != best.get(node):
            continue
        for nxt, edge in graph.get(node, []):
            new_cost = cost + edge
            if new_cost < best.get(nxt, float("inf")):
                best[nxt] = new_cost
                heapq.heappush(frontier, (new_cost + heuristic(nxt), new_cost, nxt, path + [nxt]))
    return None, float("inf")


def astar_with_stats(graph, heuristic, start, goal):
    frontier = [(heuristic(start), 0, start, [start])]
    best = {start: 0}
    explored = []
    while frontier:
        _, cost, node, path = heapq.heappop(frontier)
        if cost != best.get(node):
            continue
        explored.append(node)
        if node == goal:
            return path, round(cost, 2), len(explored), explored
        for nxt, edge in graph.get(node, []):
            new_cost = cost + edge
            if new_cost < best.get(nxt, float("inf")):
                best[nxt] = new_cost
                heapq.heappush(frontier, (new_cost + heuristic(nxt), new_cost, nxt, path + [nxt]))
    return None, float("inf"), len(explored), explored


def greedy_best_first(graph, heuristic, start, goal):
    frontier = [(heuristic(start), start, [start])]
    visited = set()
    while frontier:
        _, node, path = heapq.heappop(frontier)
        if node == goal:
            return path
        if node in visited:
            continue
        visited.add(node)
        for nxt, _ in graph.get(node, []):
            if nxt not in visited:
                heapq.heappush(frontier, (heuristic(nxt), nxt, path + [nxt]))
    return None


def greedy_with_stats(graph, heuristic, start, goal):
    frontier = [(heuristic(start), start, [start])]
    visited = set()
    explored = []
    while frontier:
        _, node, path = heapq.heappop(frontier)
        if node in visited:
            continue
        visited.add(node)
        explored.append(node)
        if node == goal:
            return path, len(explored), explored
        for nxt, _ in graph.get(node, []):
            if nxt not in visited:
                heapq.heappush(frontier, (heuristic(nxt), nxt, path + [nxt]))
    return None, len(explored), explored


def hill_climb(start, neighbors, score, max_steps=100):
    current = start
    for _ in range(max_steps):
        options = neighbors(current)
        if not options:
            break
        candidate = max(options, key=score)
        if score(candidate) <= score(current):
            break
        current = candidate
    return current


def hill_climb_route(weighted_graph, start, goal, max_steps=50):
    """Use Hill Climbing to iteratively improve a valid route by shortcutting/swapping."""
    # Start with a valid BFS route, then test local path alternatives
    from modules.module2_search import bfs

    base = bfs({n: [nbr for nbr, _ in edges] for n, edges in weighted_graph.items()}, start, goal)
    if not base:
        return None, float("inf")

    edge_lookup = {n: dict(edges) for n, edges in weighted_graph.items()}

    def path_cost(p):
        return sum(edge_lookup[u][v] for u, v in zip(p, p[1:]))

    def neighbors(p):
        cands = []
        # Try skipping intermediate vertices if direct road exists, or 1-hop detour replacement
        for i in range(len(p) - 2):
            if p[i + 2] in edge_lookup.get(p[i], {}):
                cands.append(p[: i + 1] + p[i + 2 :])
        for i in range(1, len(p) - 1):
            prev_n, next_n = p[i - 1], p[i + 1]
            for alt, _ in weighted_graph.get(prev_n, []):
                if alt != p[i] and alt not in p and next_n in edge_lookup.get(alt, {}):
                    cands.append(p[:i] + [alt] + p[i + 1 :])
        return cands

    best_path = hill_climb(base, neighbors, lambda p: -path_cost(p), max_steps=max_steps)
    return best_path, round(path_cost(best_path), 2)


def tsp_brute_force(distance):
    """Exact TSP for small maps. distance is a square matrix; city 0 is the start."""
    n = len(distance)
    best_route, best_cost = None, float("inf")
    for order in permutations(range(1, n)):
        route = (0,) + order + (0,)
        cost = sum(distance[route[i]][route[i + 1]] for i in range(n))
        if cost < best_cost:
            best_route, best_cost = route, cost
    return list(best_route), best_cost


def tsp_greedy(distance, start=0):
    """Nearest-Neighbor Greedy TSP heuristic."""
    n = len(distance)
    visited = {start}
    route = [start]
    total_cost = 0.0
    curr = start
    while len(visited) < n:
        nxt = min(
            (city for city in range(n) if city not in visited),
            key=lambda c: distance[curr][c],
        )
        total_cost += distance[curr][nxt]
        visited.add(nxt)
        route.append(nxt)
        curr = nxt
    total_cost += distance[curr][start]
    route.append(start)
    return route, round(total_cost, 2)


def tsp_astar(distance, start=0):
    """Optimal small-instance TSP using A* with nearest-outgoing-edge lower bound heuristic."""
    n = len(distance)
    all_mask = (1 << n) - 1
    min_out = [
        min(distance[i][j] for j in range(n) if j != i) if n > 1 else 0
        for i in range(n)
    ]

    def heuristic(curr, mask):
        rem = [min_out[i] for i in range(n) if not (mask & (1 << i))]
        return sum(rem) + (min_out[curr] if mask != all_mask else distance[curr][start])

    start_mask = 1 << start
    frontier = [(heuristic(start, start_mask), 0.0, start, start_mask, [start])]
    best = {(start, start_mask): 0.0}
    explored = 0

    while frontier:
        _, cost, curr, mask, path = heapq.heappop(frontier)
        explored += 1
        if mask == all_mask:
            return path + [start], round(cost + distance[curr][start], 2), explored
        if cost > best.get((curr, mask), float("inf")):
            continue
        for nxt in range(n):
            if not (mask & (1 << nxt)):
                n_mask = mask | (1 << nxt)
                n_cost = cost + distance[curr][nxt]
                if n_cost < best.get((nxt, n_mask), float("inf")):
                    best[(nxt, n_mask)] = n_cost
                    heapq.heappush(
                        frontier,
                        (n_cost + heuristic(nxt, n_mask), n_cost, nxt, n_mask, path + [nxt]),
                    )
    return None, float("inf"), explored


def solve_8_queens():
    """Backtracking solution; returns one list where index=row and value=column."""
    board = []

    def safe(row, col):
        for r, c in enumerate(board):
            if c == col or abs(c - col) == abs(r - row):
                return False
        return True

    def place(row):
        if row == 8:
            return True
        for col in range(8):
            if safe(row, col):
                board.append(col)
                if place(row + 1):
                    return True
                board.pop()
        return False

    place(0)
    return board[:]


def solve_8_queens_hill_climbing(seed=42, max_restarts=100):
    """Solve 8-Queens using Random-Restart Hill Climbing."""
    rng = random.Random(seed)

    def attacking_pairs(board):
        conflicts = 0
        for c1 in range(8):
            for c2 in range(c1 + 1, 8):
                if board[c1] == board[c2] or abs(board[c1] - board[c2]) == abs(c1 - c2):
                    conflicts += 1
        return conflicts

    restarts = 0
    steps = 0
    for restart in range(max_restarts):
        restarts = restart
        current = [rng.randrange(8) for _ in range(8)]
        while True:
            curr_h = attacking_pairs(current)
            if curr_h == 0:
                return {"board": current, "conflicts": 0, "restarts": restarts, "steps": steps}
            best_neighbor = None
            best_h = curr_h
            for col in range(8):
                orig_row = current[col]
                for row in range(8):
                    if row == orig_row:
                        continue
                    cand = current[:]
                    cand[col] = row
                    h = attacking_pairs(cand)
                    if h < best_h:
                        best_h = h
                        best_neighbor = cand
            if best_neighbor is None:
                break
            current = best_neighbor
            steps += 1
    return {"board": current, "conflicts": attacking_pairs(current), "restarts": restarts, "steps": steps}


def solve_8_puzzle(start, goal=(1, 2, 3, 4, 5, 6, 7, 8, 0)):
    """A* for 3x3 puzzle using Manhattan distance. 0 represents the blank."""
    start, goal = tuple(start), tuple(goal)

    def h(state):
        total = 0
        for i, value in enumerate(state):
            if value:
                target = goal.index(value)
                total += abs(i // 3 - target // 3) + abs(i % 3 - target % 3)
        return total

    frontier = [(h(start), 0, start, [start])]
    best = {start: 0}
    while frontier:
        _, cost, state, path = heapq.heappop(frontier)
        if state == goal:
            return path
        if cost != best.get(state):
            continue
        blank = state.index(0)
        for nxt in (blank - 3, blank + 3, blank - 1, blank + 1):
            if nxt < 0 or nxt >= 9 or (abs(nxt // 3 - blank // 3) + abs(nxt % 3 - blank % 3) != 1):
                continue
            new = list(state)
            new[blank], new[nxt] = new[nxt], new[blank]
            new = tuple(new)
            new_cost = cost + 1
            if new_cost < best.get(new, float("inf")):
                best[new] = new_cost
                heapq.heappush(frontier, (new_cost + h(new), new_cost, new, path + [new]))
    return None


def compare_search_algorithms():
    """Return theoretical comparison of uninformed & informed search algorithms."""
    return [
        {"Algorithm": "BFS", "Time Complexity": "O(b^d)", "Space Complexity": "O(b^d)", "Complete": "Yes", "Optimal": "Yes (unit cost)"},
        {"Algorithm": "DFS", "Time Complexity": "O(b^m)", "Space Complexity": "O(b·m)", "Complete": "No (cycles/infinite)", "Optimal": "No"},
        {"Algorithm": "UCS", "Time Complexity": "O(b^(1+C*/ε))", "Space Complexity": "O(b^(1+C*/ε))", "Complete": "Yes", "Optimal": "Yes"},
        {"Algorithm": "Greedy Best-First", "Time Complexity": "O(b^m)", "Space Complexity": "O(b^m)", "Complete": "No", "Optimal": "No"},
        {"Algorithm": "A*", "Time Complexity": "O(b^d) (heuristic-guided)", "Space Complexity": "O(b^d)", "Complete": "Yes", "Optimal": "Yes (admissible h)"},
        {"Algorithm": "Hill Climbing", "Time Complexity": "O(k·b)", "Space Complexity": "O(1)", "Complete": "No (local optima)", "Optimal": "No"},
    ]


def demo():
    graph = {"A": [("B", 2), ("C", 4)], "B": [("D", 2)], "C": [("D", 1)], "D": []}
    h = {"A": 3, "B": 2, "C": 1, "D": 0}
    dist = [[0, 2, 9, 10], [1, 0, 6, 4], [15, 7, 0, 8], [6, 3, 12, 0]]
    return {
        "A*": astar(graph, h.get, "A", "D"),
        "Greedy": greedy_best_first(graph, h.get, "A", "D"),
        "Hill Climb Route": hill_climb_route(graph, "A", "D"),
        "TSP Greedy": tsp_greedy(dist),
        "TSP A*": tsp_astar(dist),
        "8 Queens (Hill Climbing)": solve_8_queens_hill_climbing(),
        "8 Puzzle moves": len(solve_8_puzzle([1, 2, 3, 4, 5, 6, 0, 7, 8])) - 1,
    }
