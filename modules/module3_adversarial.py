"""Module 3: Adversarial search — Minimax, Alpha-Beta Pruning, Tic-Tac-Toe & Traffic Competition."""

from __future__ import annotations

WIN_LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def winner(board):
    for a, b, c in WIN_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return "Draw" if " " not in board else None


def minimax(board, maximizing, stats=None):
    if stats is not None:
        stats["visited"] += 1
    result = winner(board)
    if result == "X":
        return 1
    if result == "O":
        return -1
    if result == "Draw":
        return 0
    scores = []
    player = "X" if maximizing else "O"
    for i, cell in enumerate(board):
        if cell == " ":
            board[i] = player
            scores.append(minimax(board, not maximizing, stats))
            board[i] = " "
    return max(scores) if maximizing else min(scores)


def alpha_beta(board, maximizing, alpha=-2, beta=2, stats=None):
    if stats is None:
        stats = {"visited": 0}
    stats["visited"] += 1
    result = winner(board)
    if result == "X":
        return 1
    if result == "O":
        return -1
    if result == "Draw":
        return 0
    player = "X" if maximizing else "O"
    if maximizing:
        value = -2
        for i, cell in enumerate(board):
            if cell == " ":
                board[i] = player
                value = max(value, alpha_beta(board, False, alpha, beta, stats))
                board[i] = " "
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        return value
    value = 2
    for i, cell in enumerate(board):
        if cell == " ":
            board[i] = player
            value = min(value, alpha_beta(board, True, alpha, beta, stats))
            board[i] = " "
            beta = min(beta, value)
            if alpha >= beta:
                break
    return value


def best_move(board, algorithm="alpha_beta"):
    best_score, move = -2, None
    stats = {"visited": 0}
    for i, cell in enumerate(board):
        if cell == " ":
            board[i] = "X"
            score = (
                minimax(board, False, stats)
                if algorithm == "minimax"
                else alpha_beta(board, False, -2, 2, stats)
            )
            board[i] = " "
            if score > best_score:
                best_score, move = score, i
    return move, best_score


def compare_minimax_vs_alpha_beta(board):
    """Compare selected move, score, and explored nodes for Minimax vs Alpha-Beta."""
    mm_stats = {"visited": 0}
    mm_best, mm_move = -2, None
    mm_children = []
    for i, cell in enumerate(board):
        if cell == " ":
            board_copy = board[:]
            board_copy[i] = "X"
            score = minimax(board_copy, False, mm_stats)
            mm_children.append((i, score))
            if score > mm_best:
                mm_best, mm_move = score, i

    ab_stats = {"visited": 0}
    ab_best, ab_move = -2, None
    for i, cell in enumerate(board):
        if cell == " ":
            board_copy = board[:]
            board_copy[i] = "X"
            score = alpha_beta(board_copy, False, -2, 2, ab_stats)
            if score > ab_best:
                ab_best, ab_move = score, i

    savings = 0.0
    if mm_stats["visited"] > 0:
        savings = round((1 - ab_stats["visited"] / mm_stats["visited"]) * 100, 1)

    return {
        "minimax_move": mm_move,
        "minimax_score": mm_best,
        "minimax_nodes": mm_stats["visited"],
        "alphabeta_move": ab_move,
        "alphabeta_score": ab_best,
        "alphabeta_nodes": ab_stats["visited"],
        "pruning_savings_pct": savings,
        "candidate_scores": mm_children,
    }


def traffic_competition_simulation(ns_queue: int, ew_queue: int, depth: int = 3) -> dict:
    """Two competing signal agents: MAX (North-South) vs MIN (East-West) optimizing flow."""
    actions = [("Short Green (15s)", 10), ("Normal Green (30s)", 20), ("Extended Green (45s)", 30)]

    def evaluate(ns: int, ew: int) -> int:
        return ew - ns

    def ab_traffic(ns: int, ew: int, d: int, maximizing: bool, alpha: float, beta: float, stats: dict) -> float:
        stats["nodes"] += 1
        if d == 0 or (ns == 0 and ew == 0):
            return evaluate(ns, ew)
        if maximizing:
            val = float("-inf")
            for _, clear in actions:
                new_ns = max(0, ns - clear) + 4
                new_ew = ew + 6
                val = max(val, ab_traffic(new_ns, new_ew, d - 1, False, alpha, beta, stats))
                alpha = max(alpha, val)
                if alpha >= beta:
                    break
            return val
        val = float("inf")
        for _, clear in actions:
            new_ew = max(0, ew - clear) + 4
            new_ns = ns + 6
            val = min(val, ab_traffic(new_ns, new_ew, d - 1, True, alpha, beta, stats))
            beta = min(beta, val)
            if alpha >= beta:
                break
        return val

    def mm_traffic(ns: int, ew: int, d: int, maximizing: bool, stats: dict) -> float:
        stats["nodes"] += 1
        if d == 0 or (ns == 0 and ew == 0):
            return evaluate(ns, ew)
        if maximizing:
            return max(
                mm_traffic(max(0, ns - clear) + 4, ew + 6, d - 1, False, stats)
                for _, clear in actions
            )
        return min(
            mm_traffic(ns + 6, max(0, ew - clear) + 4, d - 1, True, stats)
            for _, clear in actions
        )

    mm_stats = {"nodes": 0}
    ab_stats = {"nodes": 0}
    best_action = actions[0][0]
    best_val = float("-inf")
    action_scores = {}

    for label, clear in actions:
        new_ns = max(0, ns_queue - clear) + 4
        new_ew = ew_queue + 6
        mm_traffic(new_ns, new_ew, depth - 1, False, mm_stats)
        ab_val = ab_traffic(new_ns, new_ew, depth - 1, False, float("-inf"), float("inf"), ab_stats)
        action_scores[label] = ab_val
        if ab_val > best_val:
            best_val = ab_val
            best_action = label

    return {
        "selected_action": best_action,
        "utility_score": best_val,
        "minimax_nodes": mm_stats["nodes"],
        "alphabeta_nodes": ab_stats["nodes"],
        "pruning_savings_pct": round((1 - ab_stats["nodes"] / max(1, mm_stats["nodes"])) * 100, 1),
        "action_scores": action_scores,
    }


def demo():
    board = ["X", "O", "X", "O", "X", " ", " ", " ", "O"]
    ttt = compare_minimax_vs_alpha_beta(board)
    traffic_comp = traffic_competition_simulation(35, 20, depth=4)
    return {
        "board": board,
        "best_move": (ttt["alphabeta_move"], ttt["alphabeta_score"]),
        "score": ttt["alphabeta_score"],
        "tic_tac_toe_comparison": ttt,
        "traffic_competition": traffic_comp,
    }
