"""Module 1: AI foundations, intelligent agent architectures, and knowledge base."""

from __future__ import annotations


class TrafficKnowledgeBase:
    """Stores facts and rules about traffic conditions across city approaches."""

    def __init__(self, traffic_counts: dict[str, int]):
        self.traffic_counts = dict(traffic_counts)

    def busiest_road(self) -> str:
        if not self.traffic_counts:
            raise ValueError("Traffic information cannot be empty")
        return max(self.traffic_counts, key=self.traffic_counts.get)

    def classify_density(self, vehicles: int) -> str:
        if vehicles >= 40:
            return "High"
        if vehicles >= 20:
            return "Medium"
        return "Low"


class TrafficAgent:
    """Simple Reflex Agent: perceives counts and prioritizes the busiest road."""

    def __init__(self, knowledge_base: TrafficKnowledgeBase):
        self.knowledge_base = knowledge_base

    def make_decision(self, emergency_road: str | None = None) -> dict:
        if emergency_road and emergency_road in self.knowledge_base.traffic_counts:
            return {
                "agent_type": "Simple Reflex Agent",
                "road": emergency_road,
                "vehicles": self.knowledge_base.traffic_counts[emergency_road],
                "condition": "Emergency vehicle detected",
                "green_seconds": 60,
                "action": f"Give immediate priority to emergency vehicle on {emergency_road}",
            }
        road = self.knowledge_base.busiest_road()
        vehicles = self.knowledge_base.traffic_counts[road]
        density = self.knowledge_base.classify_density(vehicles)
        signal_map = {
            "Low": ("Short green signal", 25),
            "Medium": ("Normal green signal", 40),
            "High": ("Longer green signal", 55),
        }
        decision_label, green_sec = signal_map[density]
        return {
            "agent_type": "Simple Reflex Agent",
            "road": road,
            "vehicles": vehicles,
            "condition": f"{density} traffic",
            "green_seconds": green_sec,
            "action": f"Recommend priority for {road} ({decision_label})",
        }


class ModelBasedTrafficAgent:
    """Model-Based Reflex Agent: tracks previous queue memory to avoid starvation."""

    def __init__(self):
        self.wait_history: dict[str, int] = {}

    def perceive_and_decide(
        self,
        counts: dict[str, int],
        emergency_road: str | None = None,
    ) -> dict:
        for road in counts:
            self.wait_history.setdefault(road, 0)

        if emergency_road and emergency_road in counts:
            for road in counts:
                self.wait_history[road] = 0 if road == emergency_road else self.wait_history[road] + 1
            return {
                "agent_type": "Model-Based Reflex Agent",
                "road": emergency_road,
                "green_seconds": 60,
                "action": f"Emergency preemption on {emergency_road}",
                "wait_memory": dict(self.wait_history),
            }

        # Combine live queue + accumulated waiting cycles (starvation prevention)
        weighted = {r: counts[r] + self.wait_history[r] * 8 for r in counts}
        chosen = max(weighted, key=weighted.get)
        for road in counts:
            self.wait_history[road] = 0 if road == chosen else self.wait_history[road] + 1

        green_sec = min(60, max(20, 20 + counts[chosen] // 2))
        return {
            "agent_type": "Model-Based Reflex Agent",
            "road": chosen,
            "green_seconds": green_sec,
            "action": f"Prioritize {chosen} (weighted score {weighted[chosen]})",
            "wait_memory": dict(self.wait_history),
        }


class GoalBasedTrafficAgent:
    """Goal-Based Agent: chooses green timing to drive total queue below target."""

    def __init__(self, target_max_queue: int = 15):
        self.target_max_queue = target_max_queue

    def make_decision(self, counts: dict[str, int]) -> dict:
        busiest = max(counts, key=counts.get)
        excess = max(0, counts[busiest] - self.target_max_queue)
        # Assume ~1.2 vehicles clear per second of green
        needed_green = min(60, max(20, int(round(20 + excess / 1.2))))
        goal_met = all(v <= self.target_max_queue for v in counts.values())
        return {
            "agent_type": "Goal-Based Agent",
            "road": busiest,
            "green_seconds": needed_green,
            "goal_met": goal_met,
            "action": (
                f"Goal satisfied (all queues <= {self.target_max_queue})"
                if goal_met
                else f"Allocate {needed_green}s to {busiest} to reduce queue below {self.target_max_queue}"
            ),
        }


class UtilityBasedTrafficAgent:
    """Utility-Based Agent: maximizes throughput minus waiting-delay penalty."""

    def evaluate_utility(self, road_count: int, waiting_sec: float, emergency: bool) -> float:
        throughput_gain = min(road_count, 50) * 1.8
        delay_penalty = waiting_sec * 0.35
        emergency_bonus = 120.0 if emergency else 0.0
        return round(throughput_gain + emergency_bonus - delay_penalty, 2)

    def make_decision(
        self,
        counts: dict[str, int],
        waits: dict[str, float] | None = None,
        emergency_road: str | None = None,
    ) -> dict:
        waits = waits or {r: 30.0 for r in counts}
        utilities = {
            road: self.evaluate_utility(
                counts[road], waits.get(road, 30.0), road == emergency_road
            )
            for road in counts
        }
        best_road = max(utilities, key=utilities.get)
        return {
            "agent_type": "Utility-Based Agent",
            "road": best_road,
            "utilities": utilities,
            "green_seconds": 60 if best_road == emergency_road else min(60, max(20, 20 + counts[best_road] // 2)),
            "action": f"Select {best_road} with highest utility ({utilities[best_road]})",
        }


def demo() -> dict:
    kb = TrafficKnowledgeBase({"North": 30, "South": 12, "East": 45, "West": 8})
    reflex = TrafficAgent(kb).make_decision()
    model_based = ModelBasedTrafficAgent().perceive_and_decide(kb.traffic_counts)
    goal_based = GoalBasedTrafficAgent(15).make_decision(kb.traffic_counts)
    utility_based = UtilityBasedTrafficAgent().make_decision(kb.traffic_counts)
    return {
        "road": reflex["road"],
        "vehicles": reflex["vehicles"],
        "action": reflex["action"],
        "agents": {
            "simple_reflex": reflex,
            "model_based": model_based,
            "goal_based": goal_based,
            "utility_based": utility_based,
        },
    }
