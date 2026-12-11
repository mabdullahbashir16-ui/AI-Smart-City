"""Module 5: Rule-based expert system and Mamdani Fuzzy Logic traffic signal controller."""

from __future__ import annotations

import numpy as np


def traffic_expert(vehicle_count, waiting_seconds, emergency=False):
    """Explainable IF-THEN expert rules; returns a traffic recommendation."""
    if emergency:
        return "EMERGENCY PRIORITY: Immediately clear lane and force green signal"
    if vehicle_count >= 40 or waiting_seconds >= 90:
        return "High congestion: extend green time"
    if vehicle_count >= 20 or waiting_seconds >= 45:
        return "Medium congestion: use normal green time"
    return "Low congestion: short green time is sufficient"


def triangular(value, left, peak, right):
    if value <= left or value >= right:
        return 0.0
    if value == peak:
        return 1.0
    if value < peak:
        return (value - left) / (peak - left)
    return (right - value) / (right - peak)


def fuzzy_green_time(vehicle_count, waiting_time=30.0, density=None, emergency=False):
    """Multi-input fuzzy traffic controller returning crisp green signal duration (20-60s)."""
    if emergency:
        return 60.0

    low_v = max(0.0, min(1.0, (40.0 - vehicle_count) / 30.0))
    med_v = triangular(vehicle_count, 10.0, 30.0, 50.0)
    high_v = max(0.0, min(1.0, (vehicle_count - 30.0) / 30.0))

    low_w = max(0.0, min(1.0, (60.0 - waiting_time) / 45.0))
    med_w = triangular(waiting_time, 20.0, 60.0, 100.0)
    high_w = max(0.0, min(1.0, (waiting_time - 60.0) / 60.0))

    # Mamdani rule strengths combining vehicles + waiting time (+ optional density)
    density_boost = 0.0
    if density is not None:
        density_boost = min(0.25, max(0.0, (density - 12.0) / 40.0))

    r_short = min(low_v, max(low_w, 0.35))
    r_normal = max(min(med_v, med_w), 0.5 * med_v, 0.4 * med_w)
    r_long = min(1.0, max(high_v, high_w) + density_boost)

    memberships = [(r_short, 23.0), (r_normal, 40.0), (r_long, 58.0)]
    denom = sum(w for w, _ in memberships)
    if denom == 0:
        return 25.0
    crisp = sum(w * out for w, out in memberships) / denom
    return round(max(20.0, min(60.0, crisp)), 1)


def mamdani_fuzzy_details(vehicle_count: float, density: float, waiting_time: float, emergency: bool) -> dict:
    """Compute fuzzy signal duration using scikit-fuzzy (with analytical fallback) + membership degrees."""
    low_v = round(max(0.0, min(1.0, (40.0 - vehicle_count) / 30.0)), 3)
    med_v = round(triangular(vehicle_count, 10.0, 30.0, 50.0), 3)
    high_v = round(max(0.0, min(1.0, (vehicle_count - 30.0) / 30.0)), 3)

    skfuzzy_used = False
    crisp_green = fuzzy_green_time(vehicle_count, waiting_time, density, emergency)

    if not emergency:
        try:
            import skfuzzy as fuzz
            from skfuzzy import control as ctrl

            u_veh = ctrl.Antecedent(np.arange(0, 101, 1), "vehicles")
            u_wait = ctrl.Antecedent(np.arange(0, 181, 1), "waiting")
            u_green = ctrl.Consequent(np.arange(15, 65, 1), "green")

            u_veh["low"] = fuzz.trimf(u_veh.universe, [0, 0, 35])
            u_veh["medium"] = fuzz.trimf(u_veh.universe, [15, 45, 75])
            u_veh["high"] = fuzz.trimf(u_veh.universe, [55, 100, 100])

            u_wait["short"] = fuzz.trimf(u_wait.universe, [0, 0, 50])
            u_wait["medium"] = fuzz.trimf(u_wait.universe, [30, 75, 120])
            u_wait["long"] = fuzz.trimf(u_wait.universe, [90, 180, 180])

            u_green["short"] = fuzz.trimf(u_green.universe, [15, 22, 32])
            u_green["normal"] = fuzz.trimf(u_green.universe, [28, 40, 50])
            u_green["long"] = fuzz.trimf(u_green.universe, [45, 58, 64])

            rules = [
                ctrl.Rule(u_veh["low"] & u_wait["short"], u_green["short"]),
                ctrl.Rule(u_veh["low"] & u_wait["medium"], u_green["normal"]),
                ctrl.Rule(u_veh["medium"] & u_wait["short"], u_green["normal"]),
                ctrl.Rule(u_veh["medium"] & u_wait["medium"], u_green["normal"]),
                ctrl.Rule(u_veh["medium"] & u_wait["long"], u_green["long"]),
                ctrl.Rule(u_veh["high"] | u_wait["long"], u_green["long"]),
            ]

            sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
            sim.input["vehicles"] = float(max(0, min(100, vehicle_count)))
            sim.input["waiting"] = float(max(0, min(180, waiting_time)))
            sim.compute()
            crisp_green = round(float(sim.output["green"]), 1)
            skfuzzy_used = True
        except Exception:
            pass

    return {
        "green_seconds": crisp_green,
        "expert_advice": traffic_expert(vehicle_count, waiting_time, emergency),
        "memberships": {"Low": low_v, "Medium": med_v, "High": high_v},
        "engine": "scikit-fuzzy Mamdani" if (skfuzzy_used and not emergency) else ("Emergency Override" if emergency else "Weighted Fuzzy Fallback"),
    }


def fuzzy_surface_grid():
    """Return X (vehicles), Y (waiting time), Z (green seconds) arrays for 3D surface plotting."""
    v_vals = np.linspace(5, 95, 19)
    w_vals = np.linspace(5, 175, 19)
    z = np.zeros((len(w_vals), len(v_vals)))
    for i, w in enumerate(w_vals):
        for j, v in enumerate(v_vals):
            z[i, j] = fuzzy_green_time(float(v), float(w))
    return v_vals, w_vals, z


def demo():
    return {
        "expert_system": traffic_expert(46, 70),
        "fuzzy_green_seconds": fuzzy_green_time(46, 70),
        "mamdani_details": mamdani_fuzzy_details(46, 11.5, 70, False),
    }
