"""Module 9: OpenCV Vehicle Detection & Autonomous Emergency Robot Navigation."""

from __future__ import annotations

import heapq
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def count_vehicles_from_input(counts):
    """Transparent fallback when no camera/model weights are available."""
    allowed = {"car", "bus", "motorcycle", "truck"}
    return {name: int(counts.get(name, 0)) for name in sorted(allowed)}


def detect_vehicles_yolo(image_path, model_path):
    """Optional YOLO adapter. Requires ultralytics and user-supplied compatible weights."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Optional detection needs: pip install ultralytics") from exc
    model = YOLO(model_path)
    results = model(image_path)
    names = model.names
    counts = {"car": 0, "bus": 0, "motorcycle": 0, "truck": 0}
    for result in results:
        for box in result.boxes:
            label = names[int(box.cls[0])]
            if label in counts:
                counts[label] += 1
    return counts


def create_sample_traffic_scene(scene_id: int = 1) -> np.ndarray:
    """Create a realistic synthetic multi-lane smart city road scene (BGR) for OpenCV detection."""
    h, w = 480, 800
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Green roadside shoulders & asphalt road
    img[:, :] = (46, 95, 48)
    cv2.rectangle(img, (0, 65), (w, 415), (62, 66, 72), -1)

    # Road shoulders & dashed lane dividers
    cv2.line(img, (0, 72), (w, 72), (220, 220, 220), 3)
    cv2.line(img, (0, 408), (w, 408), (220, 220, 220), 3)
    for y_lane in (185, 298):
        for x in range(15, w, 55):
            cv2.line(img, (x, y_lane), (x + 28, y_lane), (235, 235, 210), 3)

    def draw_vehicle(x, y, vw, vh, body_bgr, v_type):
        # Shadow
        cv2.rectangle(img, (x + 4, y + 4), (x + vw + 4, y + vh + 4), (35, 38, 42), -1)
        # Body
        cv2.rectangle(img, (x, y), (x + vw, y + vh), body_bgr, -1)
        cv2.rectangle(img, (x, y), (x + vw, y + vh), (25, 25, 30), 2)
        if v_type in ("Car", "Bus"):
            # Windshield & rear window
            cv2.rectangle(img, (x + int(vw * 0.62), y + 5), (x + int(vw * 0.85), y + vh - 5), (45, 55, 70), -1)
            cv2.rectangle(img, (x + int(vw * 0.14), y + 6), (x + int(vw * 0.30), y + vh - 6), (45, 55, 70), -1)
        elif v_type == "Truck":
            # Cab vs cargo trailer
            cv2.rectangle(img, (x + int(vw * 0.72), y + 2), (x + vw - 2, y + vh - 2), (210, 215, 225), -1)
            cv2.rectangle(img, (x + int(vw * 0.76), y + 6), (x + int(vw * 0.94), y + vh - 6), (40, 50, 65), -1)
        elif v_type == "Motorcycle":
            cv2.rectangle(img, (x + int(vw * 0.35), y + 4), (x + int(vw * 0.65), y + vh - 4), (30, 30, 35), -1)

    if scene_id == 1:
        specs = [
            # Cars
            (55, 102, 86, 42, (230, 140, 40), "Car"),
            (250, 108, 88, 44, (215, 220, 230), "Car"),
            (520, 98, 84, 42, (50, 75, 220), "Car"),
            (130, 330, 88, 44, (45, 190, 225), "Car"),
            (460, 334, 86, 42, (195, 195, 205), "Car"),
            # Bus
            (320, 210, 165, 58, (35, 175, 240), "Bus"),
            # Truck
            (580, 208, 145, 62, (90, 115, 195), "Truck"),
            # Motorcycles
            (185, 226, 44, 22, (240, 240, 90), "Motorcycle"),
            (690, 125, 44, 22, (245, 130, 210), "Motorcycle"),
        ]
    else:
        specs = [
            (40, 98, 88, 44, (220, 225, 235), "Car"),
            (195, 104, 86, 42, (40, 110, 235), "Car"),
            (360, 100, 90, 44, (45, 185, 115), "Car"),
            (540, 104, 86, 42, (235, 155, 45), "Car"),
            (85, 212, 165, 58, (30, 170, 235), "Bus"),
            (490, 212, 170, 58, (40, 185, 245), "Bus"),
            (240, 326, 146, 62, (110, 130, 200), "Truck"),
            (610, 332, 88, 44, (220, 220, 230), "Car"),
            (450, 344, 44, 22, (240, 230, 85), "Motorcycle"),
            (710, 230, 44, 22, (230, 110, 195), "Motorcycle"),
            (320, 232, 44, 22, (100, 235, 235), "Motorcycle"),
        ]

    for x, y, vw, vh, col, kind in specs:
        draw_vehicle(x, y, vw, vh, col, kind)
    return img


def detect_vehicles_opencv(image_input) -> tuple[np.ndarray, dict[str, int], list[dict]]:
    """Detect and classify vehicles (Car, Bus, Motorcycle, Truck) using OpenCV contour analysis."""
    if isinstance(image_input, (str, Path)):
        bgr = cv2.imread(str(image_input))
        if bgr is None:
            raise ValueError(f"Could not read image: {image_input}")
    else:
        bgr = np.asarray(image_input).copy()

    # Resize large uploads consistently for reliable bounding-box heuristics
    h, w = bgr.shape[:2]
    scale = 800.0 / w if w > 0 else 1.0
    if abs(scale - 1.0) > 0.05:
        bgr = cv2.resize(bgr, (800, max(240, int(h * scale))))

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Isolate non-background road objects via color saturation + edge contrast + adaptive threshold
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    sat_mask = cv2.inRange(hsv, (0, 45, 50), (180, 255, 255))
    bright_mask = cv2.inRange(gray, 155, 255)
    # Exclude thin horizontal white lane markings using morphological opening
    lane_clean = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    combined = cv2.bitwise_or(sat_mask, lane_clean)
    combined = cv2.bitwise_or(combined, cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1))

    # Focus on road corridor if aspect matches standard road view; keep full frame for custom photos
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    counts = {"Car": 0, "Bus": 0, "Motorcycle": 0, "Truck": 0}
    detections: list[dict] = []
    annotated = bgr.copy()

    box_colors = {
        "Car": (56, 189, 248),         # Cyan-blue
        "Bus": (34, 197, 94),          # Emerald
        "Motorcycle": (250, 204, 21),  # Amber
        "Truck": (244, 114, 182),      # Pink-magenta
    }

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        # Filter out road markings, noise, and giant whole-background contours
        if area < 650 or area > 45000:
            continue
        if bw < 20 or bh < 14:
            continue
        # Ignore full-width horizontal lines or vertical borders
        aspect = bw / max(1, bh)
        if aspect > 5.5 or aspect < 0.25:
            continue
        # Skip green roadside bands in synthetic scene (top/bottom edges)
        if y < 60 or (y + bh) > (bgr.shape[0] - 50):
            # Only skip if it's purely green grass
            roi_hsv = hsv[y : y + bh, x : x + bw]
            mean_h = float(np.mean(roi_hsv[:, :, 0]))
            if 40 <= mean_h <= 80:
                continue

        if area < 1700:
            label = "Motorcycle"
        elif area < 5800:
            label = "Car"
        elif aspect >= 2.5 and area >= 7200:
            label = "Bus"
        else:
            label = "Truck"

        counts[label] += 1
        detections.append({"label": label, "bbox": (x, y, bw, bh), "area": area})

        col_bgr = box_colors[label][::-1]
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), col_bgr, 2)
        cv2.rectangle(annotated, (x, max(0, y - 20)), (x + max(75, len(label) * 9 + 12), y), col_bgr, -1)
        cv2.putText(
            annotated,
            label,
            (x + 4, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 20, 30),
            2,
            cv2.LINE_AA,
        )

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return annotated_rgb, counts, detections


def robot_bfs(grid, start, goal):
    """Find a shortest path in a grid: 0=free cell, 1=obstacle."""
    rows, cols = len(grid), len(grid[0])
    queue = deque([(start, [start])])
    visited = {start}
    while queue:
        (r, c), path = queue.popleft()
        if (r, c) == goal:
            return path
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(((nr, nc), path + [(nr, nc)]))
    return None


def simulate_emergency_robot(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> dict:
    """Autonomous emergency robot A* navigation with obstacle-avoidance telemetry."""
    rows, cols = len(grid), len(grid[0])

    def h(pos):
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    frontier = [(h(start), 0, start, [start])]
    best = {start: 0}
    explored = 0

    while frontier:
        _, cost, curr, path = heapq.heappop(frontier)
        explored += 1
        if curr == goal:
            obstacles_near = 0
            for r, c in path:
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                        obstacles_near += 1
            return {
                "reached": True,
                "path": path,
                "steps": len(path) - 1,
                "nodes_explored": explored,
                "obstacles_avoided": obstacles_near,
            }
        if cost > best.get(curr, float("inf")):
            continue
        r, c = curr
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                ncost = cost + 1
                if ncost < best.get((nr, nc), float("inf")):
                    best[(nr, nc)] = ncost
                    heapq.heappush(frontier, (ncost + h((nr, nc)), ncost, (nr, nc), path + [(nr, nc)]))

    return {"reached": False, "path": [], "steps": 0, "nodes_explored": explored, "obstacles_avoided": 0}


def demo():
    scene = create_sample_traffic_scene(1)
    _, counts, _ = detect_vehicles_opencv(scene)
    grid = [[0, 0, 0, 0], [1, 1, 0, 1], [0, 0, 0, 0], [0, 1, 1, 0]]
    robot_res = simulate_emergency_robot(grid, (0, 0), (3, 3))
    return {
        "opencv_detected_counts": counts,
        "manual_vehicle_counts": count_vehicles_from_input({"car": 12, "bus": 2, "motorcycle": 7}),
        "emergency_robot_path": robot_res["path"],
    }
