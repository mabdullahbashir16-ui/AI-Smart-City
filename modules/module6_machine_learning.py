"""Module 6: K-Means Clustering & Support Vector Machine (educational scratch + scikit-learn on city dataset)."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def kmeans(points, k=2, iterations=20):
    """K-Means with deterministic initial centers (first k points)."""
    if k < 1 or k > len(points):
        raise ValueError("k must be between 1 and number of points")
    centers = [list(point) for point in points[:k]]
    labels = [0] * len(points)
    for _ in range(iterations):
        for i, point in enumerate(points):
            labels[i] = min(range(k), key=lambda c: euclidean(point, centers[c]))
        new_centers = []
        for cluster in range(k):
            members = [points[i] for i, label in enumerate(labels) if label == cluster]
            if not members:
                new_centers.append(centers[cluster])
            else:
                new_centers.append(
                    [sum(row[d] for row in members) / len(members) for d in range(len(points[0]))]
                )
        if new_centers == centers:
            break
        centers = new_centers
    return labels, centers


def train_linear_svm(points, labels, learning_rate=0.01, epochs=500, regularization=0.01):
    """Simple hinge-loss linear classifier; labels must be -1 or +1."""
    weights = [0.0] * len(points[0])
    bias = 0.0
    for _ in range(epochs):
        for point, label in zip(points, labels):
            margin = label * (sum(w * x for w, x in zip(weights, point)) + bias)
            if margin < 1:
                weights = [w + learning_rate * (label * x - regularization * w) for w, x in zip(weights, point)]
                bias += learning_rate * label
            else:
                weights = [w - learning_rate * regularization * w for w in weights]
    return weights, bias


def svm_predict(point, weights, bias):
    return 1 if sum(w * x for w, x in zip(weights, point)) + bias >= 0 else -1


def svm_visualization_data(points, labels, weights, bias, tolerance=0.35):
    """Return line and approximate support-vector data for a 2D SVM explanation."""
    if len(weights) != 2 or weights[1] == 0:
        raise ValueError("Visualization needs two features and a non-zero second weight")
    slope = -weights[0] / weights[1]
    intercept = -bias / weights[1]
    margin_minus = (-1 - bias) / weights[1]
    margin_plus = (1 - bias) / weights[1]
    candidates = []
    for point, label in zip(points, labels):
        functional_margin = label * (weights[0] * point[0] + weights[1] * point[1] + bias)
        if abs(functional_margin - 1) <= tolerance:
            candidates.append(list(point))
    return {
        "slope": slope,
        "decision_intercept": intercept,
        "margin_minus_intercept": margin_minus,
        "margin_plus_intercept": margin_plus,
        "support_vector_candidates": candidates,
    }


def train_city_svm_and_kmeans(df: pd.DataFrame, kernel: str = "rbf") -> dict:
    """Train scikit-learn SVM (supervised) & K-Means (unsupervised) on smart city traffic CSV."""
    features = ["vehicle_count", "hour", "average_speed_kmh", "road_occupancy"]
    clean = df[features + ["traffic_level"]].dropna().copy()

    X = clean[features].to_numpy(dtype=float)
    y = np.asarray(clean["traffic_level"].tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    svm_model = SVC(kernel=kernel, C=2.0, probability=True, random_state=42)
    svm_model.fit(X_train_s, y_train)
    y_pred = svm_model.predict(X_test_s)

    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    labels_order = ["Low", "Medium", "High"]
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)

    # K-Means clustering on standardized traffic states (k=3 traffic patterns)
    X_all_s = scaler.transform(X)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = km.fit_predict(X_all_s)
    centers_orig = scaler.inverse_transform(km.cluster_centers_)

    clean["cluster"] = clusters
    cluster_summary = (
        clean.groupby("cluster")[["vehicle_count", "average_speed_kmh", "road_occupancy"]]
        .mean()
        .round(2)
        .reset_index()
    )

    return {
        "svm_model": svm_model,
        "scaler": scaler,
        "accuracy": acc,
        "confusion_matrix": cm,
        "labels_order": labels_order,
        "report": classification_report(y_test, y_pred, output_dict=True),
        "support_vectors_count": int(sum(svm_model.n_support_)),
        "kmeans_summary": cluster_summary,
        "centers_original": centers_orig,
        "sample_df": clean.sample(min(600, len(clean)), random_state=42),
    }


def demo():
    points = [[1, 1], [1.5, 1.2], [5, 5], [6, 5.5]]
    clusters = kmeans(points, 2)
    train_x = [[1, 1], [2, 1], [4, 4], [5, 5]]
    train_y = [-1, -1, 1, 1]
    weights, bias = train_linear_svm(train_x, train_y)
    return {
        "kmeans_labels": clusters[0],
        "cluster_centers": clusters[1],
        "svm_weights": weights,
        "svm_bias": bias,
        "prediction_for_traffic_sample": svm_predict([4.5, 4.5], weights, bias),
    }
