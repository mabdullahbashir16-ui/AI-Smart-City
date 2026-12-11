"""Module 7: Artificial Neural Networks — Tiny XOR demo + Traffic Congestion Backpropagation MLP."""

from __future__ import annotations

import math
import random
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def sigmoid(value):
    value = max(-60, min(60, value))
    return 1 / (1 + math.exp(-value))


class TinyNeuralNetwork:
    """Two input neurons, two hidden neurons, and one output neuron (XOR demo)."""

    def __init__(self, seed=1):
        rng = random.Random(seed)
        self.w1 = [[rng.uniform(-1, 1) for _ in range(2)] for _ in range(2)]
        self.b1 = [rng.uniform(-1, 1) for _ in range(2)]
        self.w2 = [rng.uniform(-1, 1) for _ in range(2)]
        self.b2 = rng.uniform(-1, 1)

    def forward(self, inputs):
        hidden = [sigmoid(sum(self.w1[j][i] * inputs[i] for i in range(2)) + self.b1[j]) for j in range(2)]
        output = sigmoid(sum(self.w2[j] * hidden[j] for j in range(2)) + self.b2)
        return hidden, output

    def predict(self, inputs):
        return self.forward(inputs)[1]

    def train(self, samples, epochs=10000, learning_rate=0.5):
        for _ in range(epochs):
            for inputs, target in samples:
                hidden, output = self.forward(inputs)
                output_error = (target - output) * output * (1 - output)
                hidden_errors = [output_error * self.w2[j] * hidden[j] * (1 - hidden[j]) for j in range(2)]
                for j in range(2):
                    self.w2[j] += learning_rate * output_error * hidden[j]
                    for i in range(2):
                        self.w1[j][i] += learning_rate * hidden_errors[j] * inputs[i]
                    self.b1[j] += learning_rate * hidden_errors[j]
                self.b2 += learning_rate * output_error


class TrafficBackpropANN:
    """NumPy Multi-Layer Perceptron (4 -> H1 -> H2 -> 3) with explicit forward & backpropagation."""

    def __init__(self, input_dim: int = 4, hidden1: int = 16, hidden2: int = 10, output_dim: int = 3, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden1))
        self.b1 = np.zeros((1, hidden1))
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden1), size=(hidden1, hidden2))
        self.b2 = np.zeros((1, hidden2))
        self.W3 = rng.normal(0, np.sqrt(2.0 / hidden2), size=(hidden2, output_dim))
        self.b3 = np.zeros((1, output_dim))
        self.loss_history: list[float] = []
        self.acc_history: list[float] = []

    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def _relu_grad(z: np.ndarray) -> np.ndarray:
        return (z > 0).astype(float)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X: np.ndarray) -> dict[str, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        a1 = self._relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = self._relu(z2)
        z3 = a2 @ self.W3 + self.b3
        probs = self._softmax(z3)
        return {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3, "probs": probs}

    def backward_and_step(self, cache: dict[str, np.ndarray], y_onehot: np.ndarray, lr: float) -> float:
        m = cache["X"].shape[0]
        probs = cache["probs"]
        loss = -np.mean(np.sum(y_onehot * np.log(np.clip(probs, 1e-9, 1.0)), axis=1))

        dz3 = (probs - y_onehot) / m
        dW3 = cache["a2"].T @ dz3
        db3 = np.sum(dz3, axis=0, keepdims=True)

        da2 = dz3 @ self.W3.T
        dz2 = da2 * self._relu_grad(cache["z2"])
        dW2 = cache["a1"].T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * self._relu_grad(cache["z1"])
        dW1 = cache["X"].T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        return float(loss)

    def fit(self, X: np.ndarray, y_idx: np.ndarray, epochs: int = 140, lr: float = 0.08) -> None:
        y_onehot = np.eye(3)[y_idx]
        self.loss_history = []
        self.acc_history = []
        for _ in range(epochs):
            cache = self.forward(X)
            loss = self.backward_and_step(cache, y_onehot, lr)
            preds = np.argmax(cache["probs"], axis=1)
            acc = float(np.mean(preds == y_idx))
            self.loss_history.append(round(loss, 4))
            self.acc_history.append(round(acc, 4))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)["probs"]

    def predict_idx(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def train_city_ann(df: pd.DataFrame, epochs: int = 140, lr: float = 0.08) -> dict:
    """Train TrafficBackpropANN on vehicle_count, hour, average_speed_kmh, road_occupancy."""
    features = ["vehicle_count", "hour", "average_speed_kmh", "road_occupancy"]
    labels_order = ["Low", "Medium", "High"]
    label_to_idx = {name: i for i, name in enumerate(labels_order)}

    clean = df[features + ["traffic_level"]].dropna().copy()
    clean = clean[clean["traffic_level"].isin(labels_order)]

    X = clean[features].values
    y = np.array([label_to_idx[val] for val in clean["traffic_level"].values])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    ann = TrafficBackpropANN(input_dim=4, hidden1=16, hidden2=10, output_dim=3, seed=42)
    ann.fit(X_train_s, y_train, epochs=epochs, lr=lr)

    y_pred = ann.predict_idx(X_test_s)
    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    return {
        "model": ann,
        "scaler": scaler,
        "labels_order": labels_order,
        "accuracy": acc,
        "loss_history": ann.loss_history,
        "acc_history": ann.acc_history,
        "confusion_matrix": cm,
        "architecture": "4 Input -> 16 Hidden (ReLU) -> 10 Hidden (ReLU) -> 3 Output (Softmax)",
        "weight_norms": {
            "W1": round(float(np.linalg.norm(ann.W1)), 3),
            "W2": round(float(np.linalg.norm(ann.W2)), 3),
            "W3": round(float(np.linalg.norm(ann.W3)), 3),
        },
    }


def demo():
    xor = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]
    network = TinyNeuralNetwork()
    network.train(xor)
    return {str(inputs): round(network.predict(inputs), 3) for inputs, _ in xor}
