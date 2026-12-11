"""Lightweight pure-NumPy CART Decision Tree meta-scheduler for runtime policy switching."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Optional

import numpy as np

FEATURE_NAMES = [
    "task_size_cv",
    "mean_task_weight",
    "worker_cpu_std",
    "worker_power_spread",
    "queue_pressure",
]


def extract_runtime_features(
    pending_tasks: list[dict[str, Any]],
    workers: dict[str, dict[str, Any]],
) -> list[float]:
    """
    Extract 5 deterministic runtime features describing the pending task queue
    and live worker cluster state.
    """
    if pending_tasks:
        weights = [float(t.get("complexity", 3)) for t in pending_tasks]
        mean_w = sum(weights) / len(weights)
        var_w = sum((w - mean_w) ** 2 for w in weights) / len(weights)
        cv_w = math.sqrt(var_w) / max(mean_w, 1e-6)
    else:
        mean_w = 0.0
        cv_w = 0.0

    alive = [w for w in workers.values() if w.get("alive", True)]
    if alive:
        cpus = [float(w.get("effective_cpu", w.get("cpu_percent", 0.0))) for w in alive]
        mean_cpu = sum(cpus) / len(cpus)
        cpu_std = math.sqrt(sum((c - mean_cpu) ** 2 for c in cpus) / len(cpus))
        p_ranges = [float(w.get("p_max", 7.0)) - float(w.get("p_idle", 2.1)) for w in alive]
        power_spread = max(p_ranges) - min(p_ranges)
        total_cap = sum(max(1, int(w.get("max_concurrency", 1))) for w in alive)
        queue_pressure = len(pending_tasks) / max(total_cap, 1)
    else:
        cpu_std = 0.0
        power_spread = 0.0
        queue_pressure = 0.0

    return [
        round(cv_w, 6),
        round(mean_w, 6),
        round(cpu_std, 6),
        round(power_spread, 6),
        round(queue_pressure, 6),
    ]


class _TreeNode:
    def __init__(
        self,
        predicted_class: str,
        samples: int,
        gini: float,
        feature_idx: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional[_TreeNode] = None,
        right: Optional[_TreeNode] = None,
    ) -> None:
        self.predicted_class = predicted_class
        self.samples = samples
        self.gini = gini
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right

    def is_leaf(self) -> bool:
        return self.feature_idx is None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "predicted_class": self.predicted_class,
            "samples": self.samples,
            "gini": round(self.gini, 4),
        }
        if not self.is_leaf():
            d["feature_idx"] = self.feature_idx
            d["feature_name"] = FEATURE_NAMES[self.feature_idx]  # type: ignore[index]
            d["threshold"] = round(float(self.threshold), 6)  # type: ignore[arg-type]
            d["left"] = self.left.to_dict()  # type: ignore[union-attr]
            d["right"] = self.right.to_dict()  # type: ignore[union-attr]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _TreeNode:
        left = cls.from_dict(data["left"]) if "left" in data else None
        right = cls.from_dict(data["right"]) if "right" in data else None
        return cls(
            predicted_class=data["predicted_class"],
            samples=int(data["samples"]),
            gini=float(data["gini"]),
            feature_idx=data.get("feature_idx"),
            threshold=data.get("threshold"),
            left=left,
            right=right,
        )


class DecisionTreeMetaScheduler:
    """Interpretable Gini-CART decision tree trained on experimental scheduler logs."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 2) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.root: Optional[_TreeNode] = None
        self.classes_: list[str] = []

    @staticmethod
    def _gini(labels: list[str]) -> float:
        n = len(labels)
        if n == 0:
            return 0.0
        counts: dict[str, int] = {}
        for lbl in labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        return 1.0 - sum((c / n) ** 2 for c in counts.values())

    @staticmethod
    def _majority(labels: list[str]) -> str:
        counts: dict[str, int] = {}
        for lbl in labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    def _best_split(
        self, X: np.ndarray, y: list[str]
    ) -> tuple[Optional[int], Optional[float], float]:
        n, m = X.shape
        parent_gini = self._gini(y)
        best_gain = 0.0
        best_idx: Optional[int] = None
        best_thr: Optional[float] = None

        for feat_idx in range(m):
            vals = sorted(set(float(v) for v in X[:, feat_idx]))
            if len(vals) < 2:
                continue
            thresholds = [(vals[i] + vals[i + 1]) * 0.5 for i in range(len(vals) - 1)]
            for thr in thresholds:
                left_y = [y[i] for i in range(n) if X[i, feat_idx] <= thr]
                right_y = [y[i] for i in range(n) if X[i, feat_idx] > thr]
                if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
                    continue
                weighted_gini = (
                    (len(left_y) / n) * self._gini(left_y)
                    + (len(right_y) / n) * self._gini(right_y)
                )
                gain = parent_gini - weighted_gini
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_idx = feat_idx
                    best_thr = thr
        return best_idx, best_thr, best_gain

    def _build(self, X: np.ndarray, y: list[str], depth: int) -> _TreeNode:
        majority_cls = self._majority(y)
        node_gini = self._gini(y)
        if depth >= self.max_depth or len(set(y)) <= 1 or len(y) < 2 * self.min_samples_leaf:
            return _TreeNode(predicted_class=majority_cls, samples=len(y), gini=node_gini)

        feat_idx, thr, gain = self._best_split(X, y)
        if feat_idx is None or thr is None or gain <= 0.0:
            return _TreeNode(predicted_class=majority_cls, samples=len(y), gini=node_gini)

        left_mask = X[:, feat_idx] <= thr
        right_mask = ~left_mask
        left_y = [y[i] for i in range(len(y)) if left_mask[i]]
        right_y = [y[i] for i in range(len(y)) if right_mask[i]]

        return _TreeNode(
            predicted_class=majority_cls,
            samples=len(y),
            gini=node_gini,
            feature_idx=feat_idx,
            threshold=thr,
            left=self._build(X[left_mask], left_y, depth + 1),
            right=self._build(X[right_mask], right_y, depth + 1),
        )

    def fit(self, X: list[list[float]], y: list[str]) -> DecisionTreeMetaScheduler:
        arr = np.asarray(X, dtype=np.float64)
        self.classes_ = sorted(set(y))
        self.root = self._build(arr, list(y), depth=0)
        return self

    def predict_one(self, features: list[float]) -> tuple[str, float]:
        """Predict best policy label and measure exact inference time in microseconds."""
        t0 = time.perf_counter_ns()
        node = self.root
        if node is None:
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            return "EAWS", dt_us
        while not node.is_leaf():
            assert node.feature_idx is not None and node.threshold is not None
            if features[node.feature_idx] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        return node.predicted_class, dt_us

    def export_rules(self) -> list[str]:
        """Return human-readable IF-THEN rules for inspection and academic reporting."""
        if self.root is None:
            return []
        rules: list[str] = []

        def _walk(node: _TreeNode, prefix: list[str]) -> None:
            if node.is_leaf():
                cond = " AND ".join(prefix) if prefix else "TRUE"
                rules.append(f"IF {cond} THEN {node.predicted_class} (n={node.samples})")
                return
            assert node.feature_idx is not None and node.threshold is not None
            fname = FEATURE_NAMES[node.feature_idx]
            _walk(node.left, prefix + [f"{fname} <= {node.threshold:.3f}"])  # type: ignore[arg-type]
            _walk(node.right, prefix + [f"{fname} > {node.threshold:.3f}"])  # type: ignore[arg-type]

        _walk(self.root, [])
        return rules

    def save(self, path: str) -> None:
        payload = {
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "feature_names": FEATURE_NAMES,
            "classes": self.classes_,
            "tree": self.root.to_dict() if self.root else None,
            "rules": self.export_rules(),
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    @classmethod
    def load(cls, path: str) -> DecisionTreeMetaScheduler:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        model = cls(
            max_depth=int(payload["max_depth"]),
            min_samples_leaf=int(payload["min_samples_leaf"]),
        )
        model.classes_ = list(payload.get("classes", []))
        if payload.get("tree"):
            model.root = _TreeNode.from_dict(payload["tree"])
        return model
