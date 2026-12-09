#!/usr/bin/env python3
"""
384-dim Category Logistic Regression Classifier
===============================================
Lightweight multinomial LogisticRegression head over L2-normalized 384-dim
embeddings (`minilm-thai-products-v1`), with L1-centroid cosine fallback for
newly created taxonomy_nodes not yet seen during training (cold start).
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Safely L2-normalize a 2D array row-wise without NaN on zero vectors."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class CategoryClassifier:
    """Multinomial Logistic Regression head over 384-dim product embeddings."""

    DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "model_cache" / "category_logreg.joblib"
    EXPECTED_DIM = 384

    def __init__(self, c: float = 50.0, class_weight: str = "balanced", max_iter: int = 1000):
        self.c = c
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.model: Optional[LogisticRegression] = None
        self.is_trained: bool = False
        self.metadata: Dict[str, Any] = {}

    def fit(
        self,
        embeddings: np.ndarray,
        category_ids: Sequence[str],
        source: str = "train",
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fit LogisticRegression on L2-normalized 384-dim embeddings."""
        X = np.asarray(embeddings, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.EXPECTED_DIM:
            raise ValueError(
                f"Expected embeddings shape (N, {self.EXPECTED_DIM}), got {X.shape}"
            )
        if len(category_ids) != X.shape[0]:
            raise ValueError(
                f"Length mismatch: {X.shape[0]} embeddings vs {len(category_ids)} labels"
            )
        if X.shape[0] < 10:
            raise ValueError("Need at least 10 samples to train CategoryClassifier")

        unique_classes = set(category_ids)
        if len(unique_classes) < 2:
            raise ValueError("Need at least 2 distinct categories to train CategoryClassifier")

        X_norm = _l2_normalize_rows(X)
        clf = LogisticRegression(
            C=self.c,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            random_state=42,
        )
        clf.fit(X_norm, list(category_ids))

        self.model = clf
        self.is_trained = True
        self.metadata = {
            "model_type": "logistic_regression",
            "C": self.c,
            "class_weight": self.class_weight,
            "embedding_dim": self.EXPECTED_DIM,
            "n_samples": int(X.shape[0]),
            "n_classes": int(len(clf.classes_)),
            "source": source,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra_metadata:
            self.metadata.update(extra_metadata)
        return dict(self.metadata)

    def predict_proba_map(
        self,
        embedding: np.ndarray,
        l1_centroids: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Predict category probabilities with L1 centroid fallback for cold-start categories."""
        if not self.is_trained or self.model is None:
            raise RuntimeError("CategoryClassifier is not trained")

        emb_norm = _l2_normalize_rows(np.asarray(embedding, dtype=np.float32))[0]
        probs = self.model.predict_proba(emb_norm.reshape(1, -1))[0]

        allowed_ids = set(l1_centroids.keys()) if l1_centroids else None
        scores: Dict[str, float] = {}
        for cid, prob in zip(self.model.classes_, probs):
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            scores[str(cid)] = float(prob)

        # Cold-start fallback for newly added L1 taxonomy_nodes absent from clf.classes_.
        # Raw cosine sim (~0.4-0.6) is on a different scale from 115-class multinomial
        # probabilities (which sum to 1.0), so only strong semantic matches (sim > 0.70)
        # receive competitive probability-scale scores without hijacking trained classes.
        cold_start_threshold = 0.70
        if l1_centroids:
            for cid, cent in l1_centroids.items():
                if cid in scores or cent is None:
                    continue
                cent_arr = np.asarray(cent, dtype=np.float32)
                cent_norm_val = float(np.linalg.norm(cent_arr))
                if cent_norm_val == 0.0:
                    continue
                sim = float(np.dot(emb_norm, cent_arr / cent_norm_val))
                scores[cid] = max(0.0, (sim - cold_start_threshold) / (1.0 - cold_start_threshold))

        return scores

    def save(self, filepath: Optional[Path | str] = None) -> Path:
        """Persist trained classifier to disk using joblib compression."""
        if not self.is_trained or self.model is None:
            raise RuntimeError("Cannot save untrained CategoryClassifier")
        target = Path(filepath or self.DEFAULT_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "c": self.c,
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "metadata": self.metadata,
        }
        joblib.dump(payload, target, compress=3)
        logger.info(f"Saved CategoryClassifier to {target}")
        return target

    @classmethod
    def load(cls, filepath: Optional[Path | str] = None) -> "CategoryClassifier":
        """Load a persisted CategoryClassifier from disk."""
        target = Path(filepath or cls.DEFAULT_MODEL_PATH)
        payload = joblib.load(target)
        instance = cls(
            c=payload.get("c", 50.0),
            class_weight=payload.get("class_weight", "balanced"),
            max_iter=payload.get("max_iter", 1000),
        )
        instance.model = payload["model"]
        instance.is_trained = True
        instance.metadata = payload.get("metadata", {})
        return instance
