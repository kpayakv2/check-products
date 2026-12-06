"""Tests for AI Agent Judge integration and paginated similarity_matches loading in /scan-internal."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.api.routers import internal_match


def _pair_vectors(axis: int, cosine: float, dims: int = 8) -> tuple[list[float], list[float]]:
    first, second = [0.0] * dims, [0.0] * dims
    first[axis] = 1.0
    second[axis] = cosine
    second[axis + 1] = math.sqrt(1 - cosine**2)
    return first, second


PRODUCTS = [
    {"id": "p1", "name_th": "แป้งแคร์สีชมพู", "sku": "S1", "category_id": "c1"},
    {"id": "p2", "name_th": "แป้งแคร์ชมพู", "sku": "S2", "category_id": "c1"},
    {"id": "p3", "name_th": "ถังปูน 15 สี sp", "sku": "S3", "category_id": "c1"},
    {"id": "p4", "name_th": "ถังปูน 15 สี SP", "sku": "S4", "category_id": "c1"},
    {"id": "p5", "name_th": "สบู่อิงอร 85g มะขาม", "sku": "S5", "category_id": "c1"},
    {"id": "p6", "name_th": "สบู่อิงอร 85g มะขามแท้", "sku": "S6", "category_id": "c1"},
    {"id": "p7", "name_th": "ขันปั๊ม 12 ซม", "sku": "S7", "category_id": "c1"},
    {"id": "p8", "name_th": "ขันปั๊ม 12 ซม บาง", "sku": "S8", "category_id": "c1"},
]
VECTORS = [
    *_pair_vectors(0, 0.99),  # p1-p2: NEEDS_JUDGMENT, highest cosine, agent=duplicate
    *_pair_vectors(2, 0.94),  # p3-p4: DUPLICATE rule, lower cosine, must sort first
    *_pair_vectors(4, 0.97),  # p5-p6: NEEDS_JUDGMENT, agent=different
    *_pair_vectors(6, 0.95),  # p7-p8: NEEDS_JUDGMENT, agent=uncertain (page 2 >1000 rows!)
]


class _PaginatedQuery:
    def __init__(self, rows):
        self._rows = list(rows)
        self._start = 0
        self._end = len(self._rows) - 1

    def select(self, *_):
        return self

    def order(self, *_):
        return self

    def range(self, start: int, end: int):
        self._start = start
        self._end = end
        return self

    def execute(self):
        return SimpleNamespace(data=self._rows[self._start : self._end + 1])


def test_fetch_similarity_match_state_paginates_past_1000_rows():
    filler = [
        {
            "id": f"fill-{idx:04d}",
            "product_a_id": f"fa-{idx}",
            "product_b_id": f"fb-{idx}",
            "reviewed": False,
            "metadata": {},
        }
        for idx in range(1005)
    ]
    rows = filler + [
        {
            "id": "z-rev",
            "product_a_id": "x2",
            "product_b_id": "x1",
            "reviewed": True,
            "metadata": {},
        },
        {
            "id": "z-agent",
            "product_a_id": "p8",
            "product_b_id": "p7",
            "reviewed": False,
            "metadata": {
                "agent_judge": {
                    "verdict": "uncertain",
                    "confidence_score": 0.76,
                    "reason": "ฝั่งหนึ่งระบุ บาง",
                }
            },
        },
    ]

    class _Supabase:
        def table(self, name):
            assert name == "similarity_matches"
            return _PaginatedQuery(rows)

    reviewed_pairs, agent_judgments = internal_match.fetch_similarity_match_state(_Supabase(), page_size=1000)
    assert ("x1", "x2") in reviewed_pairs
    assert agent_judgments[("p7", "p8")]["verdict"] == "uncertain"
    assert agent_judgments[("p7", "p8")]["confidence_score"] == 0.76


def test_scan_internal_attaches_agent_verdicts_counts_and_keeps_duplicate_sort(monkeypatch):
    sm_rows = [
        {
            "id": "m1",
            "product_a_id": "p1",
            "product_b_id": "p2",
            "reviewed": False,
            "metadata": {
                "agent_judge": {
                    "verdict": "duplicate",
                    "confidence_score": 0.97,
                    "reason": "แป้งแคร์สีชมพูเดียวกัน",
                }
            },
        },
        {
            "id": "m2",
            "product_a_id": "p5",
            "product_b_id": "p6",
            "reviewed": False,
            "metadata": {
                "agent_judge": {
                    "verdict": "different",
                    "confidence_score": 0.98,
                    "reason": "คนละสูตร มะขาม vs มะขามแท้",
                }
            },
        },
        {
            "id": "m3",
            "product_a_id": "p7",
            "product_b_id": "p8",
            "reviewed": False,
            "metadata": {
                "agent_judge": {
                    "verdict": "uncertain",
                    "confidence_score": 0.74,
                    "reason": "ฝั่งหนึ่งระบุ บาง",
                }
            },
        },
    ]

    class _SimpleTable:
        def __init__(self, rows):
            self._rows = rows
            self._start = 0
            self._end = len(rows) - 1

        def select(self, *_):
            return self

        def order(self, *_):
            return self

        def range(self, s, e):
            self._start, self._end = s, e
            return self

        def execute(self):
            return SimpleNamespace(data=self._rows[self._start : self._end + 1])

    class _Supabase:
        def table(self, name):
            if name == "taxonomy_nodes":
                return _SimpleTable([{"id": "c1", "name_th": "หมวดทดสอบ"}])
            if name == "similarity_matches":
                return _SimpleTable(sm_rows)
            raise AssertionError(name)

    monkeypatch.setattr(internal_match, "get_taxonomy_service", lambda: SimpleNamespace(supabase=_Supabase()))
    monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: PRODUCTS)
    monkeypatch.setattr(
        internal_match,
        "initialize_dedup_embedding_model",
        lambda: SimpleNamespace(encode=lambda names: np.array(VECTORS[: len(names)])),
    )
    # Fallback mode (ml_system=None) should also propagate agent_* fields
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: None)

    internal_match.run_scan_task_background("agent-test", threshold=0.90, limit=100)
    task = internal_match.SCAN_TASKS.pop("agent-test")
    assert task["status"] == "completed", task["error"]
    res = task["result"]

    assert [p["id_a"] + p["id_b"] for p in res["results"]] == ["p3p4", "p1p2", "p5p6", "p7p8"]
    assert res["agent_duplicate_count"] == 1
    assert res["agent_different_count"] == 1
    assert res["agent_uncertain_count"] == 1

    by_pair = {p["id_a"] + p["id_b"]: p for p in res["results"]}
    assert by_pair["p1p2"]["agent_verdict"] == "duplicate"
    assert by_pair["p1p2"]["agent_confidence"] == pytest.approx(0.97)
    assert by_pair["p1p2"]["agent_reason"] == "แป้งแคร์สีชมพูเดียวกัน"
    assert by_pair["p3p4"]["agent_verdict"] is None
