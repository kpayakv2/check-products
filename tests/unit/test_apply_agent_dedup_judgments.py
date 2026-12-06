"""Tests for safely persisting AI Agent dedup judgments to similarity_matches."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class FakeSimilarityStore:
    """In-memory stand-in for public.similarity_matches supporting apply & revert."""

    def __init__(self, initial_rows: List[Dict[str, Any]]):
        self.rows: Dict[str, Dict[str, Any]] = {
            r["id"]: json.loads(json.dumps(r)) for r in initial_rows
        }
        self._next_id = 1000

    def fetch_all(self) -> List[Dict[str, Any]]:
        return [json.loads(json.dumps(r)) for r in self.rows.values()]

    def update_metadata(self, row_id: str, metadata: Dict[str, Any]) -> None:
        assert self.rows[row_id]["reviewed"] is False, "Must never modify reviewed=True rows"
        self.rows[row_id]["metadata"] = json.loads(json.dumps(metadata))

    def insert_row(self, payload: Dict[str, Any]) -> str:
        assert payload["reviewed"] is False, "Machine verdict must never set reviewed=True"
        assert payload["product_a_id"] < payload["product_b_id"], "Unordered canonical order required"
        new_id = f"new-{self._next_id}"
        self._next_id += 1
        row = json.loads(json.dumps(payload))
        row["id"] = new_id
        self.rows[new_id] = row
        return new_id

    def delete_row(self, row_id: str) -> None:
        self.rows.pop(row_id, None)


def _sample_records() -> List[Dict[str, Any]]:
    return [
        # 1. Existing reviewed=True pair (unsorted input order: zzz before aaa) -> MUST BE SKIPPED
        {
            "pair_id": "STK-001",
            "id_a": "zzz-1",
            "id_b": "aaa-1",
            "similarity": 0.94,
            "raw_verdict": "duplicate",
            "agent_verdict": "duplicate",
            "confidence": "high",
            "confidence_score": 0.96,
            "reason": "ชื่อและรุ่นตรงกัน",
            "model": "test-model",
            "judged_at": "2026-12-06T22:00:00+00:00",
        },
        # 2. Existing reviewed=False pair (reverse IDs bbb-2 > aaa-2) -> UPDATE ONLY metadata.agent_judge
        {
            "pair_id": "STK-002",
            "id_a": "bbb-2",
            "id_b": "aaa-2",
            "similarity": 0.91,
            "raw_verdict": "different",
            "agent_verdict": "uncertain",
            "confidence": "low",
            "confidence_score": 0.72,
            "reason": "ขาดข้อมูลหน่วยขาย",
            "model": "test-model",
            "judged_at": "2026-12-06T22:00:00+00:00",
        },
        # 3. Missing pair (ccc-3 > aaa-3) -> INSERT with reviewed=False, is_duplicate=False
        {
            "pair_id": "STK-003",
            "id_a": "ccc-3",
            "id_b": "aaa-3",
            "similarity": 0.92,
            "raw_verdict": "different",
            "agent_verdict": "different",
            "confidence": "high",
            "confidence_score": 0.99,
            "reason": "คนละสูตร",
            "model": "test-model",
            "judged_at": "2026-12-06T22:00:00+00:00",
        },
    ]


def test_canonical_pair_key_orders_ids_lexically():
    from scripts.apply_agent_dedup_judgments import canonical_pair_key

    assert canonical_pair_key("uuid-b", "uuid-a") == ("uuid-a", "uuid-b")
    assert canonical_pair_key("uuid-a", "uuid-b") == ("uuid-a", "uuid-b")


def test_apply_and_revert_preserve_reviewed_true_and_existing_columns(tmp_path: Path):
    from scripts.apply_agent_dedup_judgments import apply_judgments, revert_judgments

    store = FakeSimilarityStore(
        [
            {
                "id": "row-reviewed",
                "product_a_id": "aaa-1",
                "product_b_id": "zzz-1",
                "similarity_score": 0.94,
                "match_type": "human",
                "algorithm": "cosine",
                "is_duplicate": True,
                "reviewed": True,
                "metadata": {"resolved_action": "merge"},
            },
            {
                "id": "row-open",
                "product_a_id": "aaa-2",
                "product_b_id": "bbb-2",
                "similarity_score": 0.91,
                "match_type": "semantic",
                "algorithm": "cosine",
                "is_duplicate": False,
                "reviewed": False,
                "metadata": {"source": "scan"},
            },
        ]
    )
    backup_path = tmp_path / "backup.json"

    dry_summary = apply_judgments(store, _sample_records(), backup_path=backup_path, dry_run=True)
    assert dry_summary["skipped_reviewed_true"] == 1
    assert dry_summary["updated_existing_open"] == 1
    assert dry_summary["inserted_new"] == 1
    assert not backup_path.exists()
    assert len(store.rows) == 2
    assert "agent_judge" not in store.rows["row-open"]["metadata"]

    summary = apply_judgments(store, _sample_records(), backup_path=backup_path, dry_run=False)
    assert summary["skipped_reviewed_true"] == 1
    assert summary["updated_existing_open"] == 1
    assert summary["inserted_new"] == 1
    assert backup_path.exists()

    # Human-reviewed row completely untouched
    assert store.rows["row-reviewed"]["reviewed"] is True
    assert store.rows["row-reviewed"]["metadata"] == {"resolved_action": "merge"}

    # Open row preserves legacy fields and merges metadata.agent_judge
    open_row = store.rows["row-open"]
    assert open_row["reviewed"] is False
    assert open_row["algorithm"] == "cosine"
    assert open_row["match_type"] == "semantic"
    assert open_row["is_duplicate"] is False
    assert open_row["metadata"]["source"] == "scan"
    assert open_row["metadata"]["agent_judge"]["verdict"] == "uncertain"
    assert open_row["metadata"]["agent_judge"]["confidence"] == "low"

    # Inserted row enforces canonical ordering, reviewed=False, is_duplicate=False, agent_judge_v1
    inserted = [r for r in store.rows.values() if r["id"] not in {"row-reviewed", "row-open"}]
    assert len(inserted) == 1
    ins = inserted[0]
    assert (ins["product_a_id"], ins["product_b_id"]) == ("aaa-3", "ccc-3")
    assert ins["reviewed"] is False
    assert ins["is_duplicate"] is False
    assert ins["algorithm"] == "agent_judge_v1"
    assert ins["match_type"] == "agent_different"
    assert ins["metadata"]["agent_judge"]["verdict"] == "different"

    # Revert restores exact prior state
    rev_summary = revert_judgments(store, backup_path=backup_path, dry_run=False)
    assert rev_summary["reverted_updates"] == 1
    assert rev_summary["deleted_inserts"] == 1
    assert set(store.rows.keys()) == {"row-reviewed", "row-open"}
    assert store.rows["row-open"]["metadata"] == {"source": "scan"}
