#!/usr/bin/env python3
"""Safely persist AI Agent deduplication verdicts to public.similarity_matches.

Invariants:
- Never sets `reviewed = True` (human decisions only — see CONTEXT.md).
- Never modifies rows where `reviewed` is already True.
- Uses canonical unordered pair ordering (product_a_id < product_b_id, ADR 0003).
- Saves a reversible backup JSON before applying mutations (--revert restores state).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import psycopg2
from psycopg2.extras import Json, RealDictCursor

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STOCK_JSON = REPO_ROOT / ".scratch" / "agent-judge" / "stock_scan_250_judgments.json"
DEFAULT_UNSURE_JSON = REPO_ROOT / ".scratch" / "agent-judge" / "unsure_23_verdicts.json"
DEFAULT_BACKUP_JSON = REPO_ROOT / ".scratch" / "agent-judge" / "similarity_matches_backup_before_agent.json"
DEFAULT_DB_DSN = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:54325/postgres")

MATCH_TYPE_MAP = {
    "duplicate": "agent_duplicate",
    "different": "agent_different",
    "uncertain": "needs_review",
}


def canonical_pair_key(id_a: str, id_b: str) -> Tuple[str, str]:
    """Return unordered canonical pair key (min_id, max_id) per ADR 0003."""
    a, b = str(id_a), str(id_b)
    return (a, b) if a <= b else (b, a)


def build_agent_judge_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    """Build normalized metadata.agent_judge dict from a compiled judge record."""
    return {
        "pair_id": record.get("pair_id"),
        "verdict": record["agent_verdict"],
        "raw_verdict": record.get("raw_verdict", record["agent_verdict"]),
        "confidence": record["confidence"],
        "confidence_score": float(record["confidence_score"]),
        "reason": record["reason"],
        "model": record.get("model"),
        "judged_at": record.get("judged_at"),
    }


def load_combined_records(
    stock_path: Path = DEFAULT_STOCK_JSON,
    unsure_path: Path = DEFAULT_UNSURE_JSON,
) -> List[Dict[str, Any]]:
    """Load stock 250 + resolved stock unsure pairs, letting evidence-backed unsure override."""
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}

    if stock_path.exists():
        stock_items = json.loads(stock_path.read_text(encoding="utf-8")).get("items", [])
        for r in stock_items:
            if r.get("id_a") and r.get("id_b"):
                by_key[canonical_pair_key(r["id_a"], r["id_b"])] = r

    if unsure_path.exists():
        unsure_items = json.loads(unsure_path.read_text(encoding="utf-8")).get("items", [])
        for r in unsure_items:
            if r.get("kind") == "pair" and r.get("id_a") and r.get("id_b"):
                key = canonical_pair_key(r["id_a"], r["id_b"])
                merged = dict(by_key.get(key, {}))
                merged.update(r)
                by_key[key] = merged

    return list(by_key.values())


class PostgresSimilarityStore:
    """Direct PostgreSQL persistence adapter for similarity_matches."""

    def __init__(self, dsn: str = DEFAULT_DB_DSN):
        self.conn = psycopg2.connect(dsn, connect_timeout=10)

    def close(self) -> None:
        self.conn.close()

    def fetch_all(self) -> List[Dict[str, Any]]:
        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    id::text AS id,
                    product_a_id::text AS product_a_id,
                    product_b_id::text AS product_b_id,
                    similarity_score,
                    match_type,
                    algorithm,
                    is_duplicate,
                    reviewed,
                    metadata
                FROM similarity_matches
                """
            )
            return [dict(r) for r in cur.fetchall()]

    def update_metadata(self, row_id: str, metadata: Dict[str, Any]) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE similarity_matches
                SET metadata = %s
                WHERE id = %s::uuid AND COALESCE(reviewed, FALSE) = FALSE
                """,
                (Json(metadata), row_id),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"Expected 1 updated row for id={row_id}, got {cur.rowcount}")

    def insert_row(self, payload: Dict[str, Any]) -> str:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO similarity_matches (
                    product_a_id,
                    product_b_id,
                    similarity_score,
                    match_type,
                    algorithm,
                    is_duplicate,
                    reviewed,
                    metadata
                )
                VALUES (%s::uuid, %s::uuid, %s, %s, %s, %s, FALSE, %s)
                RETURNING id::text
                """,
                (
                    payload["product_a_id"],
                    payload["product_b_id"],
                    float(payload["similarity_score"]),
                    payload["match_type"],
                    payload["algorithm"],
                    bool(payload["is_duplicate"]),
                    Json(payload["metadata"]),
                ),
            )
            return cur.fetchone()[0]

    def delete_row(self, row_id: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM similarity_matches
                WHERE id = %s::uuid AND COALESCE(reviewed, FALSE) = FALSE AND algorithm = 'agent_judge_v1'
                """,
                (row_id,),
            )

    def commit(self) -> None:
        self.conn.commit()


def apply_judgments(
    store: Any,
    records: Iterable[Dict[str, Any]],
    backup_path: Path = DEFAULT_BACKUP_JSON,
    dry_run: bool = True,
) -> Dict[str, int]:
    """Persist AI Agent judgments as unreviewed machine guesses (reviewed=False)."""
    existing_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in store.fetch_all():
        key = canonical_pair_key(row["product_a_id"], row["product_b_id"])
        existing_by_key[key] = row

    deduped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in records:
        if not rec.get("id_a") or not rec.get("id_b"):
            continue
        key = canonical_pair_key(rec["id_a"], rec["id_b"])
        if key[0] == key[1]:
            continue
        deduped[key] = rec

    skipped_reviewed_true = 0
    updated_existing_open = 0
    inserted_new = 0
    backup_updates: List[Dict[str, Any]] = []
    inserted_ids: List[str] = []

    planned_updates: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    planned_inserts: List[Dict[str, Any]] = []

    for key, rec in deduped.items():
        agent_payload = build_agent_judge_payload(rec)
        existing = existing_by_key.get(key)
        if existing is not None:
            if existing.get("reviewed"):
                skipped_reviewed_true += 1
                continue
            prev_meta = dict(existing.get("metadata") or {})
            new_meta = dict(prev_meta)
            new_meta["agent_judge"] = agent_payload
            planned_updates.append((existing["id"], prev_meta, new_meta))
            updated_existing_open += 1
        else:
            verdict = rec["agent_verdict"]
            planned_inserts.append(
                {
                    "product_a_id": key[0],
                    "product_b_id": key[1],
                    "similarity_score": float(rec.get("similarity") or rec.get("confidence_score") or 0.90),
                    "match_type": MATCH_TYPE_MAP.get(verdict, "needs_review"),
                    "algorithm": "agent_judge_v1",
                    "is_duplicate": False,
                    "reviewed": False,
                    "metadata": {"agent_judge": agent_payload},
                }
            )
            inserted_new += 1

    if not dry_run:
        for row_id, prev_meta, new_meta in planned_updates:
            backup_updates.append({"id": row_id, "previous_metadata": prev_meta})
            store.update_metadata(row_id, new_meta)
        for payload in planned_inserts:
            new_id = store.insert_row(payload)
            inserted_ids.append(new_id)

        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text(
            json.dumps(
                {
                    "updated_rows": backup_updates,
                    "inserted_ids": inserted_ids,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if hasattr(store, "commit"):
            store.commit()

    return {
        "total_target_pairs": len(deduped),
        "skipped_reviewed_true": skipped_reviewed_true,
        "updated_existing_open": updated_existing_open,
        "inserted_new": inserted_new,
    }


def revert_judgments(
    store: Any,
    backup_path: Path = DEFAULT_BACKUP_JSON,
    dry_run: bool = True,
) -> Dict[str, int]:
    """Revert previous --apply using saved backup JSON."""
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    backup = json.loads(backup_path.read_text(encoding="utf-8"))
    updated_rows = backup.get("updated_rows", [])
    inserted_ids = backup.get("inserted_ids", [])

    if not dry_run:
        for item in updated_rows:
            store.update_metadata(item["id"], item["previous_metadata"])
        for row_id in inserted_ids:
            store.delete_row(row_id)
        if hasattr(store, "commit"):
            store.commit()

    return {
        "reverted_updates": len(updated_rows),
        "deleted_inserts": len(inserted_ids),
    }


def main(argv: Optional[List[str]] = None) -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Persist AI Agent dedup judgments cleanly.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Preview changes without modifying Postgres.")
    mode.add_argument("--apply", action="store_true", help="Write unreviewed agent_judge verdicts to Postgres.")
    mode.add_argument("--revert", action="store_true", help="Revert changes using backup JSON.")
    parser.add_argument("--stock-json", type=Path, default=DEFAULT_STOCK_JSON)
    parser.add_argument("--unsure-json", type=Path, default=DEFAULT_UNSURE_JSON)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_JSON)
    args = parser.parse_args(argv)

    store = PostgresSimilarityStore()
    try:
        if args.revert:
            summary = revert_judgments(store, backup_path=args.backup_path, dry_run=False)
        else:
            records = load_combined_records(stock_path=args.stock_json, unsure_path=args.unsure_json)
            summary = apply_judgments(store, records, backup_path=args.backup_path, dry_run=args.dry_run)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
