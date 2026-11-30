#!/usr/bin/env python3
"""Re-embed all `taxonomy_nodes` rows using the active 384-dim embedding model.

Supports four text/prototype modes (`name`, `name_with_parent`, `keywords`,
`centroid`) plus automatic backup before overwrite and `--revert` to restore
previous embeddings cleanly.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.legacy_dataset import LegacyProduct, load_legacy_products, stratified_split

DEFAULT_BACKUP_PATH = BASE_DIR / ".scratch" / "taxonomy_embeddings_backup.json"
DEFAULT_SUPABASE_URL = "http://127.0.0.1:54331"
VALID_MODES = ("name", "name_with_parent", "keywords", "centroid")


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def build_node_text(
    node: Dict[str, Any],
    mode: str,
    parent_names: Dict[str, str],
) -> str:
    """Build the text representation of a taxonomy node for embedding."""
    name_th = str(node.get("name_th") or "").strip()
    if mode == "name":
        return name_th
    if mode == "name_with_parent":
        parent_id = node.get("parent_id")
        parent_name = parent_names.get(parent_id) if parent_id else None
        return f"{name_th} ({parent_name})" if parent_name else name_th
    if mode == "keywords":
        keywords = [str(kw).strip() for kw in (node.get("keywords") or []) if str(kw).strip()]
        return " ".join([name_th] + keywords).strip()
    raise ValueError(f"Unsupported build_node_text mode: {mode!r}")


def compute_train_centroids(
    nodes: Sequence[Dict[str, Any]],
    model: Any,
    legacy_products: Optional[Sequence[LegacyProduct]] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Compute L2-normalized 384-dim centroid vectors per node from the train split ONLY.

    Any node whose `name_th` does not appear in `stratified_split(..., seed=seed)[0]`
    falls back to the L2-normalized embedding of `node['name_th']`.
    """
    products = list(legacy_products) if legacy_products is not None else load_legacy_products()
    train_split, _ = stratified_split(products, test_ratio=0.2, seed=seed)

    by_sub: Dict[str, List[str]] = defaultdict(list)
    for item in train_split:
        by_sub[item.sub_category].append(item.name)

    train_names: List[str] = []
    train_subs: List[str] = []
    for sub_cat in sorted(by_sub):
        for name in by_sub[sub_cat]:
            train_names.append(name)
            train_subs.append(sub_cat)

    sub_vectors: Dict[str, List[np.ndarray]] = defaultdict(list)
    if train_names:
        encoded = np.asarray(model.encode(train_names), dtype=np.float32)
        for sub_cat, vec in zip(train_subs, encoded):
            sub_vectors[sub_cat].append(_l2_normalize_vec(vec))

    centroids_by_sub: Dict[str, np.ndarray] = {}
    for sub_cat, vecs in sub_vectors.items():
        centroids_by_sub[sub_cat] = _l2_normalize_vec(np.mean(np.vstack(vecs), axis=0))

    missing_nodes = [n for n in nodes if n.get("name_th") not in centroids_by_sub]
    fallback_by_id: Dict[str, np.ndarray] = {}
    if missing_nodes:
        fallback_texts = [str(n.get("name_th") or "") for n in missing_nodes]
        fallback_embs = np.asarray(model.encode(fallback_texts), dtype=np.float32)
        for node, emb in zip(missing_nodes, fallback_embs):
            fallback_by_id[node["id"]] = _l2_normalize_vec(emb)

    result: Dict[str, np.ndarray] = {}
    for node in nodes:
        node_id = node["id"]
        sub_name = str(node.get("name_th") or "")
        if sub_name in centroids_by_sub:
            result[node_id] = centroids_by_sub[sub_name]
        else:
            result[node_id] = fallback_by_id[node_id]
    return result


def compute_node_embeddings(
    nodes: Sequence[Dict[str, Any]],
    model: Any,
    mode: str = "name",
    legacy_products: Optional[Sequence[LegacyProduct]] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Compute target embeddings for all `taxonomy_nodes` rows according to `mode`."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")

    if mode == "centroid":
        return compute_train_centroids(nodes, model, legacy_products=legacy_products, seed=seed)

    parent_names = {n["id"]: str(n.get("name_th") or "") for n in nodes}
    texts = [build_node_text(n, mode, parent_names) for n in nodes]
    embs = np.asarray(model.encode(texts), dtype=np.float32) if texts else np.empty((0, 0), dtype=np.float32)
    return {
        node["id"]: _l2_normalize_vec(emb)
        for node, emb in zip(nodes, embs)
    }


def _load_supabase_client():
    from dotenv import load_dotenv
    from supabase import create_client

    env_path = BASE_DIR / "taxonomy-app" / ".env.local"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    url = os.environ.get("SUPABASE_URL") or DEFAULT_SUPABASE_URL
    if not url.startswith("http"):
        url = DEFAULT_SUPABASE_URL
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not key:
        raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY is required in environment or taxonomy-app/.env.local")
    return create_client(url, key)


def _fetch_all_taxonomy_nodes(supabase: Any) -> List[Dict[str, Any]]:
    res = (
        supabase.table("taxonomy_nodes")
        .select("id, name_th, parent_id, keywords, embedding")
        .order("id")
        .execute()
    )
    return list(res.data or [])


def _save_backup(nodes: Sequence[Dict[str, Any]], backup_path: Path) -> None:
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "id": n["id"],
            "name_th": n.get("name_th"),
            "embedding": n.get("embedding"),
        }
        for n in nodes
    ]
    backup_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _revert_from_backup(supabase: Any, backup_path: Path, dry_run: bool = False) -> int:
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    rows = json.loads(backup_path.read_text(encoding="utf-8"))
    if dry_run:
        print(f"[DRY-RUN] Would restore {len(rows)} taxonomy_nodes embeddings from {backup_path}")
        return len(rows)

    restored = 0
    for row in rows:
        supabase.table("taxonomy_nodes").update({"embedding": row["embedding"]}).eq("id", row["id"]).execute()
        restored += 1
    print(f"Restored {restored} taxonomy_nodes embeddings from {backup_path}")
    return restored


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Re-embed all taxonomy_nodes rows with the active 384-dim embedding model."
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="name",
        help="Text/prototype strategy for category embeddings (default: name)",
    )
    parser.add_argument(
        "--backup-path",
        type=Path,
        default=DEFAULT_BACKUP_PATH,
        help="Where to write existing taxonomy_nodes embeddings before updating",
    )
    parser.add_argument(
        "--revert",
        type=Path,
        default=None,
        help="Restore taxonomy_nodes embeddings from a saved backup JSON file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute embeddings and print summary without modifying Supabase",
    )
    args = parser.parse_args()

    supabase = _load_supabase_client()

    if args.revert is not None:
        _revert_from_backup(supabase, args.revert, dry_run=args.dry_run)
        return 0

    from src.api.dependencies import EXPECTED_EMBEDDING_DIM, initialize_embedding_model

    model = initialize_embedding_model()
    nodes = _fetch_all_taxonomy_nodes(supabase)
    if not nodes:
        print("No taxonomy_nodes rows found.")
        return 0

    embeddings = compute_node_embeddings(nodes, model, mode=args.mode)
    sample_dim = len(next(iter(embeddings.values())))
    if sample_dim != EXPECTED_EMBEDDING_DIM:
        raise ValueError(f"Expected {EXPECTED_EMBEDDING_DIM}-dim embeddings, got {sample_dim}")

    print(f"Computed {len(embeddings)} embeddings ({sample_dim}-dim) in mode={args.mode!r}")
    if args.dry_run:
        print("[DRY-RUN] Skipping backup and database updates.")
        return 0

    _save_backup(nodes, args.backup_path)
    print(f"Saved backup of {len(nodes)} existing embeddings to {args.backup_path}")

    updated = 0
    for node in nodes:
        vec = embeddings[node["id"]].tolist()
        supabase.table("taxonomy_nodes").update({"embedding": vec}).eq("id", node["id"]).execute()
        updated += 1
    print(f"Updated {updated} taxonomy_nodes embeddings in Supabase.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
