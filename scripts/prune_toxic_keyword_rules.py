#!/usr/bin/env python3
"""ล้าง/ปิดใช้งานกฎคีย์เวิร์ดที่ทำให้การจัดหมวดหมู่ผิดพลาดแบบย้อนกลับได้ (Reversible)

ประเมินความแม่นยำของคำใน `keyword_rules` (`match_type='contains'`) บน **train split เท่านั้น**
(จาก `src/utils/legacy_dataset.py` — ห้ามแตะ `test` split เด็ดขาด):
1. ปิดใช้งาน (`is_active=false`) กฎ `match_type='auto_learned'` ทั้งหมด
2. ปิดใช้งาน (`is_active=false`) กฎ `contains` ที่ผูกอยู่กับหมวดแม่ L0 (`parent_id IS NULL`)
3. คัดคำใน `contains` L1 ที่สั้นเกินไป (`< min_length`) หรือแม่นต่ำบน `train` (`hits >= min_hits` และ `precision < min_precision`)
   และปิดกฎถ้าไม่เหลือคำเลย

รันแบบ --dry-run เป็นค่าเริ่มต้น; ใช้ --apply เพื่อสำรองข้อมูลลง `backups/` แล้วเขียนลง Supabase
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Set, Tuple

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

from src.core.fresh_implementations import (  # noqa: E402
    ThaiTextProcessor,
    tokenize_thai,
    tokens_contain_phrase,
)
from src.utils.legacy_dataset import load_legacy_products, stratified_split  # noqa: E402

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")


def _evaluate_contains_keywords_on_train(
    rules: List[Dict[str, Any]],
    l1_names: Dict[str, str],
    train_products: list,
) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """นับ (total_hits, cat_hits) บน train split สำหรับแต่ละ (category_id, keyword)."""
    processor = ThaiTextProcessor(remove_all_spaces=False)
    tokenized_train = [
        (p.sub_category, tokenize_thai(processor.process(p.name)))
        for p in train_products
    ]

    unique_kws: Set[str] = set()
    for rule in rules:
        if rule.get("match_type") == "contains" and rule.get("is_active", True):
            for kw in rule.get("keywords") or []:
                if kw:
                    unique_kws.add(kw)

    # Precompute which train items match each keyword
    kw_hits: Dict[str, List[str]] = defaultdict(list)
    for sub_cat, p_tokens in tokenized_train:
        for kw in unique_kws:
            if tokens_contain_phrase(p_tokens, kw):
                kw_hits[kw].append(sub_cat)

    stats: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for rule in rules:
        if rule.get("match_type") != "contains":
            continue
        cat_id = rule.get("category_id")
        cat_name = l1_names.get(cat_id, "")
        for kw in rule.get("keywords") or []:
            matched_cats = kw_hits.get(kw, [])
            total_hits = len(matched_cats)
            cat_hits = sum(1 for c in matched_cats if c == cat_name)
            stats[(cat_id, kw)] = (total_hits, cat_hits)
    return stats


def plan_pruning(
    rules: List[Dict[str, Any]],
    nodes: List[Dict[str, Any]],
    train_products: list,
    min_precision: float = 0.70,
    min_hits: int = 3,
    min_length: int = 3,
) -> Dict[str, Any]:
    """คำนวณแผนการปิด/คัดคำโดยยังไม่เขียน DB."""
    l0_ids = {n["id"] for n in nodes if not n.get("parent_id")}
    l1_names = {n["id"]: n["name_th"] for n in nodes if n.get("parent_id")}

    kw_stats = _evaluate_contains_keywords_on_train(rules, l1_names, train_products)

    actions: List[Dict[str, Any]] = []
    for rule in rules:
        rule_id = rule["id"]
        match_type = rule.get("match_type")
        is_active = bool(rule.get("is_active", True))
        cat_id = rule.get("category_id")
        keywords = list(rule.get("keywords") or [])

        if not is_active:
            continue

        if match_type == "auto_learned":
            actions.append({
                "id": rule_id,
                "code": rule.get("code"),
                "match_type": match_type,
                "action": "deactivate",
                "reason": "unvetted_auto_learned",
                "patch": {"is_active": False},
            })
            continue

        if match_type == "contains":
            if not cat_id or cat_id in l0_ids or cat_id not in l1_names:
                actions.append({
                    "id": rule_id,
                    "code": rule.get("code"),
                    "match_type": match_type,
                    "action": "deactivate",
                    "reason": "l0_or_unknown_category",
                    "patch": {"is_active": False},
                })
                continue

            kept: List[str] = []
            removed: List[Dict[str, Any]] = []
            for kw in keywords:
                clean_kw = (kw or "").strip()
                if len(clean_kw) < min_length:
                    removed.append({"keyword": kw, "reason": f"len<{min_length}"})
                    continue
                total_hits, cat_hits = kw_stats.get((cat_id, kw), (0, 0))
                if total_hits >= min_hits:
                    precision = cat_hits / total_hits
                    if precision < min_precision:
                        removed.append({
                            "keyword": kw,
                            "reason": f"prec={precision:.2f} ({cat_hits}/{total_hits})",
                        })
                        continue
                kept.append(kw)

            if removed:
                if not kept:
                    actions.append({
                        "id": rule_id,
                        "code": rule.get("code"),
                        "match_type": match_type,
                        "action": "deactivate",
                        "reason": "no_keywords_remaining",
                        "removed": removed,
                        "patch": {"is_active": False},
                    })
                else:
                    actions.append({
                        "id": rule_id,
                        "code": rule.get("code"),
                        "match_type": match_type,
                        "action": "prune_keywords",
                        "kept_count": len(kept),
                        "removed": removed,
                        "patch": {"keywords": kept},
                    })

    return {
        "actions": actions,
        "summary": {
            "total_active_inspected": sum(1 for r in rules if r.get("is_active", True)),
            "deactivated_auto_learned": sum(1 for a in actions if a.get("reason") == "unvetted_auto_learned"),
            "deactivated_contains": sum(1 for a in actions if a["match_type"] == "contains" and a["action"] == "deactivate"),
            "pruned_contains_rules": sum(1 for a in actions if a["action"] == "prune_keywords"),
            "total_keywords_removed": sum(len(a.get("removed", [])) for a in actions),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="สำรองข้อมูลและเขียนการเปลี่ยนแปลงลง Supabase")
    parser.add_argument("--min-precision", type=float, default=0.70, help="ความแม่นยำขั้นต่ำบน train (ค่าเริ่มต้น 0.70)")
    parser.add_argument("--min-hits", type=int, default=3, help="จำนวนครั้งที่ต้องเจอบน train ก่อนคัดทิ้ง (ค่าเริ่มต้น 3)")
    parser.add_argument("--min-length", type=int, default=3, help="ความยาวตัวอักษรขั้นต่ำของ keyword (ค่าเริ่มต้น 3)")
    args = parser.parse_args()

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not (url and key):
        print("❌ ไม่พบ SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY", file=sys.stderr)
        return 1

    supabase = create_client(url, key)
    nodes = supabase.table("taxonomy_nodes").select("id, name_th, parent_id").execute().data or []
    rules = supabase.table("keyword_rules").select("*").execute().data or []

    train_products, test_products = stratified_split(load_legacy_products())
    print(f"📚 ประเมินบน train {len(train_products)} รายการ (กัน test ไว้ {len(test_products)} รายการ ไม่แตะ)")

    plan = plan_pruning(
        rules=rules,
        nodes=nodes,
        train_products=train_products,
        min_precision=args.min_precision,
        min_hits=args.min_hits,
        min_length=args.min_length,
    )

    print("📊 สรุปแผน:")
    for k, v in plan["summary"].items():
        print(f"   - {k}: {v}")

    for act in plan["actions"]:
        if act["action"] == "deactivate":
            print(f"   [DEACTIVATE] {act['code']} ({act['match_type']}): {act['reason']}")
        else:
            removed_str = ", ".join(f"{r['keyword']}({r['reason']})" for r in act["removed"][:6])
            extra = f" +{len(act['removed']) - 6} more" if len(act["removed"]) > 6 else ""
            print(f"   [PRUNE] {act['code']}: เหลือ {act['kept_count']} คำ | ตัดออก: {removed_str}{extra}")

    if not args.apply:
        print("\n(dry-run ไม่ได้เขียนลงฐานข้อมูล — รันด้วย --apply เพื่อดำเนินการ)")
        return 0

    backup_dir = BASE_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"keyword_rules_backup_{ts}.json"
    backup_path.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 สำรอง keyword_rules ({len(rules)} แถว) ไว้ที่ {backup_path}")

    now_iso = datetime.now().isoformat()
    for act in plan["actions"]:
        patch = dict(act["patch"])
        patch["updated_at"] = now_iso
        supabase.table("keyword_rules").update(patch).eq("id", act["id"]).execute()

    print(f"✅ อัปเดต keyword_rules สำเร็จ {len(plan['actions'])} รายการ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
