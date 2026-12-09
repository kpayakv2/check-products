#!/usr/bin/env python3
"""จัดการคลังคำพ้อง (Synonyms) ให้สะอาดและใช้ได้จริงกับ Token-Boundary Canonicalizer

1. ตรวจสอบคู่คำพ้อง/คำสะกดต่างกันทุกคู่บน `legacy_dataset.py` **train split เท่านั้น**
   เพื่อกันไม่ให้คู่คำพ้องที่มีความหมายชนกันข้ามหมวดถูกนำไปใช้
2. บน `--apply`:
   - สำรอง `synonym_lemmas` + `synonym_terms` ทั้งหมดลง `backups/synonyms_backup_<ts>.json`
   - ปิดใช้งาน (`is_active=false`) กลุ่มคำพ้องเก่าที่ไม่ได้อยู่ในชุด `SYN-CUR-*` (ย้อนกลับได้)
   - เพิ่ม/อัปเดตชุดคำพ้อง/คำสะกด/ทับศัพท์ที่คัดกรองแล้ว (`SYN-CUR-*`, `is_active=true`, `is_verified=true`)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

from src.core.fresh_implementations import ThaiTextProcessor, tokenize_thai  # noqa: E402
from src.utils.legacy_dataset import load_legacy_products, stratified_split  # noqa: E402

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")


# (code, name_th, description, [(term, is_primary, language), ...])
CURATED_SYNONYM_GROUPS: List[Tuple[str, str, str, List[Tuple[str, bool, str]]]] = [
    ("SYN-CUR-001", "สแตนเลส", "สะกดต่างกัน/ทับศัพท์ของสแตนเลส", [
        ("สแตนเลส", True, "th"), ("เลส", False, "th"), ("สเตนเลส", False, "th"), ("stainless", False, "en"),
    ]),
    ("SYN-CUR-002", "แพ็ค", "สะกดต่างกัน/ทับศัพท์ของแพ็ค", [
        ("แพ็ค", True, "th"), ("แพค", False, "th"), ("แพ๊ค", False, "th"), ("pack", False, "en"),
    ]),
    ("SYN-CUR-003", "คัตเตอร์", "สะกดต่างกัน/ทับศัพท์ของคัตเตอร์", [
        ("คัตเตอร์", True, "th"), ("คัทเตอร์", False, "th"), ("cutter", False, "en"),
    ]),
    ("SYN-CUR-004", "พลาสติก", "สะกดต่างกัน/ทับศัพท์ของพลาสติก", [
        ("พลาสติก", True, "th"), ("พลาสติค", False, "th"), ("plastic", False, "en"),
    ]),
    ("SYN-CUR-005", "อะคริลิค", "สะกดต่างกัน/ทับศัพท์ของอะคริลิค", [
        ("อะคริลิค", True, "th"), ("อะคริลิก", False, "th"), ("อคริลิค", False, "th"), ("acrylic", False, "en"),
    ]),
    ("SYN-CUR-006", "ซิลิโคน", "สะกดต่างกัน/ทับศัพท์ของซิลิโคน", [
        ("ซิลิโคน", True, "th"), ("ซิลิโคลน", False, "th"), ("silicone", False, "en"),
    ]),
    ("SYN-CUR-007", "ฟอยล์", "สะกดต่างกัน/ทับศัพท์ของฟอยล์", [
        ("ฟอยล์", True, "th"), ("ฟอย", False, "th"), ("ฟอยด์", False, "th"), ("foil", False, "en"),
    ]),
    ("SYN-CUR-008", "โอโม่", "แบรนด์ผงซักฟอกโอโม่ ไทย/อังกฤษ", [
        ("โอโม่", True, "th"), ("omo", False, "en"),
    ]),
    ("SYN-CUR-009", "บรีส", "แบรนด์ผงซักฟอกบรีส ไทย/อังกฤษ", [
        ("บรีส", True, "th"), ("breeze", False, "en"),
    ]),
    ("SYN-CUR-010", "เดทตอล", "แบรนด์น้ำยาฆ่าเชื้อเดทตอล ไทย/อังกฤษ", [
        ("เดทตอล", True, "th"), ("dettol", False, "en"),
    ]),
    ("SYN-CUR-011", "ซันไลต์", "แบรนด์น้ำยาล้างจานซันไลต์ ไทย/อังกฤษ", [
        ("ซันไลต์", True, "th"), ("ซันไลท์", False, "th"), ("ซันไล", False, "th"), ("sunlight", False, "en"),
    ]),
    ("SYN-CUR-012", "ไฮยีน", "แบรนด์น้ำยาปรับผ้านุ่มไฮยีน ไทย/อังกฤษ", [
        ("ไฮยีน", True, "th"), ("ไฮยีนส์", False, "th"), ("hygiene", False, "en"),
    ]),
    ("SYN-CUR-013", "ดาวน์นี่", "แบรนด์น้ำยาปรับผ้านุ่มดาวน์นี่ ไทย/อังกฤษ", [
        ("ดาวน์นี่", True, "th"), ("ดาวนี่", False, "th"), ("downy", False, "en"),
    ]),
    ("SYN-CUR-014", "คอลเกต", "แบรนด์ยาสีฟันคอลเกต ไทย/อังกฤษ", [
        ("คอลเกต", True, "th"), ("colgate", False, "en"),
    ]),
    ("SYN-CUR-015", "ลักส์", "แบรนด์สบู่ลักส์ ไทย/อังกฤษ", [
        ("ลักส์", True, "th"), ("lux", False, "en"),
    ]),
    ("SYN-CUR-016", "โพรเทคส์", "แบรนด์สบู่โพรเทคส์ ไทย/อังกฤษ", [
        ("โพรเทคส์", True, "th"), ("โฟรเทคส์", False, "th"), ("โพรเทค", False, "th"), ("protex", False, "en"),
    ]),
    ("SYN-CUR-017", "เปา", "แบรนด์ผงซักฟอกเปา ไทย/อังกฤษ", [
        ("เปา", True, "th"), ("pao", False, "en"),
    ]),
    ("SYN-CUR-018", "แอทแทค", "แบรนด์ผงซักฟอกแอทแทค ไทย/อังกฤษ", [
        ("แอทแทค", True, "th"), ("attack", False, "en"),
    ]),
    ("SYN-CUR-019", "ไฟน์ไลน์", "แบรนด์น้ำยาปรับผ้านุ่มไฟน์ไลน์ ไทย/อังกฤษ", [
        ("ไฟน์ไลน์", True, "th"), ("fineline", False, "en"),
    ]),
    ("SYN-CUR-020", "วิกซอล", "แบรนด์น้ำยาล้างห้องน้ำวิกซอล ไทย/อังกฤษ", [
        ("วิกซอล", True, "th"), ("vixol", False, "en"),
    ]),
    ("SYN-CUR-021", "เป็ด", "แบรนด์น้ำยาทำความสะอาดเป็ด (เช็ค collision กับ b-duck ก่อน)", [
        ("เป็ด", True, "th"), ("duck", False, "en"),
    ]),
]


def audit_curated_groups_on_train(
    groups: List[Tuple[str, str, str, List[Tuple[str, bool, str]]]],
    train_products: list,
) -> Tuple[List[Tuple[str, str, str, List[Tuple[str, bool, str]]]], List[Dict[str, Any]]]:
    """ตรวจสอบแต่ละกลุ่มบน train split เท่านั้น: ถ้า term รองชี้ไปคนละหมวดหลักกับคำหลักอย่างชัดเจน ให้ตัดtermนั้นออก."""
    proc = ThaiTextProcessor(remove_all_spaces=False)
    tokenized_train = [
        (p.sub_category, set(tokenize_thai(proc.process(p.name))))
        for p in train_products
    ]

    approved_groups: List[Tuple[str, str, str, List[Tuple[str, bool, str]]]] = []
    rejected_terms: List[Dict[str, Any]] = []

    for code, name_th, desc, terms in groups:
        primary_term = next((t[0] for t in terms if t[1]), name_th)
        p_tokens = tokenize_thai(proc.process(primary_term))
        primary_cats: Counter = Counter()
        if len(p_tokens) == 1:
            for sub_cat, tok_set in tokenized_train:
                if p_tokens[0] in tok_set:
                    primary_cats[sub_cat] += 1

        top_primary_cat = primary_cats.most_common(1)[0][0] if primary_cats else None

        kept_terms: List[Tuple[str, bool, str]] = []
        for term, is_primary, lang in terms:
            if is_primary:
                kept_terms.append((term, is_primary, lang))
                continue

            v_tokens = tokenize_thai(proc.process(term))
            if not v_tokens:
                continue

            # Check single-token collision on train if primary has dominant category
            if len(v_tokens) == 1 and top_primary_cat:
                v_cats: Counter = Counter()
                for sub_cat, tok_set in tokenized_train:
                    if v_tokens[0] in tok_set:
                        v_cats[sub_cat] += 1
                total_v = sum(v_cats.values())
                if total_v >= 3:
                    top_v_cat, top_v_hits = v_cats.most_common(1)[0]
                    # Reject if variant predominantly belongs to a DIFFERENT category
                    if top_v_cat != top_primary_cat and (top_v_hits / total_v) >= 0.6 and v_cats.get(top_primary_cat, 0) == 0:
                        rejected_terms.append({
                            "code": code,
                            "term": term,
                            "primary": primary_term,
                            "primary_top_cat": top_primary_cat,
                            "variant_top_cat": f"{top_v_cat} ({top_v_hits}/{total_v})",
                        })
                        continue

            kept_terms.append((term, is_primary, lang))

        if len(kept_terms) >= 2:
            approved_groups.append((code, name_th, desc, kept_terms))

    return approved_groups, rejected_terms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="สำรองข้อมูลและเขียนคำพ้องที่คัดแล้วลง Supabase")
    args = parser.parse_args()

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not (url and key):
        print("❌ ไม่พบ SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY", file=sys.stderr)
        return 1

    train_products, test_products = stratified_split(load_legacy_products())
    print(f"📚 ตรวจสอบคำพ้องบน train {len(train_products)} รายการ (กัน test ไว้ {len(test_products)} รายการ ไม่แตะ)")

    approved_groups, rejected_terms = audit_curated_groups_on_train(CURATED_SYNONYM_GROUPS, train_products)
    print(f"✅ ผ่านเกณฑ์ {len(approved_groups)} กลุ่ม ({sum(len(g[3]) for g in approved_groups)} terms)")
    for rej in rejected_terms:
        print(f"   ⚠️  ตัด '{rej['term']}' ออกจาก '{rej['primary']}' (ใน train ชี้ไป '{rej['variant_top_cat']}' แทน '{rej['primary_top_cat']}')")

    supabase = create_client(url, key)
    existing_lemmas = supabase.table("synonym_lemmas").select("*").execute().data or []
    existing_terms = supabase.table("synonym_terms").select("*").execute().data or []

    stale_to_deactivate = [
        row for row in existing_lemmas
        if row.get("is_active", True) and not str(row.get("code") or "").startswith("SYN-CUR-")
    ]
    print(f"🧹 กลุ่มเก่าที่จะปิดใช้งาน (is_active=false, ย้อนกลับได้): {len(stale_to_deactivate)}/{len(existing_lemmas)} แถว")

    if not args.apply:
        print("\n(dry-run ไม่ได้เขียนลงฐานข้อมูล — รันด้วย --apply เพื่อดำเนินการ)")
        return 0

    backup_dir = BASE_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"synonyms_backup_{ts}.json"
    backup_path.write_text(
        json.dumps({"synonym_lemmas": existing_lemmas, "synonym_terms": existing_terms}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"💾 สำรอง synonyms ({len(existing_lemmas)} lemmas, {len(existing_terms)} terms) ไว้ที่ {backup_path}")

    now_iso = datetime.now().isoformat()
    for row in stale_to_deactivate:
        supabase.table("synonym_lemmas").update({"is_active": False, "updated_at": now_iso}).eq("id", row["id"]).execute()

    by_code = {row.get("code"): row for row in existing_lemmas if row.get("code")}
    upserted = 0
    for code, name_th, desc, terms in approved_groups:
        existing = by_code.get(code)
        if existing:
            lemma_id = existing["id"]
            supabase.table("synonym_lemmas").update({
                "name_th": name_th,
                "description": desc,
                "category_id": None,
                "is_active": True,
                "updated_at": now_iso,
            }).eq("id", lemma_id).execute()
            supabase.table("synonym_terms").delete().eq("lemma_id", lemma_id).execute()
        else:
            ins = supabase.table("synonym_lemmas").insert({
                "code": code,
                "name_th": name_th,
                "description": desc,
                "category_id": None,
                "is_active": True,
                "created_at": now_iso,
                "updated_at": now_iso,
            }).execute()
            lemma_id = ins.data[0]["id"]

        term_rows = [
            {
                "lemma_id": lemma_id,
                "term": term,
                "is_primary": is_primary,
                "confidence_score": 1.0,
                "source": "manual",
                "language": lang,
                "is_verified": True,
            }
            for term, is_primary, lang in terms
        ]
        supabase.table("synonym_terms").insert(term_rows).execute()
        upserted += 1

    print(f"✅ อัปเดต/เพิ่มกลุ่มคำพ้องที่คัดแล้ว {upserted} กลุ่มสำเร็จ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
