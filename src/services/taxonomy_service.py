#!/usr/bin/env python3
"""
Taxonomy Service
================
Centralized service for managing taxonomy nodes, keyword rules, and reference products.
Consolidates Supabase interactions to eliminate code duplication across scripts.
"""

import json
import logging
import re
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

# Import ThaiTextProcessor
from src.core.fresh_implementations import (
    ThaiTextProcessor,
    merge_short_token_runs,
    tokenize_thai,
)

logger = logging.getLogger(__name__)

class TaxonomyService:
    """Service to handle all taxonomy and rule-related operations with Supabase."""

    # keyword ที่สั้นกว่านี้จะ match กลางคำจนจัดหมวดผิด (เช่น "สี" ใน "ยาสีฟัน")
    MIN_KEYWORD_LENGTH = 3

    # หน่วยวัดที่หลุดมาเป็น token แยกหลังตัดตัวเลขออก เช่น "1500g" -> "1500" + "g"
    # ถ้าไม่กรองจะไปเกาะกับคำถัดไปกลายเป็น keyword เพี้ยน เช่น "gออริจิ"
    MEASUREMENT_UNITS = {
        'g', 'kg', 'mg', 'ml', 'l', 'cc', 'oz', 'lb', 'pcs', 'pc',
        'ก', 'กก', 'กรัม', 'มล', 'ลิตร', 'ซม', 'มม', 'นิ้ว', 'ห่อ', 'ชิ้น',
    }

    def __init__(self, supabase_client):
        self.supabase = supabase_client
        self.category_names = {}
        self.category_embeddings = {}
        self.l1_category_ids: set = set()
        self.keyword_rules = []
        self.reference_lessons = []
        self.synonym_canonicalizer = None
        self.processor = ThaiTextProcessor()
        self.keyword_text_processor = ThaiTextProcessor(remove_all_spaces=False)
        
        # Stopwords for Thai products
        self.product_stopwords = {
            'ขนาด', 'ราคาพิเศษ', 'ตรา', 'รส', 'สูตร', 'แพ็ค', 'กล่อง', 
            'แถม', 'ฟรี', 'ราคา', 'บาท', 'จำนวน', 'จำกัด', 'จัดชุด',
            'ประหยัด', 'สุดคุ้ม', 'ของแท้', 'ส่งฟรี', 'โปรโมชั่น',
            'กลม', 'เหลี่ยม', 'ใหญ่', 'เล็ก', 'กลาง', 'ยาว', 'สั้น',
            'หนา', 'บาง', 'ใส', 'ดำ', 'ขาว', 'แดง', 'เขียว', 'ฟ้า',
            'ชมพู', 'คละสี', 'คละลาย', 'เบอร์', 'รุ่น', 'แบบ', 'ชุด',
            'เซต', 'อย่างดี',
        }
        
    def extract_auto_keywords(self, product_name: str) -> List[str]:
        """
        Extract meaningful keywords from a product name for auto-learning.
        Removes measurements (g, ml, kg), numbers, and common Thai product stopwords.
        """
        if not product_name:
            return []
            
        # 1. Clean with ThaiTextProcessor
        cleaned = self.processor.process(product_name)

        # 2. แบ่งตามช่องว่างที่คนพิมพ์ไว้ก่อน — เป็นขอบเขตคำที่เชื่อถือได้ที่สุด
        #    ถ้าไม่แบ่ง เศษของ "บรีส" จะไปเกาะกับ "เอกเซล" กลายเป็น "บรีสเอก"
        segments: List[List[str]] = []
        for chunk in cleaned.split():
            # ตัดคำจริง ไม่ใช่ split() เพราะภาษาไทยไม่เว้นวรรคภายในคำ
            # split() เดิมให้ token ก้อนเดียวติดขนาดมาด้วย เช่น "ยาสีฟันดอกบัวคู่150g"
            # ซึ่งไม่มีวันไป match สินค้าตัวอื่น ทำให้ระบบเรียนจาก UI แล้วไม่ได้อะไรเลย
            segments.append([])
            for token in tokenize_thai(chunk):
                # ตัวเลขและหน่วยวัดเป็นเส้นแบ่งด้วย ไม่งั้น "150g ออริจิ" -> "gออริจิ"
                # และ "โอโม่2100g" จะเสีย "โอ" ไปจนเหลือแค่ "โม่"
                if re.search(r'\d', token) or token in self.MEASUREMENT_UNITS:
                    segments.append([])
                    continue
                segments[-1].append(token)

        extracted = []
        for segment in segments:
            # รวมเศษแบรนด์ที่พจนานุกรมไม่รู้จักกลับเป็นคำเดียว เช่น บ|รี|ส -> บรีส
            for token in merge_short_token_runs(segment, self.MIN_KEYWORD_LENGTH):
                if token in self.product_stopwords:
                    continue

                # เศษคำสั้นเกินไปจะ match มั่ว (บทเรียนจาก "สี" ที่ไป match ใน "ยาสีฟัน")
                if len(token) < self.MIN_KEYWORD_LENGTH:
                    continue

                # "รสต้มยำกุ้ง" -> เก็บเฉพาะส่วนที่บอกรสชาติ
                if token.startswith('รส') and len(token) > 2:
                    extracted.append(token[2:])
                    continue

                extracted.append(token)

        return extracted

    def _fetch_approved_products_paginated(self, page_size: int = 1000) -> List[Dict[str, Any]]:
        """ดึงสินค้าที่ status='approved' แบบแบ่งหน้า (Supabase จำกัดสูงสุด 1,000 แถวต่อคำขอ)."""
        rows: List[Dict[str, Any]] = []
        offset = 0
        while True:
            res = (
                self.supabase.table("products")
                .select("name_th, category_id")
                .eq("status", "approved")
                .range(offset, offset + page_size - 1)
                .execute()
            )
            batch = getattr(res, "data", None) or []
            rows.extend(batch)
            if len(batch) < page_size:
                break
            offset += page_size
        return rows

    def _filter_keywords_by_precision_gate(
        self,
        candidate_keywords: List[str],
        category_id: str,
        min_precision: float = 0.85,
        min_support: int = 3,
    ) -> List[str]:
        """คัดเฉพาะ keyword ที่แม่นยำ >= min_precision และเจอ >= min_support บนสินค้า approved."""
        from src.core.fresh_implementations import tokens_contain_phrase

        eligible = [kw for kw in candidate_keywords if len(kw) >= self.MIN_KEYWORD_LENGTH]
        if not eligible:
            return []

        approved_rows = self._fetch_approved_products_paginated()
        if not approved_rows:
            return []

        tokenized_products = [
            (row.get("category_id"), tokenize_thai(row.get("name_th") or ""))
            for row in approved_rows
            if row.get("name_th")
        ]

        passed: List[str] = []
        for kw in eligible:
            # นับสินค้าที่ยืนยันครั้งนี้เพิ่ม 1 รายการใน category_id เป้าหมาย
            total_hits = 1
            cat_hits = 1
            for prod_cat_id, p_tokens in tokenized_products:
                if tokens_contain_phrase(p_tokens, kw):
                    total_hits += 1
                    if prod_cat_id == category_id:
                        cat_hits += 1

            precision = cat_hits / total_hits
            if cat_hits >= min_support and precision >= min_precision:
                passed.append(kw)

        return passed

    def learn_from_verified_product(self, product_name: str, category_id: str) -> Dict[str, Any]:
        """
        Auto-learn new keyword rules from a verified product.
        Enforces MIN_KEYWORD_LENGTH, precision/support gating, and refreshes cached rules.
        """
        candidate_keywords = [
            kw for kw in self.extract_auto_keywords(product_name)
            if len(kw) >= self.MIN_KEYWORD_LENGTH
        ]
        if not candidate_keywords:
            return {"status": "skipped", "message": "No meaningful keywords found"}

        new_keywords = self._filter_keywords_by_precision_gate(candidate_keywords, category_id)
        if not new_keywords:
            return {
                "status": "skipped",
                "reason": "below_precision_gate",
                "message": "Keywords did not pass precision/support gate",
                "rejected_keywords": candidate_keywords,
            }

        try:
            # 1. Look for an existing 'auto_learned' rule for this category
            res = self.supabase.table("keyword_rules")\
                .select("*")\
                .eq("category_id", category_id)\
                .eq("match_type", "auto_learned")\
                .execute()
            
            from datetime import datetime
            
            if res.data:
                # Update existing rule
                existing_rule = res.data[0]
                existing_keywords = set(existing_rule.get("keywords") or [])
                
                # Filter for truly new keywords
                to_add = [kw for kw in new_keywords if kw not in existing_keywords and len(kw) >= self.MIN_KEYWORD_LENGTH]
                
                if not to_add:
                    return {"status": "no_change", "message": "Keywords already exist"}
                    
                updated_keywords = list(existing_keywords.union(to_add))
                self.supabase.table("keyword_rules")\
                    .update({"keywords": updated_keywords, "is_active": True, "updated_at": datetime.now().isoformat()})\
                    .eq("id", existing_rule["id"])\
                    .execute()

                self.load_keyword_rules()
                return {
                    "status": "updated",
                    "new_keywords": to_add,
                    "total_keywords": len(updated_keywords)
                }
            else:
                # Create new rule
                to_add = [kw for kw in new_keywords if len(kw) >= self.MIN_KEYWORD_LENGTH]
                if not to_add:
                    return {"status": "skipped", "message": "Keywords too short"}
                    
                import uuid
                auto_code = f"auto_kw_{uuid.uuid4().hex[:8]}"
                
                rule_data = {
                    "code": auto_code,
                    "name": f"Auto-learned for Category {category_id[:8]}",
                    "keywords": to_add,
                    "category_id": category_id,
                    "match_type": "auto_learned",
                    "priority": 5, # Low priority
                    "is_active": True,
                    "created_at": datetime.now().isoformat()
                }
                
                self.supabase.table("keyword_rules").insert(rule_data).execute()
                self.load_keyword_rules()
                
                return {
                    "status": "created",
                    "code": auto_code,
                    "new_keywords": to_add
                }
                
        except Exception as e:
            logger.error(f"Auto-learning failed: {e}")
            return {"status": "error", "message": str(e)}

    def load_taxonomy_nodes(self) -> bool:
        """Load category nodes and their embeddings."""
        try:
            logger.info("Loading Taxonomy Nodes...")
            res = self.supabase.table("taxonomy_nodes").select("id, name_th, parent_id, embedding, keywords").execute()
            
            self.category_names = {node['id']: node['name_th'] for node in res.data}
            self.l1_category_ids = {node['id'] for node in res.data if node.get('parent_id')}
            self.category_embeddings = {}
            
            for node in res.data:
                if node.get('embedding'):
                    emb = node['embedding']
                    if isinstance(emb, str):
                        emb = json.loads(emb)
                    self.category_embeddings[node['id']] = np.array(emb)
            
            logger.info(f"Loaded {len(self.category_names)} categories ({len(self.l1_category_ids)} L1).")
            return True
        except Exception as e:
            logger.error(f"Failed to load taxonomy nodes: {e}")
            return False
            
    def load_synonyms(self) -> bool:
        """Load active synonym lemmas and verified terms into SynonymCanonicalizer."""
        try:
            from src.core.synonym_canonicalizer import SynonymCanonicalizer

            lemmas_res = (
                self.supabase.table("synonym_lemmas")
                .select("id, name_th, is_active")
                .eq("is_active", True)
                .execute()
            )
            terms_res = (
                self.supabase.table("synonym_terms")
                .select("lemma_id, term, is_primary, is_verified")
                .eq("is_verified", True)
                .execute()
            )
            lemmas = getattr(lemmas_res, "data", None) or []
            terms = getattr(terms_res, "data", None) or []
            self.synonym_canonicalizer = SynonymCanonicalizer.from_db_rows(
                lemmas=lemmas,
                terms=terms,
                processor=self.keyword_text_processor,
            )
            logger.info(
                f"Loaded {len(self.synonym_canonicalizer.mapping)} verified synonym mappings."
            )
            return True
        except Exception as e:
            logger.warning(f"Failed to load synonyms (continuing without canonicalizer): {e}")
            return False

    def load_keyword_rules(self) -> bool:
        """Load keyword classification rules and pre-tokenize active keywords."""
        try:
            logger.info("Loading Keyword Rules...")
            res = self.supabase.table("keyword_rules").select("*").execute()
            rules = res.data or []
            canonicalizer = self.synonym_canonicalizer
            for rule in rules:
                tokenized_kws = []
                for kw in rule.get("keywords") or []:
                    if not kw:
                        continue
                    norm_kw = self.keyword_text_processor.process(kw)
                    kw_tokens = tokenize_thai(norm_kw)
                    if canonicalizer is not None:
                        kw_tokens = canonicalizer.canonicalize_tokens(kw_tokens)
                    if kw_tokens:
                        tokenized_kws.append((kw, tuple(kw_tokens)))
                rule["_tokenized_keywords"] = tokenized_kws
            self.keyword_rules = rules
            logger.info(f"Loaded {len(self.keyword_rules)} keyword rules (pre-tokenized).")
            return True
        except Exception as e:
            logger.error(f"Failed to load keyword rules: {e}")
            return False
            
    def load_reference_lessons(self) -> bool:
        """Load approved products (lessons) as reference data."""
        try:
            print("📖 Loading reference lessons (approved products)...")
            res = self.supabase.table("products").select("id, name_th, category_id, embedding").eq("status", "approved").execute()
            
            processed_lessons = []
            for lesson in res.data:
                if lesson.get('embedding'):
                    emb = lesson['embedding']
                    if isinstance(emb, str):
                        emb = json.loads(emb)
                    lesson['embedding_arr'] = np.array(emb)
                    processed_lessons.append(lesson)
            
            self.reference_lessons = processed_lessons
            print(f"✅ Loaded {len(self.reference_lessons)} reference lessons.")
            return True
        except Exception as e:
            logger.error(f"Failed to load reference lessons: {e}")
            return False
            
    def load_all_metadata(self) -> bool:
        """Load all metadata required for classification."""
        success = self.load_taxonomy_nodes()
        self.load_synonyms()
        success &= self.load_keyword_rules()
        success &= self.load_reference_lessons()
        return success

    def get_category_name(self, category_id: str) -> str:
        """Get Thai name for a category ID."""
        return self.category_names.get(category_id, "Unknown")
        
    def get_all_categories(self) -> Dict[str, str]:
        """Get mapping of all category IDs to names."""
        return self.category_names
