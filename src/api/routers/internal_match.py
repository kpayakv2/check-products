from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
import logging
import re
import threading
import time
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.api.models import (
    ScanInternalRequest, ScanInternalResponse, InternalDuplicatePair,
    ProductMatchResult, ImportDeduplicationRequest, ImportDeduplicationResponse
)
from src.api.dependencies import (
    get_taxonomy_service,
    get_ml_learning_system,
    get_supabase_client,
    initialize_dedup_embedding_model,
)
from src.services.human_feedback_system import ProductComparison, FeedbackType
from src.core.fresh_implementations import create_import_name_cleaner, create_standard_name_cleaner
from src.core.product_identity import PairVerdict, classify_pair

# Global in-memory storage for asynchronous scan tasks
SCAN_TASKS: Dict[str, dict] = {}

# ป้ายที่แปลว่า "สินค้าคู่นี้คือตัวเดียวกัน (มีในสตอกแล้ว)"
#
# ระวังคำศัพท์สองชุดที่ชนกันในระบบนี้:
#   1. FeedbackType.SIMILAR = "สินค้าคล้าย แต่**ไม่ซ้ำ**" (คนละสินค้า เช่น กระชอนพลาสติก vs กระชอนเลส)
#   2. ฟิลด์ mlPrediction ที่ API ส่งออก ใช้คำว่า "similar" แปลว่า "เจอคู่ที่ตรงกัน ควรให้คนดู"
# คนละความหมายกันคนละชุด — ตรงนี้ยึดความหมายชุดที่ 1
# มีแต่ DUPLICATE เท่านั้นที่แปลว่า "สินค้าตัวนี้มีในสตอกแล้ว ไม่ต้องนำเข้า"
#
# บั๊กเดิม: โค้ดเทียบ pred_label กับ FeedbackType.SIMILAR.value ซึ่งโมเดลไม่เคยทำนายออกมาเลย
# (เทรนจาก similarity_matches ที่มีแค่ 'duplicate'/'different' — ดู
# ml_feedback_learning._fetch_training_data) เงื่อนไขจึงเป็นเท็จเสมอ ทุกคู่ถูกรายงานว่า
# "different" หมด รวมถึงคู่ที่ต่างกันแค่ช่องว่าง เช่น
# "แขวนเสื้อลวด+หนีบ 99 SM" vs "แขวนเสื้อลวด + หนีบ 99 SM" (ความคล้าย 0.96)
MATCH_LABELS = frozenset({FeedbackType.DUPLICATE.value})


def is_match_label(pred_label) -> bool:
    """โมเดลทำนายว่าคู่นี้เป็นสินค้าตัวเดียวกันหรือไม่

    ใช้ตัดสินว่าสินค้าใหม่ที่กำลังตรวจ "มีในสตอกแล้ว" หรือ "ยังไม่เคยมี"
    """
    return str(pred_label) in MATCH_LABELS


def is_pair_resolved(pair_key, reviewed_pairs, name_a: str, name_b: str) -> bool:
    """คู่นี้ไม่ต้องให้คนดูแล้วหรือยัง

    สองเหตุผลที่คัดออกได้: คนตรวจไปแล้ว หรือกฎอ่านตัวเลขตัดสินว่าเป็นคนละสินค้า
    กฎคัดออกได้เฉพาะฝั่งนั้น — ฝั่งที่กฎว่า "ซ้ำ" ยังต้องให้คนยืนยันก่อนรวมสินค้า
    และเมื่อกฎเงียบ คู่นั้นต้องถึงมือคน ห้ามคัดออกเงียบๆ

    เดิมคัดออกเฉพาะคู่ที่ reviewed=true ทำให้คู่ที่ embedding จับผิดถูกยื่นให้คนดูซ้ำทุกครั้ง
    ที่สแกน (`หม้อหู - จระเข้ #22` กับ `#28` ได้คะแนน 0.996)
    """
    if pair_key in reviewed_pairs:
        return True
    return classify_pair(name_a, name_b) is PairVerdict.DIFFERENT


def annotate_identity(
    matches: List[ProductMatchResult],
    clean: Callable[[str], str] = lambda name: name,
) -> List[ProductMatchResult]:
    """ติดคำตัดสินของกฎอ่านตัวเลขให้ทุกคู่ที่จับคู่ได้ตอนนำเข้า

    wizard เคยตัดสินว่าสินค้านำเข้า "มีในสตอกแล้ว" (ทิ้งโดยไม่มีคนเห็น) จากคะแนนความคล้ายอย่างเดียว
    วัดกับไฟล์ทดสอบ 405 รายการแล้วทิ้งผิด 3 จาก 37 เช่น `กะละมัง 004 58` ถูกจับคู่กับ `004/53`
    ส่งคำตัดสินไปให้ frontend ใช้ ไม่ให้มีกฎซ้ำสองภาษา

    `clean` ล้างทั้งสองฝั่งก่อนเทียบ — ชื่อที่แสดงในคู่ (newProduct/oldProduct) ไม่ถูกแก้
    """
    for match in matches:
        if getattr(match, "matched_by", "embedding") == "barcode_exact":
            continue
        match.identityVerdict = classify_pair(clean(match.newProduct), clean(match.oldProduct)).name.lower()
    return matches


PRODUCTS_FETCH_PAGE_SIZE = 1000


def fetch_similarity_match_state(
    supabase, page_size: int = PRODUCTS_FETCH_PAGE_SIZE
) -> Tuple[set, Dict[Tuple[str, str], dict]]:
    """Fetch all reviewed pairs and machine agent_judge metadata without PostgREST's 1,000-row cap."""
    reviewed_pairs: set = set()
    agent_judgments: Dict[Tuple[str, str], dict] = {}

    probe = supabase.table("similarity_matches").select("product_a_id, product_b_id, reviewed, metadata")
    if hasattr(probe, "order") and hasattr(probe, "range"):
        offset = 0
        while True:
            res = (
                supabase.table("similarity_matches")
                .select("product_a_id, product_b_id, reviewed, metadata")
                .order("id")
                .range(offset, offset + page_size - 1)
                .execute()
            )
            rows = res.data or []
            if not rows:
                break
            for m in rows:
                a_id, b_id = m.get("product_a_id"), m.get("product_b_id")
                if not a_id or not b_id:
                    continue
                pair = tuple(sorted([a_id, b_id]))
                if m.get("reviewed") is True:
                    reviewed_pairs.add(pair)
                meta = m.get("metadata")
                if isinstance(meta, dict) and isinstance(meta.get("agent_judge"), dict):
                    agent_judgments[pair] = meta["agent_judge"]
            offset += len(rows)
            if len(rows) < page_size:
                break
        return reviewed_pairs, agent_judgments

    # Compatibility fallback for minimal unit-test stubs implementing only .select().eq().execute()
    reviewed_res = (
        supabase.table("similarity_matches")
        .select("product_a_id, product_b_id")
        .eq("reviewed", True)
        .execute()
    )
    if reviewed_res.data:
        for m in reviewed_res.data:
            pair = tuple(sorted([m["product_a_id"], m["product_b_id"]]))
            reviewed_pairs.add(pair)
    return reviewed_pairs, agent_judgments


SCAN_COSINE_CHUNK_SIZE = 512
_VALID_MATCH_BARCODE_RE = re.compile(r"^\d{8,14}$")


def _normalize_match_barcode(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = re.sub(r"\s+", "", str(raw).strip())
    return cleaned if _VALID_MATCH_BARCODE_RE.fullmatch(cleaned) else None


def _extract_product_barcodes(prod: dict) -> List[str]:
    """Return deduplicated normalized 8-14 digit barcodes from primary column and metadata.alt_barcodes."""
    seen: set = set()
    barcodes: List[str] = []

    def _add(val: Any) -> None:
        norm = _normalize_match_barcode(val)
        if norm and norm not in seen:
            seen.add(norm)
            barcodes.append(norm)

    _add(prod.get("barcode"))
    meta = prod.get("metadata")
    if isinstance(meta, dict):
        alts = meta.get("alt_barcodes")
        if isinstance(alts, list):
            for alt in alts:
                _add(alt)
    return barcodes


def _extract_data_warnings(metadata: Any) -> List[str]:
    if not isinstance(metadata, dict):
        return []
    raw = metadata.get("data_warnings")
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if item is not None]


def find_cosine_pairs_chunked(
    normalized_emb: np.ndarray,
    threshold: float,
    chunk_size: int = SCAN_COSINE_CHUNK_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute upper-triangle cosine pairs >= threshold in fixed row chunks to bound RAM."""
    n = normalized_emb.shape[0]
    if n < 2:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )

    i_parts: List[np.ndarray] = []
    j_parts: List[np.ndarray] = []
    s_parts: List[np.ndarray] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = np.dot(normalized_emb[start:end], normalized_emb[start:n].T)
        triu_mask = np.triu(np.ones(block.shape, dtype=bool), k=1)
        r_idx, c_idx = np.where((block >= threshold) & triu_mask)
        if len(r_idx) > 0:
            i_parts.append(r_idx + start)
            j_parts.append(c_idx + start)
            s_parts.append(block[r_idx, c_idx].astype(np.float32, copy=False))

    if not i_parts:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )

    return np.concatenate(i_parts), np.concatenate(j_parts), np.concatenate(s_parts)


def _build_internal_pair_dict(
    products: List[dict],
    category_mapping: Dict[str, str],
    agent_judgments: Dict[Tuple[str, str], dict],
    i: int,
    j: int,
    sim: float,
    ml_prediction: str,
    confidence: float,
    reason: str,
) -> dict:
    pa, pb = products[i], products[j]
    id_a, id_b = pa["id"], pb["id"]
    cat_id_a = pa.get("category_id") or ""
    cat_id_b = pb.get("category_id") or ""
    return {
        "id_a": id_a,
        "name_a": pa["name_th"],
        "sku_a": pa.get("sku") or "N/A",
        "category_a": category_mapping.get(cat_id_a, "Unmapped"),
        "category_id_a": cat_id_a,
        "id_b": id_b,
        "name_b": pb["name_th"],
        "sku_b": pb.get("sku") or "N/A",
        "category_b": category_mapping.get(cat_id_b, "Unmapped"),
        "category_id_b": cat_id_b,
        "similarity": round(sim, 4),
        "ml_prediction": ml_prediction,
        "confidence": round(confidence, 4),
        "reason": reason,
        "price_a": pa.get("price"),
        "price_b": pb.get("price"),
        "cost_a": pa.get("cost"),
        "cost_b": pb.get("cost"),
        "barcode_a": pa.get("barcode"),
        "barcode_b": pb.get("barcode"),
        "warnings_a": _extract_data_warnings(pa.get("metadata")),
        "warnings_b": _extract_data_warnings(pb.get("metadata")),
        **_agent_fields_for_pair(agent_judgments, id_a, id_b),
    }


def _agent_fields_for_pair(
    agent_judgments: Dict[Tuple[str, str], dict], id_a: str, id_b: str
) -> dict:
    judge = agent_judgments.get(tuple(sorted([id_a, id_b])))
    if not judge:
        return {"agent_verdict": None, "agent_confidence": None, "agent_reason": None}
    score = judge.get("confidence_score")
    return {
        "agent_verdict": judge.get("verdict"),
        "agent_confidence": round(float(score), 4) if score is not None else None,
        "agent_reason": judge.get("reason"),
    }


def fetch_all_approved_products(supabase, columns: str, page_size: int = PRODUCTS_FETCH_PAGE_SIZE) -> list:
    """ดึงสินค้าที่ status='approved' ทั้งหมด แบ่งหน้าด้วย .range()

    บั๊กเดิม: เรียก .select(...).eq("status","approved").execute() เฉยๆ โดยไม่มี .order()
    และไม่แบ่งหน้า — PostgREST จำกัดผลลัพธ์ไว้ที่ 1,000 แถวต่อ request เสมอ (ตั้งค่าที่
    db-max-rows) ทั้งที่สต๊อกมี 3,000+ แถว การตรวจของซ้ำจึงเทียบกับสต๊อกได้แค่ ~1 ใน 3
    แบบสุ่มไม่คงที่ในแต่ละครั้ง (ไม่มี ORDER BY แปลว่า Postgres ไม่การันตีว่าแถวไหนจะมาก่อน)

    ต้องมี .order("id") คู่กับ .range() เสมอ — ถ้าไม่มี การแบ่งหน้าไม่การันตีว่าจะได้ครบ
    ไม่ซ้ำ เพราะ Postgres อาจคืนลำดับแถวต่างกันในแต่ละ request แม้ข้อมูลไม่เปลี่ยน
    """
    all_products: list = []
    offset = 0
    while True:
        res = supabase.table("products")\
                      .select(columns)\
                      .eq("status", "approved")\
                      .order("id")\
                      .range(offset, offset + page_size - 1)\
                      .execute()
        data = res.data or []
        if not data:
            break
        all_products.extend(data)
        offset += len(data)
        if len(data) < page_size:
            break
    return all_products

_DEDUP_EMB_LOCK = threading.Lock()
_DEDUP_ENCODE_LOCK = threading.Lock()
_DEDUP_EMB_CACHE: Dict[Tuple[str, str], np.ndarray] = {}
_DEDUP_EMB_CACHE_MAX = 50_000


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def encode_dedup_texts(
    embedding_model,
    cleaned_texts: List[str],
    *,
    use_cache: bool = True,
) -> np.ndarray:
    """Encode cleaned product names for deduplication and return L2-normalized float32 rows.

    Caches per `(model_name, cleaned_text)` in RAM only when `use_cache=True` and the
    model exposes a non-empty string `model_name` (unit-test mocks without `model_name`
    bypass the cache cleanly).
    """
    if not cleaned_texts:
        return np.empty((0, 0), dtype=np.float32)

    raw_model_name = getattr(embedding_model, "model_name", None)
    cache_enabled = use_cache and isinstance(raw_model_name, str) and bool(raw_model_name)
    if not cache_enabled:
        return _l2_normalize_rows(embedding_model.encode(cleaned_texts))

    model_key = raw_model_name
    cached_vecs: List[Optional[np.ndarray]] = [None] * len(cleaned_texts)
    missing_texts: List[str] = []
    missing_seen: Dict[str, int] = {}

    with _DEDUP_EMB_LOCK:
        for idx, text in enumerate(cleaned_texts):
            vec = _DEDUP_EMB_CACHE.get((model_key, text))
            if vec is not None:
                cached_vecs[idx] = vec
            elif text not in missing_seen:
                missing_seen[text] = len(missing_texts)
                missing_texts.append(text)

    if missing_texts:
        with _DEDUP_ENCODE_LOCK:
            still_missing: List[str] = []
            still_missing_seen: Dict[str, int] = {}
            with _DEDUP_EMB_LOCK:
                for idx, text in enumerate(cleaned_texts):
                    if cached_vecs[idx] is not None:
                        continue
                    vec = _DEDUP_EMB_CACHE.get((model_key, text))
                    if vec is not None:
                        cached_vecs[idx] = vec
                    elif text not in still_missing_seen:
                        still_missing_seen[text] = len(still_missing)
                        still_missing.append(text)

            if still_missing:
                encoded = _l2_normalize_rows(embedding_model.encode(still_missing))
                with _DEDUP_EMB_LOCK:
                    if len(_DEDUP_EMB_CACHE) + len(still_missing) > _DEDUP_EMB_CACHE_MAX:
                        _DEDUP_EMB_CACHE.clear()
                    for m_idx, text in enumerate(still_missing):
                        _DEDUP_EMB_CACHE[(model_key, text)] = encoded[m_idx]

                for idx, text in enumerate(cleaned_texts):
                    if cached_vecs[idx] is None:
                        cached_vecs[idx] = encoded[still_missing_seen[text]]

    return np.vstack(cached_vecs).astype(np.float32, copy=False)


def select_best_import_candidate(
    input_name: str,
    row_scores: np.ndarray,
    stock_names: List[str],
    threshold: float,
    top_k: int = 20,
) -> Optional[Tuple[int, float]]:
    """Select the best stock candidate above `threshold` without letting a wrong-SKU argmax veto a true match.

    Inspects the top-K candidates above `threshold` sorted by descending cosine similarity:
    1. Returns the highest-scoring `PairVerdict.DUPLICATE` candidate if any exists in top-K.
    2. Otherwise returns the highest-scoring non-`DIFFERENT` candidate (`NEEDS_JUDGMENT`).
    3. If every candidate in top-K is `PairVerdict.DIFFERENT`, falls back to the top-1 argmax
       so `annotate_identity` marks it `different` (`'new'`).
    """
    above = np.where(row_scores >= threshold)[0]
    if len(above) == 0:
        return None

    order = above[np.argsort(-row_scores[above])][:top_k]
    best_nj: Optional[Tuple[int, float]] = None

    for idx_raw in order:
        j = int(idx_raw)
        score = float(row_scores[j])
        verdict = classify_pair(input_name, stock_names[j])
        if verdict is PairVerdict.DUPLICATE:
            return j, score
        if verdict is not PairVerdict.DIFFERENT and best_nj is None:
            best_nj = (j, score)

    if best_nj is not None:
        return best_nj

    top1 = int(order[0])
    return top1, float(row_scores[top1])


class ScanStartResponse(BaseModel):
    task_id: str
    status: str
    message: str

class ScanTaskStatusResponse(BaseModel):
    task_id: str
    status: str
    progress: int
    message: str
    result: Optional[ScanInternalResponse] = None
    error: Optional[str] = None


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/match", tags=["Matching"])

# คำเตือนที่ส่งถึงคน — ห้ามใส่ str(e) (API Contract ใน AGENTS.md) รายละเอียดอยู่ใน logger.exception ฝั่งเซิร์ฟเวอร์
ML_NOT_READY_WARNING = "โมเดล ML ตรวจซ้ำยังไม่พร้อมใช้งาน กำลังใช้ระบบสำรอง (เทียบความคล้ายของชื่ออย่างเดียว)"
ML_CRASH_WARNING = "โมเดล ML ตรวจซ้ำขัดข้องระหว่างประเมิน จึงใช้ระบบสำรอง (เทียบความคล้ายของชื่ออย่างเดียว) แทน"


def ml_not_ready_warnings(ml_system) -> List[str]:
    """คำเตือนเมื่อโมเดล ML ตรวจซ้ำไม่พร้อม พร้อมเหตุผลจาก load_error ถ้ามี (ข้อความที่เราเขียนเอง ไม่ใช่ str(e))"""
    warnings = [ML_NOT_READY_WARNING]
    load_error = getattr(getattr(ml_system, "model", None), "load_error", None)
    if load_error:
        warnings.append(load_error)
    return warnings

def run_scan_task_background(task_id: str, threshold: float, limit: int):
    """Execute scan_internal_duplicates logic in the background and update SCAN_TASKS."""
    start_time = time.time()
    SCAN_TASKS[task_id] = {
        "status": "processing",
        "progress": 5,
        "message": "กำลังเตรียมตัวเชื่อมต่อฐานข้อมูล...",
        "result": None,
        "error": None
    }
    try:
        # Get Taxonomy Service to obtain Supabase Client
        SCAN_TASKS[task_id]["message"] = "กำลังเชื่อมต่อกับ Supabase..."
        SCAN_TASKS[task_id]["progress"] = 10
        service = get_taxonomy_service()
        if not service or not service.supabase:
            raise Exception("Supabase connection unavailable")
            
        supabase = service.supabase
        ml_system = get_ml_learning_system()
        
        # 1. Fetch Taxonomy Category Names Mapping
        SCAN_TASKS[task_id]["message"] = "กำลังโหลดข้อมูลหมวดหมู่และประวัติรีวิว..."
        SCAN_TASKS[task_id]["progress"] = 15
        cat_res = supabase.table("taxonomy_nodes").select("id, name_th").execute()
        category_mapping = {cat["id"]: cat["name_th"] for cat in cat_res.data}
        
        # 1.5 Fetch all similarity_matches state (reviewed=true exclusions + agent_judge verdicts)
        reviewed_pairs, agent_judgments = fetch_similarity_match_state(supabase)
        
        # 2. Fetch all Approved Products in pages (แบ่งหน้า — ดู fetch_all_approved_products)
        SCAN_TASKS[task_id]["message"] = "กำลังดาวน์โหลดรายการสินค้าที่ได้รับการอนุมัติ..."
        SCAN_TASKS[task_id]["progress"] = 25
        all_products = fetch_all_approved_products(
            supabase, "id, name_th, sku, category_id, price, cost, barcode, metadata"
        )

        # 3. Clean product names with the standard cleaner
        SCAN_TASKS[task_id]["message"] = "กำลังทำความสะอาดชื่อสินค้าภาษาไทย..."
        SCAN_TASKS[task_id]["progress"] = 40
        processor = create_standard_name_cleaner()
        
        valid_products = [p for p in all_products if p.get('name_th')]
        
        if len(valid_products) < 2:
            SCAN_TASKS[task_id] = {
                "status": "completed",
                "progress": 100,
                "message": "สแกนเสร็จสิ้น (คลังสินค้ามีรายการน้อยกว่า 2 รายการ)",
                "result": {
                    "total_scanned": len(all_products),
                    "candidates_found": 0,
                    "skipped_resolved": 0,
                    "ml_different_count": 0,
                    "agent_duplicate_count": 0,
                    "agent_different_count": 0,
                    "agent_uncertain_count": 0,
                    "pairs_found": 0,
                    "results": [],
                    "processing_time": round(time.time() - start_time, 3),
                    "fallback_active": False,
                    "system_warnings": []
                },
                "error": None
            }
            return
            
        # 4. Extract data, clean names, and generate fresh embeddings dynamically
        SCAN_TASKS[task_id]["message"] = f"กำลังคำนวณเวกเตอร์เอ็มเบดดิงสดให้กับสินค้า {len(valid_products)} รายการ..."
        SCAN_TASKS[task_id]["progress"] = 55
        ids = [p['id'] for p in valid_products]
        names = [p['name_th'] for p in valid_products]
        skus = [p['sku'] or "N/A" for p in valid_products]
        cat_ids = [p['category_id'] or "" for p in valid_products]
        
        cleaned_names = [processor.process(name) for name in names]
        
        # Generate fresh dedup embeddings using the dedicated dedup model
        embedding_model = initialize_dedup_embedding_model()
        normalized_emb = encode_dedup_texts(embedding_model, cleaned_names, use_cache=True)

        # 5. Cosine Similarity in 512-row chunks to keep RAM bounded
        SCAN_TASKS[task_id]["message"] = "ปัญญาประดิษฐ์กำลังวิเคราะห์และสแกนกลุ่มสินค้าซ้ำซ้อน..."
        SCAN_TASKS[task_id]["progress"] = 75
        i_indices, j_indices, pair_scores = find_cosine_pairs_chunked(
            normalized_emb, threshold, chunk_size=SCAN_COSINE_CHUNK_SIZE
        )

        # 6. Process candidate pairs and apply batch ML inference
        SCAN_TASKS[task_id]["message"] = f"กำลังสแกนเปรียบเทียบคู่สินค้าก้ำกึ่ง {len(i_indices)} คู่ ด้วย Machine Learning..."
        SCAN_TASKS[task_id]["progress"] = 85
        duplicate_pairs = []
        fallback_active = False
        system_warnings = []

        # คัดคู่ที่คนหรือกฎตัดสินไปแล้วออกครั้งเดียว ก่อนแยกทาง ML / ระบบสำรอง
        open_candidates = []
        for idx in range(len(i_indices)):
            i, j, sim = int(i_indices[idx]), int(j_indices[idx]), float(pair_scores[idx])
            if is_pair_resolved(tuple(sorted([ids[i], ids[j]])), reviewed_pairs, names[i], names[j]):
                continue
            open_candidates.append((i, j, sim))
        skipped_resolved = len(i_indices) - len(open_candidates)

        # --- STAGE 2: Batch ML Inference ---
        # fallback_active หมายถึงโมเดลใช้ไม่ได้เท่านั้น — โมเดลพร้อมแต่ไม่มีคู่ให้ประเมินไม่ใช่ระบบสำรอง
        # (เดิม else ก้อนเดียวรับทั้งสองกรณี สแกนที่ไม่เจออะไรจึงขึ้นกล่อง "ระบบ AI ไม่พร้อมใช้งาน" ผิดๆ)
        ml_ready = bool(ml_system and ml_system.model.is_trained)
        if not open_candidates:
            if not ml_ready:
                fallback_active = True
                system_warnings.extend(ml_not_ready_warnings(ml_system))
        elif ml_ready:
            try:
                comparisons = [
                    ProductComparison(
                        id="inference",
                        product1=names[i],
                        product2=names[j],
                        similarity_score=sim,
                        confidence_score=0.8,
                        ml_prediction=FeedbackType.SIMILAR,
                    )
                    for i, j, sim in open_candidates
                ]

                if comparisons:
                    X = ml_system.model.feature_extractor.extract_features(comparisons)
                    predictions = ml_system.model.model.predict(X)
                    probabilities = ml_system.model.model.predict_proba(X)
                    predicted_labels = ml_system.model.label_encoder.inverse_transform(predictions)

                    for idx, (i, j, sim) in enumerate(open_candidates):
                        pred_label = predicted_labels[idx]
                        conf = float(max(probabilities[idx]))
                        ml_pred_str = "similar" if is_match_label(pred_label) else "different"
                        ml_label_th = "อาจซ้ำกัน" if ml_pred_str == "similar" else "อาจแตกต่าง"
                        reason_str = f"ความคล้ายเวกเตอร์ {sim*100:.1f}% | ML ประเมิน: {ml_label_th} (มั่นใจ {conf*100:.1f}%)"
                        duplicate_pairs.append(
                            _build_internal_pair_dict(
                                valid_products,
                                category_mapping,
                                agent_judgments,
                                i,
                                j,
                                sim,
                                ml_pred_str,
                                conf,
                                reason_str,
                            )
                        )
            except Exception:
                logger.exception("Batch ML Inference failed. Falling back to non-ML scan.")
                fallback_active = True
                system_warnings.append(ML_CRASH_WARNING)
                duplicate_pairs = [
                    _build_internal_pair_dict(
                        valid_products,
                        category_mapping,
                        agent_judgments,
                        i,
                        j,
                        sim,
                        "similar",
                        sim,
                        f"ความคล้ายเวกเตอร์ {sim*100:.1f}% (ระบบสำรอง - ไม่มีข้อมูล ML)",
                    )
                    for i, j, sim in open_candidates
                ]
        else:
            fallback_active = True
            system_warnings.extend(ml_not_ready_warnings(ml_system))
            load_error = getattr(getattr(ml_system, "model", None), "load_error", None)
            logger.warning(f"สแกนตรวจซ้ำใช้ระบบสำรอง: {load_error or 'โมเดล ML ยังไม่ได้เทรน'}")
            duplicate_pairs = [
                _build_internal_pair_dict(
                    valid_products,
                    category_mapping,
                    agent_judgments,
                    i,
                    j,
                    sim,
                    "similar",
                    sim,
                    f"ความคล้ายเวกเตอร์ {sim*100:.1f}% (ระบบสำรอง - ไม่มีข้อมูล ML)",
                )
                for i, j, sim in open_candidates
            ]
            
        # ตั๋ว 06 (ทางเลือก ค): เลิกเรียงแบบ binary ที่ผลักคู่ ML='different' ลงท้ายคิวเพดาน limit
        # เรียง DUPLICATE จากกฎตัวเลขขึ้นก่อน แล้วตามด้วยคะแนนความคล้ายจากมากไปน้อย
        # คำทำนายของ ML แสดงเป็นป้ายข้อมูลเท่านั้น ไม่ดันของซ้ำจริงตกเพดาน limit
        duplicate_pairs.sort(
            key=lambda x: (
                classify_pair(x["name_a"], x["name_b"]) is not PairVerdict.DUPLICATE,
                -x["similarity"],
            )
        )
        results = duplicate_pairs[:limit]
        processing_time = time.time() - start_time

        SCAN_TASKS[task_id] = {
            "status": "completed",
            "progress": 100,
            "message": "สแกนตรวจสอบเสร็จสิ้นเรียบร้อยแล้ว!",
            "result": {
                "total_scanned": len(all_products),
                "candidates_found": len(i_indices),
                "skipped_resolved": skipped_resolved,
                "ml_different_count": sum(p["ml_prediction"] == "different" for p in duplicate_pairs),
                "agent_duplicate_count": sum(p.get("agent_verdict") == "duplicate" for p in duplicate_pairs),
                "agent_different_count": sum(p.get("agent_verdict") == "different" for p in duplicate_pairs),
                "agent_uncertain_count": sum(p.get("agent_verdict") == "uncertain" for p in duplicate_pairs),
                "pairs_found": len(duplicate_pairs),
                "results": results,
                "processing_time": round(processing_time, 3),
                "fallback_active": fallback_active,
                "system_warnings": system_warnings
            },
            "error": None
        }
        
    except Exception as e:
        logger.exception(f"Background scan task {task_id} failed")
        SCAN_TASKS[task_id] = {
            "status": "failed",
            "progress": 100,
            "message": "เกิดข้อผิดพลาดในการประมวลผล",
            "result": None,
            "error": str(e)
        }


@router.post("/scan-internal", response_model=ScanStartResponse)
async def scan_internal_duplicates(request: ScanInternalRequest, background_tasks: BackgroundTasks):
    """
    Start an asynchronous background task to scan approved products for duplicates using pairwise cosine similarity.
    """
    import uuid
    task_id = str(uuid.uuid4())
    SCAN_TASKS[task_id] = {
        "status": "pending",
        "progress": 0,
        "message": "กำลังยืนยันคิวงานสแกน...",
        "result": None,
        "error": None
    }
    background_tasks.add_task(run_scan_task_background, task_id, request.threshold, request.limit)
    return ScanStartResponse(
        task_id=task_id,
        status="pending",
        message="เริ่มสแกนตรวจสอบในเบื้องหลังเรียบร้อยแล้ว"
    )

@router.get("/scan-internal/status/{task_id}", response_model=ScanTaskStatusResponse)
async def get_internal_scan_status(task_id: str):
    """
    Get the status, progress, or results of a background scan task.
    """
    task = SCAN_TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="ไม่พบรหัสงานสแกนที่ระบุ")
    return ScanTaskStatusResponse(
        task_id=task_id,
        status=task["status"],
        progress=task["progress"],
        message=task["message"],
        result=task["result"],
        error=task["error"]
    )


@router.post("/import-dedup", response_model=ImportDeduplicationResponse)
async def deduplicate_imports(request: ImportDeduplicationRequest):
    """
    Deduplicate a list of imported product names against the existing approved database products
    using dedicated dedup embeddings coupled with numeric-identity top-K selection and ML badges.

    `fallback_active` is true when the dedup ML model was not used (not trained, failed to load,
    or crashed during inference) — every pair then carries cosine-only scores, and
    `system_warnings` says why in Thai. The wizard shows it as a banner.
    """
    try:
        # 1. Get Supabase client and dependencies
        supabase = get_supabase_client()
        if not supabase:
            raise HTTPException(status_code=503, detail="Supabase connection unavailable")

        ml_system = get_ml_learning_system()
        embedding_model = initialize_dedup_embedding_model()

        input_products = request.products
        if not input_products:
            return ImportDeduplicationResponse(results=[])

        # 2. Fetch approved products from database (แบ่งหน้า — ดู fetch_all_approved_products)
        logger.info("Fetching approved products for import deduplication...")
        db_products = fetch_all_approved_products(supabase, "id, name_th, price, cost, barcode, metadata")
        db_products = [p for p in db_products if p.get("name_th")]
        if not db_products:
            return ImportDeduplicationResponse(results=[])

        # 2.5 Exact 8-14 digit numeric barcode lookup (primary + metadata.alt_barcodes) before embedding
        stock_by_barcode: Dict[str, int] = {}
        for j, prod in enumerate(db_products):
            for bc in _extract_product_barcodes(prod):
                if bc not in stock_by_barcode:
                    stock_by_barcode[bc] = j

        exact_matches: Dict[int, Tuple[int, str]] = {}
        remaining_indices: List[int] = []
        input_barcodes = request.barcodes or []
        for i in range(len(input_products)):
            bc = _normalize_match_barcode(input_barcodes[i]) if i < len(input_barcodes) else None
            if bc and bc in stock_by_barcode:
                exact_matches[i] = (stock_by_barcode[bc], bc)
            else:
                remaining_indices.append(i)

        # 3. Clean both stock names and remaining input names with the wizard's cleaner
        # (the same one /api/v1/clean used, so already-cleaned input comes out unchanged)
        # — embeddings and the numeric rule both see the two sides cleaned the same way
        processor = create_import_name_cleaner()
        candidates: List[Tuple[int, int, float]] = []
        if remaining_indices:
            db_names = [p["name_th"] for p in db_products]
            cleaned_db_names = [processor.process(name) for name in db_names]
            cleaned_input_products = [processor.process(input_products[i]) for i in remaining_indices]

            logger.info(f"Generating dedup embeddings for {len(remaining_indices)} imported products...")
            normalized_db = encode_dedup_texts(embedding_model, cleaned_db_names, use_cache=True)
            normalized_in = encode_dedup_texts(embedding_model, cleaned_input_products, use_cache=False)
            if normalized_db.size > 0 and normalized_in.size > 0:
                similarity_matrix = np.dot(normalized_in, normalized_db.T)
                for row_idx, orig_i in enumerate(remaining_indices):
                    picked = select_best_import_candidate(
                        cleaned_input_products[row_idx],
                        similarity_matrix[row_idx],
                        cleaned_db_names,
                        request.threshold,
                    )
                    if picked is not None:
                        j_orig, sim = picked
                        candidates.append((orig_i, j_orig, sim))

        # 7. Build embedding matches (with ML badges or fallback) and merge with EAN-13 matches
        embedding_match_by_input: Dict[int, ProductMatchResult] = {}

        def _make_embedding_match(
            i: int, j: int, sim: float, confidence: float, ml_pred: str, reason: str,
            p_different: Optional[float] = None, auto_new: bool = False,
        ) -> ProductMatchResult:
            stock_item = db_products[j]
            return ProductMatchResult(
                id=f"review_{i + 1}",
                newProduct=input_products[i],
                oldProduct=stock_item["name_th"],
                oldProductId=stock_item.get("id"),
                oldPrice=stock_item.get("price"),
                oldBarcode=stock_item.get("barcode"),
                oldCost=stock_item.get("cost"),
                matchedBy="embedding",
                similarity=round(sim, 4),
                confidence=round(confidence, 4),
                mlPrediction=ml_pred,
                status="pending",
                reason=reason,
                mlDifferentProbability=p_different,
                mlAutoNew=auto_new,
            )

        ml_ready = bool(ml_system and ml_system.model.is_trained)
        fallback_active = not ml_ready
        system_warnings: List[str] = [] if ml_ready else ml_not_ready_warnings(ml_system)

        if ml_ready and candidates:
            try:
                logger.info(f"Running ML inference on {len(candidates)} candidates...")
                comparisons = [
                    ProductComparison(
                        id="inference",
                        product1=input_products[i],
                        product2=db_products[j]["name_th"],
                        similarity_score=sim,
                        confidence_score=0.8,
                        ml_prediction=FeedbackType.SIMILAR,
                    )
                    for idx, (i, j, sim) in enumerate(candidates)
                ]

                X = ml_system.model.feature_extractor.extract_features(comparisons)
                predictions = ml_system.model.model.predict(X)
                probabilities = ml_system.model.model.predict_proba(X)
                predicted_labels = ml_system.model.label_encoder.inverse_transform(predictions)
                different_col = list(ml_system.model.label_encoder.classes_).index("different")
                policy = ml_system.model.auto_new

                for idx, (i, j, sim) in enumerate(candidates):
                    p_different = round(float(probabilities[idx][different_col]), 4)
                    pred_label = predicted_labels[idx]
                    conf = float(max(probabilities[idx]))
                    matched = is_match_label(pred_label)
                    confidence = float(min(0.95, sim + 0.1)) if matched else float(sim)
                    ml_pred = "similar" if matched else "different"
                    ml_guess = "อาจซ้ำกัน" if matched else "อาจแตกต่าง"
                    embedding_match_by_input[i] = _make_embedding_match(
                        i,
                        j,
                        sim,
                        confidence,
                        ml_pred,
                        f"ความคล้าย {sim*100:.1f}% - ML เดาว่า{ml_guess} (มั่นใจ {conf*100:.0f}%)",
                        p_different=p_different,
                        auto_new=policy.enabled and p_different >= policy.min_proba,
                    )
            except Exception:
                logger.exception("ML inference failed in batch import deduplication")
                fallback_active = True
                system_warnings.append(ML_CRASH_WARNING)
                embedding_match_by_input.clear()
                for i, j, sim in candidates:
                    confidence = float(min(0.95, sim + 0.1))
                    ml_pred = "similar" if sim > 0.8 else "different"
                    embedding_match_by_input[i] = _make_embedding_match(
                        i,
                        j,
                        sim,
                        confidence,
                        ml_pred,
                        f"ความคล้าย {sim*100:.1f}% - {'อาจซ้ำกัน' if ml_pred == 'similar' else 'อาจแตกต่าง'}",
                    )
        else:
            if candidates and not ml_ready:
                load_error = getattr(getattr(ml_system, "model", None), "load_error", None)
                logger.warning(
                    f"นำเข้าตรวจซ้ำใช้ระบบสำรอง (Cosine) ไม่มี ML: {load_error or 'โมเดลยังไม่ได้เทรน'}"
                )
            for i, j, sim in candidates:
                confidence = float(min(0.95, sim + 0.1))
                ml_pred = "similar" if sim > 0.8 else "different"
                embedding_match_by_input[i] = _make_embedding_match(
                    i,
                    j,
                    sim,
                    confidence,
                    ml_pred,
                    f"ความคล้าย {sim*100:.1f}% - {'อาจซ้ำกัน' if ml_pred == 'similar' else 'อาจแตกต่าง'}",
                )

        matches: List[ProductMatchResult] = []
        for i in range(len(input_products)):
            if i in exact_matches:
                j, matched_bc = exact_matches[i]
                stock_item = db_products[j]
                matches.append(
                    ProductMatchResult(
                        id=f"review_{i + 1}",
                        newProduct=input_products[i],
                        oldProduct=stock_item["name_th"],
                        oldProductId=stock_item.get("id"),
                        oldPrice=stock_item.get("price"),
                        oldBarcode=stock_item.get("barcode"),
                        oldCost=stock_item.get("cost"),
                        matchedBy="barcode_exact",
                        similarity=1.0,
                        confidence=1.0,
                        mlPrediction="similar",
                        identityVerdict="duplicate",
                        status="pending",
                        reason=f"ตรงบาร์โค้ด ({matched_bc})",
                    )
                )
            elif i in embedding_match_by_input:
                matches.append(embedding_match_by_input[i])

        return ImportDeduplicationResponse(
            results=annotate_identity(matches, clean=processor.process),
            fallback_active=fallback_active,
            system_warnings=system_warnings,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Import deduplication failed")
        raise HTTPException(status_code=500, detail="Import deduplication failed")


