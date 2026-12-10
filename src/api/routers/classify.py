from fastapi import APIRouter, HTTPException
import time
import logging
import numpy as np
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field

from src.api.dependencies import (
    app_state,
    get_category_classifier,
    get_supabase_client,
    get_taxonomy_service,
    initialize_embedding_model,
)
from src.api.models import CategoryRetrainResponse
from src.core.fresh_implementations import (
    create_standard_name_cleaner,
    tokenize_thai,
    tokens_contain_phrase,
    tokens_contain_token_seq,
)
from src.core.scoring_logic import calculate_hybrid_score
from src.services.category_learning import CategoryLearningLoop, should_auto_approve
from src.services.category_trainer import count_human_confirmed, train_category_classifier

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/classify", tags=["Classification"])

_KEYWORD_TEXT_PROCESSOR = create_standard_name_cleaner()


# =============================================================================
# Pydantic Models
# =============================================================================

class CategoryRequest(BaseModel):
    """Category classification request."""
    product_name: str = Field(..., description="Product name to classify")
    method: Literal["keyword", "embedding", "logreg", "hybrid"] = Field(
        "hybrid",
        description="Classification method: keyword, embedding, logreg, or hybrid",
    )
    top_k: int = Field(3, description="Number of suggestions to return")


class BatchCategoryRequest(BaseModel):
    """Batch category classification request."""
    products: List[str] = Field(..., description="List of product names")
    method: Literal["keyword", "embedding", "logreg", "hybrid"] = Field(
        "hybrid",
        description="Classification method",
    )
    top_k: int = Field(3, description="Number of suggestions per product")


class CategorySuggestion(BaseModel):
    """Single category suggestion."""
    category_id: str
    category_name: str
    confidence: float
    method: str
    matched_keyword: Optional[str] = None


class CategoryResponse(BaseModel):
    """Category classification response."""
    product_name: str
    category_id: Optional[str] = None
    category_name: Optional[str] = None
    confidence: float = 0.0
    suggestions: List[CategorySuggestion] = []
    # true เมื่อโมเดลพิสูจน์แล้วว่าอนุมัติหมวดเองได้ และคำตอบนี้มั่นใจถึงเกณฑ์ (ดู category_learning)
    auto_approve: bool = False
    processing_time: float


class BatchCategoryResponse(BaseModel):
    """Batch category classification response."""
    total_products: int
    results: List[CategoryResponse]
    processing_time: float


# =============================================================================
# Classification Logic
# =============================================================================

def _classify_keyword_based(
    product_name: str,
    keyword_rules: list,
    category_names: dict,
    top_k: int = 5,
    l1_category_ids: Optional[set] = None,
    canonicalizer=None,
) -> List[Dict]:
    """
    Keyword-based classification.
    วนหา keyword_rules ที่ match ชื่อสินค้า แล้ว score ตาม priority + จำนวน match (bounded)
    """
    # Normalize เบาๆ (รวมสระอำแยก + เคลียร์เครื่องหมาย) แล้วตัดคำก่อนเทียบ
    normalized_name = _KEYWORD_TEXT_PROCESSOR.process(product_name)
    product_tokens = tokenize_thai(normalized_name)
    if canonicalizer is not None:
        product_tokens = canonicalizer.canonicalize_tokens(product_tokens)

    scores: Dict[str, float] = {}
    matched_kw: Dict[str, str] = {}

    for rule in keyword_rules:
        if not rule.get("is_active", True):
            continue

        cat_id = rule.get("category_id")
        if not cat_id:
            continue
        if l1_category_ids and cat_id not in l1_category_ids:
            continue

        priority = rule.get("priority", 5)  # 10=highest priority, 1=lowest
        pretokenized = rule.get("_tokenized_keywords")

        # score per rule = (จำนวน keyword ที่ match + ความเฉพาะเจาะจงของคำ) * priority_scale
        match_count = 0
        best_match = None
        max_kw_len = 0
        if pretokenized is not None:
            for kw, kw_tokens in pretokenized:
                if kw_tokens and tokens_contain_token_seq(product_tokens, kw_tokens):
                    match_count += 1
                    if len(kw) > max_kw_len:
                        max_kw_len = len(kw)
                        best_match = kw
        else:
            for kw in rule.get("keywords") or []:
                if kw and tokens_contain_phrase(product_tokens, kw):
                    match_count += 1
                    if len(kw) > max_kw_len:
                        max_kw_len = len(kw)
                        best_match = kw

        if match_count > 0:
            # คำที่มีความยาว/เฉพาะเจาะจงสูง (เช่น 'ฟองน้ำฉาบปูน') จะได้ค่าน้ำหนักมากกว่าคำเดี่ยวกว้างๆ (เช่น 'ฟองน้ำ')
            specificity = max_kw_len / 5.0
            rule_score = (match_count + specificity) * (max(priority, 1) / 10.0)
            current = scores.get(cat_id, 0.0)
            if rule_score > current:
                scores[cat_id] = rule_score
                matched_kw[cat_id] = best_match or ""

    if not scores:
        return []

    # Bounded normalization (ไม่หาร max_score เพื่อไม่ให้กฎอ่อนๆ พุ่งเป็น 1.0)
    results = []
    for cat_id, raw_score in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]:
        confidence = min(raw_score / 3.0, 1.0)
        results.append({
            "category_id": cat_id,
            "category_name": category_names.get(cat_id, "Unknown"),
            "confidence": round(confidence, 4),
            "method": "keyword",
            "matched_keyword": matched_kw.get(cat_id),
        })

    return results


def _compute_centroid_scores(
    product_emb: np.ndarray,
    category_embeddings: dict,
    l1_category_ids: Optional[set] = None,
) -> Dict[str, float]:
    """Compute cosine similarity against all (optionally L1-only) category centroids."""
    product_norm = np.linalg.norm(product_emb)
    if product_norm == 0:
        return {}
    product_emb_normalized = product_emb / product_norm

    scores: Dict[str, float] = {}
    for cat_id, cat_emb in category_embeddings.items():
        if l1_category_ids and cat_id not in l1_category_ids:
            continue
        cat_norm = np.linalg.norm(cat_emb)
        if cat_norm == 0:
            continue
        cat_emb_normalized = cat_emb / cat_norm
        sim = float(np.dot(product_emb_normalized, cat_emb_normalized))
        scores[cat_id] = max(sim, 0.0)
    return scores


def _classify_embedding_based(
    product_name: str,
    category_embeddings: dict,
    category_names: dict,
    embedding_model,
    top_k: int = 5,
    l1_category_ids: Optional[set] = None,
) -> List[Dict]:
    """
    Embedding-based classification.
    Encode ชื่อสินค้า → 384-dim → cosine similarity กับ category_embeddings
    """
    if not category_embeddings:
        return []

    # Encode product
    try:
        product_emb = embedding_model.encode([product_name])[0]
    except Exception as e:
        logger.error(f"Embedding encode failed: {e}")
        return []

    score_map = _compute_centroid_scores(product_emb, category_embeddings, l1_category_ids=l1_category_ids)
    sorted_scores = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
    results = []
    for cat_id, sim in sorted_scores[:top_k]:
        results.append({
            "category_id": cat_id,
            "category_name": category_names.get(cat_id, "Unknown"),
            "confidence": round(sim, 4),
            "method": "embedding",
            "matched_keyword": None,
        })

    return results


def _compute_ml_scores(
    product_emb: np.ndarray,
    category_embeddings: dict,
    l1_category_ids: Optional[set] = None,
    category_classifier=None,
) -> Dict[str, float]:
    """Compute ML scores using LogReg head (with L1 centroid fallback) or centroids."""
    l1_centroids = {
        cid: emb
        for cid, emb in category_embeddings.items()
        if not l1_category_ids or cid in l1_category_ids
    }
    if category_classifier is not None and getattr(category_classifier, "is_trained", False):
        return category_classifier.predict_proba_map(product_emb, l1_centroids=l1_centroids)
    return _compute_centroid_scores(product_emb, category_embeddings, l1_category_ids=l1_category_ids)


def _classify_logreg_based(
    product_name: str,
    category_embeddings: dict,
    category_names: dict,
    embedding_model,
    top_k: int = 5,
    l1_category_ids: Optional[set] = None,
    category_classifier=None,
) -> List[Dict]:
    """Classification using 384-dim LogReg head (+ L1 centroid cold-start fallback)."""
    try:
        product_emb = embedding_model.encode([product_name])[0]
    except Exception as e:
        logger.error(f"Embedding encode failed in logreg: {e}")
        return []

    score_map = _compute_ml_scores(
        product_emb,
        category_embeddings,
        l1_category_ids=l1_category_ids,
        category_classifier=category_classifier,
    )
    sorted_scores = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
    return [
        {
            "category_id": cat_id,
            "category_name": category_names.get(cat_id, "Unknown"),
            "confidence": round(score, 4),
            "method": "logreg",
            "matched_keyword": None,
        }
        for cat_id, score in sorted_scores[:top_k]
    ]


def _classify_hybrid(
    product_name: str,
    keyword_rules: list,
    category_embeddings: dict,
    category_names: dict,
    embedding_model,
    top_k: int = 3,
    l1_category_ids: Optional[set] = None,
    category_classifier=None,
    canonicalizer=None,
) -> List[Dict]:
    """
    Hybrid classification: Keyword + LogReg/Centroid ML scores over full L1 candidate space.
    """
    kw_results = _classify_keyword_based(
        product_name,
        keyword_rules,
        category_names,
        top_k=max(top_k * 5, 20),
        l1_category_ids=l1_category_ids,
        canonicalizer=canonicalizer,
    )

    ml_scores: Dict[str, float] = {}
    if category_embeddings or (category_classifier is not None and getattr(category_classifier, "is_trained", False)):
        try:
            product_emb = embedding_model.encode([product_name])[0]
            ml_scores = _compute_ml_scores(
                product_emb,
                category_embeddings,
                l1_category_ids=l1_category_ids,
                category_classifier=category_classifier,
            )
        except Exception as e:
            logger.error(f"Embedding encode failed in hybrid: {e}")

    kw_map = {r["category_id"]: r for r in kw_results}
    candidate_ids = set(kw_map.keys()) | set(ml_scores.keys())

    # Compute hybrid score over full L1 space (no top-6 embedding zeroing)
    results = []
    for cid in candidate_ids:
        kw_entry = kw_map.get(cid)
        kw_score = kw_entry["confidence"] if kw_entry else 0.0
        emb_score = ml_scores.get(cid, 0.0)
        hybrid_score = calculate_hybrid_score(kw_score, emb_score, keyword_weight=0.15)
        results.append({
            "category_id": cid,
            "category_name": category_names.get(cid, "Unknown"),
            "confidence": round(hybrid_score, 4),
            "method": "hybrid",
            "matched_keyword": kw_entry.get("matched_keyword") if kw_entry else None,
        })

    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results[:top_k]


def _run_classification(product_name: str, method: str, top_k: int,
                        taxonomy_service, embedding_model, category_classifier=None) -> List[Dict]:
    """Entry point for classification. Loads data lazily if needed."""
    # Ensure taxonomy data is loaded (synonyms before keyword rules so pre-tokenization uses them)
    if not taxonomy_service.category_names:
        taxonomy_service.load_taxonomy_nodes()
    if getattr(taxonomy_service, "synonym_canonicalizer", None) is None:
        taxonomy_service.load_synonyms()
    if not taxonomy_service.keyword_rules:
        taxonomy_service.load_keyword_rules()

    kw_rules = taxonomy_service.keyword_rules
    cat_embs = taxonomy_service.category_embeddings
    cat_names = taxonomy_service.category_names
    l1_ids = getattr(taxonomy_service, "l1_category_ids", None) or None
    canonicalizer = getattr(taxonomy_service, "synonym_canonicalizer", None)

    if method == "keyword":
        return _classify_keyword_based(
            product_name, kw_rules, cat_names, top_k,
            l1_category_ids=l1_ids, canonicalizer=canonicalizer,
        )
    elif method == "embedding":
        return _classify_embedding_based(
            product_name, cat_embs, cat_names, embedding_model, top_k, l1_category_ids=l1_ids,
        )
    elif method == "logreg":
        return _classify_logreg_based(
            product_name, cat_embs, cat_names, embedding_model, top_k,
            l1_category_ids=l1_ids, category_classifier=category_classifier,
        )
    else:  # hybrid (default)
        return _classify_hybrid(
            product_name, kw_rules, cat_embs, cat_names, embedding_model, top_k,
            l1_category_ids=l1_ids, category_classifier=category_classifier, canonicalizer=canonicalizer,
        )


# =============================================================================
# Endpoints
# =============================================================================

@router.post("/category", response_model=CategoryResponse)
async def classify_category(request: CategoryRequest):
    """
    Classify a product into a taxonomy category.

    Methods:
    - keyword : Keyword matching only (fast, rule-based)
    - embedding: Vector similarity only (semantic)
    - hybrid  : Keyword 60% + Embedding 40% (default, most accurate)
    """
    start_time = time.time()
    try:
        taxonomy_service = get_taxonomy_service()
        if not taxonomy_service:
            raise HTTPException(status_code=503, detail="TaxonomyService unavailable — Supabase not connected")

        embedding_model = initialize_embedding_model()
        category_classifier = get_category_classifier()

        suggestions_raw = _run_classification(
            product_name=request.product_name,
            method=request.method,
            top_k=request.top_k,
            taxonomy_service=taxonomy_service,
            embedding_model=embedding_model,
            category_classifier=category_classifier,
        )

        suggestions = [CategorySuggestion(**s) for s in suggestions_raw]

        top = suggestions[0] if suggestions else None

        return CategoryResponse(
            product_name=request.product_name,
            category_id=top.category_id if top else None,
            category_name=top.category_name if top else None,
            confidence=top.confidence if top else 0.0,
            suggestions=suggestions,
            auto_approve=bool(top) and should_auto_approve(category_classifier, top.confidence, request.method),
            processing_time=round(time.time() - start_time, 3),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Category classification failed")
        raise HTTPException(status_code=500, detail="Classification failed")


@router.post("/batch", response_model=BatchCategoryResponse)
async def classify_batch(request: BatchCategoryRequest):
    """Classify multiple products in batch."""
    start_time = time.time()
    try:
        taxonomy_service = get_taxonomy_service()
        if not taxonomy_service:
            raise HTTPException(status_code=503, detail="TaxonomyService unavailable")

        embedding_model = initialize_embedding_model()
        category_classifier = get_category_classifier()

        # Pre-load taxonomy once for the whole batch
        if not taxonomy_service.category_names:
            taxonomy_service.load_taxonomy_nodes()
        if getattr(taxonomy_service, "synonym_canonicalizer", None) is None:
            taxonomy_service.load_synonyms()
        if not taxonomy_service.keyword_rules:
            taxonomy_service.load_keyword_rules()

        results = []
        for product_name in request.products:
            t0 = time.time()
            suggestions_raw = _run_classification(
                product_name=product_name,
                method=request.method,
                top_k=request.top_k,
                taxonomy_service=taxonomy_service,
                embedding_model=embedding_model,
                category_classifier=category_classifier,
            )
            suggestions = [CategorySuggestion(**s) for s in suggestions_raw]
            top = suggestions[0] if suggestions else None

            results.append(CategoryResponse(
                product_name=product_name,
                category_id=top.category_id if top else None,
                category_name=top.category_name if top else None,
                confidence=top.confidence if top else 0.0,
                suggestions=suggestions,
                auto_approve=bool(top) and should_auto_approve(category_classifier, top.confidence, request.method),
                processing_time=round(time.time() - t0, 3),
            ))

        return BatchCategoryResponse(
            total_products=len(request.products),
            results=results,
            processing_time=round(time.time() - start_time, 3),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Batch classification failed")
        raise HTTPException(status_code=500, detail="Batch classification failed")


def category_learning_loop(supabase_client) -> CategoryLearningLoop:
    """ประกอบวงเรียนรู้จัดหมวดเข้ากับเส้นทางจัดหมวดจริง — ใช้ทั้งปุ่ม retrain และรอบอัตโนมัติ"""
    taxonomy_service = get_taxonomy_service()
    embedding_model = initialize_embedding_model()

    def classify_with(product_name: str, classifier) -> tuple:
        top = _run_classification(product_name, "hybrid", 1, taxonomy_service, embedding_model, classifier)
        return (top[0]["category_name"], top[0]["confidence"]) if top else (None, 0.0)

    def set_current(classifier) -> None:
        app_state["category_classifier"] = classifier

    return CategoryLearningLoop(
        train=lambda: train_category_classifier(supabase_client, embedding_model),
        classify_with=classify_with,
        get_current=get_category_classifier,
        set_current=set_current,
        count_human_confirmed=lambda: count_human_confirmed(supabase_client),
    )


def retrain_category_if_due() -> Optional[Dict[str, Any]]:
    """รอบอัตโนมัติ (api_server): เทรนใหม่เมื่อคนยืนยันหมวดครบ CATEGORY_RETRAIN_EVERY ตัว"""
    supabase_client = get_supabase_client()
    if not supabase_client:
        return None
    return category_learning_loop(supabase_client).retrain_if_due()


@router.post("/retrain", response_model=CategoryRetrainResponse)
def retrain_category_classifier():
    """Retrain the LogReg head; it replaces the live one only if top-1 on the legacy test split does not drop."""
    start_time = time.time()
    try:
        supabase_client = get_supabase_client()
        if not supabase_client:
            raise HTTPException(status_code=503, detail="Supabase unavailable")

        result = category_learning_loop(supabase_client).retrain()

        taxonomy_service = get_taxonomy_service()
        if taxonomy_service:
            taxonomy_service.load_taxonomy_nodes()

        kept = result["status"] == "kept_current"
        return CategoryRetrainResponse(
            status=result["status"],
            message=("Candidate scored lower on the test split; the current model stays"
                     if kept else "Category classifier retrained successfully"),
            training=result["training"],
            test_split=result["test_split"],
            auto_approve=result["auto_approve"],
            processing_time=round(time.time() - start_time, 3),
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Category classifier retraining failed")
        raise HTTPException(status_code=500, detail="Category classifier retraining failed")
