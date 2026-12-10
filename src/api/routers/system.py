from fastapi import APIRouter, HTTPException
import time
import logging
from datetime import datetime
from pathlib import Path

from src.api.models import (
    SystemHealth,
    CleanTextRequest,
    CleanTextResponse,
    CleanTextResult,
    CacheReloadResponse,
)
from src.api.dependencies import app_state, reload_classification_caches
from src.core.fresh_implementations import create_import_name_cleaner

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["System"])
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent

@router.get("/health", response_model=SystemHealth)
async def health_check():
    """System health check."""
    uptime = time.time() - app_state["start_time"]

    # โมเดล ML ตรวจซ้ำโหลดตอนใช้ครั้งแรก ถ้าไฟล์ใช้ไม่ได้ต้องบอกเหตุผล ไม่ใช่ปล่อยให้ตกทางสำรองเงียบ
    ml_system = app_state.get("ml_learning_system")
    if ml_system is None:
        ml_dedup = "not_loaded"
    elif ml_system.model.is_trained:
        ml_dedup = "operational"
    else:
        ml_dedup = f"untrained: {getattr(ml_system.model, 'load_error', None) or 'ยังไม่ได้เทรน'}"
    
    return SystemHealth(
        status="healthy",
        timestamp=datetime.now(),
        version="5.0.0",
        uptime=uptime,
        components={
            "embedding_model": "operational" if app_state.get("embedding_model") else "initializing",
            "dedup_embedding_model": "operational" if app_state.get("dedup_embedding_model") else "initializing",
            "taxonomy_service": "operational" if app_state.get("taxonomy_service") else "initializing",
            "category_classifier": "operational" if app_state.get("category_classifier") else "fallback_centroid",
            "ml_dedup_model": ml_dedup,
        }
    )

@router.post("/cache/reload", response_model=CacheReloadResponse)
def reload_caches():
    """Reload in-memory taxonomy nodes, verified synonyms, keyword rules, and LogReg head."""
    start_time = time.time()
    try:
        reloaded = reload_classification_caches()
        return CacheReloadResponse(
            status="success",
            reloaded=reloaded,
            processing_time=round(time.time() - start_time, 3),
        )
    except Exception:
        logger.exception("Cache reload failed")
        raise HTTPException(status_code=500, detail="Cache reload failed")

@router.post("/clean", response_model=CleanTextResponse)
def clean_texts(request: CleanTextRequest):
    """
    Clean and normalize Thai product names.
    Used for Step 2 of the import wizard.
    """
    try:
        start_time = time.time()
        # ต้องเป็นตัวเดียวกับที่ /import-dedup ใช้ล้างทั้งสองฝั่ง — ดู create_import_name_cleaner
        processor = create_import_name_cleaner()
        
        results = []
        for text in request.texts:
            cleaned = processor.process(text)
            results.append(CleanTextResult(
                original=text,
                cleaned=cleaned
            ))
            
        processing_time = time.time() - start_time
        
        return CleanTextResponse(
            results=results,
            processing_time=round(processing_time, 3)
        )
    except Exception as e:
        logger.exception("Text cleaning failed")
        raise HTTPException(status_code=500, detail="Text cleaning failed")
