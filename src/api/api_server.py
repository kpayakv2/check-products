#!/usr/bin/env python3
"""
Phase 5: FastAPI Backend for Product Similarity API
==================================================

Production-ready REST API with real-time capabilities.
"""

import asyncio
import os
import sys

# Reconfigure stdout/stderr to replace characters that cannot be encoded in the local terminal's codepage (e.g. cp874/cp1252)
# This prevents UnicodeEncodeError crashes when printing emojis or special characters on Windows command prompts.
try:
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
except AttributeError:
    pass

from pathlib import Path
import logging
from dotenv import load_dotenv

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Load environment variables robustly
env_path = BASE_DIR / "taxonomy-app" / ".env.local"
load_dotenv(dotenv_path=str(env_path))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.dependencies import (
    get_ml_learning_system,
    initialize_dedup_embedding_model,
    initialize_embedding_model,
)
from src.api.routers import embed, system, learn, internal_match, classify, import_parse
from src.api.routers.classify import retrain_category_if_due


# =============================================================================
# FastAPI Application Setup
# =============================================================================

app = FastAPI(
    title="Product Similarity API",
    description="Advanced product matching API with AI-powered similarity detection",
    version="5.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for web interface
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# API Endpoints & Routers
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    print("[PHAYAK] Starting Product Similarity API v5.0.0")
    initialize_embedding_model()
    initialize_dedup_embedding_model()
    
    # Create necessary directories
    os.makedirs(BASE_DIR / "results", exist_ok=True)
    os.makedirs(BASE_DIR / "uploads", exist_ok=True)

    asyncio.create_task(_auto_retrain_loop())


AUTO_RETRAIN_CHECK_SECONDS = 600


async def _auto_retrain_loop():
    """ทุก 10 นาที: เทรนใหม่เมื่อคนตัดสินครบ — ตรวจซ้ำทุก 20 คู่ (retrain_if_due), จัดหมวดทุก 50 ตัว
    (retrain_category_if_due) · งานหนักรันนอก event loop"""
    while True:
        await asyncio.sleep(AUTO_RETRAIN_CHECK_SECONDS)
        try:
            ml_system = get_ml_learning_system()
            if ml_system is not None:
                await asyncio.to_thread(ml_system.retrain_if_due)
        except Exception:
            logger.exception("เช็กเทรน ML ตรวจซ้ำอัตโนมัติไม่สำเร็จ จะลองใหม่รอบหน้า")
        try:
            await asyncio.to_thread(retrain_category_if_due)
        except Exception:
            logger.exception("เช็กเทรนตัวจัดหมวดอัตโนมัติไม่สำเร็จ จะลองใหม่รอบหน้า")


@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "name": "Product Similarity API",
        "version": "5.0.0",
        "status": "operational",
        "endpoints": {
            "health": "/api/v1/health",
            "clean": "/api/v1/clean",
            "classify": "/api/classify/category",
            "classify_batch": "/api/classify/batch",
            "embeddings": "/api/embed",
            "batch_embeddings": "/api/embed/batch",
            "scan_internal": "/api/v1/match/scan-internal",
            "scan_status": "/api/v1/match/scan-internal/status/{task_id}",
            "import_dedup": "/api/v1/match/import-dedup",
            "import_parse": "/api/v1/import/parse-spreadsheet",
            "learn_verify": "/api/v1/learn/verify",
            "learn_status": "/api/v1/learn/status",
            "learn_retrain": "/api/v1/learn/retrain",
            "learn_history": "/api/v1/learn/history",
            "docs": "/docs"
        }
    }


# Include Routers
app.include_router(system.router)
app.include_router(embed.router)
app.include_router(learn.router)
app.include_router(internal_match.router)
app.include_router(classify.router)
app.include_router(import_parse.router)


if __name__ == "__main__":
    import uvicorn
    
    print("[PHAYAK] Starting Product Similarity API Server (Local Provider Mode)...")
    print("[DOCS] API Documentation: http://127.0.0.1:8000/docs")
    print("[HEALTH] Health Check: http://127.0.0.1:8000/api/v1/health")
    
    uvicorn.run(
        "src.api.api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
