import time
import uuid
import os
import logging
from typing import Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)

# Import our Phase 4 pipeline
from src.core.fresh_architecture import ProductSimilarityPipeline
from src.core.fresh_implementations import ComponentFactory
from src.main import Phase4Config

# Import embedding model
from src.core.advanced_models import SentenceTransformerModel

# Import API config
from src.api.models import APIConfig

try:
    from supabase import create_client, Client
except ImportError:
    print("WARNING: Supabase not installed. Category classification will be unavailable.")
    Client = None

# Global state management
app_state = {
    "start_time": time.time(),
    "jobs": {},  # job_id -> JobStatus
    "config": APIConfig(),
    "pipeline": None,  # Lazy initialization
    "embedding_model": None,  # Lazy initialization for embeddings (classification)
    "dedup_embedding_model": None,  # Lazy initialization for deduplication embeddings
    "taxonomy_service": None,
    "category_classifier": None,
    "supabase_client": None,
    "ml_learning_system": None,
}

def initialize_pipeline():
    """Initialize the product similarity pipeline."""
    if app_state["pipeline"] is None:
        print("[PIPELINE] Initializing Phase 4 pipeline...")
        
        # Create configuration
        config = Phase4Config()
        config.model_name = "tfidf"
        config.similarity_method = "cosine"
        config.enable_performance_tracking = True
        config.include_metadata = True
        config.include_confidence_scores = True
        
        # Create components
        data_source = ComponentFactory.create_data_source("csv")
        data_sink = ComponentFactory.create_data_sink("csv")
        text_processor = ComponentFactory.create_text_processor("thai", remove_all_spaces=True)
        embedding_model = ComponentFactory.create_embedding_model("tfidf")
        similarity_calculator = ComponentFactory.create_similarity_calculator("cosine")
        
        # Create matcher
        from src.core.fresh_architecture import ProductMatcher
        matcher = ProductMatcher(
            embedding_model=embedding_model,
            similarity_calculator=similarity_calculator,
            text_processor=text_processor,
            config=config
        )
        
        # Create pipeline
        pipeline = ProductSimilarityPipeline(
            data_source=data_source,
            data_sink=data_sink,
            product_matcher=matcher
        )
        
        app_state["pipeline"] = pipeline
        print("[PIPELINE] Pipeline initialized successfully!")
    
    return app_state["pipeline"]


def get_supabase_client() -> Optional[Client]:
    """Initialize and return the Supabase Client."""
    if "supabase_client" not in app_state or app_state["supabase_client"] is None:
        try:
            # โหลด .env.local ถ้ายังไม่ได้โหลด
            try:
                from dotenv import load_dotenv
                from pathlib import Path
                env_path = Path(__file__).parent.parent.parent / "taxonomy-app/.env.local"
                if env_path.exists():
                    load_dotenv(env_path, override=False)
            except ImportError:
                pass

            # ลำดับความสำคัญ: SUPABASE_URL (absolute) > NEXT_PUBLIC_SUPABASE_URL
            url = os.environ.get("SUPABASE_URL") or os.environ.get("NEXT_PUBLIC_SUPABASE_URL")
            key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("NEXT_PUBLIC_SUPABASE_ANON_KEY")

            # ถ้า URL เป็น relative path ให้ใช้ local URL แทน
            if url and not url.startswith("http"):
                url = "http://127.0.0.1:54331"
                logger.warning(f"⚠️ SUPABASE_URL เป็น relative path ใช้ fallback: {url}")

            if not url or not key:
                logger.warning("⚠️ Supabase credentials missing.")
                return None

            app_state["supabase_client"] = create_client(url, key)
            logger.info(f"✅ Supabase connected: {url}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Supabase: {e}", exc_info=True)
            return None

    return app_state["supabase_client"]

def get_taxonomy_service() -> Optional[Any]:
    """Initialize and return the TaxonomyService."""
    if "taxonomy_service" not in app_state or app_state["taxonomy_service"] is None:
        try:
            supabase = get_supabase_client()
            if not supabase:
                return None
                
            from src.services.taxonomy_service import TaxonomyService
            app_state["taxonomy_service"] = TaxonomyService(supabase)
            logger.info("✅ TaxonomyService initialized!")
        except Exception as e:
            logger.error(f"❌ Failed to initialize TaxonomyService: {e}", exc_info=True)
            return None
            
    return app_state["taxonomy_service"]

def get_ml_learning_system() -> Optional[Any]:
    """Initialize and return the ContinuousLearningSystem."""
    if "ml_learning_system" not in app_state or app_state["ml_learning_system"] is None:
        try:
            supabase = get_supabase_client()
            if not supabase:
                logger.warning("⚠️ Cannot initialize ContinuousLearningSystem: Supabase client is None")
                return None
            from src.services.ml_feedback_learning import ContinuousLearningSystem
            app_state["ml_learning_system"] = ContinuousLearningSystem(supabase)
            logger.info("✅ ContinuousLearningSystem initialized!")
        except Exception as e:
            logger.error(f"❌ Failed to initialize ContinuousLearningSystem: {e}", exc_info=True)
            return None
    return app_state["ml_learning_system"]


def create_job_id() -> str:
    """Create a unique job ID."""
    return str(uuid.uuid4())


DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_DEDUP_EMBEDDING_MODEL = DEFAULT_EMBEDDING_MODEL
EXPECTED_EMBEDDING_DIM = 384


def _resolve_model_from_env(env_var: str, default_name: str) -> str:
    """Resolve an embedding model name or local directory from an env var."""
    try:
        from dotenv import load_dotenv

        env_path = Path(__file__).resolve().parents[2] / "taxonomy-app" / ".env.local"
        if env_path.exists():
            load_dotenv(env_path, override=False)
    except ImportError:
        pass

    configured = os.environ.get(env_var, "").strip()
    if not configured:
        return default_name

    candidate = Path(configured)
    if not candidate.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / candidate
    if not candidate.exists():
        raise FileNotFoundError(
            f"{env_var} does not exist: {candidate}"
        )
    return str(candidate)


def resolve_embedding_model_name() -> str:
    """Resolve the active embedding model name or local fine-tuned directory.

    Reads `EMBEDDING_MODEL_PATH` from the environment (loading `taxonomy-app/.env.local`
    when available). Relative paths are resolved against the repository root. Missing
    explicit paths raise `FileNotFoundError` instead of silently falling back.
    """
    return _resolve_model_from_env("EMBEDDING_MODEL_PATH", DEFAULT_EMBEDDING_MODEL)


def resolve_dedup_embedding_model_name() -> str:
    """Resolve the embedding model used for product deduplication.

    Reads `DEDUP_EMBEDDING_MODEL_PATH` from the environment (defaulting to
    `paraphrase-multilingual-MiniLM-L12-v2` so classification fine-tuning never
    distorts dedup similarity scores). Relative paths are resolved against the
    repository root and missing explicit paths raise `FileNotFoundError`.
    """
    return _resolve_model_from_env("DEDUP_EMBEDDING_MODEL_PATH", DEFAULT_DEDUP_EMBEDDING_MODEL)


def _load_checked_embedding_model(model_name: str, label: str):
    """Instantiate a SentenceTransformerModel and verify its 384-dim output."""
    print(f"[MODEL] Loading {label} Sentence Transformer model ({EXPECTED_EMBEDDING_DIM}-dim): {model_name}")
    try:
        model = SentenceTransformerModel(model_name=model_name)
        dim = model.get_dimension()
        if dim != EXPECTED_EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EXPECTED_EMBEDDING_DIM}-dim embedding model, got {dim}"
            )
        print(f"[MODEL] {label} model loaded! Dimension: {dim}")
        return model
    except Exception as e:
        print(f"[MODEL] Failed to load {label} model: {e}")
        raise


def initialize_embedding_model():
    """Initialize the 384-dim sentence transformer model."""
    if app_state["embedding_model"] is None:
        model_name = resolve_embedding_model_name()
        app_state["embedding_model"] = _load_checked_embedding_model(model_name, "classification")

    return app_state["embedding_model"]


def initialize_dedup_embedding_model():
    """Initialize the 384-dim sentence transformer model used for deduplication."""
    if app_state["dedup_embedding_model"] is None:
        model_name = resolve_dedup_embedding_model_name()
        if app_state["embedding_model"] is not None and model_name == resolve_embedding_model_name():
            app_state["dedup_embedding_model"] = app_state["embedding_model"]
        else:
            app_state["dedup_embedding_model"] = _load_checked_embedding_model(model_name, "dedup")

    return app_state["dedup_embedding_model"]


def get_category_classifier(reload: bool = False):
    """Load the persisted 384-dim CategoryClassifier if available (None if missing)."""
    from src.core.category_classifier import CategoryClassifier

    if reload or app_state.get("category_classifier") is None:
        model_path = CategoryClassifier.DEFAULT_MODEL_PATH
        if model_path.exists():
            try:
                app_state["category_classifier"] = CategoryClassifier.load(model_path)
                logger.info(f"✅ CategoryClassifier loaded from {model_path}")
            except Exception as e:
                logger.warning(f"⚠️ Failed to load CategoryClassifier from {model_path}: {e}")
                app_state["category_classifier"] = None
        else:
            app_state["category_classifier"] = None

    return app_state.get("category_classifier")


def reload_classification_caches() -> dict:
    """Reload taxonomy nodes, synonyms, pre-tokenized keyword rules, and LogReg head."""
    taxonomy_service = get_taxonomy_service()
    nodes_ok = False
    synonyms_ok = False
    rules_ok = False

    if taxonomy_service:
        nodes_ok = taxonomy_service.load_taxonomy_nodes()
        synonyms_ok = taxonomy_service.load_synonyms()
        rules_ok = taxonomy_service.load_keyword_rules()

    classifier = get_category_classifier(reload=True)
    return {
        "taxonomy_loaded": nodes_ok,
        "categories": len(taxonomy_service.category_names) if taxonomy_service else 0,
        "l1_categories": len(getattr(taxonomy_service, "l1_category_ids", ())) if taxonomy_service else 0,
        "synonyms_loaded": synonyms_ok,
        "synonym_mappings": len(taxonomy_service.synonym_canonicalizer.mapping)
        if (taxonomy_service and taxonomy_service.synonym_canonicalizer)
        else 0,
        "keyword_rules_loaded": rules_ok,
        "keyword_rules": len(taxonomy_service.keyword_rules) if taxonomy_service else 0,
        "logreg_loaded": bool(classifier and classifier.is_trained),
        "logreg_classes": int(classifier.metadata.get("n_classes", 0))
        if (classifier and classifier.is_trained)
        else 0,
    }
