from pydantic import BaseModel, Field, model_validator
from typing import List, Optional, Dict, Any, Literal
from datetime import datetime


class ProductMatchRequest(BaseModel):
    """Single product matching request."""
    query_product: str = Field(..., description="Product name to match")
    reference_products: List[str] = Field(..., description="List of reference products")
    threshold: Optional[float] = Field(0.6, description="Similarity threshold")
    top_k: Optional[int] = Field(10, description="Maximum number of results")
    include_metadata: Optional[bool] = Field(True, description="Include processing metadata")
    include_confidence: Optional[bool] = Field(True, description="Include confidence scores")


class BatchMatchRequest(BaseModel):
    """Batch product matching request."""
    query_products: List[str] = Field(..., description="List of query products")
    reference_products: List[str] = Field(..., description="List of reference products")
    threshold: Optional[float] = Field(0.6, description="Similarity threshold")
    top_k: Optional[int] = Field(10, description="Maximum number of results per query")
    include_metadata: Optional[bool] = Field(True, description="Include processing metadata")
    include_confidence: Optional[bool] = Field(True, description="Include confidence scores")


class MatchResult(BaseModel):
    """Single match result."""
    query_product: str
    matched_product: str
    similarity_score: float
    rank: int
    confidence_score: Optional[float] = None
    confidence_level: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class BatchMatchResponse(BaseModel):
    """Batch matching response."""
    job_id: str
    status: str
    total_queries: int
    processed: int
    matches_found: int
    processing_time: Optional[float] = None
    results: Optional[List[MatchResult]] = None
    performance_report: Optional[Dict[str, Any]] = None


class CleanTextRequest(BaseModel):
    """Batch text cleaning request."""
    texts: List[str] = Field(..., description="List of raw texts to clean")


class CleanTextResult(BaseModel):
    """Single cleaned text result."""
    original: str
    cleaned: str


class CleanTextResponse(BaseModel):
    """Batch cleaning response."""
    results: List[CleanTextResult]
    processing_time: float


class JobStatus(BaseModel):
    """Background job status."""
    job_id: str
    status: str  # pending, processing, completed, failed
    progress: float = 0.0
    message: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    results_url: Optional[str] = None


class SystemHealth(BaseModel):
    """System health check response."""
    status: str
    timestamp: datetime
    version: str
    uptime: float
    components: Dict[str, str]


class APIConfig(BaseModel):
    """API configuration."""
    default_threshold: float = 0.6
    default_top_k: int = 10
    max_batch_size: int = 1000
    max_file_size: int = 50 * 1024 * 1024  # 50MB
    allowed_file_types: List[str] = ["csv", "xlsx", "json"]


class LearnVerifyRequest(BaseModel):
    """Request for auto-learning from verified product."""
    product_name: str = Field(..., description="The verified product name")
    category_id: str = Field(..., description="The confirmed category ID")


class EmbeddingRequest(BaseModel):
    """Single embedding request."""
    text: str = Field(..., description="Text to embed")


class BatchEmbeddingRequest(BaseModel):
    """Batch embedding request."""
    texts: List[str] = Field(..., description="Texts to embed")


class EmbeddingResponse(BaseModel):
    """Embedding response."""
    embedding: List[float]
    dimension: int
    model: str
    processing_time: float


class BatchEmbeddingResponse(BaseModel):
    """Batch embedding response."""
    embeddings: List[List[float]]
    count: int
    dimension: int
    model: str
    processing_time: float


class ScanInternalRequest(BaseModel):
    """Request to scan for internal duplicates."""
    threshold: Optional[float] = Field(0.90, description="Similarity threshold for matching")
    limit: Optional[int] = Field(100, description="Maximum number of duplicate pairs to return")


class InternalDuplicatePair(BaseModel):
    """A pair of internally duplicated products."""
    id_a: str
    name_a: str
    sku_a: str
    category_a: str
    category_id_a: str
    id_b: str
    name_b: str
    sku_b: str
    category_b: str
    category_id_b: str
    similarity: float
    ml_prediction: Optional[str] = None
    confidence: Optional[float] = None
    reason: Optional[str] = None
    agent_verdict: Optional[str] = None
    agent_confidence: Optional[float] = None
    agent_reason: Optional[str] = None
    price_a: Optional[float] = None
    price_b: Optional[float] = None
    cost_a: Optional[float] = None
    cost_b: Optional[float] = None
    barcode_a: Optional[str] = None
    barcode_b: Optional[str] = None
    warnings_a: List[str] = Field(default_factory=list)
    warnings_b: List[str] = Field(default_factory=list)


class ScanInternalResponse(BaseModel):
    """Response containing duplicate pairs found within the database."""
    total_scanned: int
    # ชั้นของคิว (ตั๋ว 02): ถึงเกณฑ์คะแนน → ตัดคู่ที่คน/กฎตัดสินแล้ว → pairs_found → ตัดที่เพดาน → results
    candidates_found: int = 0
    skipped_resolved: int = 0
    # ML เดาว่าคนละชิ้น — ยังอยู่ในคิว แค่ติดป้ายให้คนเห็น (ไม่ซ่อนและไม่ผลักท้ายคิว)
    ml_different_count: int = 0
    agent_duplicate_count: int = 0
    agent_different_count: int = 0
    agent_uncertain_count: int = 0
    pairs_found: int
    results: List[InternalDuplicatePair]
    processing_time: float
    fallback_active: bool = False
    system_warnings: List[str] = Field(default_factory=list)


class ProductMatchResult(BaseModel):
    """Unified file-based product match result."""
    id: str
    new_product: str = Field(..., alias="newProduct")
    old_product: str = Field(..., alias="oldProduct")
    # id จริงของสินค้าในคลังที่จับคู่ได้ — จำเป็นเวลาต้องบันทึกคู่ลง similarity_matches
    # ซึ่งมี FK บังคับทั้งสองฝั่ง (ฟิลด์ `id` ด้านบนเป็นเลขลำดับรีวิว ไม่ใช่ id ของสินค้า)
    old_product_id: Optional[str] = Field(None, alias="oldProductId")
    # ราคาสินค้าฝั่งสต๊อกที่จับคู่ได้ — ให้ frontend เทียบกับราคาของใหม่เพื่อช่วยตัดสินใจ
    old_price: Optional[float] = Field(None, alias="oldPrice")
    old_barcode: Optional[str] = Field(None, alias="oldBarcode")
    old_cost: Optional[float] = Field(None, alias="oldCost")
    matched_by: Literal["barcode_exact", "embedding"] = Field("embedding", alias="matchedBy")
    similarity: float
    confidence: float
    ml_prediction: str = Field("similar", alias="mlPrediction")  # 'similar' or 'different'
    status: str = "pending"
    reason: str
    # คำตัดสินของกฎอ่านตัวเลข (src/core/product_identity): 'different' | 'duplicate' | 'needs_judgment'
    # frontend ใช้ตัดสินว่าสินค้านำเข้าจะถูกทิ้ง ส่งให้คนดู หรือนับเป็นของใหม่ — ไม่ต้องมีกฎซ้ำอีกภาษา
    identity_verdict: Optional[str] = Field(None, alias="identityVerdict")
    # ความน่าจะเป็นที่ ML ให้ว่า "ไม่ซ้ำ" (None เมื่อ ML ไม่ได้ทำงาน)
    ml_different_probability: Optional[float] = Field(None, alias="mlDifferentProbability")
    # ML ได้สิทธิ์และมั่นใจพอจะตัดสิน "ไม่ซ้ำ → ของใหม่" เอง (AutoNewPolicy) — frontend ใช้เฉพาะโซนรีวิว
    # ที่กฎตัวเลขตัดสินไม่ได้ ดู classifyDedupBucket
    ml_auto_new: bool = Field(False, alias="mlAutoNew")

    model_config = {
        "populate_by_name": True,
    }

    @property
    def newProduct(self) -> str:
        return self.new_product

    @property
    def oldProduct(self) -> str:
        return self.old_product

    @property
    def oldProductId(self) -> Optional[str]:
        return self.old_product_id

    @property
    def oldPrice(self) -> Optional[float]:
        return self.old_price

    @property
    def oldBarcode(self) -> Optional[str]:
        return self.old_barcode

    @property
    def oldCost(self) -> Optional[float]:
        return self.old_cost

    @property
    def matchedBy(self) -> str:
        return self.matched_by

    @property
    def mlPrediction(self) -> str:
        return self.ml_prediction

    @property
    def identityVerdict(self) -> Optional[str]:
        return self.identity_verdict

    @identityVerdict.setter
    def identityVerdict(self, value: Optional[str]):
        self.identity_verdict = value


class ImportDeduplicationResponse(BaseModel):
    """ผลตรวจซ้ำตอนนำเข้า — ห่อเหมือน ScanInternalResponse เพื่อให้ wizard รู้ว่าใช้ระบบสำรองแทน ML อยู่หรือไม่"""
    results: List[ProductMatchResult]
    fallback_active: bool = False
    system_warnings: List[str] = Field(default_factory=list)


class ImportDeduplicationRequest(BaseModel):
    """Request schema for batch product deduplication against database."""
    products: List[str] = Field(..., description="List of product names to deduplicate")
    barcodes: Optional[List[Optional[str]]] = Field(
        None,
        description="Optional barcodes aligned with products for exact numeric barcode matching (8-14 digits + alt_barcodes) before embedding",
    )
    threshold: Optional[float] = Field(0.75, description="Similarity threshold")

    @model_validator(mode="after")
    def _validate_barcodes_length(self) -> "ImportDeduplicationRequest":
        if self.barcodes is not None and len(self.barcodes) != len(self.products):
            raise ValueError("barcodes length must match products length")
        return self


class CacheReloadResponse(BaseModel):
    """Response for FastAPI classification cache reload."""
    status: str
    reloaded: Dict[str, Any]
    processing_time: float


class CategoryRetrainResponse(BaseModel):
    """Response from retraining CategoryClassifier.

    `kept_current`: the candidate answered fewer legacy test-split items right, so the live model stays.
    `auto_approve` is the measured right to approve categories without a person (see category_learning).
    """
    status: Literal["success", "kept_current"]
    message: str
    training: Dict[str, Any]
    test_split: Dict[str, Optional[Dict[str, int]]]
    auto_approve: Dict[str, Any]
    processing_time: float



