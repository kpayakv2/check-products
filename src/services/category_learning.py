"""วงเรียนรู้จัดหมวด: เครื่องอนุมัติหมวดเองเมื่อพิสูจน์ได้ และเทรนใหม่จากหมวดที่คนยืนยัน

มติเจ้าของ 2026-12-10:
- อนุมัติเองเมื่อมั่นใจ ≥ 0.7 และขอบบน 95% ของอัตราผิด (วัดบน test split ของข้อมูลเก่า) ≤ 5%
- เทรนใหม่อัตโนมัติทุก 50 ตัวที่คนยืนยันหมวด โมเดลใหม่ใช้ได้เมื่อ top-1 บน test split ไม่ลดลง (กฎข้อ 6)

ข้อมูลเทรนเพิ่มคือสินค้านำเข้าที่คนยืนยันเท่านั้น ตัวที่เครื่องอนุมัติเอง (`category_decided_by: ml_auto`)
ไม่ถูกนำมาเรียน ไม่งั้นเครื่องจะเรียนจากคำตอบของตัวเอง
"""
from __future__ import annotations

import json
import logging
import shutil
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.core.category_classifier import CategoryClassifier
from src.utils.error_bound import upper_error_bound

logger = logging.getLogger(__name__)

AUTO_APPROVE_MIN_CONFIDENCE = 0.7
AUTO_APPROVE_MAX_ERROR = 0.05
CATEGORY_RETRAIN_EVERY = 50
# ความมั่นใจที่วัดไว้มาจากเส้นทาง hybrid เท่านั้น วิธีอื่นให้คะแนนคนละสเกล
MEASURED_METHOD = "hybrid"

# ปุ่ม retrain กับรอบอัตโนมัติอยู่ในโปรเซสเดียวกัน ห้ามเทรนพร้อมกัน
_RETRAIN_LOCK = threading.Lock()


@dataclass(frozen=True)
class AutoApprovePolicy:
    min_confidence: float
    items: int
    wrong: int
    upper_bound: float
    enabled: bool

    @classmethod
    def off(cls) -> "AutoApprovePolicy":
        return cls(min_confidence=AUTO_APPROVE_MIN_CONFIDENCE, items=0, wrong=0, upper_bound=1.0, enabled=False)


def measure_auto_approve(picks: Iterable[Tuple[float, bool]]) -> AutoApprovePolicy:
    """`picks` = (ความมั่นใจ, ตอบถูกไหม) ของทุกรายการใน test split"""
    confident = [correct for confidence, correct in picks if confidence >= AUTO_APPROVE_MIN_CONFIDENCE]
    wrong = sum(not correct for correct in confident)
    upper = upper_error_bound(wrong, len(confident))
    return AutoApprovePolicy(
        min_confidence=AUTO_APPROVE_MIN_CONFIDENCE,
        items=len(confident),
        wrong=wrong,
        upper_bound=round(upper, 4),
        enabled=bool(confident) and upper <= AUTO_APPROVE_MAX_ERROR,
    )


def auto_approve_policy(classifier: Any) -> AutoApprovePolicy:
    """สิทธิ์ที่วัดไว้ตอนเทรน — โมเดลที่ไม่มีค่านี้ (เทรนก่อนมีวงเรียนรู้) ถือว่าปิด"""
    saved = (getattr(classifier, "metadata", None) or {}).get("auto_approve")
    return AutoApprovePolicy(**saved) if saved else AutoApprovePolicy.off()


def should_auto_approve(classifier: Any, confidence: float, method: str) -> bool:
    policy = auto_approve_policy(classifier)
    return method == MEASURED_METHOD and policy.enabled and confidence >= policy.min_confidence


def human_confirmed_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """สินค้าที่คนยืนยันหมวด — ไม่รวมของเก่า (อยู่ในไฟล์ legacy แล้ว) และตัวที่เครื่องอนุมัติเอง"""
    confirmed = []
    for row in rows:
        metadata = row.get("metadata") or {}
        if row.get("status") != "approved" or not row.get("category_id"):
            continue
        if metadata.get("source") == "legacy_labelled" or metadata.get("category_decided_by") == "ml_auto":
            continue
        confirmed.append(row)
    return confirmed


@dataclass(frozen=True)
class TestSplitScore:
    total: int
    top1_correct: int
    picks: Tuple[Tuple[float, bool], ...]

    def summary(self) -> Dict[str, int]:
        return {"top1_correct": self.top1_correct, "total": self.total}


ClassifyTop1 = Callable[[str, Optional[CategoryClassifier]], Tuple[Optional[str], float]]


def score_on_test_split(
    classify_with: ClassifyTop1, model: Optional[CategoryClassifier], test_products: Sequence[Any]
) -> TestSplitScore:
    picks = []
    for product in test_products:
        category_name, confidence = classify_with(product.name, model)
        picks.append((confidence, category_name == product.sub_category))
    return TestSplitScore(total=len(picks), top1_correct=sum(ok for _, ok in picks), picks=tuple(picks))


def _legacy_test_split() -> list:
    from src.utils.legacy_dataset import load_legacy_products, stratified_split

    return stratified_split(load_legacy_products())[1]


class CategoryLearningLoop:
    def __init__(
        self,
        *,
        train: Callable[[], Tuple[CategoryClassifier, Dict[str, Any]]],
        classify_with: ClassifyTop1,
        get_current: Callable[[], Optional[CategoryClassifier]],
        set_current: Callable[[CategoryClassifier], None],
        count_human_confirmed: Callable[[], int],
        test_products: Optional[Sequence[Any]] = None,
        model_path: Optional[Path | str] = None,
    ):
        self.train = train
        self.classify_with = classify_with
        self.get_current = get_current
        self.set_current = set_current
        self.count_human_confirmed = count_human_confirmed
        self._test_products = test_products
        self.model_path = Path(model_path or CategoryClassifier.DEFAULT_MODEL_PATH)

    @property
    def test_products(self) -> Sequence[Any]:
        if self._test_products is None:
            self._test_products = _legacy_test_split()
        return self._test_products

    def retrain(self) -> Dict[str, Any]:
        with _RETRAIN_LOCK:
            return self._retrain_locked()

    def _retrain_locked(self) -> Dict[str, Any]:
        current = self.get_current()
        candidate, training = self.train()
        current_score = score_on_test_split(self.classify_with, current, self.test_products)
        candidate_score = score_on_test_split(self.classify_with, candidate, self.test_products)
        test_split = {"current": current_score.summary(), "candidate": candidate_score.summary()}

        accepted = current is None or candidate_score.top1_correct >= current_score.top1_correct
        model, score = (candidate, candidate_score) if accepted else (current, current_score)
        policy = measure_auto_approve(score.picks)
        model.metadata["auto_approve"] = asdict(policy)
        model.metadata["test_split"] = score.summary()

        if accepted and self.model_path.exists():
            shutil.copy2(self.model_path, self.model_path.with_name(self.model_path.name + ".bak"))
        model.save(self.model_path)
        self.set_current(model)

        logger.info("Category retrain %s: test split %s, auto_approve %s",
                    "accepted" if accepted else "kept current", test_split, policy)
        return {
            "status": "success" if accepted else "kept_current",
            "training": training,
            "test_split": test_split,
            "auto_approve": asdict(policy),
        }

    @property
    def _state_path(self) -> Path:
        return self.model_path.with_name(self.model_path.name + ".state.json")

    def read_state(self) -> Optional[int]:
        try:
            return json.loads(self._state_path.read_text(encoding="utf-8"))["human_confirmed_at_last_retrain"]
        except (OSError, ValueError, KeyError):
            return None

    def _write_state(self, count: int) -> None:
        self._state_path.write_text(json.dumps({"human_confirmed_at_last_retrain": count}), encoding="utf-8")

    def retrain_if_due(self, every: int = CATEGORY_RETRAIN_EVERY) -> Optional[Dict[str, Any]]:
        confirmed = self.count_human_confirmed()
        last = self.read_state()
        if last is None:
            self._write_state(confirmed)
            return None
        if confirmed - last < every:
            return None
        result = self.retrain()
        self._write_state(confirmed)
        return result
