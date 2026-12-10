"""ขอบบนของอัตราผิด — ใช้ตัดสินว่าเครื่องตัดสินแทนคนได้หรือยัง (ตรวจซ้ำและจัดหมวดใช้ตัวเดียวกัน)"""
from scipy.stats import beta


def upper_error_bound(wrong: int, total: int, confidence: float = 0.95) -> float:
    """ขอบบนแบบ Clopper–Pearson ของอัตราผิด `wrong / total` — ผิด 0 จาก 59 ได้ราว 5%"""
    if total <= wrong:
        return 1.0
    return float(beta.ppf(confidence, wrong + 1, total - wrong))
