# 06: เทรนโมเดล ML ตรวจซ้ำใหม่ด้วยคะแนนจาก embedding ตัวปัจจุบัน

**Labels:** `ml`, `bug`
**Parent:** [แผนที่](../map.md)
**Blocked by:** — (ควรทำหลังตั๋ว 02 ซึ่งทำให้ป้าย ML ไม่ซ่อนคู่แล้ว)
**Assignee:** —
**Status:** closed (2026-12-06)
**เปิดเมื่อ:** 2026-11-30 (จาก grilling ตั๋ว 02)

## ปัญหา (อ่านจากโค้ด ยังไม่ได้วัด)

`model_cache/feedback_model.joblib` เทรนล่าสุด 2026-10-12 · ตอนเทรนใช้ `similarity_score` ที่เก็บในแถว `similarity_matches` (`ml_feedback_learning.py:448`) ซึ่งคำนวณด้วย embedding ตัวเก่า แต่ตอนใช้งาน (`internal_match.py`) คะแนนคำนวณสดจาก embedding ตัวใหม่ (`minilm-thai-products-v1`, 2026-11-30) ที่ให้คะแนนคู่คนละสินค้าต่ำลง — feature หลักของโมเดลจึงอยู่คนละสเกลระหว่างเทรนกับใช้

## งาน

1. ยืนยันด้วยตัวเลข: คะแนนที่เก็บไว้ vs คะแนนที่คำนวณสดของคู่เดียวกัน ต่างกันแค่ไหน
2. ให้การเทรนคำนวณคะแนนสดด้วย embedding ปัจจุบันแทนการอ่านค่าที่เก็บไว้ (หรือ re-score แถวที่คนตัดสินก่อนเทรน)
3. วัดโมเดลกับคำตอบของคน โดยตั้งเกณฑ์ไว้ก่อนวัด · ถ้าไม่ดีกว่ากฎตัวเลข + คะแนนเปล่าๆ ให้พิจารณาเอาป้าย ML ออก

ห้ามเทรนกับเซิร์ฟเวอร์จริงจากเทสต์ (แก้แล้วในตั๋ว 02)

---

## ปิดตั๋ว (2026-12-06) — ทำตามมติ Swarm (ทางเลือก ค)

1. **ผลวัดจริง (Swarm `.scratch/swarm-dedup/mlmodel/report.md`):**
   - `stored` vs `live v1` ต่างกันเฉลี่ย `-0.0656` (`|Δ| ≥ 0.05` = `42.1%`), แต่ `similarity_score` มี importance เดิมแค่ `0.0838`
   - การเรียงแบบ binary `(ml_prediction == 'different', -similarity)` เดิมดันคู่ซ้ำจริงตกเกินเพดาน `limit=100` ถึง `60%–75%` ทั้งในโมเดลเก่าและโมเดลที่ retrain ใหม่
   - ฝั่ง Import กิ่ง `mlPrediction === 'similar'` ที่ `< 0.80` ช่วยกู้ได้เพียง `0–1/404` รายการ
2. **สิ่งที่แก้ไข:**
   - `src/services/ml_feedback_learning.py`: `_fetch_training_data()` กรองเฉพาะคู่ `NEEDS_JUDGMENT` (`441` แถว) และคำนวณ cosine สดจาก dedup embedding model + `ThaiTextProcessor(remove_all_spaces=False)`
   - `src/api/routers/internal_match.py`: `/scan-internal` เรียง `PairVerdict.DUPLICATE` ขึ้นก่อน แล้วตามด้วย `-similarity` (ML แสดงเป็นป้ายข้อมูลเท่านั้น ไม่ผลักคู่ลงท้ายเพดาน `limit`)
   - `taxonomy-app/utils/price.ts`: ถอดกิ่ง `mlPrediction === 'similar'` ที่ `< 0.80` ออกจาก `classifyDedupBucket`
   - `taxonomy-app/components/data-quality/DeduplicationTab.tsx`, `src/api/models.py`: อัปเดตคำอธิบายและป้าย UI
3. **ผลเทรนโมเดลจริง (`POST /api/v1/learn/retrain`):**
   - `model_cache/feedback_model.joblib` (SHA256: `3DAA960A96F04364F9F3722D503EBDF055B102DDF2D397EAD2DCE7B8032CAB1D`, `602,220` bytes)
   - `total_samples = 441`, `test_accuracy = 91.01%`, `cv_mean_accuracy = 90.03% ± 6.38%`, `average_confidence = 87.93%` (`similarity_score` importance `10.82%`)
