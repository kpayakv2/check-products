"""วัดว่าตัวกรอง ML ในเส้นทางนำเข้า (/import-dedup) ทิ้งคู่ไปกี่คู่ — อ่านอย่างเดียว ไม่เขียน DB"""
import json, sys, collections
import numpy as np
sys.path.insert(0, '.')
from src.api.dependencies import get_ml_learning_system, get_supabase_client, initialize_embedding_model
from src.api.routers.internal_match import fetch_all_approved_products, is_match_label
from src.services.human_feedback_system import ProductComparison, FeedbackType
from src.core.fresh_implementations import ThaiTextProcessor
from src.core.product_identity import classify_pair

data = json.load(open('.scratch/dedup-evidence-and-ml-filter/data/import_dedup_now.json', encoding='utf-8'))
rows = data['rows']
names = [r['name_th'] for r in rows]
sb = get_supabase_client(); ml = get_ml_learning_system(); emb = initialize_embedding_model()
db = fetch_all_approved_products(sb, "id, name_th, embedding")
db = [p for p in db if p.get('embedding')]
E = np.array([json.loads(p['embedding']) if isinstance(p['embedding'], str) else p['embedding'] for p in db], dtype=np.float32)
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
proc = ThaiTextProcessor()
X = emb.encode([proc.process(n) for n in names]); X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
S = X @ E.T
cands = []
for i in range(len(names)):
    j = int(np.argmax(S[i])); s = float(S[i, j])
    if s >= 0.75: cands.append((i, j, s))
comps = [ProductComparison(id="m", product1=names[i], product2=db[j]['name_th'], product1_cleaned=ml.text_processor.process(names[i]),
         product2_cleaned=ml.text_processor.process(db[j]['name_th']), similarity_score=s, confidence_score=0.8, ml_prediction=FeedbackType.SIMILAR) for i, j, s in cands]
F = ml.model.feature_extractor.extract_features(comps)
pred = ml.model.label_encoder.inverse_transform(ml.model.model.predict(F)); prob = ml.model.model.predict_proba(F)
c = collections.Counter(); dropped = []
for k, (i, j, s) in enumerate(cands):
    conf = float(max(prob[k])); drop = pred[k] == FeedbackType.DIFFERENT.value and conf > 0.6
    band = '>=0.95' if s >= 0.95 else '0.90-0.95' if s >= 0.90 else '0.75-0.90'
    rule = classify_pair(names[i], db[j]['name_th']).name
    c[(band, 'dropped' if drop else 'kept', rule)] += 1
    if drop: dropped.append({'new': names[i], 'stock': db[j]['name_th'], 'score': round(s, 4), 'ml_conf': round(conf, 3), 'rule': rule,
                             'bucket_now': (rows[i]['metadata'] or {}).get('dedup_bucket'), 'status_now': rows[i]['status']})
print('candidates >=0.75:', len(cands))
for k in sorted(c): print(k, c[k])
json.dump(dropped, open('.scratch/dedup-evidence-and-ml-filter/data/import_ml_dropped.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('dropped & rule not DIFFERENT, top by score:')
for d in sorted([d for d in dropped if d['rule'] != 'DIFFERENT'], key=lambda d: -d['score'])[:15]:
    print(f" {d['score']:.3f} conf {d['ml_conf']:.2f} {d['rule']:9} [{d['bucket_now']}] {d['new']} <> {d['stock']}")
