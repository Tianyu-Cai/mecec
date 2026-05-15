from bert_score import score
import json

pred=json.load(open('output/result/val_pred_qwen3.5_122b.json',encoding='utf-8'))
gold=json.load(open('data/MECEC/processed/val.json',encoding='utf-8'))
# build dicts by id
pred_map={p['id']:p.get('gpt_label','') or p.get('prediction','') for p in pred}
gold_map={g['id']:g.get('gpt_label','') for g in gold}
ids=list(set(pred_map.keys()) & set(gold_map.keys()))[:100]
if not ids:
    print('no overlap')
    raise SystemExit(1)
cands=[pred_map[i] for i in ids]
refs=[gold_map[i] for i in ids]
print('sample size', len(ids))
for rescale in (False, True):
    P,R,F=score(cands, refs, lang='en', rescale_with_baseline=rescale, verbose=False, batch_size=16)
    print('rescale', rescale, 'mean f1', float(F.mean().item()))
