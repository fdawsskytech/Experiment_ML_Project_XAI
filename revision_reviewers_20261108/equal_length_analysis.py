"""Post hoc equal-length sensitivity analysis using saved explanations and masks."""
import json, math, csv
from pathlib import Path
import numpy as np
from audit_experiment import metrics
P=Path(__file__).parent
details=json.loads((P/'explanations.json').read_text())
old=json.loads((P/'predictions.json').read_text())
truth={(r['model'],r['test_id'],r['u'],r['round']):r['truth'] for r in old}
methods=['LIME','Parzen','Greedy','Random'];rows=[];lengths={}
for model,docs in details.items():
    lengths[model]=[]
    for doc in docs:
        sets={'LIME':doc['lime_runs'][0],'Parzen':doc['parzen'],'Greedy':doc['greedy'],'Random':doc['random']}
        s=min(10,*[len(v) for v in sets.values()]);lengths[model].append(s)
        for u in [.05,.1,.25,.5]:
            m=int(u*2000)
            null_hit=1-math.comb(2000-s,m)/math.comb(2000,m)
            for rep in range(10):
                mask=set(np.random.RandomState(1000+rep).permutation(2000)[:m])
                for method,values in sets.items():
                    chosen=[int(v[0]) for v in values[:s]]
                    assert len(set(chosen))==s
                    rows.append(dict(model=model,test_id=doc['test_id'],u=u,round=rep,method=method,length=s,
                        truth=truth[model,doc['test_id'],u,rep],flag=int(bool(set(chosen)&mask)),null_hit=null_hit))
out=[]
for model in details:
    for u in [.05,.1,.25,.5]:
        for method in methods:
            rr=[r for r in rows if r['model']==model and r['u']==u and r['method']==method]
            out.append(dict(model=model,u=u,method=method,mean_length=float(np.mean(lengths[model])),
                min_length=min(lengths[model]),max_length=max(lengths[model]),
                null_hit=float(np.mean([r['null_hit'] for r in rr])),**metrics([r['truth'] for r in rr],[r['flag'] for r in rr])))
assert len(rows)==38400
for model in details:
    for u in [.05,.1,.25,.5]:
        vals=[r for r in out if r['model']==model and r['u']==u]
        assert len({r['null_hit'] for r in vals})==1
        assert len({r['prevalence'] for r in vals})==1
report=dict(status='PASS',design='Post hoc common length s=min(10, all four available set lengths) for each document; truncate existing rankings, no refitting. Same masks and ground truth. Descriptive sensitivity only.',
    caution='Equal length equalizes marginal random-mask intersection probability, not semantic quality or false-positive behavior conditional on flips. The raw any-hit metric is not intrinsically length-neutral.',results=out)
(P/'equal_length_analysis.json').write_text(json.dumps(report,indent=2))
(P/'equal_length_predictions.json').write_text(json.dumps(rows))
with (P/'equal_length_analysis.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(json.dumps([r for r in out if r['u']==.25],indent=2))
