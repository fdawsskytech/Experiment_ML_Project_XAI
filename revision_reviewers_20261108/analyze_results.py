import json, itertools
from pathlib import Path
import numpy as np
from scipy.stats import t
from audit_experiment import metrics, stable_parzen
from scipy.sparse import csr_matrix
P=Path(__file__).parent

def tests():
    m=metrics([0,0,1,1],[0,1,0,1])
    assert all(m[k]==1 for k in ['TP','TN','FP','FN'])
    assert m['f1']==m['trusted_f1']==.5
    m=metrics([0,0,0,1],[0,0,0,0]); assert m['f1']==0 and abs(m['trusted_f1']-6/7)<1e-12
    X=np.array([[1.,0],[0,1],[1,1]]); y=np.array([0,1,1]); x=csr_matrix([[1.,1]])
    e,p=stable_parzen(x,X,y); w=np.exp(-.5*((X-x.toarray())**2).sum(1)); q=w@y/w.sum()
    assert abs(p-q)<1e-12
    grad=dict(e)
    for j in range(2):
        a=x.toarray().copy(); b=a.copy(); a[0,j]+=1e-5;b[0,j]-=1e-5
        _,pa=stable_parzen(csr_matrix(a),X,y); _,pb=stable_parzen(csr_matrix(b),X,y)
        assert abs((pa-pb)/2e-5-grad[j])<1e-7
    _,p=stable_parzen(csr_matrix(np.ones((1,2000))),np.zeros((2,2000)),np.array([0,1]))
    assert np.isfinite(p) and p==.5
    (P/'validation.txt').write_text('PASS: hand-computed confusion counts and positive-class reversal; Gaussian probability equivalence; analytic gradient finite differences; extreme-distance finite output.\n')

def main():
    tests()
    rows=json.loads((P/'predictions.json').read_text()); output={}; comparisons=[]
    for model in ['LR','RF','SVM','KNN']:
        subset=[r for r in rows if r['model']==model and r['u']==.25 and r['k']==10]
        ids=sorted(set(r['test_id'] for r in subset)); methods=['LIME','Parzen','Greedy','Random']
        counts={}
        for method in methods:
            rr=[r for r in subset if r['method']==method]
            per=[]
            for i in ids:
                di=[r for r in rr if r['test_id']==i]
                m=metrics([r['truth'] for r in di],[r['flag'] for r in di]); per.append([m[k] for k in ['TP','FP','FN','TN']])
            counts[method]=np.array(per)
        boot=np.random.RandomState(612).randint(0,len(ids),(5000,len(ids)))
        def f1(c):
            den=2*c[...,0]+c[...,1]+c[...,2]
            return np.divide(2*c[...,0],den,out=np.zeros_like(den,dtype=float),where=den!=0)
        info={}
        for method in methods:
            rr=[r for r in subset if r['method']==method]
            m=metrics([r['truth'] for r in rr],[r['flag'] for r in rr])
            bf=f1(counts[method][boot].sum(1)); m['f1_ci95']=np.quantile(bf,[.025,.975]).tolist(); info[method]=m
        base=counts['LIME']; basef=f1(base.sum(0)); baseboot=f1(base[boot].sum(1))
        for method in methods[1:]:
            other=counts[method]; observed=float(basef-f1(other.sum(0)))
            bd=baseboot-f1(other[boot].sum(1))
            rng=np.random.RandomState(913); signs=rng.randint(0,2,(10000,len(ids),1))
            a=np.where(signs,base[None,:,:],other[None,:,:]).sum(1)
            b=np.where(signs,other[None,:,:],base[None,:,:]).sum(1)
            p=(1+np.sum(abs(f1(a)-f1(b))>=abs(observed)-1e-12))/10001
            comparisons.append(dict(model=model,contrast='LIME - '+method,f1_difference=observed,ci95=np.quantile(bd,[.025,.975]).tolist(),p=float(p)))
        output[model]=info
    # Holm family: all 12 model x method primary contrasts.
    order=sorted(range(len(comparisons)),key=lambda i:comparisons[i]['p']); running=0
    for rank,i in enumerate(order):
        running=max(running,min(1.,(len(order)-rank)*comparisons[i]['p']));comparisons[i]['holm_p']=running
    out=dict(primary=output,comparisons=comparisons,bootstrap_replicates=5000,permutations=10000,
             inference='Document-cluster resampling conditional on fitted models, fixed split, masks, and first explanation seed; excludes training and mask-generation uncertainty.')
    (P/'statistical_analysis.json').write_text(json.dumps(out,indent=2))
    # Complete empirical sensitivity, retaining document/round dependence explicitly.
    sensitivity=[]
    for model,u,k,method in itertools.product(['LR','RF','SVM','KNN'],[.05,.1,.25,.5],[1,5,10],['LIME','Parzen','Greedy','Random']):
        rr=[r for r in rows if r['model']==model and r['u']==u and r['k']==k and r['method']==method]
        sensitivity.append(dict(model=model,u=u,k=k,method=method,**metrics([r['truth'] for r in rr],[r['flag'] for r in rr])))
    (P/'sensitivity.json').write_text(json.dumps(sensitivity,indent=2))
    import csv
    with (P/'sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sensitivity[0]));w.writeheader();w.writerows(sensitivity)
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
