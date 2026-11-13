import json,itertools
from pathlib import Path
import numpy as np
from audit_experiment import metrics
P=Path(__file__).parent

def analyze(rows):
    methods=sorted(set(r['method'] for r in rows));ids=sorted(set(r['id'] for r in rows));counts={};out={};comparisons=[]
    rng=np.random.RandomState(612);boot=rng.randint(len(ids),size=(5000,len(ids)))
    def f1(c):
        den=2*c[...,0]+c[...,1]+c[...,2]
        return np.divide(2*c[...,0],den,out=np.zeros_like(den,dtype=float),where=den!=0)
    for method in methods:
        rr=[r for r in rows if r['method']==method];cs=[]
        for i in ids:
            ri=[r for r in rr if r['id']==i];m=metrics([r['truth'] for r in ri],[r['flag'] for r in ri]);cs.append([m[k] for k in ['TP','FP','FN','TN']])
        counts[method]=np.array(cs);m=metrics([r['truth'] for r in rr],[r['flag'] for r in rr]);m['ci95']=np.quantile(f1(counts[method][boot].sum(1)),[.025,.975]).tolist();out[method]=m
    for method in methods:
        if method=='LIME':continue
        a,b=counts['LIME'],counts[method];diff=float(f1(a.sum(0))-f1(b.sum(0)));bd=f1(a[boot].sum(1))-f1(b[boot].sum(1))
        signs=np.random.RandomState(913).randint(2,size=(10000,len(ids),1));pa=np.where(signs,a[None],b[None]).sum(1);pb=np.where(signs,b[None],a[None]).sum(1)
        p=(1+np.sum(abs(f1(pa)-f1(pb))>=abs(diff)-1e-12))/10001
        comparisons.append(dict(contrast='LIME - '+method,difference=diff,ci95=np.quantile(bd,[.025,.975]).tolist(),p=float(p)))
    return dict(metrics=out,comparisons=comparisons)

def main():
    s=json.loads((P/'sms_results_refined.json').read_text());assert s.get('completed')
    out={'BoW LR':analyze(json.loads((P/'sms_bow_comparison.json').read_text())['records']),'Frozen BERT':analyze(s['bert']['records'])}
    allc=[c for r in out.values() for c in r['comparisons']];running=0
    for rank,c in enumerate(sorted(allc,key=lambda x:x['p'])):
        running=max(running,min(1.,(len(allc)-rank)*c['p']));c['holm_p']=running
    (P/'sms_statistics.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
