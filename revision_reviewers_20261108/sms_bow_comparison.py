import json,zipfile,sys,warnings,itertools
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
P=Path(__file__).parent;sys.path.insert(0,str(P));sys.path.insert(0,str(P.parent))
from audit_experiment import metrics
import explainers

def main():
    meta=json.loads((P/'sms_results.json').read_text());raw=zipfile.ZipFile(P/'sms_spam.zip').read('SMSSpamCollection')
    grouped={}
    for line in raw.decode().splitlines():
        if '\t' in line:
            label,text=line.split('\t',1);grouped.setdefault(text,set()).add(label)
    items=[(text,next(iter(l))) for text,l in grouped.items() if len(l)==1]
    texts=[x[0] for x in items];y=np.array([int(x[1]=='spam') for x in items]);a=meta['train_ids'];ev=meta['explanation_ids']
    vec=CountVectorizer(binary=True,lowercase=False,max_features=2000);X=vec.fit_transform([texts[i] for i in a]);E=vec.transform([texts[i] for i in ev])
    model=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(X,y[a]);pred=model.predict(E)
    exps=[];details=[]
    for i,x in enumerate(E):
        ids=x.indices;sets=[];runs=[]
        if len(ids)<2: raise ValueError('Sparse instance too short for legacy sampler')
        for r in range(3):
            np.random.seed(5000+10*i+r)
            lime=explainers.GeneralizedLocalExplainer(lambda d:np.sqrt(np.exp(-d*d/625)),explainers.data_labels_distances_mapping_text,num_samples=500,return_mean=True,return_mapped=True,verbose=False)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');e,b=lime.explain_instance(x,1,model.predict_proba,5)
            sets.append(set(j for j,v in e));runs.append((e,b))
        exact=sorted(ids,key=lambda j:-abs(model.coef_[0,j]))[:5]
        random=np.random.RandomState(90000+i).permutation(ids)[:5]
        exps.append({'LIME':list(sets[0]),'Exact linear SHAP':list(exact),'Random':list(random)})
        np.random.seed(20000+i);Z,Y,dist,mapping=explainers.data_labels_distances_mapping_text(x,model.predict_proba,500)
        e,b=runs[0];coef=dict(e);yp=b+Z@np.array([coef.get(j,0.) for j in mapping]);mae=np.average(abs(yp-Y[:,1]),weights=np.exp(-dist*dist/625))
        jac=np.mean([len(s&t)/len(s|t) if s|t else 1. for s,t in itertools.combinations(sets,2)])
        details.append(dict(id=int(ev[i]),lime_jaccard=float(jac),lime_weighted_mae=float(mae)))
    rows=[]
    for r in range(10):
        U=set(np.random.RandomState(1000+r).permutation(X.shape[1])[:X.shape[1]//4]);keep=np.ones(X.shape[1]);keep[list(U)]=0
        truth=model.predict(E.multiply(keep).tocsr())!=pred
        for i,es in enumerate(exps):
            for method,e in es.items():rows.append(dict(id=int(ev[i]),round=r,method=method,truth=int(truth[i]),flag=int(bool(set(e)&U))))
    result=dict(records=rows,details=details,metrics={m:metrics([r['truth'] for r in rows if r['method']==m],[r['flag'] for r in rows if r['method']==m]) for m in exps[0]})
    (P/'sms_bow_comparison.json').write_text(json.dumps(result,indent=2));print(result['metrics'])
if __name__=='__main__':main()
