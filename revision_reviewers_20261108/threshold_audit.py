"""Reconstruct legacy-style decision rules on the NEW matched models and masks.
Not a rerun of the unequal historical settings and not the original publication.
"""
import json,sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
P=Path(__file__).parent;sys.path.insert(0,str(P.parent))
from load_datasets import LoadDataset
from audit_experiment import metrics

def main():
    audit=json.loads((P/'dataset_audit.json').read_text())['corrected'];exp=json.loads((P/'explanations.json').read_text())
    train,y,test,yt,_=LoadDataset('religion');a=audit['train_keep_original_indices'];b=audit['test_keep_original_indices'];ids=audit['evaluation_filtered_indices']
    train=[train[i] for i in a];y=y[a];test=[test[i] for i in b]
    v=CountVectorizer(binary=True,lowercase=False,max_features=2000);X=v.fit_transform(train);E=v.transform(test)[ids]
    models={'LR':LogisticRegression(C=1,max_iter=2000,random_state=42),'RF':RandomForestClassifier(n_estimators=100,max_depth=5,n_jobs=1,random_state=42),'SVM':SVC(C=10,gamma=.001,probability=True,random_state=42),'KNN':KNeighborsClassifier(n_neighbors=5,algorithm='brute',n_jobs=1)}
    output={}
    for name,m in models.items():
        m.fit(X,y);pred=m.predict(E);p=m.predict_proba(E)[:,1];rows=[]
        for r in range(10):
            U=set(np.random.RandomState(1000+r).permutation(X.shape[1])[:500]);keep=np.ones(X.shape[1]);keep[list(U)]=0;truth=m.predict(E.multiply(keep).tocsr())!=pred
            for i,d in enumerate(exp[name]):
                e=d['lime_runs'][0];sur=d['lime_means'][0]+sum(w for j,w in e if j not in U)
                pe=d['parzen'];pm=d['parzen_probability'];ps=pm-sum(w for j,w in pe if j in U)
                flags={'LIME':(sur>.5)!=(p[i]>.5),'Parzen':(ps>.5)!=(pm>.5),'Greedy':bool(set(j for j,w in d['greedy'])&U),'Random':bool(set(j for j,w in d['random'])&U)}
                for method,flag in flags.items():rows.append(dict(id=int(ids[i]),round=r,method=method,truth=int(truth[i]),flag=int(flag)))
        output[name]={method:metrics([r['truth'] for r in rows if r['method']==method],[r['flag'] for r in rows if r['method']==method]) for method in flags}
    (P/'threshold_audit.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))
if __name__=='__main__':main()
