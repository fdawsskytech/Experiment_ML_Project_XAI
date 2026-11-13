import json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score
P=Path(__file__).parent
s=json.loads((P/'sms_results.json').read_text());r=json.loads((P/'sms_bow_comparison.json').read_text())
grouped={}
for line in zipfile.ZipFile(P/'sms_spam.zip').read('SMSSpamCollection').decode().splitlines():
    if '\t' in line:
        label,text=line.split('\t',1);grouped.setdefault(text,set()).add(label)
items=[(t,next(iter(l))) for t,l in grouped.items() if len(l)==1];texts=[t for t,l in items];y=np.array([int(l=='spam') for t,l in items])
a=s['train_ids'];b=s['test_ids'];ids=s['explanation_ids'];v=CountVectorizer(binary=True,lowercase=False,max_features=2000)
X=v.fit_transform([texts[i] for i in a]);T=v.transform([texts[i] for i in b]);E=v.transform([texts[i] for i in ids]);m=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(X,y[a]);pred=m.predict(E)
for rr in range(10):
    U=set(np.random.RandomState(1000+rr).permutation(X.shape[1])[:X.shape[1]//4]);keep=np.ones(X.shape[1]);keep[list(U)]=0;truth=m.predict(E.multiply(keep).tocsr())!=pred
    for i,x in enumerate(E):
        rank=sorted(x.indices,key=lambda j:-abs(m.coef_[0,j]))[:5];flag=int(bool(U&set(rank)))
        row=next(z for z in r['records'] if z['id']==ids[i] and z['round']==rr and z['method']=='Exact linear SHAP')
        assert row['truth']==int(truth[i]) and row['flag']==flag
r['accuracy']=float(accuracy_score(y[b],m.predict(T)));r['classification_f1']=float(f1_score(y[b],m.predict(T)));r['sklearn_version']=sklearn.__version__;r['model_consistency_verified']=True
(P/'sms_bow_comparison.json').write_text(json.dumps(r,indent=2));print(r['accuracy'],r['classification_f1'],r['sklearn_version'])
