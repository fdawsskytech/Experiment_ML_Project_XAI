"""Independent SMS extension: fixed split, BoW LR and frozen BERT linear probe.
No tuning on test data. Transformer masking is an explicitly distinct protocol.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[key]='2'
import sys,json,zipfile,hashlib,itertools,time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from scipy.special import expit
P=Path(__file__).parent
sys.path.insert(0,str(P))
from audit_experiment import metrics

def save(o): (P/'sms_results.json').write_text(json.dumps(o,indent=2))
def summary(rows):
    out={}
    for method in sorted(set(r['method'] for r in rows)):
        rr=[r for r in rows if r['method']==method]
        out[method]=metrics([r['truth'] for r in rr],[r['flag'] for r in rr])
    return out

def run():
    previous=json.loads((P/'sms_results.json').read_text()) if (P/'sms_results.json').exists() else {}
    raw=zipfile.ZipFile(P/'sms_spam.zip').read('SMSSpamCollection')
    records=[line.split('\t',1) for line in raw.decode('utf-8').splitlines() if '\t' in line]
    grouped={}
    for label,text in records: grouped.setdefault(text,set()).add(label)
    items=[(text,next(iter(labs))) for text,labs in grouped.items() if len(labs)==1]
    texts=[r[0] for r in items]; y=np.array([int(r[1]=='spam') for r in items])
    a,b=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    a,_=train_test_split(a,train_size=1200,stratify=y[a],random_state=43)
    b,_=train_test_split(b,train_size=300,stratify=y[b],random_state=44)
    rng=np.random.RandomState(45)
    ev=np.concatenate([rng.choice(b[y[b]==c],15,replace=False) for c in [0,1]])
    train=[texts[i] for i in a]; test=[texts[i] for i in b]
    info=dict(raw_rows=len(records),deduplicated_unambiguous=len(items),conflicting_texts=sum(len(v)>1 for v in grouped.values()),
        sha256=hashlib.sha256(raw).hexdigest(),train_ids=a.tolist(),test_ids=b.tolist(),explanation_ids=ev.tolist(),
        train_class_counts=np.bincount(y[a]).tolist(),test_class_counts=np.bincount(y[b]).tolist(),
        protocol='1200 training / 300 held-out evaluation; 30 explanations stratified 15 per class; 10 masks; q=.25; k=5. Balanced explanation sample does not estimate natural-population prevalence.')
    vec=CountVectorizer(binary=True,lowercase=False,max_features=2000)
    X=vec.fit_transform(train); T=vec.transform(test); E=vec.transform([texts[i] for i in ev])
    lr=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(X,y[a]); pred=lr.predict(E)
    rows=[]; exps=[]
    for x in E:
        ids=x.indices; rank=sorted(ids,key=lambda j:-abs(lr.coef_[0,j]))[:5]
        exps.append(rank)
    for r in range(10):
        U=set(np.random.RandomState(1000+r).permutation(X.shape[1])[:X.shape[1]//4]); keep=np.ones(X.shape[1]);keep[list(U)]=0
        truth=lr.predict(E.multiply(keep).tocsr())!=pred
        for i,exp in enumerate(exps):
            rows.append(dict(id=int(ev[i]),round=r,method='Exact linear SHAP',truth=int(truth[i]),flag=int(bool(set(exp)&U))))
    info['bow']=dict(accuracy=float(accuracy_score(y[b],lr.predict(T))),classification_f1=float(f1_score(y[b],lr.predict(T))),vocabulary=X.shape[1],metrics=summary(rows),records=rows,
        attribution='Exact Shapley values of linear log odds with a point-mass all-zero reference: phi_j=w_j*x_j. No conditional feature model or probability-space SHAP claim.')
    if 'bert' in previous: info['bert']=previous['bert']
    save(info)
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(2); torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained('bert-base-uncased',local_files_only=True)
    bert=AutoModel.from_pretrained('bert-base-uncased',local_files_only=True).eval()
    for p in bert.parameters(): p.requires_grad_(False)
    def pool(ids=None,attention=None,embeds=None):
        h=bert(input_ids=ids,attention_mask=attention,inputs_embeds=embeds).last_hidden_state
        return (h*attention[:,:,None]).sum(1)/attention.sum(1)[:,None]
    def encode(ts):
        out=[]
        for start in range(0,len(ts),24):
            v=tok(ts[start:start+24],return_tensors='pt',padding=True,truncation=True,max_length=96)
            with torch.no_grad(): out.append(pool(v['input_ids'],v['attention_mask']).numpy())
            if start%240==0: print('BERT encoded',start,'/',len(ts),flush=True)
        return np.vstack(out)
    cache=P/'sms_bert_embeddings.npz'
    if cache.exists(): z=np.load(cache); A=z['A']; B=z['B']
    else:
        A=encode(train);B=encode(test);np.savez(cache,A=A,B=B)
    head=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(A,y[a])
    w=torch.tensor(head.coef_[0],dtype=torch.float32); bias=float(head.intercept_[0])
    info['bert']=dict(accuracy=float(accuracy_score(y[b],head.predict(B))),classification_f1=float(f1_score(y[b],head.predict(B))),
        model='bert-base-uncased frozen encoder, mean pooling including special tokens, L2 logistic head C=1; maximum length 96; no end-to-end fine tuning',details=[],records=[])
    if 'bert' in previous:
        info['bert']['details']=previous['bert']['details']
        info['bert']['records']=previous['bert']['records']
    def prob(ids,attention):
        outs=[]
        with torch.no_grad():
            for s in range(0,len(ids),24): outs.extend(torch.sigmoid(pool(ids[s:s+24],attention[s:s+24])@w+bias).numpy().tolist())
        return np.array(outs)
    for count,ii in enumerate(ev):
        if any(v['id']==int(ii) for v in info['bert']['details']): continue
        v=tok(texts[ii],return_tensors='pt',truncation=True,max_length=96)
        ids=v['input_ids'];att=v['attention_mask']; n=ids.shape[1]-2; positions=np.arange(1,n+1)
        if n==0: raise ValueError('empty SMS')
        base=ids.clone();base[:,1:-1]=tok.mask_token_id
        original=float(prob(ids,att)[0]); original_label=original>=.5
        def perturb(Z):
            batch=ids.repeat(len(Z),1); batch[:,1:-1]=torch.where(torch.tensor(Z,dtype=torch.bool),batch[:,1:-1],tok.mask_token_id)
            return prob(batch,att.repeat(len(Z),1))
        lime_sets=[]; models=[]; fidelity=[]
        for seed in [100,101,102]:
            Z=np.random.RandomState(seed+count*10).binomial(1,.5,(128,n));Z[0]=1
            pp=perturb(Z); dist=1-np.sqrt(Z.mean(1));weights=np.exp(-dist**2/.25**2)
            init=Ridge(alpha=1).fit(Z,pp,sample_weight=weights)
            top=np.argsort(-abs(init.coef_),kind='stable')[:min(5,n)]
            local=Ridge(alpha=1).fit(Z[:,top],pp,sample_weight=weights)
            lime_sets.append(set(top.tolist()));models.append((top,local))
        Z=np.random.RandomState(12345+count).binomial(1,.5,(128,n));ptrue=perturb(Z)
        top,local=models[0];weights=np.exp(-(1-np.sqrt(Z.mean(1)))**2/.25**2)
        mae=float(np.average(abs(ptrue-local.predict(Z[:,top])),weights=weights))
        # Integrated gradients of spam probability, same [MASK] baseline and attention.
        start=bert.embeddings.word_embeddings(base).detach(); end=bert.embeddings.word_embeddings(ids).detach(); delta=end-start
        grad=torch.zeros_like(start)
        for step in range(25):
            e=(start+delta*(step/24)).detach().requires_grad_(True)
            p=torch.sigmoid(pool(attention=att,embeds=e)@w+bias)
            g=torch.autograd.grad(p.sum(),e)[0]
            grad+=g*(.5 if step in [0,24] else 1.)/24
        ig=(delta*grad).sum(2).detach().numpy()[0]
        igrank=np.argsort(-abs(ig[1:-1]),kind='stable')[:min(5,n)]
        residual=float(ig.sum()-(original-float(prob(base,att)[0])))
        randomrank=np.random.RandomState(30000+count).permutation(n)[:min(5,n)]
        masks=[]
        for r in range(10):
            U=set(np.random.RandomState(1000+r).permutation(n)[:max(1,int(.25*n))]);z=np.ones(n);z[list(U)]=0;masks.append(z)
        truth=(perturb(np.array(masks))>=.5)!=original_label
        for r,z in enumerate(masks):
            U=set(np.flatnonzero(z==0))
            for method,rank in [('LIME',models[0][0]),('Integrated Gradients',igrank),('Random',randomrank)]:
                info['bert']['records'].append(dict(id=int(ii),round=r,method=method,truth=int(truth[r]),flag=int(bool(set(rank)&U))))
        jac=np.mean([len(x&z)/len(x|z) for x,z in itertools.combinations(lime_sets,2)])
        info['bert']['details'].append(dict(id=int(ii),tokens=n,lime_jaccard=float(jac),lime_weighted_mae=mae,ig_completeness_residual=residual))
        info['bert']['metrics']=summary(info['bert']['records']);save(info)
        print('BERT explained',count+1,'/30',flush=True)
    import platform,sklearn,transformers
    info['versions']=dict(python=platform.python_version(),sklearn=sklearn.__version__,torch=torch.__version__,transformers=transformers.__version__)
    info['completed']=True;save(info)

if __name__=='__main__': run()
