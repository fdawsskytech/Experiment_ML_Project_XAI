"""Independent matched-condition diagnostic; leaves all legacy scripts/results intact.
Run with the project's Python environment. Outputs are measurements, not a multi-dataset benchmark.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import sys, json, hashlib, random, time, itertools, warnings
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from load_datasets import LoadDataset
import explainers
OUT=Path(__file__).parent

def metrics(y,p):
    tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
    div=lambda a,b: a/b if b else 0.
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,prevalence=div(tp+fn,len(y)),
                precision=div(tp,tp+fp),recall=div(tp,tp+fn),
                f1=div(2*tp,2*tp+fp+fn),trusted_f1=div(2*tn,2*tn+fp+fn),
                balanced_accuracy=(div(tp,tp+fn)+div(tn,tn+fp))/2)

def stable_parzen(x,train,labels,k=10):
    # Algebraically identical Gaussian gradient, normalized in log space.
    a=x.toarray().ravel(); diff=train-a
    logits=-.5*np.sum(diff*diff,axis=1)
    w=np.exp(logits-logits.max()); w/=w.sum()
    prob=float(w@labels)
    gradient=(w*labels)@diff-prob*(w@diff)
    ids=x.indices
    ids=sorted(ids,key=lambda j:(-abs(gradient[j]),int(j)))[:k]
    return [(int(j),float(gradient[j])) for j in ids],prob

def greedy(x,model,k):
    z=x.copy(); label=int(model.predict(z)[0]); chosen=[]
    for _ in range(k):
        ids=z.indices[z.data!=0]
        if len(ids)==0: break
        before=model.predict_proba(z)[0,label]
        from scipy.sparse import vstack
        batch=vstack([z]*len(ids)).tolil()
        batch[np.arange(len(ids)),ids]=0
        vals=model.predict_proba(batch.tocsr())[:,label]
        j=int(np.argmax(before-vals))
        if before-vals[j]<0: break
        chosen.append((int(ids[j]),1.)); z[0,ids[j]]=0
        if vals[j]<.5: break
    return chosen

def main():
    train,y,test,yt,_=LoadDataset('religion')
    vec=CountVectorizer(lowercase=False,binary=True,max_features=2000)
    X=vec.fit_transform(train); T=vec.transform(test)
    rng=np.random.RandomState(20261108)
    ids=np.concatenate([rng.choice(np.flatnonzero(yt==c),30,replace=False) for c in [0,1]])
    rng.shuffle(ids); E=T[ids]; D=X.shape[1]
    full=CountVectorizer(lowercase=False,binary=True).fit(train)
    manifest=[]
    for group in ['atheism','christianity']:
        for p in sorted((ROOT/'religion_dataset'/group).iterdir()):
            if p.is_file(): manifest.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    splits={name: [hashlib.sha256(s.encode()).hexdigest() for s in data] for name,data in [('train',train),('test',test)]}
    audit=dict(train=len(train),test=len(test),train_class_counts=np.bincount(y).tolist(),test_class_counts=np.bincount(yt).tolist(),
               full_vocabulary=len(full.vocabulary_),matched_vocabulary=D,evaluation_ids=ids.tolist(),
               raw_counts={g:sum((ROOT/m['path']).parent.name==g for m in manifest) for g in ['atheism','christianity']},
               exact_train_test_overlap=len(set(splits['train'])&set(splits['test'])),manifest=manifest,split_hashes=splits)
    # Correct exact-text leakage for the NEW diagnostic only. Preserve legacy provenance above.
    train_keep=[]; test_keep=[]; seen=set()
    for i,s in enumerate(test):
        if s not in seen: test_keep.append(i);seen.add(s)
    for i,s in enumerate(train):
        if s not in seen: train_keep.append(i);seen.add(s)
    train=[train[i] for i in train_keep]; y=y[train_keep]
    test=[test[i] for i in test_keep]; yt=yt[test_keep]
    vec=CountVectorizer(lowercase=False,binary=True,max_features=2000)
    X=vec.fit_transform(train); T=vec.transform(test)
    rng=np.random.RandomState(20261108)
    ids=np.concatenate([rng.choice(np.flatnonzero(yt==c),30,replace=False) for c in [0,1]])
    rng.shuffle(ids); E=T[ids]; D=X.shape[1]
    audit['corrected']=dict(train=len(train),test=len(test),train_class_counts=np.bincount(y).tolist(),test_class_counts=np.bincount(yt).tolist(),train_keep_original_indices=train_keep,test_keep_original_indices=test_keep,evaluation_filtered_indices=ids.tolist(),evaluation_original_indices=[test_keep[i] for i in ids],exact_train_test_overlap=len(set(train)&set(test)))
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
    models={'LR':LogisticRegression(C=1,max_iter=2000,random_state=42),
            'RF':RandomForestClassifier(n_estimators=100,max_depth=5,n_jobs=1,random_state=42),
            'SVM':SVC(C=10,gamma=.001,probability=True,random_state=42),
            'KNN':KNeighborsClassifier(n_neighbors=5,algorithm='brute',n_jobs=1)}
    pz_ids=np.arange(len(train))
    pz_train=X[pz_ids].toarray()
    masks={}
    for u in [.05,.1,.25,.5]:
        for r in range(10):
            masks[u,r]=np.random.RandomState(1000+r).permutation(D)[:int(u*D)]
    results={}; records=[]; detail={}
    for name,model in models.items():
        start=time.perf_counter(); model.fit(X,y); fit=time.perf_counter()-start
        pred=model.predict(E); proba=model.predict_proba(E)[:,1]
        exps={m:[] for m in ['LIME','Parzen','Greedy','Random']}; stability=[]; fidelity=[]
        pz_y=model.predict(X[pz_ids]); full_details=[]
        for i,x in enumerate(E):
            lime_runs=[]; means=[]
            for rep in range(3):
                np.random.seed(42000+i*10+rep)
                lime=explainers.GeneralizedLocalExplainer(lambda d:np.sqrt(np.exp(-d*d/625)),
                      explainers.data_labels_distances_mapping_text,num_samples=500,return_mean=True,return_mapped=True,verbose=False)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    e,mean=lime.explain_instance(x,1,model.predict_proba,10)
                if not np.isfinite([mean]+[v for j,v in e]).all(): raise ValueError('Nonfinite LIME')
                lime_runs.append([(int(j),float(v)) for j,v in e]); means.append(float(mean))
            sets=[set(j for j,v in e) for e in lime_runs]
            stability.append(float(np.mean([len(a&b)/len(a|b) if a|b else 1. for a,b in itertools.combinations(sets,2)])))
            np.random.seed(80000+i)
            data,labels,dist,mapping=explainers.data_labels_distances_mapping_text(x,model.predict_proba,500)
            coeff=dict(lime_runs[0]); surrogate=means[0]+data@np.array([coeff.get(j,0.) for j in mapping])
            weights=np.exp(-dist*dist/625)
            fidelity.append(float(np.average(np.abs(labels[:,1]-surrogate),weights=weights)))
            pe,pm=stable_parzen(x,pz_train,pz_y)
            ge=greedy(x,model,10)
            rr=np.random.RandomState(90000+i).choice(x.indices,min(10,x.nnz),replace=False)
            re=[(int(j),1.) for j in rr]
            for m,e in [('LIME',lime_runs[0]),('Parzen',pe),('Greedy',ge),('Random',re)]: exps[m].append(e)
            full_details.append(dict(test_id=int(ids[i]),lime_runs=lime_runs,lime_means=means,parzen=pe,parzen_probability=pm,greedy=ge,random=re))
            if (i+1)%10==0: print(name,'explained',i+1,'/60',flush=True)
        summaries=[]
        for (u,r),unt in masks.items():
            masked=E.copy(); keep=np.ones(D); keep[unt]=0; masked=masked.multiply(keep).tocsr()
            truth=(model.predict(masked)!=pred).astype(int); U=set(unt)
            for k in [1,5,10]:
                for m in exps:
                    flags=np.array([bool(set(j for j,v in e[:k])&U) for e in exps[m]],dtype=int)
                    row=dict(model=name,u=u,round=r,k=k,method=m,**metrics(truth,flags)); summaries.append(row)
                    for i in range(60): records.append(dict(model=name,u=u,round=r,k=k,method=m,test_id=int(ids[i]),truth=int(truth[i]),flag=int(flags[i])))
        results[name]=dict(classification_accuracy=float(accuracy_score(yt,model.predict(T))),classification_confusion=confusion_matrix(yt,model.predict(T)).tolist(),
             fit_seconds=fit,lime_jaccard_mean=float(np.mean(stability)),lime_jaccard_sd=float(np.std(stability,ddof=1)),
             lime_heldout_weighted_mae=float(np.mean(fidelity)),jaccard_per_document=stability,mae_per_document=fidelity,
             explanation_length={m:float(np.mean([len(e) for e in es])) for m,es in exps.items()},summaries=summaries)
        detail[name]=full_details
        (OUT/'matched_results.json').write_text(json.dumps(results,indent=2))
        (OUT/'predictions.json').write_text(json.dumps(records))
        (OUT/'explanations.json').write_text(json.dumps(detail))
        print('Completed',name,'seconds',round(time.perf_counter()-start,1),flush=True)
    # Seed-paired legacy analysis, conditional on the fixed dataset (not independent datasets).
    legacy=json.loads((ROOT/'results/paper_like_religion/robust_run/section_5_3_logreg.json').read_text())
    paired=[]
    for method in ['parzen','greedy','random']:
        diff=np.array([r['f1']['LIME']-r['f1'][method] for r in legacy['run_summaries']])
        se=stats.sem(diff); ci=stats.t.interval(.95,len(diff)-1,loc=diff.mean(),scale=se)
        flips=np.array(list(itertools.product([-1,1],repeat=len(diff))))
        p=float(np.mean(abs((flips*diff).mean(1))>=abs(diff.mean())-1e-12))
        paired.append(dict(method=method,mean_difference=float(diff.mean()),ci95=list(ci),dz=float(diff.mean()/diff.std(ddof=1)),exact_p=p))
    for row in paired: row['holm_p']=min(1.,row['exact_p']*3)
    (OUT/'legacy_paired_statistics.json').write_text(json.dumps(paired,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
