"""Adaptive numerical IG validation; preserves the original 24-step records."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import json,zipfile
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from sklearn.linear_model import LogisticRegression
P=Path(__file__).parent
def main():
    s=json.loads((P/'sms_results.json').read_text());cache=P/'ig_refinements_gauss.json';done=json.loads(cache.read_text()) if cache.exists() else {}
    todo=[d for d in s['bert']['details'] if abs(d['ig_completeness_residual'])>.005 and (str(d['id']) not in done or abs(done[str(d['id'])]['residual'])>.005)]
    if todo:
        torch.set_num_threads(2)
        tok=AutoTokenizer.from_pretrained('bert-base-uncased',local_files_only=True)
        model=AutoModel.from_pretrained('bert-base-uncased',local_files_only=True).eval()
        for p in model.parameters():p.requires_grad_(False)
        grouped={}
        for line in zipfile.ZipFile(P/'sms_spam.zip').read('SMSSpamCollection').decode().splitlines():
            if '\t' in line:
                label,text=line.split('\t',1);grouped.setdefault(text,set()).add(label)
        items=[(text,next(iter(l))) for text,l in grouped.items() if len(l)==1];y=np.array([int(l=='spam') for t,l in items])
        A=np.load(P/'sms_bert_embeddings.npz')['A'];head=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(A,y[s['train_ids']]);w=torch.tensor(head.coef_[0],dtype=torch.float32);bias=float(head.intercept_[0])
        def prob(e,att):
            h=model(inputs_embeds=e,attention_mask=att).last_hidden_state
            return torch.sigmoid(((h*att[:,:,None]).sum(1)/att.sum(1)[:,None])@w+bias)
        for d in todo:
            v=tok(items[d['id']][0],return_tensors='pt',truncation=True,max_length=96);ids=v['input_ids'];att=v['attention_mask'];base=ids.clone();base[:,1:-1]=tok.mask_token_id
            a=model.embeddings.word_embeddings(base).detach();b=model.embeddings.word_embeddings(ids).detach();delta=b-a
            with torch.no_grad():diff=float(prob(b,att)-prob(a,att))
            key=str(d['id']);residual=done[key]['residual'] if key in done else None
            for steps in ([] if key in done else [32,64,128]):
                grad=torch.zeros_like(a)
                nodes,quad_weights=np.polynomial.legendre.leggauss(steps)
                nodes=(nodes+1)/2;quad_weights=quad_weights/2
                for start in range(0,steps,4):
                    jj=list(range(start,min(start+4,steps)));alphas=torch.tensor(nodes[jj],dtype=torch.float32)[:,None,None]
                    e=(a+alphas*delta).detach().requires_grad_(True);pp=prob(e,att.repeat(len(jj),1))
                    g=torch.autograd.grad(pp.sum(),e)[0]
                    weights=torch.tensor(quad_weights[jj],dtype=torch.float32)[:,None,None]
                    grad+=(g*weights).sum(0,keepdim=True)
                attribution=(delta*grad).sum(2).detach().numpy()[0];residual=float(attribution.sum()-diff)
                if abs(residual)<=.005:break
            if abs(residual)>.005:
                nodes8,weights8=np.polynomial.legendre.leggauss(8);evaluations=0
                def integrate(lo,hi,depth=0):
                    nonlocal evaluations
                    nodes=lo+(nodes8+1)*(hi-lo)/2;weights=weights8*(hi-lo)/2
                    gsum=torch.zeros_like(a)
                    for start in [0,4]:
                        alphas=torch.tensor(nodes[start:start+4],dtype=torch.float32)[:,None,None]
                        e=(a+alphas*delta).detach().requires_grad_(True)
                        g=torch.autograd.grad(prob(e,att.repeat(4,1)).sum(),e)[0]
                        ww=torch.tensor(weights[start:start+4],dtype=torch.float32)[:,None,None]
                        gsum+=(g*ww).sum(0,keepdim=True)
                    evaluations+=8
                    aa=(delta*gsum).sum(2).detach().numpy()[0]
                    with torch.no_grad(): target=float(prob(a+hi*delta,att)-prob(a+lo*delta,att))
                    if abs(float(aa.sum())-target)<=.0025*(hi-lo) or depth>=8:return aa
                    mid=(lo+hi)/2
                    return integrate(lo,mid,depth+1)+integrate(mid,hi,depth+1)
                attribution=integrate(0.,1.);residual=float(attribution.sum()-diff);steps=-evaluations
            rank=np.argsort(-abs(attribution[1:-1]),kind='stable')[:5].tolist()
            done[str(d['id'])]=dict(steps=steps,residual=residual,rank=rank,original_residual=d['ig_completeness_residual'])
            cache.write_text(json.dumps(done,indent=2));print('Refined',d['id'],steps,residual,flush=True)
    # Final artifact only when all underlying documents are complete and validated.
    s=json.loads((P/'sms_results.json').read_text())
    if not s.get('completed'):return
    if any(abs(d['ig_completeness_residual'])>.005 and str(d['id']) not in done for d in s['bert']['details']):return
    for d in s['bert']['details']:
        key=str(d['id']);d['ig_intervals']=24;d['ig_quadrature']='trapezoidal'
        if key not in done:continue
        q=done[key];d.pop('ig_intervals');d['ig_nodes']=abs(q['steps']);d['ig_quadrature']='adaptive Gauss-Legendre' if q['steps']<0 else 'Gauss-Legendre';d['ig_original_24step_residual']=d['ig_completeness_residual'];d['ig_completeness_residual']=q['residual']
        n=d['tokens']
        for row in s['bert']['records']:
            if row['id']==d['id'] and row['method']=='Integrated Gradients':
                U=set(np.random.RandomState(1000+row['round']).permutation(n)[:max(1,int(.25*n))]);row['flag']=int(bool(U&set(q['rank'])))
    from expanded_sms import summary
    s['bert']['metrics']=summary(s['bert']['records']);s['ig_refinement']='24 trapezoidal intervals initially; residual >.005 triggers 32/64/128 Gauss-Legendre nodes; residual still >.005 triggers adaptive 8-node segment quadrature, segment tolerance .0025 times segment width and maximum depth 8.'
    (P/'sms_results_refined.json').write_text(json.dumps(s,indent=2))
if __name__=='__main__':main()
