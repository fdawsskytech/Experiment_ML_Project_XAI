import json,hashlib,platform,sys
from pathlib import Path
import numpy as np
import sklearn,scipy
from audit_experiment import metrics
from analyze_results import tests
P=Path(__file__).parent
def read(n):return json.loads((P/n).read_text())
def main():
    tests();rows=read('predictions.json');results=read('matched_results.json');stats=read('statistical_analysis.json')
    assert len(rows)==4*4*10*3*4*60
    keys=[tuple(r[k] for k in ['model','u','round','k','method','test_id']) for r in rows];assert len(set(keys))==len(rows)
    truths={}
    for row in rows:
        key=tuple(row[k] for k in ['model','u','round','test_id'])
        assert truths.setdefault(key,row['truth'])==row['truth']
    for model,out in stats['primary'].items():
        for method,val in out.items():
            rr=[r for r in rows if r['model']==model and r['method']==method and r['u']==.25 and r['k']==10]
            m=metrics([r['truth'] for r in rr],[r['flag'] for r in rr]);assert len(rr)==600
            assert all(abs(m[k]-val[k])<1e-12 for k in m)
    audit=read('dataset_audit.json');a=audit['corrected'];assert a['exact_train_test_overlap']==0
    assert len(a['evaluation_filtered_indices'])==len(set(a['evaluation_filtered_indices']))==60
    sms=read('sms_results_refined.json');assert sms['completed'];assert not set(sms['train_ids'])&set(sms['test_ids'])
    assert len(sms['bert']['details'])==30 and len(sms['bert']['records'])==900
    assert max(abs(d['ig_completeness_residual']) for d in sms['bert']['details'])<=.005
    sstat=read('sms_statistics.json');bow=read('sms_bow_comparison.json')
    assert bow['model_consistency_verified']
    for name,rows in [('BoW LR',bow['records']),('Frozen BERT',sms['bert']['records'])]:
        for method,v in sstat[name]['metrics'].items():
            rr=[r for r in rows if r['method']==method];m=metrics([r['truth'] for r in rr],[r['flag'] for r in rr]);assert len(rr)==300
            assert all(abs(m[k]-v[k])<1e-12 for k in m)
    source=P.parent/'Trustworthiness Assessment with Explainable AI v4 last_revised.docx'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='42d81fb94643fae8951ab4d97a94e98129ca6302b9b58c11e11d6ad4fa008ab3'
    output=dict(status='PASS',checks=['hand-computed metrics and positive-class reversal','Parzen finite differences and stable probability','complete unique factorial prediction records','shared ground truth across explainers and k','primary counts independently reconstructed','no exact Religion train/test text overlap','no SMS split-index overlap','all SMS records and counts reconstructed','original DOCX SHA256 unchanged'],
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
        transformer_versions=sms['versions'])
    (P/'validation_report.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))
    files=list(P.glob('*.py'))+list(P.glob('*.json'))+list(P.glob('*.csv'))+[P.parent/'explainers.py',P.parent/'load_datasets.py']
    (P/'file_hashes.json').write_text(json.dumps({str(p.relative_to(P.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
if __name__=='__main__':main()
