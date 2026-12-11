"""Evidence identities and explicit recovery for a single local writer."""
from contextlib import contextmanager
import fcntl
import os
import platform
import sys
from pathlib import Path
from core import *

SCHEMA = 2

@contextmanager
def project_lock(root):
    p = Path(root)
    if not p.exists():
        yield
        return
    with (p / '.workflow.lock').open('a+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop('Another writer is active; wait before changing this project')
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)

def environment():
    import numpy, pandas, sklearn, joblib
    return {'python':sys.version,'numpy':numpy.__version__,'pandas':pandas.__version__,
            'scikit-learn':sklearn.__version__,'joblib':joblib.__version__,
            'platform':platform.platform()}

def computation(c, vtoken, cfg):
    return digest({'files':files(c),'task':c['task'],'metric':c['metric'],
                   'target':c['target'],'id':c['id_column'],'prediction':c['prediction_column'],
                   'validation':vtoken,'config':cfg,'environment':environment(),
                   'feature_source':sha(cfg['feature_module']) if cfg.get('feature_module') else None,
                   'source':{f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))}})

def persist_folds(p,c,v):
    from modeling import dataset,splits
    tr,_,_=dataset(c)
    features=[x for x in tr if x not in {c['id_column'],c['target'],v.get('group_column'),v.get('time_column')}]
    pairs=splits(tr,c,v,features)
    asset={'schema_version':1,'data':files(c),'validation':v,'ids':tr[c['id_column']].tolist(),
           'splitter':'sklearn-timestamp-block-v1' if v.get('time_split_unit')=='timestamp' else 'sklearn-v1',
           'folds':[{'train':a.tolist(),'valid':b.tolist()} for a,b in pairs]}
    write(p / 'validation_folds.json',asset)

def checked_folds(p,c,v):
    import numpy as np
    require((p/'validation_folds.json').exists(),'Persist validation folds with validation command first')
    asset=read(p/'validation_folds.json')
    require(asset['data']==files(c) and asset['validation']==v,'Validation fold asset stale: propose validation again')
    from modeling import dataset,splits
    tr,_,_=dataset(c)
    require(asset['ids']==tr[c['id_column']].tolist(),'Validation row ID order changed')
    features=[x for x in tr if x not in {c['id_column'],c['target'],v.get('group_column'),v.get('time_column')}]
    actual=[(np.array(f['train']),np.array(f['valid'])) for f in asset['folds']]
    expected=splits(tr,c,v,features)
    require(len(actual)==len(expected) and all(np.array_equal(a,aa) and np.array_equal(b,bb) for (a,b),(aa,bb) in zip(actual,expected)), 'Validation fold assignments corrupted or splitter changed')
    return actual

def migrate(root):
    p=Path(root); s=read(p/'state.json')
    require(s.get('schema_version',1)==1,'Only V1 projects can migrate')
    require(not (p/'state.v1.backup.json').exists(),'Migration backup already exists')
    write(p/'state.v1.backup.json',s)
    s.update(schema_version=SCHEMA,approvals={},plan_approvals={},stage='H1',
             blocking_issue='V1 approvals archived; review current evidence for V2',next_step='audit then H1; propose validation again')
    write(p/'state.json',s)

def doctor(root,recover=False):
    p,c,s=project(root)
    issues=[]
    for directory in ('experiments','validation_studies','domain_runs'):
        for out in (p/directory).glob('*'):
            if not out.is_dir():
                continue
            path = out/'record.json'
            if not path.is_file():
                issues.append({'id':out.name,'collection':directory,'issue':'Run directory has no record; preserve for diagnosis'})
            elif directory!='experiments':
                record = read(path)
                if record['status']=='running':
                    issues.append({'id':out.name,'collection':directory,'issue':'Unfinished process; restart under a new ID after review'})
                    if recover:
                        record.update(status='interrupted',error='Process exited without final receipt',recovered_at=now())
                        write(path,record)
    for r in records(p):
        out=p/'experiments'/r['experiment_id']
        if r['status']=='running':
            issues.append({'id':r['experiment_id'],'issue':'unfinished process; no writer holds project lock'})
            if recover:
                r.update(status='interrupted',error='Process exited without final receipt',recovered_at=now())
                if r.get('attempts'): r['attempts'][-1].update(status='interrupted',ended_at=now())
                write(out/'record.json',r)
                s.update(stage='H5',alert={'reason':r['error'],'experiment':r['experiment_id'],'date':now()})
        for receipt in out.glob('fold_*.complete.json'):
            for name,h in read(receipt)['artifacts'].items():
                if not (out/name).exists() or sha(out/name)!=h:
                    issues.append({'id':r['experiment_id'],'issue':'corrupt fold artifact','file':name})
        if r['status']=='completed':
            for name,h in r.get('artifacts',{}).items():
                if not (out/name).exists() or sha(out/name)!=h:
                    issues.append({'id':r['experiment_id'],'issue':'corrupt completed artifact','file':name})
    if recover and issues:
        s.update(stage='H5',alert={'reason':'Recovery/integrity review required','issues':issues,'date':now()})
        refresh(p,c,s)
    return {'issues':issues,'recovery_applied':recover,'next':'Review H5. Only a compatible Core experiment with an existing record can resume.'}

def status(root):
    """Read-only bounded metadata view: training always rehashes full inputs."""
    p,c,s=project(root)
    rs=records(p)
    snap=s.get('snapshot',{})
    unchanged=all(Path(f).exists() and [Path(f).stat().st_size,Path(f).stat().st_mtime_ns]==v for f,v in snap.get('stats',{}).items())
    unchanged=unchanged and snap.get('competition')==digest(c)
    unchanged=unchanged and snap.get('validation')==(sha(p/'validation.json') if (p/'validation.json').exists() else None)
    unchanged=unchanged and snap.get('folds')==(sha(p/'validation_folds.json') if (p/'validation_folds.json').exists() else None)
    valid=[r for r in rs if r['status']=='completed' and r['context']==snap.get('context') and r['validation_token']==snap.get('validation_token')] if unchanged else []
    best=sorted(valid,key=lambda r:r['cv_mean'],reverse=c['metric'] in ['auc','accuracy'])
    review_path=p/'submission_review.json'
    review=read(review_path) if review_path.is_file() else {}
    return {'stage':s.get('stage'),'best_cv':best[0]['cv_mean'] if best else UNKNOWN,
            'best_experiment':best[0]['experiment_id'] if best else UNKNOWN,
            'latest_experiment':rs[-1]['experiment_id'] if rs else UNKNOWN,
            'review_candidate':{k:review[k] for k in ('experiment','sha256') if k in review} or UNKNOWN,
            'hypothesis':rs[-1]['hypothesis'] if rs else UNKNOWN,
            'blocker':s.get('alert') or (s.get('blocking_issue') if unchanged else 'Inputs changed: audit/reapprove'),
            'next':s.get('next_step'),'learning':(s.get('learning') or [{'topic':'Validation: samples, groups and leakage'}])[-1]['topic'],
            'uninterpreted':[r['experiment_id'] for r in rs if r['status']=='completed' and not meaningful(r['interpretation'])],
            'integrity':'Metadata snapshot only; not a content integrity check. Training/approval rehash inputs.',
            'unfinished':[r['experiment_id'] for r in rs if r['status']=='running']}

def checkpoint(root,gate):
    p,c,s=project(root)
    return {'gate':gate,'what_we_know':status(root),'evidence':['competition.json','audit.json','validation_folds.json','EXPERIMENTS.md',s.get('latest_analysis','UNKNOWN')],
            'current_hypothesis':status(root)['hypothesis'],
            'options':['Accept the evidence and explicitly choose this direction','Revise the proposal using a named counterexample','Pause pending missing evidence'],
            'tradeoffs':'More folds cost compute; weaker split can inflate CV. More experiments increase selection bias.',
            'what_to_understand':{'H1':'What does one row mean? When are features available?','H2':'Which unseen samples does the split simulate?','H3':'Explain a hard OOF example and fold differences.','H4':'Predict the outcome of one controlled change.','H5':'Identify root cause before retrying.','H6':'Explain OOF alignment and meta-model leakage.','H7':'Identify the exact file, rules and remaining submission budget.','H8':'Separate project observations from transferable knowledge.'}[gate],
            'recommended_action':s.get('next_step','Review evidence'),
            'decision':'HUMAN INPUT REQUIRED; this briefing does not approve anything'}
