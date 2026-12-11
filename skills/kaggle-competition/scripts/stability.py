"""Finite paired split-seed study; shared folds, fixed model seeds, no search."""
import time
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from core import *
from modeling import csv_with_ids,dataset,model_features,pipeline,predict_values,score,splits
from lifecycle import checked_folds,environment
from reporting import verified_record

def study(root,name,ids,seeds,group_column=None):
    p,c,s=project(root);safe_id(name)
    check(p,c,s,'H4');rules_for(c,'train')
    require(not s.get('alert'),'Resolve alert before stability study')
    require(len(set(ids))==len(ids) and 1<=len(ids)<=4,'Use 1..4 unique model references')
    require(2<=len(seeds)<=10 and len(set(seeds))==len(seeds),'Use 2..10 distinct split seeds')
    require(all(isinstance(n,int) and 0<=n<2**32 for n in seeds),'Invalid split seeds')
    v=read(p/'validation.json')
    require(v['strategy'] in ['random','stratified'],'This study estimates shuffled split sensitivity only')
    tr,_,_=dataset(c);y=tr[c['target']].to_numpy();inputs={};configs={};reference={};group_inputs={}
    features=[col for col in tr if col not in {c['id_column'],c['target'],v.get('group_column'),v.get('time_column')}]
    primary = checked_folds(p,c,v)
    pairs_by_seed = {seed: primary if seed==v['seed'] else splits(tr,c,{**v,'seed':seed},features) for seed in seeds}
    group_pairs = None
    if group_column:
        require(group_column in tr and group_column not in {c['target'],c['id_column']},
                'Sensitivity group must be an available non-target, non-ID column')
        group_pairs = splits(tr,c,{**v,'strategy':'group','group_column':group_column},[col for col in features if col!=group_column])
    for ident in ids:
        out,r=verified_record(p,ident,{'config.json','oof.csv'})
        require(r['context']==context(c) and r['validation_token']==validation_token(p,c),'Stale reference')
        saved=read(out/'config.json');cfg=saved['plan']['config']
        if cfg.get('feature_module'):
            require('source/project_features.py' in r['artifacts'], 'Archived feature hook is missing from the manifest')
            cfg={**cfg,'feature_module':str(out/'source/project_features.py')}
        x=model_features(tr,saved['features'],cfg)
        if group_pairs is not None:
            columns = [col for col in saved['features'] if col!=group_column]
            require(columns, 'No features remain after excluding the sensitivity group')
            group_inputs[ident]=model_features(tr,columns,cfg)
        inputs[ident]=x;configs[ident]=cfg;reference[ident]=r
    dest=p/'validation_studies'/name;require(not dest.exists(),'Study ID already used; never overwrite')
    dest.mkdir(parents=True)
    # Preserve the executable study and exact reference plans, not just hashes.
    source=dest/'source';source.mkdir()
    for f in Path(__file__).parent.glob('*.py'): shutil.copy2(f,source/f.name)
    for ident in ids:
        shutil.copy2(p/'experiments'/ident/'config.json',source/f'{ident}.config.json')
        hook=p/'experiments'/ident/'source/project_features.py'
        if hook.exists(): shutil.copy2(hook,source/f'{ident}.features.py')
    start=time.perf_counter();ctx=context(c)
    record={'id':name,'status':'running','date':now(),'h4_decision':s['approvals']['H4'],
            'hypothesis':'Apparent gains may change sign under shared alternative splits',
            'reference_ids':ids,'split_seeds':seeds,'model_seeds':{n:configs[n]['seed'] for n in ids},
            'context':ctx,'validation_token':validation_token(p,c),'environment':environment(),
            'source':{f.name:sha(f) for f in Path(__file__).parent.glob('*.py')},'results':[],'group_results':[]}
    write(dest/'record.json',record)
    try:
        for seed in seeds:
            pairs=pairs_by_seed[seed]
            write(dest/f'folds_seed_{seed}.json',{'ids':tr[c['id_column']].tolist(),'folds':[{'train':a.tolist(),'valid':b.tolist()} for a,b in pairs]})
            for ident in ids:
                # Primary seed is already measured; reuse exact saved held-out asset.
                if seed==v['seed']:
                    saved_oof=csv_with_ids(p/'experiments'/ident/'oof.csv','id')
                    fold_ids=np.full(len(tr),-1,dtype=int)
                    for i,(_,b) in enumerate(pairs): fold_ids[b]=i
                    require(saved_oof['id'].tolist()==tr[c['id_column']].tolist() and np.array_equal(saved_oof['fold'],fold_ids),
                            'Reference OOF IDs or fold assignments do not match approved validation')
                    oof=saved_oof.prediction.to_numpy()
                    fold_scores=[f['score'] for f in reference[ident]['per_fold']]
                    measured=[score(y[b],oof[b],c['metric']) for _,b in pairs]
                    require(len(fold_scores)==len(measured) and np.allclose(fold_scores,measured,atol=1e-12,rtol=1e-12),
                            'Reference fold scores do not match saved held-out predictions')
                else:
                    oof=np.full(len(tr),np.nan);fold_scores=[]
                    for a,b in pairs:
                        model=pipeline(inputs[ident],c['task'],configs[ident]);model.fit(inputs[ident].iloc[a],y[a])
                        pred=predict_values(model,inputs[ident].iloc[b],c['task'],configs[ident])
                        oof[b]=pred;fold_scores.append(score(y[b],pred,c['metric']))
                np.save(dest/f'{ident}_seed_{seed}_oof.npy',oof,allow_pickle=False)
                record['results'].append({'model':ident,'split_seed':seed,'fold_scores':fold_scores,'mean':float(np.mean(fold_scores)),
                                          'pooled':score(y,oof,c['metric']),'reused_reference':seed==v['seed']})
                write(dest/'record.json',record)
        if group_pairs is not None:
            write(dest/'group_folds.json',{'group_column':group_column,'excluded_model_column':group_column,'ids':tr[c['id_column']].tolist(),'folds':[{'train':a.tolist(),'valid':b.tolist()} for a,b in group_pairs]})
            for ident in ids:
                oof=np.full(len(tr),np.nan);fold_scores=[]
                for a,b in group_pairs:
                    x=group_inputs[ident]
                    model=pipeline(x,c['task'],configs[ident]);model.fit(x.iloc[a],y[a])
                    pred=predict_values(model,x.iloc[b],c['task'],configs[ident]);oof[b]=pred
                    fold_scores.append(score(y[b],pred,c['metric']))
                np.save(dest/f'{ident}_group_oof.npy',oof,allow_pickle=False)
                record['group_results'].append({'model':ident,'fold_scores':fold_scores,'mean':float(np.mean(fold_scores)),'pooled':score(y,oof,c['metric'])})
        require(context(c)==ctx,'Data changed during study')
        record.update(status='completed',runtime_seconds=time.perf_counter()-start,
                      interpretation='Split-seed dispersion is not a confidence interval; seeds reuse the same sample. Group scores answer a different generalization question.',
                      artifacts={str(f.relative_to(dest)):sha(f) for f in dest.rglob('*') if f.is_file() and f.name!='record.json'})
    except BaseException as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}',runtime_seconds=time.perf_counter()-start)
        s.update(stage='H5',alert={'reason':record['error'],'experiment':name,'date':now()});refresh(p,c,s)
        raise
    finally: write(dest/'record.json',record)
    return {'id':name,'status':record['status'],'runtime_seconds':record['runtime_seconds'],'results':record['results'],'group_results':record['group_results']}
