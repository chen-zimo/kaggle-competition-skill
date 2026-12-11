"""Replay trusted fold checkpoints against current hash-matching local inputs."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from core import *
from lifecycle import environment
from modeling import csv_with_ids,dataset,model_features,predict_values,validate_submission
from reporting import verified_record

def replay(root,name,output):
    p,c,_=project(root);out,r=verified_record(p,name,{'config.json','environment.json','submission.csv'})
    output=Path(output).resolve()
    require(output.is_relative_to(p) and output.suffix=='.csv','Replay requires a .csv output inside the project')
    receipt_path=output.with_suffix('.receipt.json')
    require(not output.exists() and not receipt_path.exists(),'Never overwrite replay output or receipt')
    require(r['context']==context(c),'Original competition/data required for replay')
    saved=read(out/'config.json');require(saved['file_hashes']==files(c),'Data identity mismatch')
    archived_env=read(out/'environment.json')
    current_env=environment()
    necessary={'python','numpy','pandas','scikit-learn','joblib'}
    require(necessary <= set(archived_env) and all(current_env.get(k)==archived_env[k] for k in necessary),
            'Replay requires matching archived Python and model-library versions')
    _,te,sample=dataset(c);cfg=saved['plan']['config'].copy()
    folds = [f['fold'] for f in r['per_fold']]
    require(folds and folds==list(range(len(folds))), 'Unexpected checkpoint fold IDs')
    required = {f'fold_{i}.joblib' for i in folds}
    if cfg.get('feature_module'):
        required.add('source/project_features.py')
        cfg['feature_module']=str(out/'source/project_features.py')
    require(required <= set(r['artifacts']), 'Replay manifest lacks a checkpoint or archived feature hook')
    x=model_features(te,saved['features'],cfg)
    require(list(x.columns)==saved.get('derived_features',saved['features']),'Replay feature schema mismatch')
    pred=[]
    for fold in folds:
        # verified_record checked every checkpoint before deserialization.
        model=joblib.load(out/f'fold_{fold}.joblib')
        pred.append(predict_values(model,x,c['task'],cfg))
    average=np.mean(pred,axis=0)
    if c['metric']=='accuracy': average=(average>=.5).astype(int)
    mapping=pd.Series(average,index=te[c['id_column']])
    result=sample.copy();result[c['prediction_column']]=sample[c['id_column']].map(mapping)
    original=csv_with_ids(out/'submission.csv',c['id_column'])
    require(result[c['id_column']].tolist()==original[c['id_column']].tolist() and
            np.allclose(result[c['prediction_column']],original[c['prediction_column']],rtol=1e-12,atol=1e-12),
            'Replayed predictions differ from the archived submission')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.replay-') as temp:
        staged=Path(temp)/'submission.csv'
        result.to_csv(staged,index=False)
        info=validate_submission(c,staged)
        receipt={**info,'experiment':name,'status':'passed','check':'Replayed fold checkpoints match saved submission to 1e-12',
                 'source_artifact':str(out/'submission.csv'),'external_submission':False,'date':now()}
        publish_new(output,staged.read_bytes())
        try:
            publish_new(receipt_path,(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n').encode())
        except BaseException:
            output.unlink()
            raise
    return receipt
