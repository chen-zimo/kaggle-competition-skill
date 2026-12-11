"""Deliberately narrow tabular reference adapter: binary and regression CSV."""
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score, mean_squared_error, mean_absolute_error
from core import *
from csv_inputs import check_ids, csv_layout, csv_with_ids

METRICS = {'binary': ['auc','logloss','accuracy'], 'regression': ['rmse','mae','rmse_log','rmsle']}

def check_prediction_domain(values, task, metric, *, submission=False, labels=None):
    require(np.isfinite(values).all(), 'Predictions must be finite')
    if task == 'binary':
        require(((values >= 0) & (values <= 1)).all(), 'Binary predictions out of range')
        if submission and metric == 'accuracy':
            require(np.isin(values,[0,1]).all(), 'Accuracy submission requires class labels')
    if task == 'multiclass':
        require(labels and np.isin(values,labels).all(), 'Multiclass submission requires labels from the explicit class set')
    if metric == 'rmse_log':
        require((values > 0).all(), 'RMSE-log requires strictly positive values')
    if metric == 'rmsle':
        require((values >= 0).all(), 'RMSLE requires nonnegative values')

def score(y, pred, metric):
    if metric == 'auc': return float(roc_auc_score(y,pred))
    if metric == 'logloss': return float(log_loss(y,pred,labels=[0,1]))
    if metric == 'accuracy': return float(accuracy_score(y,np.asarray(pred) >= .5))
    if metric == 'rmse': return float(math.sqrt(mean_squared_error(y,pred)))
    if metric == 'mae': return float(mean_absolute_error(y,pred))
    if metric in ['rmse_log','rmsle']:
        y,pred=np.asarray(y),np.asarray(pred)
        require(np.isfinite(y).all() and np.isfinite(pred).all(), 'Log metric requires finite values')
        require((y>0).all() and (pred>0).all() if metric=='rmse_log' else (y>=0).all() and (pred>=0).all(), 'Log metric domain violation')
        transform=np.log if metric=='rmse_log' else np.log1p
        return float(np.sqrt(np.mean((transform(y)-transform(pred))**2)))
    raise Stop('Unsupported metric: implement/test exact competition metric')

def dataset(c):
    for role in ['train','test','sample_submission']:
        require(c['files'][role] != UNKNOWN, f'UNKNOWN {role}')
    target, ident = c['target'], c['id_column']
    tr, te, sample = (csv_with_ids(c['files'][role], ident, strict_rows=True) for role in ['train','test','sample_submission'])
    require(target in tr and target not in te, 'target must exist only in train')
    require(len(tr) > 5 and len(te) > 0, 'Too few rows')
    for frame in [tr,te,sample]:
        check_ids(frame, ident)
    require(len(te) == len(sample) and set(te[ident]) == set(sample[ident]), 'Sample submission IDs do not match test')
    require(c['prediction_column'] in sample and list(sample.columns) == [ident,c['prediction_column']], 'Adapter supports exactly ID + one prediction column, in that order')
    y = tr[target]
    require(y.notna().all(), 'Target contains missing values')
    require(c['task'] in METRICS and c['metric'] in METRICS[c['task']], 'Unsupported task/metric combination')
    if c['task'] == 'binary':
        require(set(y.unique()) == {0,1}, 'Binary reference adapter requires explicit labels 0/1')
    else:
        require(pd.api.types.is_numeric_dtype(y) and np.isfinite(y).all(), 'Regression target must be finite numeric')
        check_prediction_domain(y.to_numpy(), c['task'], c['metric'])
    return tr, te, sample

def splits(tr, c, v, features):
    n = v['folds']
    require(isinstance(n,int) and 2 <= n <= 10, 'folds must be 2..10')
    method = v['strategy']
    y = tr[c['target']]
    if method == 'random':
        iterator = KFold(n,shuffle=True,random_state=v['seed']).split(tr)
    elif method == 'stratified':
        require(c['task'] == 'binary', 'Stratification implemented for binary only')
        require(y.value_counts().min() >= n, 'Too few examples per class for folds')
        iterator = StratifiedKFold(n,shuffle=True,random_state=v['seed']).split(tr,y)
    elif method == 'group':
        group = v['group_column']
        require(group != c['target'] and group in tr and tr[group].notna().all(), 'Group column missing/null or uses the prediction target')
        require(tr[group].nunique() >= n, 'Not enough groups')
        iterator = GroupKFold(n).split(tr,y,tr[group])
    elif method == 'temporal':
        col = v['time_column']
        require(col != c['target'] and col in tr, 'Time column missing or uses the prediction target')
        ts = pd.to_datetime(tr[col], errors='raise', utc=True)
        require(ts.notna().all(), 'Time column contains nulls')
        gap, unit, test_size = v.get('gap',0), v.get('time_split_unit','row'), v.get('test_size')
        require(type(gap) is int and gap >= 0, 'Temporal gap must be a nonnegative integer')
        require(unit in ['row','timestamp'], 'Temporal split unit must be row or timestamp')
        require(test_size is None or (type(test_size) is int and test_size > 0), 'Temporal test size must be a positive integer')
        order = np.argsort(ts.to_numpy(), kind='stable')
        boundaries = np.arange(len(order)+1)
        if unit == 'timestamp':
            sorted_times = ts.iloc[order].array
            changes = np.flatnonzero(sorted_times[1:] != sorted_times[:-1]) + 1
            boundaries = np.r_[0,changes,len(order)]
        iterator = [(order[boundaries[a[0]]:boundaries[a[-1]+1]],
                     order[boundaries[b[0]]:boundaries[b[-1]+1]])
                    for a,b in TimeSeriesSplit(n_splits=n,gap=gap,test_size=test_size).split(boundaries[:-1])]
    else:
        raise Stop('Unsupported validation strategy')
    result = []
    hashes = pd.util.hash_pandas_object(tr[features],index=False)
    for a,b in iterator:
        require(len(a) and len(b), 'Empty fold')
        require(not set(a) & set(b), 'Fold overlap')
        if method == 'temporal':
            require(ts.iloc[a].max() < ts.iloc[b].min(), 'Temporal split divides tied timestamps; use time_split_unit=timestamp')
        if method == 'group':
            require(not set(tr.iloc[a][v['group_column']]) & set(tr.iloc[b][v['group_column']]), 'Entity leakage')
        overlap = set(hashes.iloc[a]) & set(hashes.iloc[b])
        require(not overlap or meaningful(v.get('duplicate_rationale')), 'Exact feature duplicates across folds; fix split or document justified duplicate_rationale at H2')
        if c['task'] == 'binary':
            require(y.iloc[a].nunique() == 2 and y.iloc[b].nunique() == 2, 'Single-class fold: revisit validation')
        result.append((np.asarray(a),np.asarray(b)))
    return result

def pipeline(x, task, config):
    family=config.get('model','linear')
    num = list(x.select_dtypes(include=['number','bool']).columns)
    cat = [c for c in x if c not in num]
    prep = ColumnTransformer([
        ('numeric', Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),num),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=family!='gradient_boosting'))]),cat)
    ])
    if family=='linear':
        model = LogisticRegression(C=config['regularization'],max_iter=config['max_iter'],random_state=config['seed']) if task == 'binary' else Ridge(alpha=config['regularization'],solver='lsqr')
    elif family=='dummy':
        model=DummyClassifier(strategy='prior') if task=='binary' else DummyRegressor(strategy='median')
    elif family=='random_forest':
        cls=RandomForestClassifier if task=='binary' else RandomForestRegressor
        model=cls(n_estimators=config.get('n_estimators',200),max_depth=config.get('max_depth'),min_samples_leaf=config.get('min_samples_leaf',3),random_state=config['seed'],n_jobs=2)
    elif family=='gradient_boosting':
        cls=GradientBoostingClassifier if task=='binary' else GradientBoostingRegressor
        extra={}
        if 'loss' in config:
            require(task=='regression','Explicit robust loss supports regression GB only')
            extra['loss']=config['loss']
        model=cls(n_estimators=config.get('n_estimators',150),max_depth=config.get('max_depth',2),min_samples_leaf=config.get('min_samples_leaf',8),learning_rate=config.get('learning_rate',.05),random_state=config['seed'],**extra)
        prep.sparse_threshold=0
    else:
        raise Stop('Unsupported model family')
    result=Pipeline([('preprocess',prep),('model',model)])
    transform=config.get('target_transform','none')
    if transform!='none':
        require(task=='regression','Target transforms require regression')
        result=TransformedTargetRegressor(regressor=result,func=np.log1p if transform=='log1p' else np.log,inverse_func=np.expm1 if transform=='log1p' else np.exp)
    return result

def prepare_features(frame,config):
    """Optional trusted project hook: stateless, label-free row transformations only.

    Learned imputation/encoding/scaling belong in pipeline.fit on each fold.
    The source file is hashed in compute identity and copied into every run.
    """
    path=config.get('feature_module')
    if not path: return frame.copy()
    import importlib.util
    name='project_features_'+sha(path)[:16]
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    exec(compile(Path(path).read_bytes(),str(path),'exec'),module.__dict__)
    result=module.build(frame.copy(),config.get('feature_set','base'))
    require(isinstance(result,pd.DataFrame) and result.index.equals(frame.index),'Feature hook changed row order/count')
    require(result.columns.is_unique and len(result.columns)>0,'Invalid feature output schema')
    return result

def model_features(frame, columns, config):
    result = frame[columns].copy()
    for col in result:
        if pd.api.types.is_numeric_dtype(result[col]):
            require(not np.isinf(result[col]).any(), f'{col}: infinite values')
        else:
            result[col] = result[col].astype(object).where(result[col].notna(), np.nan)
    return prepare_features(result, config)

def reject_target_copy(frame, target):
    for col in frame:
        matches = frame[col].eq(target).fillna(False)
        require(not matches.all(), f'{col}: exact target copy')

def fold_artifacts(index):
    return {f'fold_{index}_indices.npz', f'fold_{index}_predictions.npz', f'fold_{index}.joblib'}

def predict_values(model,frame,task,config):
    result=model.predict_proba(frame)[:,1] if task=='binary' else model.predict(frame)
    if config.get('prediction_floor') is not None:
        result=np.maximum(result,config['prediction_floor'])
    return result

def checked_plan(plan):
    rationale_fields = ('hypothesis','changes','expected_gain','cost','risk','why_now')
    require(isinstance(plan, dict) and set(plan) <= {'kind','config','rerun_reason',*rationale_fields},
            'Unknown experiment plan fields')
    require(plan.get('kind') == 'experiment', 'Formal plan kind must be experiment')
    for k in rationale_fields:
        require(meaningful(plan.get(k)), f'Plan requires {k}')
    cfg = plan.get('config',{})
    require(isinstance(cfg, dict) and set(cfg) <= {'seed','regularization','max_iter','drop_columns','model','n_estimators','max_depth','min_samples_leaf','learning_rate','target_transform','prediction_floor','feature_module','feature_set','loss'}, 'Invalid config or unknown config key')
    cfg = {'seed':42,'regularization':1.,'max_iter':500,'drop_columns':[],**cfg}
    require(isinstance(cfg['seed'],int) and 0 <= cfg['seed'] < 2**32, 'Invalid seed')
    require(isinstance(cfg['regularization'],(int,float)) and math.isfinite(cfg['regularization']) and cfg['regularization'] > 0, 'regularization must be positive finite')
    require(isinstance(cfg['max_iter'],int) and 1 <= cfg['max_iter'] <= 10000, 'max_iter outside 1..10000')
    require(isinstance(cfg['drop_columns'],list) and all(isinstance(x,str) for x in cfg['drop_columns']), 'drop_columns must be string list')
    cfg['regularization']=float(cfg['regularization'])
    cfg['drop_columns']=sorted(set(cfg['drop_columns']))
    require(cfg.get('model','linear') in ['linear','dummy','random_forest','gradient_boosting'],'Unknown model family')
    require(cfg.get('target_transform','none') in ['none','log','log1p'],'Unknown target transform')
    if 'loss' in cfg: require(cfg.get('model')=='gradient_boosting' and cfg['loss'] in ['squared_error','huber'],'Unsupported explicit loss')
    for k,lo,hi in [('n_estimators',1,1000),('max_depth',1,30),('min_samples_leaf',1,200)]:
        if k in cfg and cfg[k] is not None: require(isinstance(cfg[k],int) and lo<=cfg[k]<=hi,'Invalid '+k)
    if 'learning_rate' in cfg: require(isinstance(cfg['learning_rate'],(int,float)) and 0<cfg['learning_rate']<=1,'Invalid learning_rate')
    if cfg.get('prediction_floor') is not None: require(isinstance(cfg['prediction_floor'],(int,float)) and np.isfinite(cfg['prediction_floor']),'Invalid prediction floor')
    if cfg.get('feature_module'):
        require(isinstance(cfg['feature_module'],str) and Path(cfg['feature_module']).is_file(),'Missing project feature module')
        cfg['feature_module']=str(Path(cfg['feature_module']).resolve())
    require(isinstance(cfg.get('feature_set','base'),str),'Invalid feature_set')
    plan = {**plan, 'config':cfg}
    return plan

def run(root, name, plan=None, resume=False):
    p,c,s = project(root)
    safe_id(name)
    require(c['adapter'] == 'tabular', 'This adapter is guidance-only; implement domain trainer and checks before training')
    require(not s.get('alert'), 'H5 active: resolve anomaly before more training')
    check(p,c,s,'H1'); check(p,c,s,'H2')
    rules_for(c,'train')
    tr,te,sample = dataset(c)
    v = read(p / 'validation.json')
    prior = read(p/'experiments'/name/'record.json') if resume else None
    if resume:
        require(prior['status'] in ['failed','interrupted'], 'Only failed/interrupted experiments can resume; doctor first for abandoned runs')
        require(prior.get('fingerprint'), 'V1 run has no recovery contract; use a new experiment ID')
        plan = {k:prior[k] for k in ['kind','hypothesis','changes','config']} | {k:prior[k] for k in ['expected_gain','cost','risk','why_now','rerun_reason'] if k in prior}
    if plan is None:
        existing = [r for r in records(p) if r['kind'] == 'baseline' and r['status'] == 'completed' and r['validation_token'] == validation_token(p,c)]
        require(not existing, 'Baseline already exists; use a hypothesis experiment')
        plan = {'kind':'baseline','hypothesis':'A fold-fitted linear model can establish a reproducible reference and expose data/validation issues.','changes':'Minimal linear baseline; no search','config':{'seed':v['seed'],'regularization':1.,'max_iter':500,'drop_columns':[]}}
    elif plan['kind'] == 'experiment':
        check(p,c,s,'H3'); check(p,c,s,'H4')
        plan = checked_plan(plan)
        expected = plan_token(p,c,s,plan)
        approved = s.get('plan_approvals',{}).get(expected)
        require(approved, 'Exact experiment plan, feature source and H4 evidence require approval')
        if resume:
            require(prior.get('plan_approval_token') == expected and approved.get('used_by') == name,
                    'Resume requires the original plan approval for this experiment')
        else:
            require(not approved.get('used_by'), 'Plan approval already used: approve a distinct plan')
    elif plan['kind']=='baseline':
        existing=[r for r in records(p) if r['kind']=='baseline' and r['status']=='completed' and r['validation_token']==validation_token(p,c)]
        require(resume or not existing,'Baseline already exists; use a hypothesis experiment')
        if not resume:
            plan=checked_plan({**plan,'kind':'experiment'})
            plan['kind']='baseline'
    else:
        raise Stop('Unknown experiment kind')
    cfg = plan['config']
    hook = cfg.get('feature_module')
    if hook:
        require(Path(hook).resolve().is_relative_to(p), 'Feature module must be inside the project')
    drops = {c['target'],c['id_column'],v.get('group_column'),v.get('time_column'),*cfg['drop_columns']}
    require(set(cfg['drop_columns']) <= set(tr.columns), 'drop_columns contains unknown column')
    features = [col for col in tr if col not in drops]
    require(features and set(features) <= set(te.columns), 'Feature schema mismatch or empty features')
    require(set(te.columns) - {c['id_column'],v.get('group_column'),v.get('time_column'),*cfg['drop_columns']} == set(features), 'Unexpected test feature columns')
    from lifecycle import checked_folds, computation, environment
    split = checked_folds(p,c,v)
    proposed = splits(tr,c,v,features)
    require(all(np.array_equal(a,aa) and np.array_equal(b,bb) for (a,b),(aa,bb) in zip(split,proposed)) and len(split)==len(proposed), 'Stored fold assignments differ from split implementation')
    split_digest = digest([{'train':a.tolist(),'valid':b.tolist()} for a,b in split])
    fingerprint = computation(c,split_digest,cfg)
    vt, ctx = validation_token(p,c), context(c)
    for col in features:
        require(pd.api.types.is_numeric_dtype(tr[col]) == pd.api.types.is_numeric_dtype(te[col]), f'{col}: train/test dtype mismatch')
    reject_target_copy(tr[features], tr[c['target']])
    x,xt=model_features(tr,features,cfg),model_features(te,features,cfg)
    require(list(x.columns)==list(xt.columns),'Derived train/test schema differs')
    reject_target_copy(x, tr[c['target']])
    if cfg.get('target_transform') in ['log','log1p']:
        y = tr[c['target']]
        require(c['task']=='regression' and ((y > 0).all() if cfg['target_transform']=='log' else (y > -1).all()),
                'Regression target outside configured transform domain')
    if plan['kind'] == 'experiment':
        require(expected == plan_token(p,c,s,plan), 'Approved plan evidence changed during preflight')
    duplicates = [r for r in records(p) if r.get('fingerprint')==fingerprint]
    require(resume or not duplicates or meaningful(plan.get('rerun_reason')), 'Equivalent compute already attempted: '+str([(r['experiment_id'],r['status'],r.get('decision')) for r in duplicates])+'; inspect it or approve a plan with rerun_reason')
    if resume:
        require(prior['fingerprint']==fingerprint and prior['context']==context(c), 'Resume requires identical code/environment/data/config/validation')
    out = p / 'experiments' / name
    require(resume or not out.exists(), 'Experiment ID already used: never overwrite')
    out.mkdir(parents=True,exist_ok=resume)
    started = time.perf_counter()
    rec = prior or {'experiment_id':name,'date':now(),**plan,'git':git_info(p),'context':ctx,'validation_token':vt,'validation':v,'status':'running','runtime_seconds':None,'hardware':{'system':platform.platform(),'machine':platform.machine(),'cpu_count':os.cpu_count()},'interpretation':'PENDING','decision':'PENDING','notes':''}
    rec.pop('error',None)
    rec.update(status='running',fingerprint=fingerprint)
    if plan['kind'] == 'experiment':
        rec['plan_approval_token'] = expected
    rec.setdefault('attempts',[]).append({'number':len(rec.get('attempts',[]))+1,'started_at':now(),'status':'running','resume':resume})
    write(out / 'record.json',rec)
    try:
        if plan['kind'] == 'experiment' and not resume:
            approved['used_by'] = name
            write(p / 'state.json',s)
        write(out / 'config.json',{'competition':c,'validation':v,'plan':plan,'features':features,'derived_features':list(x.columns),'file_hashes':files(c)})
        write(out / 'environment.json',environment())
        src = out / 'source'; src.mkdir(exist_ok=resume)
        for f in Path(__file__).parent.glob('*.py'):
            shutil.copy2(f,src / f.name)
        if cfg.get('feature_module'):
            shutil.copy2(cfg['feature_module'],src/'project_features.py')
        require(fingerprint == computation(c,split_digest,cfg), 'Inputs, runner or environment changed during preflight')
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        y = tr[c['target']].to_numpy()
        oof = np.full(len(tr),np.nan); fold_ids = np.full(len(tr),-1,dtype=int)
        test_preds, fold_results = [], []
        for i,(a,b) in enumerate(split):
            receipt = out / f'fold_{i}.complete.json'
            if resume and receipt.exists():
                saved = read(receipt)
                require(saved['fingerprint']==fingerprint, 'Fold fingerprint mismatch')
                require(set(saved['artifacts']) == fold_artifacts(i), 'Incomplete fold manifest')
                for filename,h in saved['artifacts'].items():
                    require((out/filename).exists() and sha(out/filename)==h, 'Corrupt fold artifact: '+filename)
                with np.load(out / f'fold_{i}_predictions.npz',allow_pickle=False) as arrays:
                    pred=arrays['valid']; tp=arrays['test']
                with np.load(out / f'fold_{i}_indices.npz',allow_pickle=False) as arrays:
                    require(np.array_equal(arrays['train'],a) and np.array_equal(arrays['valid'],b), 'Saved fold indices differ')
            else:
                model = pipeline(x,c['task'],cfg)
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning)
                    model.fit(x.iloc[a], y[a])
                pred = predict_values(model,x.iloc[b],c['task'],cfg)
                tp = predict_values(model,xt,c['task'],cfg)
                check_prediction_domain(pred,c['task'],c['metric'])
                check_prediction_domain(tp,c['task'],c['metric'])
                np.savez_compressed(out / f'fold_{i}_indices.npz',train=a,valid=b)
                np.savez_compressed(out / f'fold_{i}_predictions.npz',valid=pred,test=tp)
                joblib.dump(model,out / f'fold_{i}.joblib')
                write(receipt,{'fingerprint':fingerprint,'artifacts':{n:sha(out/n) for n in sorted(fold_artifacts(i))},'completed_at':now()})
            require(pred.shape == (len(b),) and tp.shape == (len(te),), 'Unexpected fold prediction shape')
            check_prediction_domain(pred,c['task'],c['metric'])
            check_prediction_domain(tp,c['task'],c['metric'])
            oof[b] = pred; fold_ids[b] = i
            test_preds.append(tp)
            fold_results.append({'fold':i,'score':score(y[b],pred,c['metric']),'train_rows':len(a),'valid_rows':len(b)})
        require(validation_token(p,c) == vt and computation(c,split_digest,cfg) == fingerprint, 'Data, config, runner or environment changed during training')
        predicted = np.mean(test_preds,axis=0)
        require(np.isfinite(predicted).all(), 'Nonfinite test predictions')
        pd.DataFrame({'row':np.arange(len(tr)),'id':tr[c['id_column']],'target':y,'prediction':oof,'fold':fold_ids}).to_csv(out / 'oof.csv',index=False)
        pd.DataFrame({c['id_column']:te[c['id_column']],'prediction':predicted}).to_csv(out / 'test_predictions.csv',index=False)
        if c['metric'] == 'accuracy': predicted = (predicted >= .5).astype(int)
        mapping = pd.Series(predicted,index=te[c['id_column']])
        sub = sample.copy(); sub[c['prediction_column']] = sample[c['id_column']].map(mapping)
        sub.to_csv(out / 'submission.csv',index=False)
        validate_submission(c,out / 'submission.csv')
        scores = [f['score'] for f in fold_results]
        covered = np.isfinite(oof)
        rec.update(status='completed',cv_mean=float(np.mean(scores)),cv_std=float(np.std(scores)),per_fold=fold_results,pooled_oof_score=score(y[covered],oof[covered],c['metric']),oof_coverage=float(covered.mean()),result='Measured local CV; interpretation required',runtime_seconds=time.perf_counter()-started)
        rec['artifacts'] = {str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file() and f.name != 'record.json'}
        s['stage'] = 'H3' if plan['kind'] == 'baseline' else 'analysis'
        s['blocking_issue'] = '请解释各折差异及 OOF 失败样本；不可只报告分数变化'
        s['next_step'] = 'analyze，然后提交 interpretation / decision；baseline 后参与 H3'
    except BaseException as exc:
        rec.update(status='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed',error=f'{type(exc).__name__}: {exc}',runtime_seconds=time.perf_counter()-started,result='Failed; no valid score')
        s['alert'] = {'reason':rec['error'],'experiment':name,'date':now()}
        s['stage'] = 'H5'
        raise
    finally:
        rec['attempts'][-1].update(status=rec['status'],ended_at=now(),runtime_seconds=time.perf_counter()-started,error=rec.get('error'))
        write(out / 'record.json',rec)
        refresh(p,c,s)
    return rec

def validate_submission(c,path,labels=None,row_number_ids=False):
    # Compare textual IDs exactly to retain leading zeroes and detect ordering mistakes.
    ids = c['id_column']; col = c['prediction_column']
    for role in ['test','sample_submission']:
        require(c['files'][role]!=UNKNOWN, f'Provide a verified {role} CSV')
    require(c['task'] in METRICS and c['metric'] in METRICS[c['task']] or
            c['task']=='multiclass' and c['metric']=='accuracy' and labels,
            'Unsupported prediction contract; supply explicit multiclass accuracy labels or use a domain checker')
    require(ids!=col, 'ID and prediction columns must differ')
    sample = csv_with_ids(c['files']['sample_submission'],ids,strict_rows=True)
    require(list(sample.columns)==[ids,col] and len(sample)>0, 'Sample contract requires ID + one prediction column')
    sub = csv_with_ids(path,ids,strict_rows=True)
    for frame in [sample,sub]:
        check_ids(frame,ids)
    if row_number_ids:
        header,count = csv_layout(c['files']['test'],count_records=True)
        require(ids not in header, 'Use the explicit test ID column when present')
        expected_ids = {str(index) for index in range(1,count+1)}
    else:
        test = csv_with_ids(c['files']['test'],ids,strict_rows=True,usecols=[ids])
        check_ids(test,ids)
        expected_ids = set(test[ids])
    require(set(sample[ids])==expected_ids, 'Sample submission IDs do not match test')
    require(list(sub.columns) == list(sample.columns) and len(sub) == len(sample), 'Submission columns/row count mismatch')
    require(sub[ids].tolist() == sample[ids].tolist(), 'Submission ID order/content mismatch')
    a = pd.to_numeric(sub[col],errors='coerce')
    require(a.notna().all() and np.isfinite(a).all(), 'Submission has missing/nonfinite predictions')
    check_prediction_domain(a.to_numpy(),c['task'],c['metric'],submission=True,labels=labels)
    return {'rows':len(sub),'columns':list(sub.columns),'sha256':sha(path)}
