#!/usr/bin/env python3
"""Reproducible, explicitly simulated walkthrough; all temporary projects cleaned."""
from pathlib import Path
import argparse
import sys
import tempfile
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / 'skills/kaggle-competition/scripts'))
from core import read, write, sha
from kaggle import main


def fixture(base, task='binary', synthetic=True):
    base = Path(base); base.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(17)
    n = 180
    x = rng.normal(size=n); z = rng.normal(size=n)
    category = np.where(z > 0,'a','b')
    y = (x + .4*z + rng.normal(scale=.7,size=n) > 0).astype(int) if task == 'binary' else 2*x + .5*z + rng.normal(scale=.4,size=n)
    tr = pd.DataFrame({'id':[f'{i:05d}' for i in range(n)],'x':x,'z':z,'category':category,'group':np.arange(n)//6,'time':pd.date_range('2020-01-01',periods=n).astype(str),'target':y})
    tr.loc[::17,'x'] = np.nan
    te = tr.drop(columns='target').iloc[:30].copy()
    te['id'] = [f'{i+900:05d}' for i in range(len(te))]
    te['x'] = rng.normal(size=len(te)); te['category'] = 'unseen'
    sample = pd.DataFrame({'id':te['id'][::-1].to_numpy(),'target':0})
    tr.to_csv(base / 'train.csv',index=False); te.to_csv(base / 'test.csv',index=False); sample.to_csv(base / 'sample_submission.csv',index=False)
    intake = read(ROOT / 'skills/kaggle-competition/assets/intake.json')
    intake.update(name='Synthetic binary' if task=='binary' else 'Synthetic regression',competition='synthetic-only',adapter='tabular',task=task,metric='auc' if task=='binary' else 'rmse',target='target',id_column='id',prediction_column='target')
    intake['rules'] = {k:{'value':'allowed' if k in ['local_training','licensing'] else 'not_applicable','source':'tools/synthetic_demo.py — synthetic test rules'} for k in intake['rules']}
    intake['brief'].update(prediction_question='Predict generated target',sample_unit='independent synthetic row',metric_incentive='Evaluate ranking or numeric prediction',costliest_errors='No real-world consequence',real_world_task='NONE — test fixture',likely_misunderstanding='Synthetic scores are not Kaggle results',evidence_sources='tools/synthetic_demo.py fixture')
    write(base / 'intake.json',intake)
    project = base / 'project'
    args = ['init','--project',str(project),'--data',str(base),'--intake',str(base / 'intake.json')]
    if synthetic: args.append('--synthetic')
    invoke(args)
    return project

def invoke(args,expect=0):
    result = main(list(map(str,args)))
    if result != expect:
        raise AssertionError(f'CLI {args}: expected {expect}, got {result}')

def call(p,command,*args,expect=0):
    invoke([command,'--project',p,*args],expect)

def approve(p,gate):
    call(p,'approve','--gate',gate,'--by','SYNTHETIC TEST','--evidence','Explicit simulated test decision, not user approval','--simulated')

def validation(p,strategy='stratified'):
    v = {'strategy':strategy,'folds':3,'seed':42,'group_column':'group','time_column':'time','gap':2 if strategy=='temporal' else 0,'rationale':'Synthetic rows independent; compare controlled test folds','alternatives':'Group and temporal considered; test fixture choice only','risks':'Synthetic test does not establish a real competition split'}
    path = p.parent / 'validation.json'; write(path,v)
    call(p,'validation','--config',path)
    return path

def run_demo(base):
    p = fixture(base)
    call(p,'baseline','--id','blocked_before_h1',expect=2)
    approve(p,'H1'); validation(p)
    call(p,'baseline','--id','blocked_before_h2',expect=2)
    approve(p,'H2'); call(p,'baseline','--id','exp_001_baseline')
    call(p,'analyze','--id','exp_001_baseline','--subgroup','category')
    call(p,'interpret','--id','exp_001_baseline','--interpretation','Controlled synthetic baseline closes OOF/prediction loop; inspect category subgroup and per-fold variation before changing regularization.','--decision','keep')
    approve(p,'H3'); approve(p,'H4')
    plan = {'kind':'experiment','hypothesis':'Stronger L2 regularization may reduce variance of the sparse categorical coefficients in this controlled synthetic baseline.','changes':'C=0.25 instead of 1.0; same data, split and seed','expected_gain':'Unknown magnitude; test fold consistency','cost':'Three small CPU fits','risk':'May underfit; local CV tuning bias','why_now':'One controlled regularization change tests sensitivity after baseline OOF inspection','config':{'regularization':.25}}
    path = p.parent / 'experiment.json'; write(path,plan)
    call(p,'experiment','--id','blocked_plan','--plan',path,expect=2)
    call(p,'approve-plan','--plan',path,'--by','SYNTHETIC TEST','--evidence','Simulated approval of exactly this regularization test','--simulated')
    call(p,'experiment','--id','exp_002_regularization','--plan',path)
    call(p,'experiment','--id','blocked_reused_approval','--plan',path,expect=2)
    call(p,'analyze','--id','exp_002_regularization','--subgroup','category')
    a = read(p / 'experiments/exp_001_baseline/record.json'); b = read(p / 'experiments/exp_002_regularization/record.json')
    delta = [y['score']-x['score'] for x,y in zip(a['per_fold'],b['per_fold'])]
    call(p,'interpret','--id','exp_002_regularization','--interpretation',f'Paired synthetic fold deltas {delta}; mean delta {b["cv_mean"]-a["cv_mean"]:.6f}. One synthetic split does not establish generalization; retain baseline as reference.','--decision','reject')
    note = {'topic':'Fold-only preprocessing','origin':'exp_001_baseline pipeline','principle':'Fit imputation, scaling and categories on training folds only.','competition_role':'Prevent validation statistics affecting this synthetic baseline.','minimal_example':'Fit mean on rows [0,1], transform row [2] without recomputing mean.','reuse_when':'Supervised tasks with fold-based validation; respect group/time restrictions.','understanding_check':'Why is fitting imputation before split a leak?','learner_response':'UNKNOWN'}
    path = p.parent / 'learning.json'; write(path,note); call(p,'learn','--note',path)
    call(p,'submit','--action','prepare','--experiment','exp_001_baseline')
    call(p,'submit','--action','export',expect=2)
    approve(p,'H7'); call(p,'submit','--action','export')
    call(p,'alert','--reason','Simulated anomaly checkpoint test')
    call(p,'experiment','--id','blocked_h5','--plan',p.parent / 'experiment.json',expect=2)
    approve(p,'H5'); approve(p,'H8'); call(p,'retro')
    return {'synthetic':True,'baseline':{'cv_mean':a['cv_mean'],'cv_std':a['cv_std'],'folds':a['per_fold']},'experiment':{'cv_mean':b['cv_mean'],'cv_std':b['cv_std'],'folds':b['per_fold']},'paired_fold_deltas':delta,'approval_simulated':True,'network_submissions':0,'artifacts':{str(f.relative_to(p)):sha(f) for f in p.rglob('*') if f.is_file() and f.suffix in ['.md','.json','.csv']},'project_dashboard':(p / 'PROJECT_DASHBOARD.md').read_text(),'retrospective':(p / 'PROJECT_RETROSPECTIVE.md').read_text()}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='Write the synthetic receipt to this JSON file')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='kaggle-synthetic-') as d:
        result = run_demo(d)
    print('PASS: synthetic workflow completed. Simulated approvals, zero Kaggle submissions.')
    print(f"Synthetic mean AUC: baseline {result['baseline']['cv_mean']:.4f}, "
          f"regularization experiment {result['experiment']['cv_mean']:.4f}.")
    if args.report is not None:
        write(args.report, result)
        print(f'Report: {args.report.resolve()}')
