#!/usr/bin/env python3
"""Human-gated local workflow; optional official CLI read-only reconnaissance."""
import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path
from core import *

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
MODEL_PACKAGES = ('numpy','pandas','sklearn','joblib')

def preflight(packages):
    for package in packages:
        try:
            importlib.import_module(package)
        except (ImportError,OSError) as exc:
            raise Stop(f'Dependency {package} unavailable in {sys.executable} ({type(exc).__name__}); '
                       f'install the skill dependencies with this interpreter: -m pip install -r {ASSETS / "requirements.txt"}') from None

def init(a):
    p = Path(a.project).resolve()
    reuse=getattr(a,'reuse_data_directory',False)
    require(not p.exists() or (reuse and p.is_dir() and {f.name for f in p.iterdir()}=={'data'} and (p/'data').is_dir()), 'Project destination already exists; choose a new directory, or explicitly reuse a data-only directory')
    c = read(ASSETS / 'intake.json')
    if a.intake:
        supplied = read(a.intake)
        require(set(supplied) <= set(c), 'Unknown intake fields')
        for k,v in supplied.items():
            if k in ['files','rules','brief']: c[k].update(v)
            else: c[k] = v
    require(not c.get('synthetic'), 'synthetic must be set by explicit --synthetic flag')
    c['synthetic'] = a.synthetic
    if a.competition:
        c['competition'] = a.competition
        c['name'] = a.competition.rstrip('/').split('/')[-1]
    if a.adapter: c['adapter'] = a.adapter
    c['data_dir'] = str(Path(a.data).resolve()) if a.data else c.get('data_dir',UNKNOWN)
    for k in ['train','test','sample_submission']:
        arg = getattr(a,k)
        if arg: c['files'][k] = str(Path(arg).resolve())
        elif c['files'][k] != UNKNOWN:
            base = Path(a.intake).resolve().parent if a.intake else Path.cwd()
            c['files'][k] = str((base / c['files'][k]).resolve())
        elif a.data:
            candidate = Path(a.data) / f'{k}.csv'
            if candidate.is_file(): c['files'][k] = str(candidate.resolve())
    for k in ['target','task','metric','id_column','prediction_column']:
        if getattr(a,k): c[k] = getattr(a,k)
    require(c['adapter'] in ['tabular','cv','nlp','time-series','multimodal',UNKNOWN], 'Invalid adapter')
    for k in RULE_KEYS:
        require(isinstance(c['rules'].get(k),dict) and set(c['rules'][k]) == {'value','source'}, f'Rule {k} must have value/source')
    for role, path in c['files'].items():
        require(path == UNKNOWN or Path(path).is_file(), f'Missing {role} file: {path}')
    require(not a.description or Path(a.description).is_file(), 'Description file missing')
    p.mkdir(parents=True,exist_ok=reuse)
    (p / 'experiments').mkdir()
    (p / 'analysis').mkdir()
    if a.description:
        shutil.copy2(a.description,p / 'competition_source.md')
        c['description_source'] = 'competition_source.md'
    write(p / 'competition.json',c)
    write(p / 'state.json',{'schema_version':2,'stage':'intake','approvals':{},'approval_history':[]})
    brief(p,c)
    (p / 'LEARNING_NOTES.md').write_text('# Learning Notes\n\n尚未记录知识点；遇到真实问题后使用 learn。\n')
    (p / '.gitignore').write_text('experiments/*/*.joblib\nexperiments/*/*.csv\nexperiments/*/*.npz\nanalysis/*/*.csv\nsubmission*.csv\n__pycache__/\n')
    from audit import audit
    audit(p)
    (p / 'VALIDATION.md').write_text((ASSETS / 'validation.md').read_text())
    print(f'Created {p}; STOP at H1. Unknown facts remain UNKNOWN.')

def brief(p,c):
    body = '# Problem Brief\n\n事实来自用户提供资料；脚本不从 URL 猜测规则。自动提取失败就是 UNKNOWN。\n\n'
    values = {'competition':c['competition'],'task':c['task'],'target':c['target'],'metric':c['metric'],'deadline':c['deadline'],**c['brief']}
    body += table(list(values.items()),['Question / field','Answer'])
    body += '\n## Rules — review source before related actions\n\n' + table([[k,v['value'],v['source']] for k,v in c['rules'].items()],['Rule','Value','Source'])
    body += '\n## HUMAN CHECKPOINT H1\n\n先解释一个样本代表什么、为什么这个 metric 合理、特征何时可得；结合 DATA_AUDIT 中证据，不清楚就保留 UNKNOWN。\n'
    (p / 'PROBLEM_BRIEF.md').write_text(body)

def propose(a):
    p,c,s = project(a.project)
    require(c['adapter']=='tabular', 'Core validation requires the tabular adapter; use the domain validation contract')
    check(p,c,s,'H1')
    v = read(a.config)
    require(set(v) <= {'strategy','folds','seed','group_column','time_column','gap','time_split_unit','test_size','rationale','alternatives','risks','duplicate_rationale'}, 'Unknown validation field')
    require(v.get('strategy') in ['random','stratified','group','temporal'], 'Explicit strategy required')
    require(isinstance(v.get('folds'),int) and 2 <= v['folds'] <= 10, 'folds must be 2..10')
    require(isinstance(v.get('seed'),int) and 0 <= v['seed'] < 2**32, 'Valid seed required')
    for k in ['rationale','alternatives','risks']: require(meaningful(v.get(k)), f'Validation requires {k}')
    v = {'group_column':None,'time_column':None,'gap':0,'duplicate_rationale':UNKNOWN,**v}
    require(v['strategy']=='temporal' or (not v.get('time_split_unit') and v.get('test_size') is None and v['gap']==0),
            'Gap, test size and time split unit require temporal validation')
    from lifecycle import persist_folds
    persist_folds(p,c,v)
    write(p / 'validation.json',v)
    (p / 'VALIDATION.md').write_text('# Validation proposal — H2 approval required\n\n```json\n'+json.dumps(v,ensure_ascii=False,indent=2)+'\n```\n\n'+(ASSETS / 'validation.md').read_text())
    s.update(stage='H2',blocking_issue='H2：比较候选 split 与风险，确认后才能 baseline',next_step='人工选择 validation，approve H2 记录具体理由')
    refresh(p,c,s)

def plan_approval(a):
    from modeling import checked_plan
    p,c,s = project(a.project)
    check(p,c,s,'H4')
    require(not s.get('alert'), 'Resolve H5 before approving experiments')
    require(meaningful(a.by) and meaningful(a.evidence), 'Reviewer and exact decision evidence required')
    require(not a.simulated or c['synthetic'], 'Simulated approval forbidden for real project')
    plan = checked_plan(read(a.plan))
    h = plan_token(p,c,s,plan)
    require(not s.get('plan_approvals',{}).get(h,{}).get('used_by'), 'Plan approval already used; approve a distinct plan')
    provenance=authority_entry(a.authority,a.authorization_source,'H4')
    entry = {'date':now(),'by':a.by,'evidence':a.evidence,'simulated':a.simulated,'plan':plan,'token':h,**provenance}
    s.setdefault('plan_approvals',{})[h] = entry
    s.setdefault('plan_approval_history',[]).append(entry)
    refresh(p,c,s)

def submission(a):
    from reporting import submission_candidate
    from modeling import validate_submission
    p,c,s = project(a.project)
    require(not s.get('alert'), 'H5 unresolved')
    check(p,c,s,'H3')
    if a.action == 'prepare':
        source,r = submission_candidate(p,c,a.experiment)
        info = validate_submission(c,source)
        review = {'experiment':a.experiment,'file':str(source.relative_to(p)),**info,'run_digest':digest(r),'date':now()}
        write(p / 'submission_review.json',review)
        s.update(stage='H7',next_step='核实规则、选择理由、最终文件和预算；人工 approve H7',blocking_issue='最终提交前需要 H7；脚本不会上传')
    else:
        check(p,c,s,'H7')
        rules_for(c,'export')
        review = read(p / 'submission_review.json')
        content = (p / review['file']).read_bytes()
        require(hashlib.sha256(content).hexdigest() == review['sha256'], 'Approved CSV changed before export')
        dest = p / ('submission-approved-' + review['sha256'][:12] + '.csv')
        require(not dest.exists(), 'Approved export already exists; do not overwrite')
        publish_new(dest, content)
        s.update(stage='manual upload',next_step=f'用户自行上传 {dest.name}；工具未作网络提交',blocking_issue='上传前再次核实官网规则和剩余提交次数')
        print(dest)
    refresh(p,c,s)

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command',required=True)
    ini = sub.add_parser('init'); ini.add_argument('--project',required=True)
    for k in ['competition','data','intake','description','adapter','train','test','sample-submission','target','task','metric','id-column','prediction-column']:
        ini.add_argument('--'+k)
    ini.add_argument('--synthetic',action='store_true',help='Demo data only; never use for a real competition')
    ini.add_argument('--reuse-data-directory',action='store_true',help='Initialize only when the existing directory contains data/ and nothing else; never overwrite project metadata')
    for command in ['audit','status','brief','validation','approve','approve-plan','baseline','experiment','analyze','interpret','learn','alert','lb','submit','retro','resume','doctor','migrate','checkpoint','knowledge','recon','remote','stability','predict','check-submission']:
        parser = sub.add_parser(command); parser.add_argument('--project',required=True)
        if command in ['baseline','experiment','analyze','interpret','lb','resume']: parser.add_argument('--id',required=True)
        if command=='stability':
            parser.add_argument('--id',required=True);parser.add_argument('--models',nargs='+',required=True)
            parser.add_argument('--seeds',nargs='+',type=int,required=True);parser.add_argument('--group-column')
        if command=='predict':
            parser.add_argument('--id',required=True);parser.add_argument('--output',required=True)
        if command=='check-submission':
            parser.add_argument('--predictions',required=True)
            parser.add_argument('--labels',nargs='+',type=int,help='Explicit class labels for multiclass accuracy submissions')
            parser.add_argument('--row-number-ids',action='store_true',help='Competition defines IDs as one-based test record positions')
        if command == 'doctor': parser.add_argument('--recover',action='store_true')
        if command == 'recon': parser.add_argument('--slug',required=True)
        if command == 'remote':
            parser.add_argument('--action',choices=['status','fetch'],required=True)
            parser.add_argument('--kernel',required=True,help='Pinned owner/slug/version')
            parser.add_argument('--id'); parser.add_argument('--file')
        if command == 'knowledge':
            parser.add_argument('--action',choices=['add','candidate','validate','promote'],required=True)
            parser.add_argument('--note',required=True); parser.add_argument('--by'); parser.add_argument('--evidence')
        if command == 'audit': parser.add_argument('--limit',type=int,default=50000)
        if command == 'validation': parser.add_argument('--config',required=True)
        if command in ['approve','checkpoint']: parser.add_argument('--gate',choices=[f'H{i}' for i in range(1,9)],required=True)
        if command in ['approve','approve-plan']:
            parser.add_argument('--by',required=True); parser.add_argument('--evidence',required=True); parser.add_argument('--simulated',action='store_true')
            parser.add_argument('--authority',choices=['human','delegated'],default='human')
            parser.add_argument('--authorization-source',help='Preserved explicit user instruction; no credential contents')
        if command in ['experiment','approve-plan']: parser.add_argument('--plan',required=True)
        if command=='baseline': parser.add_argument('--plan',help='Optional explicit minimal baseline plan')
        if command == 'analyze': parser.add_argument('--subgroup')
        if command == 'interpret':
            parser.add_argument('--interpretation',required=True); parser.add_argument('--decision',choices=['keep','reject','investigate'],required=True); parser.add_argument('--notes',default='')
        if command == 'learn': parser.add_argument('--note',required=True)
        if command == 'alert': parser.add_argument('--reason',required=True)
        if command == 'lb': parser.add_argument('--score',type=float,required=True); parser.add_argument('--reference',required=True)
        if command == 'submit': parser.add_argument('--action',choices=['prepare','export'],required=True); parser.add_argument('--experiment',default='')
    return ap.parse_args(argv)

def _dispatch(a):
    try:
        if a.command in {'init','audit'}:
            preflight(('numpy','pandas','matplotlib'))
        elif a.command in {'validation','baseline','experiment','resume','analyze','interpret','stability','predict','submit','check-submission','approve-plan','lb','retro','knowledge'} or (a.command=='approve' and a.gate not in {'H1','H5'}):
            preflight(MODEL_PACKAGES)
        if a.command == 'init': init(a)
        elif a.command == 'audit':
            from audit import audit
            audit(a.project,a.limit)
        elif a.command == 'validation': propose(a)
        elif a.command == 'approve': approval(a.project,a.gate,a.by,a.evidence,a.simulated,a.authority,a.authorization_source)
        elif a.command == 'approve-plan': plan_approval(a)
        elif a.command=='stability':
            from stability import study
            print(json.dumps(study(a.project,a.id,a.models,a.seeds,a.group_column),ensure_ascii=False))
        elif a.command=='predict':
            from inference import replay
            print(json.dumps(replay(a.project,a.id,a.output),ensure_ascii=False))
        elif a.command in ['baseline','experiment','resume']:
            from modeling import run
            r = run(a.project,a.id,read(a.plan) if a.command in ['experiment','baseline'] and a.plan else None,resume=a.command=='resume')
            print(json.dumps({'id':r['experiment_id'],'cv':r['cv_mean'],'folds':r['per_fold']},ensure_ascii=False))
        elif a.command in ['doctor','migrate','checkpoint','status']:
            import lifecycle
            if a.command=='doctor': result=lifecycle.doctor(a.project,a.recover)
            elif a.command=='migrate': result=lifecycle.migrate(a.project)
            elif a.command=='checkpoint': result=lifecycle.checkpoint(a.project,a.gate)
            else: result=lifecycle.status(a.project)
            print(json.dumps(result,ensure_ascii=False,indent=2))
        elif a.command=='knowledge':
            import knowledge
            print(json.dumps(knowledge.update(a.project,a.action,read(a.note),a.by,a.evidence),ensure_ascii=False,indent=2))
        elif a.command=='recon':
            import native
            receipt=native.recon(a.project,a.slug)
            print(json.dumps(receipt,ensure_ascii=False,indent=2))
            if not receipt['complete']: return 2
        elif a.command == 'remote':
            import native
            receipt=native.remote(a.project,a.action,a.kernel,a.id,a.file)
            print(json.dumps(receipt,ensure_ascii=False,indent=2))
            if not receipt['status']: return 2
        elif a.command == 'submit': submission(a)
        elif a.command == 'check-submission':
            from modeling import validate_submission
            _,c,_ = project(a.project)
            print(json.dumps(validate_submission(c,a.predictions,a.labels,a.row_number_ids),ensure_ascii=False))
        elif a.command in ['brief','alert']:
            p,c,s = project(a.project)
            if a.command == 'alert':
                require(meaningful(a.reason),'Reason required'); s['alert'] = {'reason':a.reason,'date':now()}; s['stage'] = 'H5'
            if a.command == 'brief': brief(p,c)
            refresh(p,c,s)
        else:
            import reporting as rep
            if a.command == 'analyze': rep.analyze(a.project,a.id,a.subgroup)
            elif a.command == 'interpret': rep.interpret(a.project,a.id,a.interpretation,a.decision,a.notes)
            elif a.command == 'learn': rep.learn(a.project,read(a.note))
            elif a.command == 'lb': rep.leaderboard(a.project,a.id,a.score,a.reference)
            elif a.command == 'retro': rep.retro(a.project)
        return 0
    except (Stop,ValueError,KeyError,TypeError,OSError,ImportError,MemoryError) as e:
        print(f'STOP: {e}',file=sys.stderr)
        return 2

def main(argv=None):
    a = parse_args(argv)
    try:
        if a.command not in {'init','status','check-submission'} and not (a.command=='remote' and a.action=='status'):
            from lifecycle import project_lock
            with project_lock(a.project):
                return _dispatch(a)
        return _dispatch(a)
    except (Stop,OSError,ImportError) as e:
        print(f'STOP: {e}',file=sys.stderr)
        return 2

if __name__ == '__main__':
    raise SystemExit(main())
