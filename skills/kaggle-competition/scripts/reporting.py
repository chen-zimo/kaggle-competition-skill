from pathlib import Path
import numpy as np
import pandas as pd
from core import *
from modeling import csv_with_ids, score

def verified_record(p, name, required=()):
    safe_id(name)
    out = p / 'experiments' / name
    rec = read(out / 'record.json')
    require(rec['status'] == 'completed' and rec['experiment_id']==name, 'Experiment incomplete or identity mismatch')
    artifacts = rec.get('artifacts',{})
    require(artifacts and set(required) <= set(artifacts), 'Experiment manifest lacks required artifacts')
    for f,h in artifacts.items():
        path = (out / f).resolve()
        require(path.is_relative_to(out.resolve()) and path.is_file() and sha(path) == h, f'Experiment artifact missing or modified: {f}')
    return out,rec

def submission_candidate(p,c,name):
    out, run = verified_record(p,name,{'config.json','environment.json','oof.csv','test_predictions.csv','submission.csv'})
    require(run['context'] == context(c) and run['validation_token'] == validation_token(p,c), 'Experiment uses stale data or validation')
    require(meaningful(run['interpretation']) and run['decision'] == 'keep', 'Interpret and explicitly keep the selected experiment before submission')
    return out/'submission.csv', run

def analyze(root,name,subgroup=None):
    p,c,s = project(root)
    out,r = verified_record(p,name,{'oof.csv'})
    require(r['context'] == context(c), 'Data/intake changed; analysis must use original snapshot')
    oof = csv_with_ids(out / 'oof.csv','id')
    valid = oof[oof['fold'] >= 0].copy()
    require(len(valid), 'No held-out predictions')
    valid['abs_error'] = (valid['target'] - valid['prediction']).abs()
    info = {'experiment':name,'coverage':len(valid)/len(oof),'held_out_rows':len(valid),'metric':c['metric']}
    if c['task'] == 'binary':
        pred = valid['prediction'] >= .5
        y = valid['target'] == 1
        info.update(false_positive=int((pred & ~y).sum()),false_negative=int((~pred & y).sum()),high_confidence_errors=int((((valid['prediction'] > .9) & ~y) | ((valid['prediction'] < .1) & y)).sum()))
        valid['error_type'] = np.select([pred & ~y,~pred & y],['false_positive','false_negative'],default='correct')
    else:
        valid['residual'] = valid['target'] - valid['prediction']
        info['residual_quantiles'] = {str(k):float(v) for k,v in valid['residual'].quantile([0,.1,.5,.9,1]).items()}
        if c['metric'] in ['rmse_log','rmsle']:
            transform=np.log if c['metric']=='rmse_log' else np.log1p
            valid['metric_residual']=transform(valid['target'])-transform(valid['prediction'])
            valid['abs_metric_error']=valid['metric_residual'].abs()
            info['metric_residual_quantiles']={str(k):float(v) for k,v in valid['metric_residual'].quantile([0,.1,.5,.9,1]).items()}
    worst = valid.sort_values('abs_metric_error' if 'abs_metric_error' in valid else 'abs_error',ascending=False).head(20)
    dest = p / 'analysis' / name
    dest.mkdir(parents=True,exist_ok=True)
    worst.to_csv(dest / 'hard_samples.csv',index=False)
    if subgroup:
        tr = pd.read_csv(c['files']['train'])
        require(subgroup in tr and subgroup != c['target'], 'Invalid subgroup column')
        valid['subgroup'] = tr.iloc[valid['row'].astype(int)][subgroup].astype(str).to_numpy()
        require(valid['subgroup'].nunique() <= 50, 'Too many subgroups; define meaningful buckets first')
        groups = []
        for key,g in valid.groupby('subgroup'):
            val = score(g['target'],g['prediction'],c['metric']) if c['metric'] != 'auc' or g['target'].nunique() == 2 else UNKNOWN
            group = {'subgroup':key,'n':len(g),'score':val,'mean_abs_error':float(g['abs_error'].mean())}
            if 'abs_metric_error' in g:
                group['mean_abs_metric_error'] = float(g['abs_metric_error'].mean())
            groups.append(group)
        info['subgroups'] = groups
        pd.DataFrame(groups).to_csv(dest / 'subgroups.csv',index=False)
    write(dest / 'summary.json',info)
    text = f"# Error Analysis — {name}\n\n只使用 held-out OOF；coverage={info['coverage']:.1%}。temporal 初始训练段不计入成绩。\n\n"
    text += '```json\n' + __import__('json').dumps(info,ensure_ascii=False,indent=2) + '\n```\n\n'
    text += '[最难的 20 个样本](hard_samples.csv)。row 为原始 CSV 从 0 开始的数据行号。\n\n'
    text += '## 模型到底不会什么？\n\nPENDING：查看原始样本、特征获得时间及这些错误的共同机制。高残差/高置信错误不自动等于标签噪声。先解释证据，再更新 experiment interpretation。\n'
    (dest / 'ERROR_ANALYSIS.md').write_text(text)
    candidates = []
    if 'subgroups' in info and len(info['subgroups']) > 1:
        scale = 'mean_abs_metric_error' if 'abs_metric_error' in valid else 'mean_abs_error'
        worst_group = max(info['subgroups'],key=lambda g:g[scale])
        candidates.append({'priority':'A','hypothesis':f"子群 {worst_group['subgroup']} 的较大绝对误差可能来自样本稀疏或数据机制差异；先核查再提出改动",'evidence':{**worst_group,'ranked_by':scale},'expected_gain':UNKNOWN,'cost':'审阅最多 20 个 OOF 样本；不训练','risk':'小样本波动；按子群追分可能过拟合','why_now':'当前 OOF 子群误差提供了直接线索'})
    candidates.append({'priority':'B' if candidates else 'A','hypothesis':'最难样本可能共享当前线性 baseline 无法表达的机制；先定位具体变量/交互再写实验','evidence':f'{name}: analysis/{name}/hard_samples.csv','expected_gain':UNKNOWN,'cost':'审阅 20 个样本；一次受控改动','risk':'不能从高误差推断因果；不得以此直接启动模型轮询','why_now':'已有 held-out 失败样本可检验'})
    write(dest / 'next_experiments.json',candidates)
    (dest / 'NEXT_EXPERIMENTS.md').write_text('# Evidence-ranked candidates — 尚未批准\n\n' + table([[x['priority'],x['hypothesis'],x['expected_gain'],x['cost'],x['risk'],x['why_now']] for x in candidates],['Priority','Hypothesis','Expected gain','Cost','Risk','Why now']))
    s['latest_analysis'] = str(dest.relative_to(p))
    refresh(p,c,s)
    return info

def interpret(root,name,interpretation,decision,notes=''):
    p,c,s = project(root)
    out,r = verified_record(p,name)
    require((p/'analysis'/name/'summary.json').exists(), 'Analyze OOF before interpreting')
    require(meaningful(interpretation), 'Explain why, with fold/error evidence')
    require(decision in ['keep','reject','investigate'], 'decision must be keep/reject/investigate')
    r.update(interpretation=interpretation,decision=decision,notes=notes)
    r.setdefault('interpretation_history',[]).append({'date':now(),'interpretation':interpretation,'decision':decision,'notes':notes})
    write(out / 'record.json',r)
    if decision == 'investigate':
        s['alert'] = {'reason':interpretation,'experiment':name,'date':now()}
        s['stage'] = 'H5'
    refresh(p,c,s)

def learn(root,note):
    p,c,s = project(root)
    for key in ['topic','origin','principle','competition_role','minimal_example','reuse_when','understanding_check']:
        require(meaningful(note.get(key)), f'Learning note requires {key}')
    note = {**note,'date':now(),'learner_response':note.get('learner_response',UNKNOWN)}
    s.setdefault('learning',[]).append(note)
    body = '# Learning Notes\n\n仅记录真实遇到的问题。解释已提供不等于学习者已掌握。\n'
    for n in s['learning']:
        body += f"\n## {n['topic']}\n\n" + '\n\n'.join(f'**{k}**：{v}' for k,v in n.items() if k != 'topic') + '\n'
    (p / 'LEARNING_NOTES.md').write_text(body)
    refresh(p,c,s)

def leaderboard(root,name,public,reference):
    p,c,s = project(root)
    _,r = verified_record(p,name)
    require(np.isfinite(public) and meaningful(reference), 'Supply finite score and submission reference')
    require(r['context'] == context(c) and r['validation_token'] == validation_token(p,c), 'Cannot compare stale validation')
    entry = {'experiment':name,'local_cv':r['cv_mean'],'public_lb':public,'reference':reference,'date':now(),'validation_token':r['validation_token']}
    history = s.setdefault('leaderboard',[])
    compatible = [x for x in history if x['validation_token'] == entry['validation_token']]
    if compatible:
        prev = compatible[-1]; direction = 1 if c['metric'] in ['auc','accuracy'] else -1
        cv = (entry['local_cv'] - prev['local_cv']) * direction
        lb = (entry['public_lb'] - prev['public_lb']) * direction
        entry['signal'] = 'CV↑ LB↑: consistent external signal; not proof' if cv > 0 and lb > 0 else 'CV↑ LB↓: inspect split/variance/shift' if cv > 0 and lb < 0 else 'CV↓ LB↑: possible public-LB overfit; do not prefer automatically' if cv < 0 and lb > 0 else 'mixed/tied: insufficient evidence'
        entry['divergent'] = cv * lb < 0
    history.append(entry)
    recent = [x for x in history if x['validation_token'] == entry['validation_token']][-2:]
    if len(recent) == 2 and all(x.get('divergent') for x in recent):
        s['alert'] = {'reason':'Two successive CV/LB divergences; re-examine validation','date':now()}
        s['stage'] = 'H5'
    (p / 'LEADERBOARD.md').write_text('# External signal only\n\n' + table([[x['experiment'],x['local_cv'],x['public_lb'],x.get('signal','First observation'),x['reference']] for x in history],['Experiment','Local CV','Public LB','Interpretation','Reference']))
    refresh(p,c,s)

def retro(root):
    p,c,s = project(root)
    check(p,c,s,'H8')
    rs = records(p)
    pending = [r['experiment_id'] for r in rs if r['status'] == 'completed' and not meaningful(r['interpretation'])]
    require(not pending, f'Interpret experiments before retro: {pending}')
    require(not s.get('alert'), 'Resolve H5 before closing competition')
    for name in ['PROJECT_RETROSPECTIVE.md','REUSABLE_KNOWLEDGE.md','PORTFOLIO_SUMMARY.md']:
        require(not (p / name).exists(), 'Retro files already exist; edit them, do not overwrite human contributions')
    synthetic = 'SYNTHETIC DEMO；无 Kaggle 排名，无真实项目经历。\n\n' if c['synthetic'] else ''
    sections = {
        'Problem':f"{c['name']} / {c['task']} / target={c['target']}; see PROBLEM_BRIEF.md",
        'Data':f"audit.json; fingerprint={context(c)}",
        'Validation':str(read(p / 'validation.json')),
        'Baseline':', '.join(r['experiment_id'] for r in rs if r['kind'] == 'baseline'),
        'Important Experiments':'EXPERIMENTS.md → per-run record.json (includes failed runs)',
        'What Worked':'\n'.join(f"{r['experiment_id']}: {r['interpretation']}" for r in rs if r.get('decision') == 'keep') or UNKNOWN,
        'What Failed':'\n'.join(f"{r['experiment_id']}: {r.get('error',r['interpretation'])}" for r in rs if r['status'] == 'failed' or r.get('decision') == 'reject') or UNKNOWN,
        'Biggest Mistakes':'HUMAN INPUT REQUIRED：指出自己的判断失误及证据',
        'Key Insights':'HUMAN INPUT REQUIRED：结合实验和 OOF 解释机制',
        'Reusable Techniques':'REUSABLE_KNOWLEDGE.md；候选需要跨比赛证据',
        'Reusable Code':'每个 experiment/source 为确切执行源码；迁移前补充新任务测试',
        'What I Learned':'LEARNING_NOTES.md；仅 learner_response 能支持个人理解的陈述',
        'What I Would Do Differently':'HUMAN INPUT REQUIRED',
        'Final Architecture':'CSV → 项目特征/折内拟合预处理 → 各已执行模型（配置及确切源码见 experiment assets）→ OOF + fold-average test prediction；最终选择需引用实际决策',
        'Final Results': 'Local records: EXPERIMENTS.md; external results: ' + str(s.get('leaderboard',UNKNOWN)) + '; final/private rank: UNKNOWN'
    }
    (p / 'PROJECT_RETROSPECTIVE.md').write_text('# Project Retrospective — evidence draft\n\n' + synthetic + '\n\n'.join(f'## {k}\n\n{v}' for k,v in sections.items()) + '\n')
    knowledge = '# Reusable Knowledge — candidates, not automatic Skill updates\n\n' + synthetic
    for n in s.get('learning',[]):
        knowledge += f"## {n['topic']}\n\nPROJECT-SPECIFIC：{n['origin']} / {n['competition_role']}\n\nGENERALIZABLE CANDIDATE：{n['principle']}\n\n适用边界：{n['reuse_when']}\n\n跨比赛证据：UNKNOWN；尚未批准回写 Skill。\n\n"
    knowledge += '## Code candidates\n\n- scripts/modeling.py::splits：支持随机/分层/分组/严格时间先后；不支持 panel/purged horizon，复用先确认适用边界。\n- scripts/modeling.py::score：支持 auc / binary logloss / binary accuracy / rmse / mae / rmse_log / rmsle；比赛定义和数值域优先，多分类在专用 trainer 计算。\n\n反向更新规则：提交候选、跨比赛证据、反例/适用边界、最小回归测试；人工审阅具体 diff 后才修改 Skill。特定比赛的列名/阈值留在项目。\n'
    (p / 'REUSABLE_KNOWLEDGE.md').write_text(knowledge)
    role = [a for a in s.get('approval_history',[]) if not a['simulated'] and a.get('authority','human')=='human']
    portfolio = {'Problem':c['name'],'My Role':f'可核实的人工决策记录：{role}' if role else 'UNKNOWN；没有可归属个人的真实决策证据', 'Approach':sections['Final Architecture'],'Technical Stack':'Python / pandas / scikit-learn / JSON / Markdown','Experiments':sections['Important Experiments'],'Key Decisions':'approval_history in state.json；AI 训练执行与人类决策分开说明','Results':sections['Final Results'],'What I Learned':'引用 LEARNING_NOTES 中本人回答及迁移练习，不能把 AI 解释写成个人掌握'}
    (p / 'PORTFOLIO_SUMMARY.md').write_text('# Portfolio Summary — evidence draft\n\n' + synthetic + '\n\n'.join(f'## {k}\n\n{v}' for k,v in portfolio.items()) + '\n')
    s.update(stage='H8: retrospective draft awaiting human reflection',next_step='补充判断失误、学习迁移及个人贡献；审阅可泛化候选',blocking_issue='人工反思尚未完成；不是自动获得的项目经历')
    refresh(p,c,s)
