"""Small file-based workflow. JSON is the source of truth; Markdown is a view."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import tempfile
import subprocess

UNKNOWN = 'UNKNOWN'
RULE_KEYS = ['local_training', 'external_data', 'pretrained_weights', 'internet', 'team', 'submission_limit', 'api', 'licensing']

class Stop(RuntimeError):
    pass

def now():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.write-')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def publish_new(path, content):
    """Install complete bytes without replacing an existing path."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.publish-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
        os.link(temporary, path)
    finally:
        os.unlink(temporary)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise Stop(message)

def meaningful(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip().upper() not in {'UNKNOWN', 'TODO', 'PENDING'}

def safe_id(value):
    require(bool(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', value)), 'ID must be 1-80 letters/digits/underscore/hyphen')
    return value

def project(root):
    root = Path(root).resolve()
    state = read(root / 'state.json')
    require(state.get('schema_version') == 2, 'Unsupported state schema; V1 requires explicit migrate command')
    return root, read(root / 'competition.json'), state

def files(c):
    return {k: sha(v) for k, v in c['files'].items() if v != UNKNOWN}

def context(c):
    return digest({'competition': c, 'files': files(c)})

def validation_token(p, c):
    require((p / 'validation.json').exists(), 'Propose validation first')
    return digest({'context': context(c), 'validation': read(p / 'validation.json'), 'folds': sha(p / 'validation_folds.json') if (p / 'validation_folds.json').exists() else UNKNOWN})

def plan_token(p,c,s,plan):
    hook = plan['config'].get('feature_module')
    if hook:
        require(Path(hook).is_relative_to(p), 'Feature module must be inside the project')
    return digest({'plan':plan,'h4':token(p,c,s,'H4'),'feature_source':sha(hook) if hook else None})

def token(p, c, s, gate):
    if gate == 'H1':
        return context(c)
    if gate == 'H2':
        return validation_token(p, c)
    if gate in ('H3', 'H4'):
        runs = [r for r in records(p) if r['status'] == 'completed' and r['kind'] == 'baseline' and r['context'] == context(c) and r['validation_token'] == validation_token(p,c)]
        require(runs, 'Complete baseline first')
        baseline = sorted(runs, key=lambda r:r['date'])[-1]
        require(meaningful(baseline['interpretation']), 'Analyze and interpret current baseline before H3')
        analysis = p / 'analysis' / baseline['experiment_id'] / 'summary.json'
        require(analysis.exists(), 'Analyze baseline OOF before H3')
        from reporting import verified_record
        verified_record(p, baseline['experiment_id'])
        return digest({'validation': validation_token(p, c), 'baseline': baseline, 'analysis': sha(analysis)})
    if gate == 'H5':
        require(s.get('alert'), 'No active H5 alert')
        return digest(s['alert'])
    if gate == 'H6':
        return digest({'validation': validation_token(p, c), 'runs': records(p)})
    if gate == 'H7':
        require(not s.get('alert'), 'H5 unresolved')
        check(p,c,s,'H3')
        draft = read(p / 'submission_review.json')
        from reporting import submission_candidate
        source, run = submission_candidate(p,c,draft['experiment'])
        require(draft.get('run_digest') == digest(run) and draft.get('file') == str(source.relative_to(p))
                and draft.get('sha256') == sha(source), 'Submission decision or draft changed: prepare again')
        return digest({'context': context(c), 'review': draft})
    if gate == 'H8':
        return digest({'context': context(c), 'runs': records(p), 'learning': s.get('learning', [])})
    raise Stop('Unknown checkpoint')

def check(p, c, s, gate):
    approval = s.get('approvals', {}).get(gate)
    require(approval and approval['token'] == token(p, c, s, gate), f'{gate}: missing or stale HUMAN approval')

def records(p):
    return sorted([read(f) for f in (p / 'experiments').glob('*/record.json')], key=lambda r:r['date'])

def table(rows, headers):
    def cell(x):
        return str(x).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + ['| ' + ' | '.join(map(cell, r)) + ' |' for r in rows]) + '\n'

def refresh(p, c, s):
    rs = records(p)
    current = context(c)
    val = validation_token(p, c) if (p / 'validation.json').exists() else UNKNOWN
    valid = [r for r in rs if r['status'] == 'completed' and r['context'] == current and r['validation_token'] == val]
    best = sorted(valid, key=lambda r: r['cv_mean'], reverse=c['metric'] in ['auc', 'accuracy'])
    best = best[0] if best else None
    stage = s.get('stage', 'H1')
    block = s.get('alert') or s.get('blocking_issue', 'UNKNOWN')
    for gate in ['H1','H2']:
        if gate in s.get('approvals', {}):
            try:
                check(p,c,s,gate)
            except Stop:
                stage = gate + ': approval stale'
                block = '数据/intake/validation 已改变；重新 audit 并审阅 H1/H2'
                break
    body = f"# {c['name']}\n\n{'SYNTHETIC DEMO — 不是真实比赛成绩。' if c['synthetic'] else '真实比赛工作区；未知事实保留 UNKNOWN。'}\n\n"
    body += f"- 当前阶段：{stage}\n- Best CV（当前数据 / validation）：{best['cv_mean'] if best else UNKNOWN}\n- Best experiment：{best['experiment_id'] if best else UNKNOWN}\n- Validation：{read(p / 'validation.json') if val != UNKNOWN else UNKNOWN}\n- Blocking issue：{block}\n- Next step：{s.get('next_step', '审阅 PROBLEM_BRIEF.md 和 DATA_AUDIT.md，参与 H1')}\n\n"
    body += f"- Current hypothesis：{rs[-1]['hypothesis'] if rs else UNKNOWN}\n- 当前学习：{(s.get('learning') or [{'topic':'Validation：样本、实体与泄漏'}])[-1]['topic']}\n- 尚未解释：{[r['experiment_id'] for r in rs if r['status']=='completed' and not meaningful(r['interpretation'])]}\n\n"
    body += '本地 CV 不是 Kaggle 成绩；最佳分数不是自动推荐的最终方案。\n\n[赛题](PROBLEM_BRIEF.md) · [审计](DATA_AUDIT.md) · [验证](VALIDATION.md) · [实验](EXPERIMENTS.md) · [学习](LEARNING_NOTES.md)\n'
    (p / 'PROJECT_DASHBOARD.md').write_text(body)
    rows = [[r['experiment_id'], r['hypothesis'], r['changes'], f"{r.get('cv_mean', UNKNOWN)} ± {r.get('cv_std', UNKNOWN)}", r['status'], r.get('decision', 'PENDING')] for r in rs]
    (p / 'EXPERIMENTS.md').write_text('# Experiments\n\n生成视图；每次运行的 record.json 是唯一实验事实来源。\n\n' + table(rows, ['ID', 'Hypothesis', 'Change', 'CV', 'Result', 'Decision']))
    s['snapshot'] = {'context':current,'validation_token':val,'competition':digest(c),'folds':sha(p/'validation_folds.json') if (p/'validation_folds.json').exists() else None,'validation':sha(p/'validation.json') if (p/'validation.json').exists() else None,'stats':{f:[Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f in c['files'].values() if f != UNKNOWN}}
    write(p / 'state.json', s)

def git_info(p):
    try:
        commit = subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(p), 'status', '--porcelain'], stderr=subprocess.DEVNULL, text=True).strip()
        return {'commit': commit, 'dirty': bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': UNKNOWN, 'dirty': UNKNOWN}

def authority_entry(authority='human', authorization_source=None, gate=None):
    require(authority in ['human','delegated'], 'Unknown decision authority')
    if authority == 'human':
        require(authorization_source is None, 'Authorization source belongs to delegated decisions')
        return {'authority':'human'}
    require(gate not in ['H7','H8'], 'Final submission and personal retrospective cannot be delegated here')
    require(authorization_source and Path(authorization_source).is_file(), 'Delegation requires preserved user instruction')
    require(Path(authorization_source).stat().st_size > 0, 'Empty delegation source')
    return {'authority':'delegated','authorization_source':str(Path(authorization_source).resolve()),
            'authorization_sha256':sha(authorization_source), 'personal_understanding':'UNKNOWN'}

def approval(p, gate, by, evidence, simulated=False, authority='human', authorization_source=None):
    p, c, s = project(p)
    require(meaningful(by) and meaningful(evidence), 'Provide reviewer and exact user decision/message reference')
    require(not simulated or c['synthetic'], 'Simulated approval is only valid for synthetic projects')
    dependencies = {'H2': ['H1'], 'H3': ['H2'], 'H4': ['H3'], 'H6': ['H4'], 'H8': ['H3']}
    for dep in dependencies.get(gate, []):
        check(p, c, s, dep)
    if gate == 'H2':
        from lifecycle import checked_folds
        checked_folds(p,c,read(p/'validation.json'))
    provenance = authority_entry(authority,authorization_source,gate)
    entry = {'gate': gate, 'by': by, 'evidence': evidence, 'simulated': simulated, 'date': now(), 'token': token(p, c, s, gate), **provenance}
    s.setdefault('approval_history', []).append(entry)
    s.setdefault('approvals', {})[gate] = entry
    if gate == 'H5':
        s['resolved_alerts'] = s.get('resolved_alerts', []) + [s.pop('alert')]
    s['blocking_issue'] = '检查下一步所需资料；后续关卡的确认仍未授予'
    s['stage'] = {'H1': 'H2', 'H2': 'baseline', 'H3': 'analysis / H4', 'H4': 'hypothesis experiments', 'H5': 'review resolved', 'H6': 'ensemble design', 'H7': 'ready for manual upload', 'H8': 'retrospective'}[gate]
    s['next_step'] = {'H1': '提出 validation 候选，讨论 H2', 'H2': '运行一次 minimal baseline', 'H3': '先分析 OOF 错误，再讨论 H4', 'H4': '审阅并批准单项实验计划', 'H5': '按已确认的诊断结论继续', 'H6': '审阅 OOF 对齐及 stacking 方案；当前 trainer 未实现 ensemble', 'H7': 'export；用户自行上传批准的文件', 'H8': 'retro 生成事实草稿，用户完成学习与个人贡献复盘'}[gate]
    refresh(p, c, s)


def rules_for(c,action):
    """Permission fields are enums; descriptive fields remain sourced strings."""
    keys=['local_training'] if action=='train' else RULE_KEYS
    permission={'local_training','external_data','pretrained_weights','internet','api','licensing'}
    for key in keys:
        rule=c['rules'].get(key,{})
        require(meaningful(rule.get('value')) and meaningful(rule.get('source')),f'Rule {key} UNKNOWN: verify source before {action}')
        if key in permission:
            require(rule['value'] in ['allowed','forbidden','not_applicable'],f'Rule {key}: use allowed/forbidden/not_applicable/UNKNOWN')
        if key=='submission_limit':
            require((rule['value'].isdigit() and int(rule['value'])>0) or (c['synthetic'] and rule['value']=='not_applicable'),'submission_limit must be a sourced positive integer string')
    require(c['rules']['local_training']['value']=='allowed','Local training is not permitted')
    if action=='export':
        require(c['rules']['licensing']['value']=='allowed','Data/model licensing must permit the intended export')
    # Current trainer has no external-data, pretrained, or network feature.
    # A future adapter must check each added resource against these policies.
