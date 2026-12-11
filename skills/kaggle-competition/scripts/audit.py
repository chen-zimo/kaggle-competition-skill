"""Bounded CSV reconnaissance; findings are questions, never proof of leakage."""
from pathlib import Path
import json
import re
import pandas as pd
import numpy as np
from core import UNKNOWN, Stop, require, write, context, refresh, project, table
from csv_inputs import csv_with_ids

def audit(root, limit=50000):
    p, c, s = project(root)
    require(limit > 0, 'Audit row limit must be positive')
    inventory = []
    data_dir = c.get('data_dir', UNKNOWN)
    if data_dir != UNKNOWN:
        from itertools import islice
        inventory = [{'path': str(f.relative_to(data_dir)), 'bytes': f.stat().st_size} for f in islice((f for f in Path(data_dir).rglob('*') if f.is_file()),1000)]
    result = {'scope': f'first {limit} rows per CSV; head sample, not representative; no inferred task/target/rules', 'files': {}, 'warnings': [], 'inventory': inventory}
    frames = {}
    for role in ['train', 'test', 'sample_submission']:
        path = c['files'][role]
        if path == UNKNOWN:
            result['warnings'].append(f'{role}: UNKNOWN file')
            continue
        require(Path(path).is_file(), f'Missing {role}: {path}')
        if Path(path).suffix.lower() != '.csv':
            result['warnings'].append(f'{role}: non-CSV; adapter inspection required')
            continue
        df = csv_with_ids(path,c['id_column'],nrows=limit + 1)
        truncated = len(df) > limit
        df = df.head(limit)
        frames[role] = df
        ident = c['id_column']
        if ident in df:
            invalid = df[ident].isna() | df[ident].str.strip().eq('')
            if invalid.any() or df[ident].duplicated().any():
                result['warnings'].append(f'{role}: missing or duplicate IDs in observed rows')
        cols = {}
        for col in df:
            a = df[col]
            counts = a.value_counts(dropna=False)
            info = {'dtype': str(a.dtype), 'missing': int(a.isna().sum()), 'unique': int(a.nunique()), 'dominant_fraction': float(counts.iloc[0] / len(a)) if len(a) else None}
            if pd.api.types.is_numeric_dtype(a) and a.notna().any():
                finite = a.replace([np.inf, -np.inf], np.nan).dropna()
                if len(finite):
                    q1, q3 = finite.quantile([.25, .75])
                    info['iqr_outliers'] = int(((finite < q1 - 1.5 * (q3 - q1)) | (finite > q3 + 1.5 * (q3 - q1))).sum())
                    info['min_max'] = [float(finite.min()), float(finite.max())]
                info['infinite'] = int(np.isinf(a).sum())
            cols[col] = info
            if role == 'train' and (info['unique'] <= 1 or (info['dominant_fraction'] or 0) > .99):
                result['warnings'].append(f'{col}: constant/near-constant candidate')
            if role == 'train' and re.search(r'(^id$|_id$|patient|user|entity|group|time|date|future|outcome|label)', col, re.I):
                result['warnings'].append(f'{col}: inspect ID/group/time/target availability; name-based heuristic only')
        result['files'][role] = {'observed_shape': list(df.shape), 'truncated': truncated, 'duplicates': int(df.duplicated().sum()), 'columns': cols}
    train, test = frames.get('train'), frames.get('test')
    if train is not None:
        target = c['target']
        feature_cols = [x for x in train if x not in [target, c['id_column']]]
        if feature_cols:
            duplicate_count = int(train.duplicated(feature_cols).sum())
            result['feature_duplicate_rows'] = duplicate_count
            if duplicate_count:
                result['warnings'].append('Feature duplicates exist: inspect cross-fold contamination before H2')
        if target in train:
            y = train[target]
            result['target'] = {'missing': int(y.isna().sum()), 'unique': int(y.nunique())}
            if c['task'] == 'regression' and pd.api.types.is_numeric_dtype(y):
                finite = y[np.isfinite(y)]
                result['target']['quantiles'] = {str(k): float(v) for k,v in finite.quantile([0,.25,.5,.75,1]).items() if pd.notna(v)}
            else:
                result['target']['top_counts'] = {str(k): int(v) for k,v in y.value_counts().head(20).items()}
            for col in feature_cols:
                if train[col].equals(y):
                    result['warnings'].append(f'{col}: exact target copy candidate; stop and verify provenance')
        else:
            result['warnings'].append('Target missing or UNKNOWN; training blocked')
    if train is not None and test is not None:
        common = [x for x in train if x in test and x not in [c['target'], c['id_column']]]
        result['schema_difference'] = {'train_only': sorted(set(train) - set(test)), 'test_only': sorted(set(test) - set(train))}
        differences = {}
        for col in common:
            a, b = train[col], test[col]
            info = {'missing_fraction_delta_test_minus_train': float(b.isna().mean() - a.isna().mean())}
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                sd = a.std()
                shift = (b.mean() - a.mean()) / sd if sd and np.isfinite(sd) else None
                info['standardized_mean_shift'] = float(shift) if shift is not None and np.isfinite(shift) else None
            else:
                info['unseen_test_fraction'] = float((~b.isin(a.dropna().unique()) & b.notna()).mean())
            differences[col] = info
        result['train_test_differences'] = differences
        if common:
            result['train_test_feature_overlap'] = int(pd.util.hash_pandas_object(test[common], index=False).isin(pd.util.hash_pandas_object(train[common], index=False)).sum())
    result['context'] = context(c)
    write(p / 'audit.json', result)
    rows = []
    for role, f in result['files'].items():
        for col, d in f['columns'].items():
            rows.append([role, col, d['dtype'], d['missing'], d['unique'], d['dominant_fraction'], d.get('iqr_outliers', '—')])
    body = '# Data Audit\n\n' + result['scope'] + '\n\n完整机器记录：[audit.json](audit.json)。shape 是已读取行数；truncated=true 时不是总行数。\n\n'
    body += table([[r, v['observed_shape'], v['truncated'], v['duplicates']] for r,v in result['files'].items()], ['File', 'Observed shape', 'Truncated', 'Duplicate rows']) + '\n'
    body += table(rows, ['File','Column','dtype','Missing','Cardinality','Dominant fraction','IQR outliers'])
    body += '\n## 必须核实的问题\n\n' + '\n'.join('- ' + x for x in result['warnings'])
    body += '\n\n## 未被自动排除的风险\n\n- patient / user / entity、近重复样本、同源图片或文档泄漏。\n- target / feature 在预测时是否可得；特征生产时间与 label horizon。\n- preprocessing 必须只在训练折 fit；distribution shift 指标是线索。\n- 数据生成机制与 Public/Private LB 抽样是否一致。\n'
    (p / 'DATA_AUDIT.md').write_text(body)
    # Two small evidence plots, only when there is actual target data.
    if train is not None and c['target'] in train:
        import os, tempfile
        os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'kaggle-workflow-mpl'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        out = p / 'analysis'
        out.mkdir(exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3))
        y = train[c['target']]
        if c['task'] == 'regression' and pd.api.types.is_numeric_dtype(y):
            ax[0].hist(y[np.isfinite(y)], bins=20)
        else:
            y.value_counts().head(12).plot.bar(ax=ax[0])
        ax[0].set_title('Target (audit sample)')
        train.isna().mean().sort_values(ascending=False).head(10).plot.bar(ax=ax[1])
        ax[1].set_title('Missing fraction (top 10)')
        fig.tight_layout()
        fig.savefig(out / 'audit.png', dpi=120)
        plt.close(fig)
        with (p / 'DATA_AUDIT.md').open('a') as f:
            f.write('\n![Audit sample](analysis/audit.png)\n')
    if s.get('snapshot',{}).get('context') != context(c):
        s['stage'] = 'H1'
        s['blocking_issue'] = 'H1：赛题理解和审计尚需人确认；自动检查不是无泄漏证明'
    refresh(p,c,s)
    return result
