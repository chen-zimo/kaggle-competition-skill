"""Research-mode provenance and adapter boundaries; not real competition evidence."""
import sys
import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'skills/kaggle-competition/scripts'))
from core import authority_entry,Stop
from modeling import score,pipeline,checked_plan,prepare_features
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from synthetic_demo import fixture,call,approve,validation
from core import read

class ResearchExtensions(unittest.TestCase):
    def test_log_metrics_have_different_domains_and_math(self):
        self.assertAlmostEqual(score([1,4],[2,2],'rmse_log'),np.log(2))
        self.assertEqual(score([0,1],[0,1],'rmsle'),0)
        with self.assertRaises(Stop): score([1],[0],'rmse_log')
        with self.assertRaises(Stop): score([0],[-1],'rmsle')

    def test_delegation_is_not_human_understanding_or_submission(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'request.md';f.write_text('Explicit user authorization for local research')
            entry=authority_entry('delegated',str(f),'H2')
            self.assertEqual(entry['personal_understanding'],'UNKNOWN')
            self.assertIn('authorization_sha256',entry)
            for gate in ['H7','H8']:
                with self.assertRaises(Stop): authority_entry('delegated',str(f),gate)
        with self.assertRaises(Stop): authority_entry('delegated',None,'H2')

    def test_tree_and_log_transform_predictions(self):
        x=pd.DataFrame({'value':np.arange(24),'category':['a','b']*12})
        for model in ['dummy','random_forest','gradient_boosting','linear']:
            config={'regularization':1.,'max_iter':1000,'seed':42,'model':model,'n_estimators':5,'max_depth':2}
            p=pipeline(x,'binary',config);p.fit(x,np.arange(24)%2)
            self.assertEqual(p.predict_proba(x).shape,(24,2))
            config['target_transform']='log1p'
            p=pipeline(x,'regression',config);p.fit(x,np.exp(np.arange(24)/12))
            self.assertTrue(np.isfinite(p.predict(x)).all())

    def test_stateless_project_hook_preserves_rows(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'features.py';f.write_text('def build(x,variant):\n return x.iloc[::-1]\n')
            with self.assertRaises(Stop): prepare_features(pd.DataFrame({'x':[1,2]}),{'feature_module':str(f)})

    def test_robust_log_regression_retains_positive_inverse_and_rejects_binary(self):
        x=pd.DataFrame({'x':np.arange(60,dtype=float)})
        y=np.exp(np.arange(60)/30);y[45]=1.
        cfg={'model':'gradient_boosting','loss':'huber','target_transform':'log','seed':42,'n_estimators':15,'regularization':1.,'max_iter':500}
        model=pipeline(x,'regression',cfg);model.fit(x,y)
        self.assertTrue((model.predict(x)>0).all())
        with self.assertRaises(Stop): pipeline(x,'binary',cfg)

    def test_init_explicit_data_only_reuse_cannot_overwrite_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'existing';(p/'data').mkdir(parents=True)
            raw=p/'data/raw.txt';raw.write_text('preserve')
            call(p,'init','--reuse-data-directory')
            before=(p/'competition.json').read_bytes()
            call(p,'init','--reuse-data-directory',expect=2)
            self.assertEqual((p/'competition.json').read_bytes(),before)
            self.assertEqual(raw.read_text(),'preserve')

    def test_replay_roundtrip_and_tamper_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as d:
            p=fixture(Path(d));approve(p,'H1');validation(p);approve(p,'H2')
            call(p,'baseline','--id','reference')
            call(p,'predict','--id','reference','--output',p/'final/replay.csv')
            actual=pd.read_csv(p/'final/replay.csv')
            expected=pd.read_csv(p/'experiments/reference/submission.csv')
            pd.testing.assert_frame_equal(actual,expected)
            checkpoint=p/'experiments/reference/fold_0.joblib'
            checkpoint.write_bytes(checkpoint.read_bytes()+b'tamper')
            with patch('inference.joblib.load') as loader:
                call(p,'predict','--id','reference','--output',p/'final/tampered.csv',expect=2)
                loader.assert_not_called()
            self.assertFalse((p/'final/tampered.csv').exists())

    def test_stability_shared_folds_and_original_seed_reused(self):
        with tempfile.TemporaryDirectory() as d:
            p=fixture(Path(d));approve(p,'H1');validation(p);approve(p,'H2')
            call(p,'baseline','--id','reference');call(p,'analyze','--id','reference')
            call(p,'interpret','--id','reference','--interpretation','Synthetic reference inspected for integration test','--decision','keep')
            approve(p,'H3');approve(p,'H4')
            call(p,'stability','--id','paired','--models','reference','--seeds','42','7','--group-column','group')
            out=p/'validation_studies/paired';r=read(out/'record.json')
            original=pd.read_csv(p/'experiments/reference/oof.csv').prediction.to_numpy()
            np.testing.assert_allclose(np.load(out/'reference_seed_42_oof.npy'),original)
            self.assertTrue(r['results'][0]['reused_reference'])
            self.assertFalse(r['results'][1]['reused_reference'])
            self.assertTrue((out/'source/stability.py').exists())
            folds=read(out/'group_folds.json')['folds']
            train=pd.read_csv(Path(d)/'train.csv')
            for fold in folds:
                self.assertFalse(set(train.iloc[fold['train']].group)&set(train.iloc[fold['valid']].group))

if __name__=='__main__': unittest.main()
