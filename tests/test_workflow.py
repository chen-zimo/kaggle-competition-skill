import contextlib
import io
from pathlib import Path
import tempfile
import sys
import unittest
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / 'tools'))
from synthetic_demo import fixture,call,approve,validation,run_demo
from core import read,write,Stop,project,check
from modeling import splits,score,checked_plan,validate_submission,dataset

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='kaggle-test-')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def prepared(self,task='binary',strategy=None):
        p = fixture(self.base,task)
        approve(p,'H1'); validation(p,strategy or ('stratified' if task=='binary' else 'random')); approve(p,'H2')
        return p

    def test_full_human_gated_loop(self):
        result = run_demo(self.base)
        self.assertEqual(result['network_submissions'],0)
        self.assertTrue(result['approval_simulated'])
        self.assertEqual(len(result['baseline']['folds']),3)
        self.assertTrue(any(k.endswith('PORTFOLIO_SUMMARY.md') for k in result['artifacts']))

    def test_unknown_intake_no_guesses(self):
        from kaggle import main
        p = self.base / 'unknown'
        self.assertEqual(main(['init','--project',str(p),'--competition','https://www.kaggle.com/competitions/example']),0)
        c = read(p / 'competition.json')
        self.assertEqual(c['metric'],'UNKNOWN'); self.assertEqual(c['task'],'UNKNOWN')
        call(p,'baseline','--id','blocked',expect=2)

    def test_data_changes_invalidate_approval(self):
        p = self.prepared()
        tr = self.base / 'train.csv'; tr.write_text(tr.read_text()+'\n')
        call(p,'baseline','--id','stale',expect=2)
        self.assertFalse((p / 'experiments/stale').exists())

    def test_validation_changes_invalidate_approval(self):
        p = self.prepared(); v = read(p / 'validation.json'); v['seed']=7; write(p / 'validation.json',v)
        call(p,'baseline','--id','stale',expect=2)

    def test_real_project_cannot_use_simulated_approval(self):
        p = fixture(self.base,synthetic=False)
        call(p,'approve','--gate','H1','--by','test','--evidence','simulation','--simulated',expect=2)

    def test_unknown_rules_block_training(self):
        p = self.prepared(); c = read(p / 'competition.json'); c['rules']['local_training']['value']='UNKNOWN'; write(p / 'competition.json',c)
        approve(p,'H1'); approve(p,'H2')
        call(p,'baseline','--id','rules_unknown',expect=2)

    def test_reproducible_regression_and_id_alignment(self):
        p = self.prepared('regression'); call(p,'baseline','--id','regression')
        out = p / 'experiments/regression'; c = read(p / 'competition.json')
        validate_submission(c,out / 'submission.csv')
        actual = pd.read_csv(out / 'submission.csv',dtype={'id':str})
        sample = pd.read_csv(self.base / 'sample_submission.csv',dtype={'id':str})
        self.assertListEqual(actual['id'].tolist(),sample['id'].tolist())
        oof = pd.read_csv(out / 'oof.csv'); self.assertTrue(np.isfinite(oof.prediction).all())
        import joblib
        cfg=read(out / 'config.json'); model=joblib.load(out / 'fold_0.joblib')
        tr,te,_=dataset(c); indices=np.load(out / 'fold_0_indices.npz')['valid']
        np.testing.assert_allclose(model.predict(tr[cfg['features']].iloc[indices]),oof.prediction.iloc[indices],rtol=1e-10)

    def test_group_and_temporal_boundaries(self):
        p = self.prepared(); c=read(p / 'competition.json'); tr,_,_=dataset(c)
        v=read(p / 'validation.json'); v['strategy']='group'
        for a,b in splits(tr,c,v,['x','z']):
            self.assertFalse(set(tr.group.iloc[a]) & set(tr.group.iloc[b]))
        v['strategy']='temporal'; v['gap']=2
        pairs=splits(tr,c,v,['x','z'])
        for a,b in pairs: self.assertLess(tr.time.iloc[a].max(),tr.time.iloc[b].min())
        self.assertLess(sum(len(b) for a,b in pairs),len(tr))

    def test_duplicate_leakage_blocks(self):
        p = self.prepared(); c=read(p / 'competition.json'); tr,_,_=dataset(c)
        tr['x']=1.; tr['z']=2.
        with self.assertRaises(Stop): splits(tr,c,read(p / 'validation.json'),['x','z'])

    def test_metric_direction_and_math(self):
        self.assertAlmostEqual(score([0,1],[.1,.9],'auc'),1.)
        self.assertAlmostEqual(score([0,1],[.1,.9],'logloss'),-np.log(.9))
        self.assertAlmostEqual(score([1,3],[2,3],'rmse'),np.sqrt(.5))
        self.assertEqual(score([0,1],[.1,.9],'accuracy'),1.)
        self.assertEqual(score([1,3],[2,3],'mae'),.5)

    def test_plan_requires_hypothesis_and_valid_config(self):
        with self.assertRaises(Stop): checked_plan({'kind':'experiment'})
        good={'kind':'experiment',**{k:'specific evidence' for k in ['hypothesis','changes','expected_gain','cost','risk','why_now']},'config':{'regularization':float('nan')}}
        with self.assertRaises(Stop): checked_plan(good)

    def test_plan_cannot_override_run_receipt(self):
        plan = {'kind':'experiment', **dict.fromkeys(
            ['hypothesis','changes','expected_gain','cost','risk','why_now'], 'Controlled test')}
        self.assertEqual(checked_plan(plan)['kind'], 'experiment')
        with self.assertRaisesRegex(Stop, 'Unknown experiment plan fields'):
            checked_plan({**plan, 'experiment_id':'different-run'})

    def test_baseline_feature_hook_must_be_inside_project(self):
        p = self.prepared()
        hook_source = "raise AssertionError('Outside-project feature hook was executed')\n"
        outside = self.base / 'features.py'
        outside.write_text(hook_source)
        inside = p / 'outside-link.py'
        inside.symlink_to(outside)
        plan = {'kind':'baseline', **dict.fromkeys(
            ['hypothesis','changes','expected_gain','cost','risk','why_now'], 'Controlled test')}
        path = p / 'baseline_plan.json'
        write(path, {**plan, 'config':{'feature_module':str(inside)}})
        with contextlib.redirect_stderr(io.StringIO()) as error:
            call(p,'baseline','--id','outside_hook','--plan',path,expect=2)
        self.assertIn('Feature module must be inside the project', error.getvalue())
        self.assertFalse((p/'experiments/outside_hook').exists())

    def test_ragged_training_data_stops_validation(self):
        p = fixture(self.base)
        train = self.base / 'train.csv'
        frame = pd.read_csv(train, dtype={'id':str})
        frame[['target', *frame.columns.drop('target')]].to_csv(train,index=False)
        header, *rows = train.read_text().splitlines()
        # A missing field is distinct from an explicitly empty, imputable value.
        train.write_text('\n'.join([header,*rows[:-1],rows[-1].rsplit(',',1)[0]]) + '\n')
        approve(p,'H1')
        config = self.base / 'validation.json'
        write(config, {'strategy':'stratified','folds':3,'seed':42,
                       'rationale':'Controlled fixture','alternatives':'Random split','risks':'Imputation'})
        with contextlib.redirect_stderr(io.StringIO()) as error:
            call(p,'validation','--config',config,expect=2)
        self.assertIn('has the wrong field count', error.getvalue())
        self.assertFalse((p/'validation_folds.json').exists())

    def test_submission_bad_ids_and_nan_rejected(self):
        p = self.prepared(); c=read(p / 'competition.json'); sample=pd.read_csv(self.base / 'sample_submission.csv',dtype={'id':str})
        sample.loc[0,'id']='wrong'; dest=self.base / 'bad.csv'; sample.to_csv(dest,index=False)
        with self.assertRaises(Stop): validate_submission(c,dest)
        sample=pd.read_csv(self.base / 'sample_submission.csv',dtype={'id':str}); sample.loc[0,'target']=np.nan; sample.to_csv(dest,index=False)
        with self.assertRaises(Stop): validate_submission(c,dest)

    def test_init_never_overwrites(self):
        p = fixture(self.base); before=(p / 'competition.json').read_bytes()
        call(p,'init',expect=2)
        self.assertEqual((p / 'competition.json').read_bytes(),before)


    def test_repeat_run_same_seed_same_scores(self):
        p = self.prepared(); call(p,'baseline','--id','one')
        p2 = fixture(self.base / 'repeat'); approve(p2,'H1'); validation(p2); approve(p2,'H2'); call(p2,'baseline','--id','two')
        a = read(p / 'experiments/one/record.json'); b = read(p2 / 'experiments/two/record.json')
        self.assertEqual(a['cv_mean'],b['cv_mean'])
        np.testing.assert_allclose(pd.read_csv(p / 'experiments/one/oof.csv').prediction,pd.read_csv(p2 / 'experiments/two/oof.csv').prediction)

    def test_temporal_training_excludes_initial_block(self):
        p=self.prepared('regression','temporal'); call(p,'baseline','--id','temporal')
        r=read(p / 'experiments/temporal/record.json')
        self.assertLess(r['oof_coverage'],1.)
        call(p,'analyze','--id','temporal')
        analysis=read(p / 'analysis/temporal/summary.json')
        self.assertEqual(analysis['coverage'],r['oof_coverage'])

    def test_artifact_tampering_blocked(self):
        p=self.prepared(); call(p,'baseline','--id','one')
        f=p / 'experiments/one/oof.csv'; f.write_text(f.read_text()+'\n')
        call(p,'analyze','--id','one',expect=2)

    def test_temporal_ties_rejected(self):
        p=self.prepared(); c=read(p / 'competition.json'); tr,_,_=dataset(c)
        tr['time']='2020-01-01'; v=read(p / 'validation.json'); v['strategy']='temporal'
        with self.assertRaises(Stop): splits(tr,c,v,['x','z'])

    def test_training_failure_records_h5(self):
        from unittest.mock import patch
        p=self.prepared()
        with patch('modeling.pipeline',side_effect=ValueError('synthetic fit failure')):
            call(p,'baseline','--id','failure',expect=2)
        r=read(p / 'experiments/failure/record.json')
        self.assertEqual(r['status'],'failed')
        self.assertGreaterEqual(r['runtime_seconds'],0)
        self.assertEqual(read(p / 'state.json')['stage'],'H5')
        call(p,'baseline','--id','retry',expect=2)

    def test_h6_requires_h4(self):
        p=self.prepared()
        call(p,'approve','--gate','H6','--by','test','--evidence','no prior gates','--simulated',expect=2)

if __name__=='__main__': unittest.main()
